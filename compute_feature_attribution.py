"""
compute_feature_attribution.py

Axiomatic Feature Attribution for BCPGNN via 30-step Integrated Gradients (Sections 3.3.2 & 3.3.3).

Decomposes the predicted excess free energy Delta F into three physical sub-allocations:
  1. Per-Bead Conformational Attribution (Attr_bead[i], i in 1..N) -> f_bead
  2. Per-Junction Connectivity Attribution (Attr_junc[j], j in 1..N_junc) -> f_junc
  3. Global Chemical Pair Interaction Attribution (Attr_chem[a, b]) -> f_chem

Verifies the Completeness Axiom:
  sum(Attributions) == F(x) - F(x_baseline)

Supports:
  - Population mode: All 60 test polymers at their final trajectory step (population_macro_attribution.csv)
  - Targeted mode: Matched outlier vs. low-error control pairs (targeted_attribution_audit.json)
  - Statistical summary mode: Prints completeness verification, nominal (RMSE <= 1.50) vs. outlier (RMSE > 1.50)
    Welch's two-sample t-tests, and Spearman correlations with test RMSE.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
from scipy import stats

from pyg_dataset_loader import BCPGraphDataset
from model_BCP_GNN import BCPGNN


# ==============================================================================
# 1. INTEGRATED GRADIENTS CORE ENGINE (30-Step Midpoint Quadrature)
# ==============================================================================
def compute_integrated_gradients_single_graph(model, data, n_steps=30, device="cpu"):
    """
    Computes Integrated Gradients for a single BCPData graph using an n_steps
    midpoint quadrature path integral between the unperturbed baseline x^(0) and x.

    Baseline x^(0):
      - bead_x: zeros (reference state, no conformational fluctuation deviation)
      - block_alpha: zeros
      - junc_pair_feat: alpha_ab (dim 0) zeroed (no interfacial interaction contrast)
      - global_pair_feat: alpha_ab (dim 0) zeroed (no global chemical contrast)
    """
    model.eval()
    data = data.to(device)

    if not hasattr(data, "batch") or data.batch is None:
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

    # 1. Target tensors
    bx_target = data.bead_x.clone().detach()
    ba_target = data.block_alpha.clone().detach()
    jp_target = data.junc_pair_feat.clone().detach() if (hasattr(data, "junc_pair_feat") and data.junc_pair_feat is not None and data.junc_pair_feat.numel() > 0) else None
    gp_target = data.global_pair_feat.clone().detach() if (hasattr(data, "global_pair_feat") and data.global_pair_feat is not None and data.global_pair_feat.numel() > 0) else None

    # 2. Baseline tensors
    bx_base = torch.zeros_like(bx_target)
    ba_base = torch.zeros_like(ba_target)

    jp_base = jp_target.clone() if jp_target is not None else None
    if jp_base is not None and jp_base.shape[0] > 0:
        jp_base[:, 0] = 0.0  # Zero alpha_ab contrast, preserve topological lengths/signs

    gp_base = gp_target.clone() if gp_target is not None else None
    if gp_base is not None and gp_base.shape[0] > 0:
        gp_base[:, 0] = 0.0  # Zero alpha_ab contrast

    # 3. Target and Baseline predictions
    data_base = data.clone()
    data_base.batch = data.batch
    data_base.bead_x = bx_base
    data_base.block_alpha = ba_base
    if jp_base is not None:
        data_base.junc_pair_feat = jp_base
    if gp_base is not None:
        data_base.global_pair_feat = gp_base

    with torch.no_grad():
        f_base = model(data_base).item()
        f_target = model(data).item()

    delta_target = f_target - f_base

    # 4. Numerical quadrature path (midpoint rule: beta = (m - 0.5) / n_steps)
    step_alphas = [(m - 0.5) / float(n_steps) for m in range(1, n_steps + 1)]

    grad_bx_accum = torch.zeros_like(bx_target)
    grad_ba_accum = torch.zeros_like(ba_target)
    grad_jp_accum = torch.zeros_like(jp_target) if jp_target is not None else None
    grad_gp_accum = torch.zeros_like(gp_target) if gp_target is not None else None

    for alpha in step_alphas:
        data_interp = data.clone()
        data_interp.batch = data.batch

        bx_interp = (bx_base + alpha * (bx_target - bx_base)).requires_grad_(True)
        ba_interp = (ba_base + alpha * (ba_target - ba_base)).requires_grad_(True)
        data_interp.bead_x = bx_interp
        data_interp.block_alpha = ba_interp

        tensors_to_grad = [bx_interp, ba_interp]

        if jp_target is not None and jp_target.shape[0] > 0:
            jp_interp = (jp_base + alpha * (jp_target - jp_base)).requires_grad_(True)
            data_interp.junc_pair_feat = jp_interp
            tensors_to_grad.append(jp_interp)

        if gp_target is not None and gp_target.shape[0] > 0:
            gp_interp = (gp_base + alpha * (gp_target - gp_base)).requires_grad_(True)
            data_interp.global_pair_feat = gp_interp
            tensors_to_grad.append(gp_interp)

        y_interp = model(data_interp)
        grads = torch.autograd.grad(outputs=y_interp, inputs=tensors_to_grad, retain_graph=False)

        grad_bx_accum += grads[0]
        grad_ba_accum += grads[1]

        ptr = 2
        if jp_target is not None and jp_target.shape[0] > 0:
            grad_jp_accum += grads[ptr]
            ptr += 1
        if gp_target is not None and gp_target.shape[0] > 0:
            grad_gp_accum += grads[ptr]

    # 5. Multiply by (x_target - x_base) / n_steps
    attr_bx = ((bx_target - bx_base) * (grad_bx_accum / float(n_steps))).detach()
    attr_ba = ((ba_target - ba_base) * (grad_ba_accum / float(n_steps))).detach()
    attr_jp = (((jp_target - jp_base) * (grad_jp_accum / float(n_steps))).detach()
               if jp_target is not None and jp_target.shape[0] > 0 else None)
    attr_gp = (((gp_target - gp_base) * (grad_gp_accum / float(n_steps))).detach()
               if gp_target is not None and gp_target.shape[0] > 0 else None)

    sum_attr = attr_bx.sum().item() + attr_ba.sum().item()
    if attr_jp is not None:
        sum_attr += attr_jp.sum().item()
    if attr_gp is not None:
        sum_attr += attr_gp.sum().item()

    completeness_err = abs(sum_attr - delta_target)
    completeness_rel_err = (completeness_err / (abs(delta_target) + 1e-6)) * 100.0

    # 6. Physical feature aggregations
    per_bead_attr = attr_bx.sum(dim=1).cpu().numpy()  # [N]

    bead_block = data.bead_block.cpu().numpy()
    n_blocks = int(np.max(bead_block)) + 1
    per_block_attr = np.zeros(n_blocks, dtype=np.float32)
    for b in range(n_blocks):
        per_block_attr[b] = np.sum(per_bead_attr[bead_block == b])
        if b < attr_ba.shape[0]:
            per_block_attr[b] += attr_ba[b].sum().item()

    per_junc_attr = []
    if attr_jp is not None and hasattr(data, "junc_pair_index") and data.junc_pair_index is not None:
        jp_idx = data.junc_pair_index.cpu().numpy()
        jp_sums = attr_jp.sum(dim=1).cpu().numpy()
        for uj in np.unique(jp_idx):
            per_junc_attr.append(float(np.sum(jp_sums[jp_idx == uj])))
    per_junc_attr = np.array(per_junc_attr, dtype=np.float32)

    per_chem_attr = attr_gp.sum(dim=1).cpu().numpy() if attr_gp is not None else np.array([])

    s_bead = float(np.sum(np.abs(per_bead_attr)))
    s_junc = float(np.sum(np.abs(per_junc_attr))) if len(per_junc_attr) > 0 else 0.0
    s_chem = float(np.sum(np.abs(per_chem_attr))) if len(per_chem_attr) > 0 else 0.0
    s_total = s_bead + s_junc + s_chem + 1e-12

    macro_fractions = {
        "f_bead": s_bead / s_total,
        "f_junc": s_junc / s_total,
        "f_chem": s_chem / s_total,
        "s_bead": s_bead,
        "s_junc": s_junc,
        "s_chem": s_chem,
        "s_total": s_total,
    }

    return {
        "f_target": f_target,
        "f_base": f_base,
        "delta_target": delta_target,
        "sum_attr": sum_attr,
        "completeness_err": completeness_err,
        "completeness_rel_err": completeness_rel_err,
        "per_bead_attr": per_bead_attr,
        "per_block_attr": per_block_attr,
        "per_junc_attr": per_junc_attr,
        "per_chem_attr": per_chem_attr,
        "macro_fractions": macro_fractions,
    }


# ==============================================================================
# 2. TARGETED OUTLIER VS MATCHED-CONTROL AUDIT (Section 3.3.3)
# ==============================================================================
TARGETED_PAIRS = [
    {
        "pair_id": "pair1_attractive_diblock",
        "name": "Attractive Intermixing Saturation",
        "outlier_bcp": 280,  # Rank 2 outlier, RMSE=3.324, N=30, a_14=18.7
        "control_bcp": 261,  # Control diblock, RMSE=0.402, N=11, a_25=18.7
    },
    {
        "pair_id": "pair2_degree4_star",
        "name": "Quaternary Junction Hub Coordination",
        "outlier_bcp": 250,  # Rank 3 outlier, RMSE=2.975, 4-arm star hub
        "control_bcp": 255,  # Control 4-arm star, RMSE=0.803
    },
    {
        "pair_id": "pair3_linear_multiblock",
        "name": "Linear 5-Block Domain Frustration",
        "outlier_bcp": 295,  # Rank 1 outlier, RMSE=5.286, 5-block linear
        "control_bcp": 257,  # Rank 7 outlier / control, RMSE=2.492, 5-block linear
    }
]


def run_targeted_attribution_audit(dataset, model, device, out_dir, n_steps=30):
    os.makedirs(out_dir, exist_ok=True)
    results = []

    print("\n" + "=" * 70)
    print(" EXECUTING TARGETED FEATURE ATTRIBUTION AUDIT (OUTLIERS VS CONTROLS)")
    print("=" * 70)

    bcp_to_sample = {}
    for idx in range(len(dataset)):
        b, si, c = dataset._index[idx]
        if c == 0:
            if b not in bcp_to_sample or si > bcp_to_sample[b][0]:
                bcp_to_sample[b] = (si, idx)

    for pair in TARGETED_PAIRS:
        print(f"\nEvaluating Pair: {pair['name']}")
        for role, bcp_id in [("outlier", pair["outlier_bcp"]), ("control", pair["control_bcp"])]:
            if bcp_id not in bcp_to_sample:
                continue
            si, s_idx = bcp_to_sample[bcp_id]
            data = dataset.get(s_idx)

            ig_res = compute_integrated_gradients_single_graph(model, data, n_steps=n_steps, device=device)
            mf = ig_res["macro_fractions"]

            print(f"  [{role.upper()}] bcp{bcp_id} (step {si}): Target dF={ig_res['f_target']:.2f}, "
                  f"Baseline dF={ig_res['f_base']:.2f}, Completeness Err={ig_res['completeness_rel_err']:.2f}%")
            print(f"    Macro Allocations: Beads={mf['f_bead']*100:.1f}%, "
                  f"Junctions={mf['f_junc']*100:.1f}%, Chemical Alpha={mf['f_chem']*100:.1f}%")

            results.append({
                "pair_id": pair["pair_id"],
                "role": role,
                "bcp_id": bcp_id,
                "step": si,
                "f_target": ig_res["f_target"],
                "f_base": ig_res["f_base"],
                "delta_target": ig_res["delta_target"],
                "completeness_rel_err": ig_res["completeness_rel_err"],
                "f_bead": mf["f_bead"],
                "f_junc": mf["f_junc"],
                "f_chem": mf["f_chem"],
                "s_total": mf["s_total"],
                "per_bead_attr": ig_res["per_bead_attr"].tolist(),
                "per_block_attr": ig_res["per_block_attr"].tolist(),
            })

    out_json = os.path.join(out_dir, "targeted_attribution_audit.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved targeted attribution results -> {out_json}")
    return results


# ==============================================================================
# 3. POPULATION-WIDE MACRO ATTRIBUTION (Section 3.3.2)
# ==============================================================================
def run_population_attribution(dataset, model, device, out_dir, n_steps=30):
    os.makedirs(out_dir, exist_ok=True)
    bcp_to_sample = {}
    for idx in range(len(dataset)):
        b, si, c = dataset._index[idx]
        if c == 0:
            if b not in bcp_to_sample or si > bcp_to_sample[b][0]:
                bcp_to_sample[b] = (si, idx)

    print("\n" + "=" * 70)
    print(f" RUNNING POPULATION ATTRIBUTION ACROSS {len(bcp_to_sample)} TEST ARCHITECTURES")
    print("=" * 70)

    rows = []
    for count, (b_id, (si, s_idx)) in enumerate(sorted(bcp_to_sample.items())):
        data = dataset.get(s_idx)
        ig_res = compute_integrated_gradients_single_graph(model, data, n_steps=n_steps, device=device)
        mf = ig_res["macro_fractions"]

        rows.append({
            "bcp_id": int(b_id),
            "step": int(si),
            "f_target": float(ig_res["f_target"]),
            "f_base": float(ig_res["f_base"]),
            "delta_target": float(ig_res["delta_target"]),
            "completeness_rel_err": float(ig_res["completeness_rel_err"]),
            "f_bead": float(mf["f_bead"]),
            "f_junc": float(mf["f_junc"]),
            "f_chem": float(mf["f_chem"]),
            "s_bead": float(mf["s_bead"]),
            "s_junc": float(mf["s_junc"]),
            "s_chem": float(mf["s_chem"]),
            "s_total": float(mf["s_total"]),
        })

        if (count + 1) % 10 == 0 or (count + 1) == len(bcp_to_sample):
            print(f"  Evaluated {count+1}/{len(bcp_to_sample)} test chains (bcp{b_id}: rel err={ig_res['completeness_rel_err']:.2f}%)")

    df_pop = pd.DataFrame(rows)
    csv_out = os.path.join(out_dir, "population_macro_attribution.csv")
    df_pop.to_csv(csv_out, index=False)
    print(f"Saved population macro attribution -> {csv_out}")
    return df_pop


# ==============================================================================
# 4. STATISTICAL SUMMARY & WELCH'S T-TEST ANALYSIS (Sections 3.3.2 & 3.3.3)
# ==============================================================================
def print_statistical_summary(out_dir, tsne_dir):
    pop_csv = os.path.join(out_dir, "population_macro_attribution.csv")
    targeted_json = os.path.join(out_dir, "targeted_attribution_audit.json")
    tsne_csv = os.path.join(tsne_dir, "tsne_three_clusters_data.csv")

    if os.path.exists(pop_csv):
        pop_df = pd.read_csv(pop_csv)
        print("\n" + "=" * 75)
        print(" POPULATION-WIDE FEATURE ATTRIBUTION SUMMARY (60 Test Architectures)")
        print("=" * 75)
        print(f"Completeness Relative Error (%):")
        print(f"  Mean   : {pop_df['completeness_rel_err'].mean():.3f}%")
        print(f"  Median : {pop_df['completeness_rel_err'].median():.3f}%")
        print(f"  Fraction < 2% error: {(pop_df['completeness_rel_err'] < 2.0).mean()*100:.1f}%")

        print(f"\nMacro Attribution Allocation (Mean +/- SD | Median):")
        for col, label in [("f_bead", "Conformational Beads (f_bead)"),
                           ("f_chem", "Chemical Pairs       (f_chem)"),
                           ("f_junc", "Junction Hubs        (f_junc)")]:
            print(f"  {label} : {pop_df[col].mean()*100:.2f}% +/- {pop_df[col].std()*100:.2f}% "
                  f"(median: {pop_df[col].median()*100:.2f}%)")

        if os.path.exists(tsne_csv):
            tsne_ref = pd.read_csv(tsne_csv)
            merged_pop = pd.merge(pop_df, tsne_ref, on="bcp_id", how="left")
            nominal = merged_pop[merged_pop["loss_rmse"] <= 1.50]
            outliers = merged_pop[merged_pop["loss_rmse"] > 1.50]

            print(f"\nStratification by Predictive Error Tier (Mean +/- SEM):")
            for name, grp in [("Nominal Chains (RMSE <= 1.50)", nominal),
                              ("Outlier Chains (RMSE > 1.50)", outliers)]:
                n_g = len(grp)
                print(f"  {name} (n={n_g}):")
                for col in ["f_bead", "f_chem", "f_junc"]:
                    m = grp[col].mean() * 100.0
                    sem = (grp[col].std() / np.sqrt(n_g)) * 100.0
                    print(f"    {col}: {m:.2f}% +/- {sem:.2f}%")

            t_b, p_b = stats.ttest_ind(outliers["f_bead"], nominal["f_bead"], equal_var=False)
            t_c, p_c = stats.ttest_ind(outliers["f_chem"], nominal["f_chem"], equal_var=False)
            t_j, p_j = stats.ttest_ind(outliers["f_junc"], nominal["f_junc"], equal_var=False)
            print(f"\n  Two-tailed Welch's t-test (Outlier vs Nominal):")
            print(f"    f_bead: t = {t_b:.3f}, p = {p_b:.4f}")
            print(f"    f_chem: t = {t_c:.3f}, p = {p_c:.4f}")
            print(f"    f_junc: t = {t_j:.3f}, p = {p_j:.4f}")

    if os.path.exists(targeted_json):
        with open(targeted_json, "r") as f:
            targeted = json.load(f)
        print("\n" + "=" * 75)
        print(" TARGETED CASE-STUDY AUDITS (Outliers vs Matched Controls)")
        print("=" * 75)
        for item in targeted:
            print(f"[{item['pair_id']}] {item['role'].upper():7s} bcp{item['bcp_id']:3d}: "
                  f"Target dF={item['f_target']:6.2f}, Base dF={item['f_base']:5.2f} | "
                  f"Bead={item['f_bead']*100:5.1f}%, Junc={item['f_junc']*100:4.1f}%, Chem={item['f_chem']*100:5.1f}% | "
                  f"S_total={item['s_total']:5.1f}")


# ==============================================================================
# 5. MAIN CLI DRIVER
# ==============================================================================
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Computes 30-step Integrated Gradients feature attribution for BCPGNN.")
    parser.add_argument("--graph_data_dir", type=str, default=os.path.join(base_dir, "graph_data"))
    parser.add_argument("--training_runs_dir", type=str, default=os.path.join(base_dir, "training_runs"))
    parser.add_argument("--model_name", type=str, default="bipartite_dir1_jenc-deepsets_rj1_ra-deepsets")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_dir, "attribution_analysis"))
    parser.add_argument("--tsne_dir", type=str, default=os.path.join(base_dir, "tsne_analysis"))
    parser.add_argument("--eval_mode", type=str, default="both", choices=["targeted", "population", "both", "summary_only"])
    parser.add_argument("--n_steps_ig", type=int, default=30)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.eval_mode == "summary_only":
        print_statistical_summary(args.output_dir, args.tsne_dir)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    summary_path = os.path.join(args.training_runs_dir, f"{args.model_name}_summary.json")
    with open(summary_path, "r") as f:
        summary = json.load(f)
    bp = summary["best_params"]
    cell = summary["cell"]

    model = BCPGNN(
        view=cell.get("view", "bipartite"),
        directed=cell.get("directed", True),
        junction_encoder=cell.get("junction_encoder", "deepsets"),
        readout_junctions=cell.get("readout_junctions", True),
        readout_alpha_mode=cell.get("readout_alpha_mode", "deepsets"),
        hidden=bp.get("hidden", 64),
        block_enc_hidden=bp.get("block_enc_hidden", 128),
        block_enc_layers=bp.get("block_enc_layers", 4),
        n_mp_layers=bp.get("n_mp_layers", 6),
        msg_hidden=bp.get("msg_hidden", 256),
        msg_layers=bp.get("msg_layers", 1),
        update_layers=bp.get("update_layers", 1),
        readout_hidden=bp.get("readout_hidden", 256),
        readout_layers=bp.get("readout_layers", 1),
        act=bp.get("act", "leaky"),
        dropout=bp.get("dropout", 0.0),
        alpha_desc_dim=64,
    )

    model_weights = os.path.join(args.training_runs_dir, f"{args.model_name}_best.pt")
    state_dict = torch.load(model_weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("Model initialized and weights loaded.")

    print(f"Loading test dataset from {args.graph_data_dir}...")
    test_dataset = BCPGraphDataset(
        root=args.graph_data_dir,
        split="test",
        view=cell.get("view", "bipartite"),
        target="cumulative",
        include_reference=False,
        bidirectional=True
    )

    if args.eval_mode in ("targeted", "both"):
        run_targeted_attribution_audit(test_dataset, model, device, args.output_dir, n_steps=args.n_steps_ig)

    if args.eval_mode in ("population", "both"):
        run_population_attribution(test_dataset, model, device, args.output_dir, n_steps=args.n_steps_ig)

    test_dataset.close()
    print_statistical_summary(args.output_dir, args.tsne_dir)
    print("\nFeature attribution pipeline complete!")


if __name__ == "__main__":
    main()
