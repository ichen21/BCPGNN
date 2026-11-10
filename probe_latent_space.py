"""
probe_latent_space.py

Extracts learned internal latent representations from the trained SOTA BCPGNN model (Section 3.3.1):
  1. Graph-level topological pooled representation: g_pool in R^64
  2. Global chemical interaction Deep Sets representation: z_alpha in R^64
  3. Joint latent representation entering final readout: g_joint = [g_pool || z_alpha] in R^128

Performs t-SNE dimensionality reduction on the learned latent spaces across the training and testing sets,
evaluates Spearman rank correlations with total chain length N and test RMSE, and exports latent
embeddings and arrays to tsne_analysis/.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy import stats

from pyg_dataset_loader import BCPGraphDataset
from model_BCP_GNN import BCPGNN


# ==============================================================================
# 1. LATENT EXTRACTION WRAPPER
# ==============================================================================
def extract_batch_latent(model, data):
    """
    Performs forward pass up to readout, extracting:
      - g_pool: mean-pooled block/junction representation after message passing [B, 64]
      - z_alpha: global chemical interaction Deep Sets representation [B, 64]
      - g_joint: concatenated latent vector entering final readout MLP [B, 128]
      - dF_pred: final scalar free energy prediction [B]
    """
    h = model._init_nodes(data)
    ef = model._edge_features(data)
    for layer in model.layers:
        h = layer(h, data.edge_index, ef, data.num_nodes)

    if model.readout_junctions or model.view == "blockonly":
        pool_mask = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)
    else:
        pool_mask = data.node_kind == 0

    num_graphs = int(data.batch.max().item()) + 1 if hasattr(data, "batch") and data.batch is not None else 1
    batch_vec = data.batch[pool_mask] if hasattr(data, "batch") and data.batch is not None else torch.zeros(
        h[pool_mask].shape[0], dtype=torch.long, device=h.device
    )

    g_pool = scatter(h[pool_mask], batch_vec, dim=0, dim_size=num_graphs, reduce="mean")

    if model.readout_alpha:
        if model.readout_alpha_mode == "deepsets" and model.alpha_deepsets is not None:
            if hasattr(data, "global_pair_feat") and data.global_pair_feat is not None and data.global_pair_feat.numel() > 0:
                pair_graph = data.global_pair_graph if hasattr(data, "global_pair_graph") else torch.zeros(
                    data.global_pair_feat.shape[0], dtype=torch.long, device=data.global_pair_feat.device
                )
                z_alpha = model.alpha_deepsets(data.global_pair_feat, pair_graph, num_graphs)
            else:
                z_alpha = torch.zeros((num_graphs, model.alpha_desc_dim), device=g_pool.device)
        else:
            z_alpha = data.u
        g_joint = torch.cat([g_pool, z_alpha], dim=1)
    else:
        z_alpha = None
        g_joint = g_pool

    dF_pred = model.readout(g_joint).squeeze(-1)

    return {
        "g_pool": g_pool.detach().cpu().numpy(),
        "z_alpha": z_alpha.detach().cpu().numpy() if z_alpha is not None else None,
        "g_joint": g_joint.detach().cpu().numpy(),
        "dF_pred": dF_pred.detach().cpu().numpy(),
    }


# ==============================================================================
# 2. RUN EXTRACTION ACROSS DATASET
# ==============================================================================
def run_dataset_probing(dataset, model, device, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()

    sample_bcp = []
    sample_step = []
    sample_chain = []
    sample_y_true = []
    sample_y_pred = []

    list_g_pool = []
    list_z_alpha = []
    list_g_joint = []

    print(f"Extracting latent representations across {len(dataset)} samples...")
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = batch.to(device)
            res = extract_batch_latent(model, batch)

            list_g_pool.append(res["g_pool"])
            if res["z_alpha"] is not None:
                list_z_alpha.append(res["z_alpha"])
            list_g_joint.append(res["g_joint"])

            sample_y_pred.append(res["dF_pred"])
            sample_y_true.append(batch.y.detach().cpu().numpy().flatten())

            sample_bcp.extend(batch.bcp.cpu().tolist() if hasattr(batch.bcp, "cpu") else [int(x) for x in batch.bcp])
            sample_step.extend(batch.step.cpu().tolist() if hasattr(batch.step, "cpu") else [int(x) for x in batch.step])
            sample_chain.extend(batch.chain.cpu().tolist() if hasattr(batch.chain, "cpu") else [int(x) for x in batch.chain])

            if (i + 1) % 50 == 0 or (i + 1) == len(loader):
                print(f"  Processed batch {i+1}/{len(loader)}")

    g_pool_arr = np.concatenate(list_g_pool, axis=0)
    z_alpha_arr = np.concatenate(list_z_alpha, axis=0) if list_z_alpha else None
    g_joint_arr = np.concatenate(list_g_joint, axis=0)
    y_pred_arr = np.concatenate(sample_y_pred, axis=0)
    y_true_arr = np.concatenate(sample_y_true, axis=0)

    df_samples = pd.DataFrame({
        "bcp_id": sample_bcp,
        "step": sample_step,
        "chain": sample_chain,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "abs_err": np.abs(y_pred_arr - y_true_arr),
        "sq_err": (y_pred_arr - y_true_arr) ** 2,
    })

    return {
        "df_samples": df_samples,
        "g_pool": g_pool_arr,
        "z_alpha": z_alpha_arr,
        "g_joint": g_joint_arr,
    }


# ==============================================================================
# 3. AGGREGATION BY STEP AND POLYMER
# ==============================================================================
def aggregate_latent_representations(probing_results, split_name="test"):
    df_s = probing_results["df_samples"]
    g_pool = probing_results["g_pool"]
    z_alpha = probing_results["z_alpha"]
    g_joint = probing_results["g_joint"]

    # 1. Step-level aggregation: (bcp_id, step)
    step_groups = df_s.groupby(["bcp_id", "step"])
    step_records = []
    step_g_pool = []
    step_z_alpha = []
    step_g_joint = []

    for (b_id, step_val), indices in step_groups.groups.items():
        idx = indices.values
        step_records.append({
            "bcp_id": int(b_id),
            "step": int(step_val),
            "split": split_name,
            "loss_rmse": float(np.sqrt(df_s.loc[idx, "sq_err"].mean())),
            "loss_mae": float(df_s.loc[idx, "abs_err"].mean()),
        })
        step_g_pool.append(g_pool[idx].mean(axis=0))
        if z_alpha is not None:
            step_z_alpha.append(z_alpha[idx].mean(axis=0))
        step_g_joint.append(g_joint[idx].mean(axis=0))

    df_step = pd.DataFrame(step_records)
    arr_step_g_pool = np.array(step_g_pool, dtype=np.float32)
    arr_step_g_joint = np.array(step_g_joint, dtype=np.float32)
    arr_step_z_alpha = np.array(step_z_alpha, dtype=np.float32) if step_z_alpha else None

    # 2. Chain-level aggregation: (bcp_id)
    chain_groups = df_s.groupby("bcp_id")
    chain_records = []
    chain_g_pool = []
    chain_z_alpha = []
    chain_g_joint = []

    for b_id, indices in chain_groups.groups.items():
        idx = indices.values
        chain_records.append({
            "bcp_id": int(b_id),
            "split": split_name,
            "loss_rmse": float(np.sqrt(df_s.loc[idx, "sq_err"].mean())),
            "loss_mae": float(df_s.loc[idx, "abs_err"].mean()),
        })
        chain_g_pool.append(g_pool[idx].mean(axis=0))
        if z_alpha is not None:
            chain_z_alpha.append(z_alpha[idx].mean(axis=0))
        chain_g_joint.append(g_joint[idx].mean(axis=0))

    df_chain = pd.DataFrame(chain_records)
    arr_chain_g_pool = np.array(chain_g_pool, dtype=np.float32)
    arr_chain_g_joint = np.array(chain_g_joint, dtype=np.float32)
    arr_chain_z_alpha = np.array(chain_z_alpha, dtype=np.float32) if chain_z_alpha else None

    return {
        "df_step": df_step,
        "df_chain": df_chain,
        "arr_step_g_pool": arr_step_g_pool,
        "arr_step_g_joint": arr_step_g_joint,
        "arr_step_z_alpha": arr_step_z_alpha,
        "arr_chain_g_pool": arr_chain_g_pool,
        "arr_chain_g_joint": arr_chain_g_joint,
        "arr_chain_z_alpha": arr_chain_z_alpha,
    }


# ==============================================================================
# 4. MAIN CLI DRIVER
# ==============================================================================
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Probes internal latent representations of BCPGNN.")
    parser.add_argument("--graph_data_dir", type=str, default=os.path.join(base_dir, "graph_data"))
    parser.add_argument("--training_runs_dir", type=str, default=os.path.join(base_dir, "training_runs"))
    parser.add_argument("--model_name", type=str, default="bipartite_dir1_jenc-deepsets_rj1_ra-deepsets")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_dir, "tsne_analysis"))
    parser.add_argument("--tsne_ref_csv", type=str, default="tsne_three_clusters_data.csv")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--include_train", action="store_true", help="Also extract latent representations for the 210 training chains.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Load summary to instantiate SOTA model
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
    print("Loaded SOTA BCPGNN model weights successfully.")

    # 2. Probe Test Set
    print(f"\nLoading test dataset from {args.graph_data_dir}...")
    test_dataset = BCPGraphDataset(
        root=args.graph_data_dir,
        split="test",
        view=cell.get("view", "bipartite"),
        target="cumulative",
        include_reference=False,
        bidirectional=True
    )
    test_probing = run_dataset_probing(test_dataset, model, device, batch_size=args.batch_size)
    test_reduced = aggregate_latent_representations(test_probing, split_name="test")
    test_dataset.close()

    # Export test high-dimensional latent arrays
    npz_out = os.path.join(args.output_dir, "latent_representations.npz")
    np.savez_compressed(
        npz_out,
        chain_g_pool=test_reduced["arr_chain_g_pool"],
        chain_g_pooled=test_reduced["arr_chain_g_pool"],
        chain_g_joint=test_reduced["arr_chain_g_joint"],
        chain_z_alpha=test_reduced["arr_chain_z_alpha"] if test_reduced["arr_chain_z_alpha"] is not None else np.array([]),
        step_g_pool=test_reduced["arr_step_g_pool"],
        step_g_pooled=test_reduced["arr_step_g_pool"],
        step_g_joint=test_reduced["arr_step_g_joint"],
    )
    print(f"Saved test latent representations -> {npz_out}")

    # Dimensionality reduction on test chain latent spaces (Section 3.3.1)
    chain_df = test_reduced["df_chain"].copy()
    X_topo_norm = StandardScaler().fit_transform(test_reduced["arr_chain_g_pool"])
    emb_topo = TSNE(n_components=2, perplexity=min(20, len(chain_df) - 1), random_state=42, max_iter=2500).fit_transform(X_topo_norm)

    X_joint_norm = StandardScaler().fit_transform(test_reduced["arr_chain_g_joint"])
    emb_joint = TSNE(n_components=2, perplexity=min(20, len(chain_df) - 1), random_state=42, max_iter=2500).fit_transform(X_joint_norm)

    chain_df["topo_tsne_1"] = emb_topo[:, 0]
    chain_df["topo_tsne_2"] = emb_topo[:, 1]
    chain_df["joint_tsne_1"] = emb_joint[:, 0]
    chain_df["joint_tsne_2"] = emb_joint[:, 1]

    tsne_csv = os.path.join(args.output_dir, args.tsne_ref_csv)
    if not os.path.exists(tsne_csv):
        raise FileNotFoundError(f"Reference cluster metadata CSV not found: {tsne_csv}. Run analyze_tsne_clusters.py first.")
    ref_df = pd.read_csv(tsne_csv)
    ref_cols = [c for c in ["bcp_id", "cluster_id", "cluster_name", "total_N", "n_blocks", "is_branched", "max_junc_deg", "tsne_1", "tsne_2"] if c in ref_df.columns]
    merged = pd.merge(chain_df, ref_df[ref_cols], on="bcp_id", how="left")

    csv_path = os.path.join(args.output_dir, "latent_probed_chain_embeddings.csv")
    merged.to_csv(csv_path, index=False)
    print(f"Saved probed test chain embeddings -> {csv_path}")

    # Print quantitative latent space correlations (Section 3.3.1)
    print("\n" + "=" * 70)
    print(" LATENT SPACE CORRELATION SUMMARY (60 Test Polymers, Section 3.3.1)")
    print("=" * 70)
    corr_topo_N = stats.spearmanr(merged["topo_tsne_1"], merged["total_N"])
    corr_joint_N = stats.spearmanr(merged["joint_tsne_1"], merged["total_N"])
    corr_joint_loss = stats.spearmanr(merged["joint_tsne_1"], merged["loss_rmse"])
    print(f"  g_pool  t-SNE 1 vs total_N   : Spearman rho = {corr_topo_N.statistic:.4f} (p = {corr_topo_N.pvalue:.4e})")
    print(f"  g_joint t-SNE 1 vs total_N   : Spearman rho = {corr_joint_N.statistic:.4f} (p = {corr_joint_N.pvalue:.4e})")
    print(f"  g_joint t-SNE 1 vs Test RMSE : Spearman rho = {corr_joint_loss.statistic:.4f} (p = {corr_joint_loss.pvalue:.4e})")

    # 3. Optional Train Set Probing
    if args.include_train:
        print(f"\nLoading train dataset from {args.graph_data_dir}...")
        train_dataset = BCPGraphDataset(
            root=args.graph_data_dir,
            split="train",
            view=cell.get("view", "bipartite"),
            target="cumulative",
            include_reference=False,
            bidirectional=True
        )
        train_probing = run_dataset_probing(train_dataset, model, device, batch_size=args.batch_size)
        train_reduced = aggregate_latent_representations(train_probing, split_name="train")
        train_dataset.close()

        train_npz_out = os.path.join(args.output_dir, "train_latent_representations.npz")
        np.savez_compressed(
            train_npz_out,
            bcp_ids=train_reduced["df_chain"]["bcp_id"].values,
            chain_g_pool=train_reduced["arr_chain_g_pool"],
            chain_g_pooled=train_reduced["arr_chain_g_pool"],
            chain_z_alpha=train_reduced["arr_chain_z_alpha"] if train_reduced["arr_chain_z_alpha"] is not None else np.array([]),
            chain_g_joint=train_reduced["arr_chain_g_joint"],
            step_bcp_ids=train_reduced["df_step"]["bcp_id"].values,
            step_steps=train_reduced["df_step"]["step"].values,
            step_g_pool=train_reduced["arr_step_g_pool"],
            step_g_pooled=train_reduced["arr_step_g_pool"],
            step_g_joint=train_reduced["arr_step_g_joint"],
        )
        print(f"Saved train latent representations -> {train_npz_out}")


if __name__ == "__main__":
    main()
