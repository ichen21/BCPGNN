"""
analyze_tsne_clusters.py

Performs quantitative structural and error analysis corresponding to Section 3.2 and Table 3 of the manuscript:
  1. Categorizes the 270 train+test polymers into the 3 structural regimes identified in the 63-D t-SNE manifold:
     - Cluster 1: Dense linear A-B diblocks centered near (-19.6, 11.4)
     - Cluster 2: Dense inverted linear B-A diblocks centered near (-22.3, -11.4)
     - Cluster 3: Sparse multiblock (N_b in {3, 4, 5}) and branched tree-like architectures
     Exports categorized metadata to tsne_analysis/tsne_three_clusters_data.csv.
  2. Evaluates Pearson r and Spearman rho correlations (and p-values) between macromolecular descriptors
     and SOTA Deep Sets test RMSE across all 60 held-out test polymers (Table 3).
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy import stats


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Analyze structural t-SNE clusters and Table 3 RMSE correlations.")
    parser.add_argument("--tsne_dir", type=str, default=os.path.join(base_dir, "tsne_analysis"))
    parser.add_argument("--bcp_dir", type=str, default=os.path.join(base_dir, "graph_data"))
    args = parser.parse_args()

    tsne_dir = args.tsne_dir
    bcp_dir = args.bcp_dir

    csv_path = os.path.join(tsne_dir, "tsne_train_test_plot1_structure_embeddings.csv")
    df = pd.read_csv(csv_path, na_values=["None", "nan", "NaN"])

    # Cluster masks in 63-D structure t-SNE space
    c1_mask = ((df["tsne_1"] >= -25) & (df["tsne_1"] <= -15) & (df["tsne_2"] >= 6) & (df["tsne_2"] <= 16))
    c2_mask = ((df["tsne_1"] >= -27) & (df["tsne_1"] <= -17) & (df["tsne_2"] >= -17.5) & (df["tsne_2"] <= -5))

    df["cluster_id"] = 3
    df.loc[c1_mask, "cluster_id"] = 1
    df.loc[c2_mask, "cluster_id"] = 2

    df["cluster_name"] = "Cluster 3 (Sparse / Complex Multi-blocks)"
    df.loc[c1_mask, "cluster_name"] = "Cluster 1: Dense A-B Diblocks [(-20, 12)]"
    df.loc[c2_mask, "cluster_name"] = "Cluster 2: Dense B-A Diblocks [(-25, -10)]"

    # Extract detailed polymer and interaction descriptors for every chain
    rows = []
    for _, r in df.iterrows():
        b = int(r["bcp_id"])
        p_path = os.path.join(bcp_dir, f"bcp{b}", f"bcp{b}_parameters.csv")
        mat_path = os.path.join(bcp_dir, f"bcp{b}", "bcp_interaction_matrix.csv")

        with open(p_path, "r") as f:
            lines = f.read().strip().split("\n")
        blen = [float(x) for x in lines[0].split(",") if x.strip()]
        btype = [int(float(x)) for x in lines[1].split(",") if x.strip()]
        jb_rows = [[float(x) for x in l.split(",") if x.strip()] for l in lines[2:] if l.strip()]

        n_blocks = len(blen)
        total_N = sum(blen)
        seq_str = "-".join(str(t) for t in btype)
        unique_types = sorted(list(set(btype)))
        n_unique_types = len(unique_types)

        max_junc_deg = 0
        is_branched = False
        if jb_rows:
            jb_mat = np.abs(np.array(jb_rows))
            degrees = (jb_mat > 0).sum(axis=1)
            max_junc_deg = int(degrees.max())
            is_branched = bool(max_junc_deg > 2)

        mat = np.loadtxt(mat_path, delimiter=",", ndmin=2)
        m = mat.shape[0]
        off_diag = [float(mat[i, j]) for i in range(m) for j in range(i + 1, m)]
        min_offdiag = min(off_diag) if off_diag else 25.0
        max_offdiag = max(off_diag) if off_diag else 25.0
        span_offdiag = max_offdiag - min_offdiag

        all_alphas = off_diag + [25.0]
        span_all = max(all_alphas) - min(all_alphas)
        max_dev_25 = max(abs(a - 25.0) for a in off_diag) if off_diag else 0.0

        rows.append({
            "bcp_id": b,
            "cluster_id": int(r["cluster_id"]),
            "cluster_name": r["cluster_name"],
            "tsne_1": float(r["tsne_1"]),
            "tsne_2": float(r["tsne_2"]),
            "split": r["split"],
            "loss_rmse": float(r["loss_rmse"]) if pd.notna(r["loss_rmse"]) else np.nan,
            "n_blocks": n_blocks,
            "total_N": total_N,
            "seq_str": seq_str,
            "unique_types": tuple(unique_types),
            "n_unique_types": n_unique_types,
            "max_junc_deg": max_junc_deg,
            "is_branched": is_branched,
            "blen": blen,
            "btype": btype,
            "min_offdiag": min_offdiag,
            "max_offdiag": max_offdiag,
            "span_offdiag": span_offdiag,
            "span_all": span_all,
            "max_dev_25": max_dev_25,
            "chi_N_span_all": total_N * span_all / 25.0,
            "chi_N_max_dev": total_N * max_dev_25 / 25.0,
        })

    full_df = pd.DataFrame(rows)

    print("=" * 75)
    print(" 1. COMPREHENSIVE CLUSTER STRUCTURAL BREAKDOWN (Section 3.2.1)")
    print("=" * 75)

    for cid in [1, 2, 3]:
        sub = full_df[full_df["cluster_id"] == cid]
        cname = sub["cluster_name"].iloc[0]
        n_tot = len(sub)
        n_tr = len(sub[sub["split"] == "train"])
        n_te = len(sub[sub["split"] == "test"])
        c_x = sub["tsne_1"].mean()
        c_y = sub["tsne_2"].mean()

        print(f"\n>>> {cname} <<<")
        print(f"  Count: {n_tot} total ({n_tr} Train, {n_te} Test)")
        print(f"  Empirical Center: ({c_x:.2f}, {c_y:.2f})")
        print(f"  Block count distribution: {sub['n_blocks'].value_counts().to_dict()}")
        print(f"  Dominant Sequences: {sub['seq_str'].value_counts().head(4).to_dict()}")
        print(f"  Max Junction Degree: {sub['max_junc_deg'].value_counts().to_dict()}")
        print(f"  Branched Architecture Count: {sub['is_branched'].sum()} / {n_tot} ({sub['is_branched'].mean()*100:.1f}%)")
        print(f"  Chain Length N: mean={sub['total_N'].mean():.1f}, min={sub['total_N'].min():.1f}, max={sub['total_N'].max():.1f}")

        test_losses = sub[sub["split"] == "test"]["loss_rmse"].dropna()
        if len(test_losses) > 0:
            print(f"  Test Loss RMSE: mean={test_losses.mean():.3f}, median={test_losses.median():.3f}, "
                  f"min={test_losses.min():.3f}, max={test_losses.max():.3f}")

    # Save categorized CSV (preserving original schema used by downstream scripts)
    export_cols = [
        "bcp_id", "cluster_id", "cluster_name", "tsne_1", "tsne_2", "split",
        "loss_rmse", "n_blocks", "total_N", "seq_str", "unique_types",
        "n_unique_types", "max_junc_deg", "is_branched", "blen", "btype"
    ]
    output_csv = os.path.join(tsne_dir, "tsne_three_clusters_data.csv")
    full_df[export_cols].to_csv(output_csv, index=False)
    print(f"\nSaved cluster metadata to: {output_csv}")

    # 2. Correlation table (Table 3 in manuscript)
    test_df = full_df[full_df["split"] == "test"].copy().dropna(subset=["loss_rmse"])
    print("\n" + "=" * 75)
    print(f" 2. CORRELATIONS WITH TEST RMSE ACROSS ALL {len(test_df)} TEST POLYMERS (Table 3)")
    print("=" * 75)

    vars_to_correlate = [
        ("total_N",        "Total chain length N"),
        ("n_blocks",       "Number of blocks N_b"),
        ("chi_N_span_all", "Effective segregation product N * |a_max - a_min| / 25"),
        ("chi_N_max_dev",  "Effective shift product N * max|alpha_ij| / 25"),
        ("max_junc_deg",   "Maximum junction degree d_max"),
        ("span_offdiag",   "Off-diagonal interaction span |a_max - a_min|_off-diag"),
        ("span_all",       "Total interaction span |a_max - a_min|_all (incl. a_ii=25)"),
        ("max_dev_25",     "Max interaction contrast max|a_ij - 25|"),
    ]

    corr_rows = []
    for v, desc in vars_to_correlate:
        p_r, p_p = stats.pearsonr(test_df[v], test_df["loss_rmse"])
        s_r, s_p = stats.spearmanr(test_df[v], test_df["loss_rmse"])
        corr_rows.append({
            "Descriptor": desc,
            "Pearson r": p_r,
            "Pearson p": p_p,
            "Spearman rho": s_r,
            "Spearman p": s_p,
        })

    corr_df = pd.DataFrame(corr_rows)
    print(corr_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 3. Chain length tertile breakdown
    print("\n" + "=" * 75)
    print(" 3. TEST LOSS BY CHAIN LENGTH (N) TERTILES (Section 3.2.2)")
    print("=" * 75)
    test_df["N_bin"] = pd.qcut(
        test_df["total_N"], q=3,
        labels=["Short (N <= 27)", "Medium (28 <= N <= 47)", "Long (N >= 48)"]
    )
    n_group = test_df.groupby("N_bin", observed=True)["loss_rmse"].agg(["count", "mean", "std", "median", "min", "max"])
    print(n_group.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
