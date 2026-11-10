"""
compute_structural_tsne.py

Computes t-SNE embeddings for the combined training and testing BCP datasets (Section 3.2):
  1. Structure-only descriptor (63-D per polymer):
     - 270 total polymers (210 train + 60 test)
     - Saved to tsne_analysis/tsne_train_test_plot1_structure_embeddings.csv
  2. Structure + intermediate alpha trajectory descriptor (78-D = 63-D structure + 15-D alpha per step):
     - 3,767 total (polymer, step) configurations (2,976 train + 791 test)
     - Saved to tsne_analysis/tsne_train_test_plot2_structure_alpha_embeddings.csv
"""

import os
import json
import h5py
import argparse
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def extract_structure_features(bcp_raw_dir, bcp_id, max_blocks=5, n_types=5):
    """
    Extracts fixed-length 63-D macromolecular structural descriptor (no alpha):
      - composition fractions phi (5)
      - total length N, num_blocks N_b, num_junctions N_junc (3)
      - block_lengths padded (5)
      - block_length_fractions padded (5)
      - block_types_onehot (5 * 5 = 25)
      - block_adjacency upper-triangular entries (10)
      - block_degrees (5)
      - graph Laplacian eigenvalues (5)
    Total: 63 dimensions.
    """
    param_path = os.path.join(bcp_raw_dir, f"bcp{bcp_id}", f"bcp{bcp_id}_parameters.csv")
    with open(param_path, "r") as f:
        lines = f.read().strip().split("\n")

    blen = [float(x) for x in lines[0].split(",") if x.strip()]
    btype = [int(x) for x in lines[1].split(",") if x.strip()]
    n_b = len(blen)
    total_N = sum(blen)

    # 1. Type composition phi
    phi = np.zeros(n_types, dtype=np.float32)
    for l, t in zip(blen, btype):
        if 1 <= t <= n_types:
            phi[t - 1] += l
    phi = phi / total_N if total_N > 0 else phi

    # 2. Block lengths & length fractions padded to max_blocks
    blen_padded = np.zeros(max_blocks, dtype=np.float32)
    bfrac_padded = np.zeros(max_blocks, dtype=np.float32)
    blen_padded[:min(n_b, max_blocks)] = blen[:max_blocks]
    if total_N > 0:
        bfrac_padded[:min(n_b, max_blocks)] = [l / total_N for l in blen[:max_blocks]]

    # 3. Block types one-hot padded to max_blocks * n_types
    btype_onehot = np.zeros((max_blocks, n_types), dtype=np.float32)
    for bi in range(min(n_b, max_blocks)):
        t = btype[bi]
        if 1 <= t <= n_types:
            btype_onehot[bi, t - 1] = 1.0
    btype_onehot = btype_onehot.flatten()

    # 4. Junction-Block incidence & Block-block adjacency
    jb_rows = []
    for line in lines[2:]:
        if line.strip():
            jb_rows.append([float(x) for x in line.split(",") if x.strip()])
    n_junc = len(jb_rows)

    adj = np.zeros((max_blocks, max_blocks), dtype=np.float32)
    if jb_rows:
        jb_mat = np.abs(np.array(jb_rows))
        for j in range(jb_mat.shape[0]):
            connected_blks = np.where(jb_mat[j, :] > 0)[0]
            for u in connected_blks:
                for v in connected_blks:
                    if u != v and u < max_blocks and v < max_blocks:
                        adj[u, v] = 1.0
                        adj[v, u] = 1.0

    triu_indices = np.triu_indices(max_blocks, k=1)
    adj_triu = adj[triu_indices]
    deg = adj.sum(axis=1)
    laplacian = np.diag(deg) - adj
    lap_eigenvalues = np.sort(np.linalg.eigvalsh(laplacian))

    struct_vec = np.concatenate([
        phi,
        np.array([total_N, n_b, n_junc], dtype=np.float32),
        blen_padded,
        bfrac_padded,
        btype_onehot,
        adj_triu,
        deg,
        lap_eigenvalues
    ])
    return struct_vec


def extract_alpha_features(bcp_raw_dir, bcp_id, step, max_steps, n_types=5):
    """
    Extracts fixed-length 15-D alpha interaction descriptor at intermediate step j:
      - 10 pairwise alpha_ab entries (upper-triangular off-diagonal of 5x5 matrix)
      - 4 global moments: mean, std, max repulsion, repulsive fraction
      - 1 step progression ratio: j / k
    Total: 15 dimensions.
    """
    mat_path = os.path.join(bcp_raw_dir, f"bcp{bcp_id}", "bcp_interaction_matrix.csv")
    target_mat = np.loadtxt(mat_path, delimiter=",", ndmin=2)
    ref_param = 25.0
    delta_alpha = target_mat - ref_param
    alpha_at_step = delta_alpha * (step / float(max_steps))

    full_alpha = np.zeros((n_types, n_types), dtype=np.float32)
    m = min(alpha_at_step.shape[0], n_types)
    full_alpha[:m, :m] = alpha_at_step[:m, :m]

    triu_indices = np.triu_indices(n_types, k=1)
    alpha_triu = full_alpha[triu_indices]

    vals = alpha_at_step[np.triu_indices(alpha_at_step.shape[0], k=1)]
    mean_val = float(np.mean(vals)) if len(vals) > 0 else 0.0
    std_val = float(np.std(vals)) if len(vals) > 0 else 0.0
    max_val = float(np.max(vals)) if len(vals) > 0 else 0.0
    rep_frac = float(np.mean(vals > 0.0)) if len(vals) > 0 else 0.0
    step_ratio = float(step) / float(max_steps)

    alpha_vec = np.concatenate([
        alpha_triu,
        np.array([mean_val, std_val, max_val, rep_frac, step_ratio], dtype=np.float32)
    ])
    return alpha_vec


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Compute combined Train+Test structural and trajectory t-SNE embeddings.")
    parser.add_argument("--bcp_raw_dir", type=str, default=os.path.join(base_dir, "graph_data"))
    parser.add_argument("--graph_data_dir", type=str, default=os.path.join(base_dir, "graph_data"))
    parser.add_argument("--training_runs_dir", type=str, default=os.path.join(base_dir, "training_runs"))
    parser.add_argument("--model_name", type=str, default="bipartite_dir1_jenc-deepsets_rj1_ra-deepsets")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_dir, "tsne_analysis"))
    parser.add_argument("--loss_metric", type=str, default="rmse", choices=["rmse", "mse", "mae"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print(" BCP TRAIN + TEST STRUCTURAL & TRAJECTORY t-SNE COMPUTATION ")
    print("=" * 70)
    print(f"SOTA Model  : {args.model_name}")
    print(f"Loss Metric : {args.loss_metric.upper()}")
    print(f"Output Dir  : {args.output_dir}")

    # 1. Load splits (Train: 210, Test: 60)
    split_path = os.path.join(args.graph_data_dir, "split.json")
    with open(split_path, "r") as f:
        split_dict = json.load(f)
    train_ids = split_dict["train"]
    test_ids = split_dict["test"]

    print(f"Train BCPs : {len(train_ids)} (bcp{train_ids[0]} .. bcp{train_ids[-1]})")
    print(f"Test BCPs  : {len(test_ids)} (bcp{test_ids[0]} .. bcp{test_ids[-1]})")

    # 2. Load parity predictions for the Test set from SOTA Deep Sets model
    parity_path = os.path.join(args.training_runs_dir, f"{args.model_name}_parity.npz")
    if not os.path.isfile(parity_path):
        raise FileNotFoundError(f"Parity file not found: {parity_path}")
    parity = np.load(parity_path)
    y_pred = parity["y_pred"]
    y_true = parity["y_true"]
    print(f"Loaded SOTA parity predictions: {len(y_pred)} total test predictions.")

    # 3. Align Test set predictions to (bcp_id, step)
    sample_ptr = 0
    test_step_losses = {}
    test_max_steps = {}

    for b in test_ids:
        tpath = os.path.join(args.graph_data_dir, f"bcp{b}", "targets.h5")
        with h5py.File(tpath, "r") as f:
            n_steps, N_p = f["cumulative_dF"].shape
            steps = range(1, n_steps)
            test_max_steps[b] = n_steps - 1

        for si in steps:
            preds_block = y_pred[sample_ptr : sample_ptr + N_p]
            trues_block = y_true[sample_ptr : sample_ptr + N_p]
            sample_ptr += N_p

            if args.loss_metric == "rmse":
                loss_val = float(np.sqrt(np.mean((preds_block - trues_block) ** 2)))
            elif args.loss_metric == "mse":
                loss_val = float(np.mean((preds_block - trues_block) ** 2))
            else:
                loss_val = float(np.mean(np.abs(preds_block - trues_block)))

            test_step_losses[(b, si)] = loss_val

    assert sample_ptr == len(y_pred), f"Sample pointer mismatch ({sample_ptr} vs {len(y_pred)})"

    test_chain_losses = {}
    for b in test_ids:
        max_s = test_max_steps[b]
        step_vals = [test_step_losses[(b, si)] for si in range(1, max_s + 1)]
        test_chain_losses[b] = float(np.mean(step_vals))

    train_max_steps = {}
    for b in train_ids:
        tpath = os.path.join(args.graph_data_dir, f"bcp{b}", "targets.h5")
        with h5py.File(tpath, "r") as f:
            n_steps = f["cumulative_dF"].shape[0]
            train_max_steps[b] = n_steps - 1

    # 4. Compute 63-D Structure-Only t-SNE (270 polymers)
    print("\n--- Computing 63-D Structure-Only t-SNE (210 Train + 60 Test = 270 Polymers) ---")
    struct_features_all = []
    bcp_ids_all = []
    split_labels_all = []
    plot1_losses_test = []

    for b in train_ids:
        struct_features_all.append(extract_structure_features(args.bcp_raw_dir, b))
        bcp_ids_all.append(b)
        split_labels_all.append("train")
        plot1_losses_test.append(np.nan)

    for b in test_ids:
        struct_features_all.append(extract_structure_features(args.bcp_raw_dir, b))
        bcp_ids_all.append(b)
        split_labels_all.append("test")
        plot1_losses_test.append(test_chain_losses[b])

    X_struct = np.array(struct_features_all, dtype=np.float32)
    X_struct_norm = StandardScaler().fit_transform(X_struct)
    tsne1 = TSNE(n_components=2, perplexity=25, random_state=42, max_iter=2500, metric="euclidean")
    emb1 = tsne1.fit_transform(X_struct_norm)

    csv1_path = os.path.join(args.output_dir, "tsne_train_test_plot1_structure_embeddings.csv")
    with open(csv1_path, "w") as f:
        f.write(f"bcp_id,split,tsne_1,tsne_2,loss_{args.loss_metric}\n")
        for b, s, (e1, e2), l in zip(bcp_ids_all, split_labels_all, emb1, plot1_losses_test):
            l_str = f"{l:.6f}" if not np.isnan(l) else "None"
            f.write(f"{b},{s},{e1:.6f},{e2:.6f},{l_str}\n")
    print(f"Saved 63-D structure embeddings to: {csv1_path}")

    # 5. Compute 78-D Structure + Alpha Trajectory t-SNE (3,767 configurations)
    print("\n--- Computing 78-D Structure + Alpha Trajectory t-SNE (3,767 Configurations) ---")
    struct_alpha_all = []
    meta2_all = []
    plot2_losses_test = []

    for b in train_ids:
        s_feat = extract_structure_features(args.bcp_raw_dir, b)
        max_s = train_max_steps[b]
        for si in range(1, max_s + 1):
            a_feat = extract_alpha_features(args.bcp_raw_dir, b, si, max_s)
            struct_alpha_all.append(np.concatenate([s_feat, a_feat]))
            meta2_all.append((b, si, "train"))
            plot2_losses_test.append(np.nan)

    for b in test_ids:
        s_feat = extract_structure_features(args.bcp_raw_dir, b)
        max_s = test_max_steps[b]
        for si in range(1, max_s + 1):
            a_feat = extract_alpha_features(args.bcp_raw_dir, b, si, max_s)
            struct_alpha_all.append(np.concatenate([s_feat, a_feat]))
            meta2_all.append((b, si, "test"))
            plot2_losses_test.append(test_step_losses[(b, si)])

    X_struct_alpha = np.array(struct_alpha_all, dtype=np.float32)
    X_struct_alpha_norm = StandardScaler().fit_transform(X_struct_alpha)
    tsne2 = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=2500, metric="euclidean")
    emb2 = tsne2.fit_transform(X_struct_alpha_norm)

    csv2_path = os.path.join(args.output_dir, "tsne_train_test_plot2_structure_alpha_embeddings.csv")
    with open(csv2_path, "w") as f:
        f.write(f"bcp_id,step,split,tsne_1,tsne_2,loss_{args.loss_metric}\n")
        for (b, si, s), (e1, e2), l in zip(meta2_all, emb2, plot2_losses_test):
            l_str = f"{l:.6f}" if not np.isnan(l) else "None"
            f.write(f"{b},{si},{s},{e1:.6f},{e2:.6f},{l_str}\n")
    print(f"Saved 78-D structure+alpha trajectory embeddings to: {csv2_path}")


if __name__ == "__main__":
    main()
