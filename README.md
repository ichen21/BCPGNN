# Deep Sets-Augmented Graph Neural Networks for Block Copolymer Free Energy Prediction (`BCPGNN`)

This repository contains the official dataset, PyTorch Geometric model implementation, hyperparameter optimization (HPO) and training suite, latent manifold probing scripts, and axiomatic feature attribution pipeline for predicting single-chain excess free energies ($\Delta F$) across arbitrary nonlinear and multi-component block copolymers (BCPs).

The workflow bridges dissipative particle dynamics (DPD) simulations and fast Multistate Bennett Acceptance Ratio (`FastMBAR`) free energy calculations with a topology-aware **Bipartite Block--Junction Graph Neural Network (`BCPGNN`)** augmented by permutation-invariant **Deep Sets** chemical interaction encoders.

---

## Repository Structure

```text
├── generate_random_BCPs.py            # Random tree-like BCP architecture & interaction matrix generator (no LAMMPS files)
├── process_chain_data.py              # DPD trajectory post-processor & FastMBAR excess free energy calculator
├── compute_GNN_inputs.py              # Pre-computes bipartite & block-only graph topologies, HDF5 features, and targets
├── pyg_dataset_loader.py              # PyTorch Geometric dataset loader (BCPGraphDataset & BCPData)
├── model_BCP_GNN.py                   # BCPGNN architecture (BlockEncoder, JunctionDeepSetsEncoder, GlobalAlphaDeepSets, MPLayer)
├── model_BCP_GNN_hpo_training.py      # Optuna TPE hyperparameter optimization & benchmark training script
├── compute_structural_tsne.py         # Computes 63-D structural & 78-D trajectory t-SNE embeddings (Train + Test)
├── analyze_tsne_clusters.py           # Categorizes t-SNE structural regimes (Clusters 1-3) & Table 3 RMSE correlations
├── probe_latent_space.py              # Extracts internal latent spaces (g_pool, z_alpha, g_joint) & t-SNE manifolds
├── compute_feature_attribution.py     # 30-step Integrated Gradients feature attribution & statistical verification
├── graph_data/                        # Complete pre-computed graph dataset for all 300 BCP architectures (bcp0..bcp299)
│   ├── split.json                     # Fixed 70% train (210) / 10% val (30) / 20% test (60) architecture-level split
│   └── bcp<id>/                       # Per-polymer HDF5 features, targets, NPZ topologies, and CSV parameters
├── training_runs/                     # Trained model weights (*_best.pt), parity predictions (*_parity.npz), and Optuna logs
├── tsne_analysis/                     # Structural and learned latent t-SNE embeddings (.csv, .npz)
├── attribution_analysis/              # Population-wide (60 test chains) & targeted case-study Integrated Gradients data
└── figures/                           # Manuscript figures
```

---

## System Requirements & Dependencies

- **Python** $\ge 3.10$
- **PyTorch** $\ge 2.1$ & **PyTorch Geometric** (`torch_geometric`)
- **Optuna** (`optuna`)
- **NumPy**, **SciPy**, **Pandas**, **scikit-learn**, **h5py**
- **FastMBAR** *(optional; required only if running `process_chain_data.py` on raw DPD trajectories)*

Install the required packages via `pip`:

```bash
pip install torch torch_geometric optuna numpy scipy pandas scikit-learn h5py
```

---

## End-to-End Pipeline & Usage

### 1. Random Block Copolymer Architecture Generation
To generate random linear and branched (star, comb, tree-like) block copolymer architectures (`bcp{i}_parameters.csv`), bead-to-block maps (`bcp{i}_bead_block_map.csv`), and symmetric DPD interaction matrices (`bcp_interaction_matrix.csv`) without generating LAMMPS simulation input files:

```bash
python generate_random_BCPs.py
```

Key architectural parameters (configured at the top of `generate_random_BCPs.py`):
- `NUM_SIMS = 300`: Total number of distinct BCP architectures (`bcp0` through `bcp299`).
- `NUM_BLOCKS = [2, 3, 4, 5]`: Number of blocks $N_b$ per chain, with block lengths $L_b \in [3, 20]$.
- `BLOCK_TYPES = [1, 2, 3, 4, 5]`: Up to 5 distinct monomer chemistries per polymer ($m \ge 2$ realized types).
- `REF_PARAM = 25.0`: Reference homopolymer DPD repulsion parameter $a_{ii} = 75/\rho = 25.0$ ($\rho = 3$), with off-diagonal interactions $a_{ij} \sim \mathcal{U}(15.0, 50.0)$ and excess contrast $\alpha_{ij} = a_{ij} - 25.0$.

---

### 2. Graph Dataset Construction (`graph_data/`)
All 300 pre-computed polymer graph directories (`bcp0`–`bcp299`) and the canonical architecture split (`split.json`: 210 train, 30 validation, 60 test) are included in `graph_data/`. Each `graph_data/bcp<id>/` directory contains:
- `features.h5`: Per-bead conformational and energetic statistics ($\mu, \sigma$ of $E_{\text{hom}}, E_{\text{het}}, E_{\text{bond}}$), step-specific block interaction descriptors (`block_alpha`), junction pair sets (`junc_pair_feat`), and global monomer-type pair sets (`global_pair_feat`).
- `targets.h5`: Stepwise and cumulative single-chain excess free energies ($\Delta F$ in units of $k_B T$) across all $N_p = 100$ chains and alchemical steps $j \in \{1, \dots, k\}$.
- `topology_bipartite.npz` & `topology_blockonly.npz`: Directed/undirected graph incidence structures and orientation signs.
- `bcp<id>_parameters.csv`, `bcp_interaction_matrix.csv`, and `bcp<id>_bead_block_map.csv`: Raw polymer architectural parameters, $m \times m$ DPD interaction matrix, and monomer-to-block index mapping.

If regenerating `graph_data/` from processed trajectory directories:

```bash
python compute_GNN_inputs.py <raw_bcp_root> graph_data
```

---

### 3. Model Training & Hyperparameter Optimization (`training_runs/`)
The `BCPGNN` model (`model_BCP_GNN.py`) supports both **bipartite block--junction graphs** and **block-only line graphs**, directed/undirected message passing, and **Deep Sets** encoders at both junction nodes (`JunctionDeepSetsEncoder`) and the global readout (`GlobalAlphaDeepSets`).

To run Optuna hyperparameter optimization (40 trials per architectural cell) and evaluate on the held-out test set:

```bash
python model_BCP_GNN_hpo_training.py graph_data training_runs
```

Pre-trained weights (`*_best.pt`), test-set parity predictions (`*_parity.npz`), and hyperparameter summaries (`*_summary.json`) for all 9 benchmark configurations (Table 2 in the manuscript) are provided in `training_runs/`:

| Model Configuration (`cell_name`) | Graph View | Directed Edges | Junction Init | Readout $\boldsymbol{\alpha}$ | Pool Junctions | Test $R^2$ | Test MSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bipartite_dir1_jenc-deepsets_rj1_ra-deepsets` *(SOTA)* | Bipartite | Yes | Deep Sets | Deep Sets | Yes | **0.9854** | **2.226** |
| `bipartite_dir0_jenc-deepsets_rj1_ra-deepsets` | Bipartite | No | Deep Sets | Deep Sets | Yes | 0.9852 | 2.256 |
| `bipartite_dir1_jenc-deepsets_rj0_ra-deepsets` | Bipartite | Yes | Deep Sets | Deep Sets | No | 0.9846 | 2.345 |
| `blockonly_dir1_jenc-zeros_rj0_ra-deepsets` | Block-Only | Yes | N/A | Deep Sets | N/A | 0.9830 | 2.587 |
| `blockonly_dir0_jenc-zeros_rj0_ra-deepsets` | Block-Only | No | N/A | Deep Sets | N/A | 0.9825 | 2.662 |
| `bipartite_dir1_jenc-mlp_rj1_ra-moments` | Bipartite | Yes | Scalar MLP | 4-D Moments | Yes | 0.9718 | 4.294 |
| `bipartite_dir1_jenc-zeros_rj1_ra-moments` | Bipartite | Yes | Zeros | 4-D Moments | Yes | 0.9679 | 4.892 |
| `bipartite_dir1_jenc-mlp_rj0_ra-moments` | Bipartite | Yes | Scalar MLP | 4-D Moments | No | 0.9677 | 4.918 |
| `bipartite_dir0_jenc-mlp_rj1_ra-moments` | Bipartite | No | Scalar MLP | 4-D Moments | Yes | 0.9669 | 5.041 |

---

### 4. Structural & Learned Latent Space t-SNE Analysis (`tsne_analysis/`)
To compute the 63-D structural t-SNE manifold (270 train + test polymers) and the 78-D trajectory-level t-SNE manifold (3,767 polymer--step configurations), categorize the structural clusters (Clusters 1–3) and Table 3 descriptor correlations, and probe the internal learned latent spaces ($\mathbf{g}_{\text{pool}} \in \mathbb{R}^{64}$, $\mathbf{z}_{\alpha} \in \mathbb{R}^{64}$, and $\mathbf{g}_{\text{joint}} \in \mathbb{R}^{128}$):

```bash
# 1. Compute 63-D structure-only and 78-D structure+alpha t-SNE embeddings (Train + Test)
python compute_structural_tsne.py

# 2. Analyze the 3 structural clusters (Clusters 1-3) and Table 3 RMSE correlations
python analyze_tsne_clusters.py

# 3. Probe internal learned latent spaces (g_pool, z_alpha, g_joint) from the trained SOTA model
python probe_latent_space.py
```

---

### 5. Axiomatic Feature Attribution via Integrated Gradients (`attribution_analysis/`)
To decompose the SOTA model's free energy predictions into per-bead conformational ($f_{\text{bead}}$), per-junction topological ($f_{\text{junc}}$), and global chemical pair ($f_{\text{chem}}$) contributions using 30-step Integrated Gradients:

```bash
# Run both targeted outlier/control audits and population-wide (60 test chains) attribution
python compute_feature_attribution.py --eval_mode both --n_steps_ig 30
```

Pre-computed attribution datasets are located in `attribution_analysis/`:
- `population_macro_attribution.csv`: Macro-attribution fractions ($f_{\text{bead}}, f_{\text{junc}}, f_{\text{chem}}$) and completeness axiom verification across all 60 test polymers.
- `targeted_attribution_audit.json`: Bead-resolved spatial attribution profiles for the outlier vs. matched-control polymer pairs (`bcp280` vs. `bcp261`, `bcp250` vs. `bcp255`, and `bcp295` vs. `bcp257`).

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
>>>>>>> fcf70d5 (Initial commit)
