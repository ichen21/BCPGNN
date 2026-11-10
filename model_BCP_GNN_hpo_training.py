"""
Optuna hyperparameter optimization + training/eval for BCPGNN.

Protocol (mirrors Section 2.5 and Table 1 & Table 2 of the manuscript):
  * one Optuna study PER architectural cell (view / directed / junction_encoder
    / readout_junctions / readout_alpha_mode).
  * HPO surface = the FFN shapes + optimizer/loss knobs (Table 1).
  * TRAINING loss is itself a hyperparameter (MSE|MAE|Huber1|Huber0.5).
  * SELECTION metric is always val MSE (comparable across cells & losses).
  * median pruning on val MSE; early stopping on val MSE.
  * after search: retrain best config, report train/test R^2 + MSE, dump parity.

Usage:
  python model_BCP_GNN_hpo_training.py [graph_root] [study_root] [cells.json]
"""

import os, sys, json, math, copy
import numpy as np
import torch
import torch.nn as nn
import optuna
from torch_geometric.loader import DataLoader

from pyg_dataset_loader import BCPGraphDataset, bcp_worker_init
from model_BCP_GNN   import BCPGNN


# --------------------------------------------------------------------------
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_TRIALS    = 40        # 40 Optuna TPE trials per architectural cell
MAX_EPOCHS  = 40        # up to 40 epochs per trial
PATIENCE    = 10        # early-stopping patience on val MSE
NUM_WORKERS = 4


# ==========================================================================
#  loss functions (training-time hyperparameter)
# ==========================================================================
def make_loss(name):
    return {
        "mse":     nn.MSELoss(),
        "mae":     nn.L1Loss(),
        "huber1":  nn.HuberLoss(delta=1.0),
        "huber05": nn.HuberLoss(delta=0.5),
    }[name]


# ==========================================================================
#  metrics
# ==========================================================================
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        p = model(batch)
        preds.append(p.detach().cpu())
        trues.append(batch.y.detach().cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(trues).numpy()
    mse = float(np.mean((y_pred - y_true) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return mse, r2, y_pred, y_true


# ==========================================================================
#  build model from a trial + fixed architectural cell
# ==========================================================================
def build_model(trial, cell):
    hidden          = trial.suggest_categorical("hidden", [64, 96, 128, 192, 256, 320, 512])
    block_enc_hidden= trial.suggest_categorical("block_enc_hidden", [128, 256, 384, 512])
    block_enc_layers= trial.suggest_int("block_enc_layers", 2, 4)
    n_mp_layers     = trial.suggest_int("n_mp_layers", 2, 6)
    msg_hidden      = trial.suggest_categorical("msg_hidden", [64, 128, 256, 384])
    msg_layers      = trial.suggest_int("msg_layers", 1, 3)
    update_layers   = trial.suggest_int("update_layers", 1, 2)
    readout_hidden  = trial.suggest_categorical("readout_hidden", [64, 128, 256])
    readout_layers  = trial.suggest_int("readout_layers", 1, 3)
    act             = trial.suggest_categorical("act", ["relu", "leaky", "gelu"])
    dropout         = trial.suggest_float("dropout", 0.0, 0.3)

    readout_alpha_mode = cell.get("readout_alpha_mode", "deepsets")
    readout_alpha = cell.get("readout_alpha", True)

    model = BCPGNN(
        view=cell["view"], directed=cell["directed"],
        junction_encoder=cell["junction_encoder"],
        readout_junctions=cell["readout_junctions"],
        bead_in=6, hidden=hidden,
        block_enc_hidden=block_enc_hidden, block_enc_layers=block_enc_layers,
        n_mp_layers=n_mp_layers, msg_hidden=msg_hidden, msg_layers=msg_layers,
        update_layers=update_layers,
        readout_hidden=readout_hidden, readout_layers=readout_layers,
        readout_alpha=readout_alpha, readout_alpha_mode=readout_alpha_mode,
        act=act, dropout=dropout,
    ).to(DEVICE)
    return model


def suggest_optim(trial):
    lr    = trial.suggest_categorical("lr", [1e-2, 1e-3, 1e-4])
    wd    = trial.suggest_float("weight_decay", 0.0, 1e-4)
    bsz   = trial.suggest_categorical("batch_size", [32, 64, 128, 256, 512])
    loss  = trial.suggest_categorical("loss", ["mse", "mae", "huber1", "huber05"])
    return lr, wd, bsz, loss


# ==========================================================================
#  train one config with early stopping + Optuna pruning
# ==========================================================================
def train_one(model, train_ds, val_ds, lr, wd, bsz, loss_name,
              trial=None, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    train_loader = DataLoader(train_ds, batch_size=bsz, shuffle=True,
                              num_workers=NUM_WORKERS, worker_init_fn=bcp_worker_init,
                              persistent_workers=NUM_WORKERS > 0)
    val_loader   = DataLoader(val_ds, batch_size=512, shuffle=False,
                              num_workers=NUM_WORKERS, worker_init_fn=bcp_worker_init,
                              persistent_workers=NUM_WORKERS > 0)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = make_loss(loss_name)

    best_val = math.inf
    best_state = None
    stale = 0
    for epoch in range(max_epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            pred = model(batch)
            loss = loss_fn(pred, batch.y)
            loss.backward()
            opt.step()

        val_mse, _, _, _ = evaluate(model, val_loader)   # SELECTION metric = MSE

        if val_mse < best_val - 1e-6:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if trial is not None:
            trial.report(val_mse, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val


# ==========================================================================
#  objective (per architectural cell)
# ==========================================================================
def make_objective(cell, train_ds, val_ds):
    def objective(trial):
        model = build_model(trial, cell)
        lr, wd, bsz, loss_name = suggest_optim(trial)
        best_val = train_one(model, train_ds, val_ds, lr, wd, bsz, loss_name,
                             trial=trial)
        return best_val                                  # val MSE (minimize)
    return objective


# ==========================================================================
#  full run for one cell: search -> retrain best -> test eval + parity dump
# ==========================================================================
def run_cell(cell, graph_root, study_root, sampler="tpe"):
    ra_tag = f"_ra-{cell['readout_alpha_mode']}" if "readout_alpha_mode" in cell else ""
    cell_name = (f"{cell['view']}_dir{int(cell['directed'])}"
                 f"_jenc-{cell['junction_encoder']}"
                 f"_rj{int(cell['readout_junctions'])}"
                 f"{ra_tag}")
    os.makedirs(study_root, exist_ok=True)

    train_ds = BCPGraphDataset(graph_root, "train", view=cell["view"], target="cumulative")
    val_ds   = BCPGraphDataset(graph_root, "val",   view=cell["view"], target="cumulative")
    test_ds  = BCPGraphDataset(graph_root, "test",  view=cell["view"], target="cumulative")

    smp = (optuna.samplers.GPSampler() if sampler == "gp"
           else optuna.samplers.TPESampler())
    study = optuna.create_study(
        direction="minimize", sampler=smp,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))

    study.optimize(make_objective(cell, train_ds, val_ds),
                   n_trials=N_TRIALS, gc_after_trial=True)

    # ---- dump all trial results to JSON ----
    trials_out = []
    for t in study.trials:
        trials_out.append({
            "number":      t.number,
            "state":       str(t.state),
            "value":       t.value,          # val MSE (None if pruned)
            "params":      t.params,
            "duration_s":  (t.duration.total_seconds()
                            if t.duration is not None else None),
        })
    with open(os.path.join(study_root, cell_name + "_trials.json"), "w") as f:
        json.dump(trials_out, f, indent=2)

    print(f"\n=== cell {cell_name} ===")
    print("best val MSE :", study.best_value)
    print("best params  :", study.best_params)

    # ---- retrain best + test eval ----
    best  = study.best_params
    model = build_model(optuna.trial.FixedTrial(best), cell)
    train_one(model, train_ds, val_ds,
              best["lr"], best["weight_decay"], best["batch_size"], best["loss"])

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=False,
                              num_workers=NUM_WORKERS, worker_init_fn=bcp_worker_init)
    test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False,
                              num_workers=NUM_WORKERS, worker_init_fn=bcp_worker_init)

    tr_mse, tr_r2, _,  _  = evaluate(model, train_loader)
    te_mse, te_r2, yp, yt = evaluate(model, test_loader)

    print(f"train  R2={tr_r2:.4f}  MSE={tr_mse:.5f}")
    print(f"test   R2={te_r2:.4f}  MSE={te_mse:.5f}")

    out = os.path.join(study_root, cell_name)
    torch.save(model.state_dict(), out + "_best.pt")
    np.savez(out + "_parity.npz", y_pred=yp, y_true=yt)
    with open(out + "_summary.json", "w") as f:
        json.dump({"cell":          cell,
                   "best_params":   best,
                   "best_val_mse":  study.best_value,
                   "train_R2":      tr_r2,  "train_MSE": tr_mse,
                   "test_R2":       te_r2,  "test_MSE":  te_mse}, f, indent=2)

    for ds in (train_ds, val_ds, test_ds):
        ds.close()
    return dict(cell=cell_name, test_R2=te_r2, test_MSE=te_mse,
                best_val_mse=study.best_value)


# ==========================================================================
#  ablation cells (all 9 benchmark configurations in Table 2 of the manuscript)
# ==========================================================================
DEFAULT_CELLS = [
    # Deep Sets headline models (junction Deep Sets + readout Deep Sets)
    dict(view="bipartite", directed=True,  junction_encoder="deepsets", readout_junctions=True,  readout_alpha_mode="deepsets"),
    dict(view="bipartite", directed=False, junction_encoder="deepsets", readout_junctions=True,  readout_alpha_mode="deepsets"),
    dict(view="bipartite", directed=True,  junction_encoder="deepsets", readout_junctions=False, readout_alpha_mode="deepsets"),
    # Block-only view (junctions -> clique edges) with readout Deep Sets
    dict(view="blockonly", directed=True,  junction_encoder="zeros",    readout_junctions=False, readout_alpha_mode="deepsets"),
    dict(view="blockonly", directed=False, junction_encoder="zeros",    readout_junctions=False, readout_alpha_mode="deepsets"),
    # Baseline models (legacy 4-D moments + scalar MLP / zero junction init)
    dict(view="bipartite", directed=True,  junction_encoder="mlp",      readout_junctions=True,  readout_alpha_mode="moments"),
    dict(view="bipartite", directed=False, junction_encoder="mlp",      readout_junctions=True,  readout_alpha_mode="moments"),
    dict(view="bipartite", directed=True,  junction_encoder="zeros",    readout_junctions=True,  readout_alpha_mode="moments"),
    dict(view="bipartite", directed=True,  junction_encoder="mlp",      readout_junctions=False, readout_alpha_mode="moments"),
]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    graph_root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_dir, "graph_data")
    study_root = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base_dir, "training_runs")
    cells = (json.load(open(sys.argv[3])) if len(sys.argv) > 3 else DEFAULT_CELLS)

    results = []
    for cell in cells:
        results.append(run_cell(cell, graph_root, study_root))

    print("\n================ ABLATION SUMMARY ================")
    for r in sorted(results, key=lambda d: d["test_MSE"]):
        print(f"{r['cell']:55s}  testR2={r['test_R2']:.4f}  "
              f"testMSE={r['test_MSE']:.5f}  valMSE={r['best_val_mse']:.5f}")


if __name__ == "__main__":
    main()
