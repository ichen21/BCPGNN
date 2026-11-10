"""
PyG dataset for graph-based BCP free-energy learning.

Reads the converter output:
    graph_data/
        split.json
        bcp<num>/
            topology_bipartite.npz
            topology_blockonly.npz
            features.h5     (/bead_mean [n_steps,N_p,N,3], /bead_std, /alpha_step)
            targets.h5      (/cumulative_dF [n_steps,N_p], /stepwise_dF [n_steps-1,N_p])

One sample = one (bcp, step, chain).  Topology is shared across all steps/chains
of a bcp (loaded once and cached); only the per-bead feature slab and the scalar
target vary per sample.

Views:
    'blockonly' : nodes = blocks (clique-expanded junctions); edge_attr = alpha,
                  edge_orient [E,2] per-endpoint sign.
    'bipartite' : nodes = blocks ++ junctions; edge_orient [E] block-end sign,
                  junction_feat holds pooled interfacial alpha on junction nodes.

The model is responsible for pooling `bead_x` -> block-node features using
`bead_block` (the within-block encoder, option 2).
"""

import os, json
import numpy as np
import torch
import h5py
from torch_geometric.data import Data, Dataset


# ==========================================================================
#  custom Data:  bead_block indexes block NODES, so it must be offset by the
#  running node count during batching (like edge_index).
# ==========================================================================
class BCPData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "bead_block":
            return self.num_nodes
        if key == "junc_pair_index":
            return self.num_nodes
        if key == "global_pair_graph":
            return 1
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ("bead_x", "bead_block", "edge_orient", "node_kind",
                   "junction_feat", "block_alpha", "junc_pair_feat",
                   "junc_pair_index", "global_pair_feat", "global_pair_graph"):
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


# ==========================================================================
#  dataset
# ==========================================================================
class BCPGraphDataset(Dataset):
    def __init__(self, root, split, view="bipartite",
                 target="cumulative", include_reference=False,
                 bidirectional=True):
        """
        root              : graph_data/ directory
        split             : 'train' | 'val' | 'test'
        view              : 'bipartite' | 'blockonly'
        target            : 'cumulative' (step0->stepj)  |  'stepwise'
        include_reference : keep step0 (trivial dF=0) samples when cumulative
        bidirectional     : add reverse edges for message passing
        """
        super().__init__(root)
        assert view in ("bipartite", "blockonly")
        assert target in ("cumulative", "stepwise")
        self.root_dir  = root
        self.view      = view
        self.target    = target
        self.bidir     = bidirectional
        self.include_reference = include_reference

        with open(os.path.join(root, "split.json")) as f:
            self.split_ids = json.load(f)[split]

        self._topo_cache = {}          # bcp -> dict of tensors (per-process)
        self._h5feat = {}              # bcp -> open h5py.File (features)
        self._h5targ = {}              # bcp -> open h5py.File (targets)

        self._index = self._build_index()

    # ----- sample index (bcp, step_i, chain) --------------------------------
    def _build_index(self):
        idx = []
        for b in self.split_ids:
            tpath = os.path.join(self.root_dir, f"bcp{b}", "targets.h5")
            with h5py.File(tpath, "r") as f:
                if self.target == "cumulative":
                    n_steps, N_p = f["cumulative_dF"].shape
                    steps = range(1, n_steps) if not self.include_reference \
                            else range(n_steps)
                else:
                    n_trans, N_p = f["stepwise_dF"].shape
                    steps = range(n_trans)
            for si in steps:
                for c in range(N_p):
                    idx.append((b, si, c))
        return idx

    def len(self):
        return len(self._index)

    # ----- lazy per-process file / topology handles -------------------------
    def _feat(self, b):
        if b not in self._h5feat:
            self._h5feat[b] = h5py.File(
                os.path.join(self.root_dir, f"bcp{b}", "features.h5"), "r")
        return self._h5feat[b]

    def _targ(self, b):
        if b not in self._h5targ:
            self._h5targ[b] = h5py.File(
                os.path.join(self.root_dir, f"bcp{b}", "targets.h5"), "r")
        return self._h5targ[b]

    def _topology(self, b):
        if b in self._topo_cache:
            return self._topo_cache[b]
        fname = f"topology_{self.view}.npz"
        z = np.load(os.path.join(self.root_dir, f"bcp{b}", fname))

        block_type    = torch.as_tensor(z["block_type"], dtype=torch.long)
        block_of_bead = torch.as_tensor(z["block_of_bead"], dtype=torch.long)
        n_blocks      = int(block_type.numel())

        if self.view == "blockonly":
            ei     = torch.as_tensor(z["edge_index"], dtype=torch.long)     # [2,E]
            eorient= torch.as_tensor(z["edge_orient"], dtype=torch.float)   # [E,2]
            num_nodes = n_blocks

            if self.bidir and ei.numel():
                ei_r      = ei.flip(0)
                eorient_r = eorient.flip(1)                # swap per-endpoint signs
                ei      = torch.cat([ei, ei_r], dim=1)
                eorient = torch.cat([eorient, eorient_r], dim=0)

            topo = dict(
                num_nodes=num_nodes, n_blocks=n_blocks,
                edge_index=ei, edge_orient=eorient,
                block_of_bead=block_of_bead)

        else:  # bipartite
            n_junc  = int(z["n_junctions"])
            num_nodes = n_blocks + n_junc
            ei      = torch.as_tensor(z["edge_index"], dtype=torch.long).clone()
            ei[1]  += n_blocks                             # junction ids -> combined node space
            eorient = torch.as_tensor(z["edge_orient"], dtype=torch.float)  # [E]
            node_kind = torch.as_tensor(z["node_kind"], dtype=torch.long)   # [n_nodes]

            if self.bidir and ei.numel():
                ei_r      = ei.flip(0)
                eorient_r = eorient.clone()                # block-end sign, direction-agnostic
                ei      = torch.cat([ei, ei_r], dim=1)
                eorient = torch.cat([eorient, eorient_r], dim=0)

            topo = dict(
                num_nodes=num_nodes, n_blocks=n_blocks,
                edge_index=ei, edge_orient=eorient,
                node_kind=node_kind, block_of_bead=block_of_bead)

        self._topo_cache[b] = topo
        return topo

    # ----- one sample -------------------------------------------------------
    def get(self, i):
        b, si, c = self._index[i]
        topo = self._topology(b)
        feat = self._feat(b)

        # per-bead features
        bmean = torch.as_tensor(np.asarray(feat["bead_mean"][si, c]), dtype=torch.float)  # [N,3]
        bstd  = torch.as_tensor(np.asarray(feat["bead_std"][si, c]),  dtype=torch.float)  # [N,3]
        bead_x = torch.cat([bmean, bstd], dim=1)                                          # [N,6]

        # per-step alpha features
        block_alpha = torch.as_tensor(np.asarray(feat["block_alpha"][si]), dtype=torch.float)  # [n_blocks,D]
        u_global    = torch.as_tensor(np.asarray(feat["u_global"][si]),    dtype=torch.float)  # [D]

        # target
        targ = self._targ(b)
        key  = "cumulative_dF" if self.target == "cumulative" else "stepwise_dF"
        y    = float(targ[key][si, c])

        # ---- build Data (AFTER all tensors are ready) ----
        data = BCPData()
        data.num_nodes  = topo["num_nodes"]
        data.edge_index = topo["edge_index"]
        data.edge_orient= topo["edge_orient"]
        data.bead_x     = bead_x
        data.bead_block = topo["block_of_bead"]
        data.u          = u_global.unsqueeze(0)                    # [1, D]
        data.y          = torch.tensor([y], dtype=torch.float)

        if self.view == "blockonly":
            ea = torch.as_tensor(np.asarray(feat["edge_alpha"][si]), dtype=torch.float)  # [E_orig,1]
            if self.bidir:
                ea = torch.cat([ea, ea], dim=0)                    # match doubled edge_index
            data.edge_attr   = ea
            data.block_alpha = block_alpha                         # [n_blocks,D] == [num_nodes,D]
            data.junc_pair_feat = torch.zeros((0, 7), dtype=torch.float)
            data.junc_pair_index = torch.zeros((0,), dtype=torch.long)
        else:
            ja = torch.as_tensor(np.asarray(feat["junc_alpha"][si]), dtype=torch.float)  # [n_junc,1]
            data.junction_feat = ja
            data.node_kind     = topo["node_kind"]
            # zero-pad block_alpha to num_nodes (junction rows = 0)
            d = block_alpha.shape[1]
            full = torch.zeros(topo["num_nodes"], d)
            full[:topo["n_blocks"]] = block_alpha
            data.block_alpha = full                                # [num_nodes,D]

            # Deep Sets incident pair features for junction nodes
            if "junc_pair_feat" in feat and "junc_pair_junc" in feat:
                jpf = torch.as_tensor(np.asarray(feat["junc_pair_feat"][si]), dtype=torch.float)
                jpj = torch.as_tensor(np.asarray(feat["junc_pair_junc"]), dtype=torch.long)
                data.junc_pair_feat = jpf
                # Offset junction indices to bipartite combined node space
                data.junc_pair_index = jpj + topo["n_blocks"]
            else:
                data.junc_pair_feat = torch.zeros((0, 7), dtype=torch.float)
                data.junc_pair_index = torch.zeros((0,), dtype=torch.long)

        # Global Deep Sets pair features for readout
        if "global_pair_feat" in feat:
            gpf = torch.as_tensor(np.asarray(feat["global_pair_feat"][si]), dtype=torch.float)
            data.global_pair_feat = gpf
            data.global_pair_graph = torch.zeros(gpf.shape[0], dtype=torch.long)
        else:
            data.global_pair_feat = torch.zeros((0, 7), dtype=torch.float)
            data.global_pair_graph = torch.zeros((0,), dtype=torch.long)

        data.bcp = b; data.step = si; data.chain = c
        return data

    # ----- cleanup ----------------------------------------------------------
    def close(self):
        for d in (self._h5feat, self._h5targ):
            for f in d.values():
                try: f.close()
                except Exception: pass
            d.clear()


# ==========================================================================
#  worker init: h5py handles are NOT fork-safe -> reset per worker
# ==========================================================================
def bcp_worker_init(_):
    info = torch.utils.data.get_worker_info()
    if info is not None:
        ds = info.dataset
        ds._h5feat = {}
        ds._h5targ = {}
        ds._topo_cache = {}     # rebuild per worker to avoid shared state


# ==========================================================================
#  quick smoke test
# ==========================================================================
if __name__ == "__main__":
    import sys
    from torch_geometric.loader import DataLoader

    root = sys.argv[1] if len(sys.argv) > 1 else "graph_data"
    view = sys.argv[2] if len(sys.argv) > 2 else "bipartite"

    ds = BCPGraphDataset(root, split="train", view=view, target="cumulative")
    print(f"view={view}  n_samples={len(ds)}")
    loader = DataLoader(ds, batch_size=32, shuffle=True,
                        num_workers=2, worker_init_fn=bcp_worker_init)
    batch = next(iter(loader))
    print(batch)
    print("  bead_x     ", tuple(batch.bead_x.shape))
    print("  bead_block ", tuple(batch.bead_block.shape),
          "max", int(batch.bead_block.max()), "num_nodes", batch.num_nodes)
    print("  edge_index ", tuple(batch.edge_index.shape))
    print("  u          ", tuple(batch.u.shape))
    print("  y          ", tuple(batch.y.shape))