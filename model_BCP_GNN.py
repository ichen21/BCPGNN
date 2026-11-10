"""
Reference GNN for BCP free-energy prediction (BCPGNN).

Consumes BCPData batches from BCPGraphDataset (bipartite or blockonly view).

Pipeline:
    bead_x [ΣN,6] --f_init_block--> h_block (per block node, padded MLP + node alpha)
    junction nodes  --f_init_junction--> h_junc (Deep Sets / MLP / zeros)
    [T rounds] edge-conditioned message passing (directed via edge_orient)
    readout: g_pool (mean-pooled graph nodes) ++ z_alpha (global alpha Deep Sets) -> dF

Toggles (all constructor args):
    view              'bipartite' | 'blockonly'   (must match dataset)
    directed          use edge_orient in messages (else undirected)
    junction_encoder  'deepsets' | 'mlp' | 'zeros' (bipartite only)
    readout_junctions include junction nodes in graph pooling g_pool (bipartite)
    readout_alpha_mode 'deepsets' | 'moments'

HPO surface (per architectural cell):
    hidden_dim, block_enc_hidden, block_enc_layers,
    n_mp_layers, msg_hidden, msg_layers, update_layers,
    readout_hidden, readout_layers, activation, dropout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter


# --------------------------------------------------------------------------
def make_mlp(in_dim, hidden, out_dim, n_layers, act, dropout=0.0):
    """n_layers hidden layers of width `hidden`; linear output."""
    acts = {"relu": nn.ReLU, "leaky": lambda: nn.LeakyReLU(0.1), "gelu": nn.GELU}
    A = acts[act]
    layers, d = [], in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), A()]
        if dropout > 0:
            layers += [nn.Dropout(dropout)]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


# ==========================================================================
#  f_init_block : within-block encoder over per-bead (mean,std) sequences
#      input : bead_x [Σbeads, 6],  bead_block [Σbeads] -> block node id
#      output: h_block [n_block_nodes, hidden]
#  No masking is applied to -1: the model directly learns that the -1 sentinel
#  represents the absence of a bead (no bead), preserving positional structure
#  and allowing the FFN to distinguish real beads from padded slots.
# ==========================================================================
class BlockEncoder(nn.Module):
    """Padded MLP over a block's per-bead feature sequence.

    Gathers each block's beads in order, pads to PADDED_LENGTH with the -1
    sentinel, flattens to (in_ch * PADDED_LENGTH) and feeds a plain FFN.
    Order-sensitive (position k = k-th bead), so interfacial structure is kept.
    No masking is applied; the model learns directly that the -1 sentinel
    indicates the absence of a bead (no bead).
    """
    def __init__(self, in_ch, out_dim, enc_hidden=256, enc_layers=3,
                 act="relu", dropout=0.0, pad_len=20):
        super().__init__()
        self.in_ch  = in_ch
        self.pad_len = pad_len
        self.mlp = make_mlp(pad_len * in_ch, enc_hidden, out_dim,
                            enc_layers, act, dropout)

    def forward(self, bead_x, bead_block, n_block_nodes):
        device = bead_x.device
        # stable-sort beads by block id -> contiguous, original order preserved
        order = torch.argsort(bead_block, stable=True)
        bb_s  = bead_block[order]
        bx_s  = bead_x[order]

        # intra-block position (0..L-1) via segment ranks
        idx = torch.arange(bb_s.numel(), device=device)
        change = torch.ones_like(bb_s, dtype=torch.bool)
        change[1:] = bb_s[1:] != bb_s[:-1]
        seg_start = torch.cummax(torch.where(change, idx, torch.zeros_like(idx)),
                                 dim=0).values
        pos = idx - seg_start                                   # [Σbeads]

        # dense [n_block_nodes, pad_len, in_ch], -1 sentinel padding
        dense = torch.full((n_block_nodes, self.pad_len, self.in_ch),
                           -1.0, device=device)
        keep = pos < self.pad_len                               # guard overflow
        dense[bb_s[keep], pos[keep]] = bx_s[keep]

        flat = dense.permute(0, 2, 1).reshape(n_block_nodes, self.in_ch * self.pad_len)
        return self.mlp(flat)


# ==========================================================================
#  edge-conditioned message passing layer
#      message(src, dst, edge_feat) -> aggregate -> update(node, agg)
#  directed: edge_feat includes orientation sign(s); undirected: omitted.
# ==========================================================================
class MPLayer(nn.Module):
    def __init__(self, hidden, edge_dim, msg_hidden, msg_layers,
                 update_layers, act, dropout):
        super().__init__()
        self.msg = make_mlp(2 * hidden + edge_dim, msg_hidden, hidden,
                            msg_layers, act, dropout)
        self.upd = make_mlp(2 * hidden, msg_hidden, hidden,
                            update_layers, act, dropout)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edge_index, edge_feat, num_nodes):
        src, dst = edge_index
        if edge_feat is not None:
            m_in = torch.cat([h[src], h[dst], edge_feat], dim=1)
        else:
            m_in = torch.cat([h[src], h[dst]], dim=1)
        m = self.msg(m_in)
        agg = scatter(m, dst, dim=0, dim_size=num_nodes, reduce="sum")
        h_new = self.upd(torch.cat([h, agg], dim=1))
        return self.norm(h + h_new)                              # residual


# ==========================================================================
#  Deep Sets Modules for Alpha Interactions
# ==========================================================================
class JunctionDeepSetsEncoder(nn.Module):
    """Deep Sets encoder for junction nodes over incident block-pair interactions.

    For each junction j, aggregates incident block-block pairs:
      x_pair: [alpha_ab, L_a/N, L_b/N, L_a/(L_a+L_b), sign_a, sign_b, is_same_type]
      h_pair = phi_junc(x_pair)
      h_pooled = scatter(h_pair, pair_index, reduce="sum")
      h_junc = LayerNorm(rho_junc(h_pooled))
    """
    def __init__(self, in_dim=7, latent_dim=128, out_dim=128, phi_layers=2, rho_layers=2,
                 act="relu", dropout=0.0):
        super().__init__()
        self.phi = make_mlp(in_dim, latent_dim, latent_dim, phi_layers, act, dropout)
        self.rho = make_mlp(latent_dim, latent_dim, out_dim, rho_layers, act, dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, pair_feat, pair_index, num_nodes, is_junc):
        device = pair_feat.device
        n_junc = int(is_junc.sum())
        if pair_feat.numel() == 0 or pair_index.numel() == 0 or n_junc == 0:
            return torch.zeros((n_junc, self.norm.normalized_shape[0]), device=device)

        pair_h = self.phi(pair_feat)
        pooled = scatter(pair_h, pair_index, dim=0, dim_size=num_nodes, reduce="sum")

        # Determine which junction nodes received >= 1 incident pairs
        counts = scatter(torch.ones(pair_feat.shape[0], 1, device=device),
                         pair_index, dim=0, dim_size=num_nodes, reduce="sum")

        h_junc = self.norm(self.rho(pooled[is_junc]))
        has_pairs = (counts[is_junc] > 0).squeeze(-1)
        h_junc[~has_pairs] = 0.0   # Degree-1 caps remain zero
        return h_junc


class GlobalAlphaDeepSets(nn.Module):
    """Deep Sets encoder for global interaction matrix over active monomer-type pairs.

    For each unique pair of monomer types (a, b) present in the polymer:
      x_pair: [alpha_ab, phi_a, phi_b, phi_a * phi_b, n_junc_cov, is_cov, frac_cov]
      h_pair = phi_global(x_pair)
      h_pooled = scatter(h_pair, graph_index, reduce="sum")
      z_alpha = LayerNorm(rho_global(h_pooled))
    """
    def __init__(self, in_dim=7, latent_dim=128, out_dim=64, phi_layers=2, rho_layers=2,
                 act="relu", dropout=0.0):
        super().__init__()
        self.phi = make_mlp(in_dim, latent_dim, latent_dim, phi_layers, act, dropout)
        self.rho = make_mlp(latent_dim, latent_dim, out_dim, rho_layers, act, dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, pair_feat, graph_index, num_graphs):
        device = pair_feat.device
        if pair_feat.numel() == 0 or graph_index.numel() == 0 or num_graphs == 0:
            return torch.zeros((num_graphs, self.norm.normalized_shape[0]), device=device)
        pair_h = self.phi(pair_feat)
        pooled = scatter(pair_h, graph_index, dim=0, dim_size=num_graphs, reduce="sum")
        return self.norm(self.rho(pooled))


# ==========================================================================
#  full model
# ==========================================================================
class BCPGNN(nn.Module):
    def __init__(self, view="bipartite", directed=True,
                 junction_encoder="deepsets",
                 readout_junctions=True,
                 bead_in=6, hidden=128,
                 block_enc_hidden=128, block_enc_layers=2, block_enc_kernel=3,
                 n_mp_layers=4, msg_hidden=128, msg_layers=2, update_layers=1,
                 readout_hidden=128, readout_layers=2,
                 junction_alpha_dim=1, junc_pair_dim=7, global_pair_dim=7,
                 block_alpha_dim=4, alpha_desc_dim=64, readout_alpha=True,
                 readout_alpha_mode="deepsets", act="relu", dropout=0.0):
        super().__init__()
        assert view in ("bipartite", "blockonly")
        assert junction_encoder in ("deepsets", "mlp", "zeros")
        assert readout_alpha_mode in ("deepsets", "moments")
        self.view = view
        self.directed = directed
        self.junction_encoder = junction_encoder
        self.readout_junctions = readout_junctions and view == "bipartite"
        self.readout_alpha = readout_alpha
        self.readout_alpha_mode = readout_alpha_mode
        self.alpha_desc_dim = alpha_desc_dim if readout_alpha_mode == "deepsets" else block_alpha_dim
        self.block_alpha_dim = block_alpha_dim

        # project [block_enc_out ++ block_alpha] back to hidden
        self.block_alpha_proj = nn.Linear(hidden + block_alpha_dim, hidden)

        # -- block init encoder: padded MLP (order-sensitive) --
        self.block_enc = BlockEncoder(
            bead_in, hidden, enc_hidden=block_enc_hidden,
            enc_layers=block_enc_layers, act=act, dropout=dropout)

        # -- junction init (bipartite only) --
        self.junc_enc = None
        self.junc_deepsets = None
        if view == "bipartite":
            if junction_encoder == "deepsets":
                self.junc_deepsets = JunctionDeepSetsEncoder(
                    in_dim=junc_pair_dim, latent_dim=hidden, out_dim=hidden,
                    phi_layers=2, rho_layers=2, act=act, dropout=dropout)
            elif junction_encoder == "mlp":
                self.junc_enc = make_mlp(junction_alpha_dim, hidden, hidden, 2, act)
            else:  # zeros
                pass

        # -- readout alpha encoder --
        self.alpha_deepsets = None
        if readout_alpha and readout_alpha_mode == "deepsets":
            self.alpha_deepsets = GlobalAlphaDeepSets(
                in_dim=global_pair_dim, latent_dim=readout_hidden, out_dim=self.alpha_desc_dim,
                phi_layers=2, rho_layers=2, act=act, dropout=dropout)

        # -- edge feature dim --
        if view == "blockonly":
            # edge_attr (alpha) [E,1] (+ orient [E,2] if directed)
            edge_dim = 1 + (2 if directed else 0)
        else:
            # bipartite: orient sign [E,1] if directed, else 0
            edge_dim = 1 if directed else 0
        self.edge_dim = edge_dim

        # -- message passing stack --
        self.layers = nn.ModuleList([
            MPLayer(hidden, edge_dim, msg_hidden, msg_layers,
                    update_layers, act, dropout)
            for _ in range(n_mp_layers)])

        # -- readout: pooled graph repr g_pool ++ global alpha z_alpha -> scalar dF --
        readout_in = hidden + (self.alpha_desc_dim if readout_alpha else 0)
        self.readout = make_mlp(readout_in, readout_hidden, 1, readout_layers, act, dropout)

    # ----------------------------------------------------------------------
    def _init_nodes(self, data):
        # for both views: scatter bead features into full node space
        # blockonly: num_nodes = n_blocks (no junctions), so this is exact
        # bipartite: num_nodes = n_blocks + n_junctions; junction slots
        #            are filled with mlp(-1 sentinel) then immediately overwritten
        h = self.block_enc(data.bead_x, data.bead_block, data.num_nodes)
        # concat node-level alpha descriptor, project back to hidden
        h = self.block_alpha_proj(torch.cat([h, data.block_alpha], dim=1))
        if self.view == "blockonly":
            return h
        is_junc = data.node_kind == 1
        if self.junction_encoder == "deepsets" and self.junc_deepsets is not None:
            if hasattr(data, "junc_pair_feat") and data.junc_pair_feat is not None and data.junc_pair_feat.numel() > 0:
                h[is_junc] = self.junc_deepsets(data.junc_pair_feat, data.junc_pair_index, data.num_nodes, is_junc)
            else:
                h[is_junc] = 0.0
        elif self.junc_enc is not None:
            h[is_junc] = self.junc_enc(data.junction_feat)   # legacy scalar MLP
        else:
            h[is_junc] = 0.0                                 # zeros
        return h

    def _edge_features(self, data):
        if self.view == "blockonly":
            if self.directed:
                return torch.cat([data.edge_attr, data.edge_orient], dim=1)  # [E,3]
            return data.edge_attr                                            # [E,1]
        else:
            if self.directed:
                return data.edge_orient.view(-1, 1).float()                  # [E,1]
            return None

    # ----------------------------------------------------------------------
    def forward(self, data):
        h = self._init_nodes(data)
        ef = self._edge_features(data)
        for layer in self.layers:
            h = layer(h, data.edge_index, ef, data.num_nodes)

        # graph pooling g_pool (per batch graph)
        if self.readout_junctions or self.view == "blockonly":
            pool_mask = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)
        else:
            pool_mask = data.node_kind == 0                     # blocks only
        num_graphs = int(data.batch.max()) + 1
        g_pool = scatter(h[pool_mask], data.batch[pool_mask], dim=0,
                         dim_size=num_graphs, reduce="mean")
        if self.readout_alpha:
            if self.readout_alpha_mode == "deepsets" and self.alpha_deepsets is not None:
                if hasattr(data, "global_pair_feat") and data.global_pair_feat is not None and data.global_pair_feat.numel() > 0:
                    z_alpha = self.alpha_deepsets(data.global_pair_feat, data.global_pair_graph, num_graphs)
                    g_joint = torch.cat([g_pool, z_alpha], dim=1)
                else:
                    z_alpha = torch.zeros((num_graphs, self.alpha_desc_dim), device=g_pool.device)
                    g_joint = torch.cat([g_pool, z_alpha], dim=1)
            else:
                g_joint = torch.cat([g_pool, data.u], dim=1)    # global step-i alpha descriptor (legacy moments)
        else:
            g_joint = g_pool
        return self.readout(g_joint).squeeze(-1)
