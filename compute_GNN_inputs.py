"""
Convert PURE nonlinear BCP simulation outputs into graph-ready storage.

Consumes (per bcp<num>/):
    bcp<num>.dat                     LAMMPS 'full' topology w/ Bonds  (orientation only)
    bcp_interaction_matrix.csv       m x m final-step a_ij (1-indexed)
    bcp<num>_bead_block_map.csv      bead -> block (one polymer)
    bcp<num>_parameters.csv          row0=block_len, row1=block_type, rows2..=JB (junc x block)
    bcp<num>_step<i>/{Ehom,Ehet,Ek}_{mean,std}.csv   (N_p x N)  [from energy/BAR script]
    cumulative_dF.csv                (N_p x k+1) [from energy/BAR script]

Produces (per graph_data/bcp<num>/):
    topology_bipartite.npz
    topology_blockonly.npz
    features.h5
    targets.h5
And graph_data/split.json  (fixed 70/10/20 by bcp index).

Stage 0 rewrites parameters.csv IN PLACE: the JB rows (2..) become SIGNED
(+1 = junction at block head/lo-end, -1 = block tail/hi-end); invariant
sum(abs(column)) == 2 over the JB rows.  Idempotent (skips if already signed).
"""

import os, re, sys, glob, json
import numpy as np
import h5py

# split boundaries (0-indexed bcp id)
N_BCP        = 300
TRAIN_END    = 210          # 0..209   -> train  (70%)
VAL_END      = 240          # 210..239 -> val    (10%)
                            # 240..299 -> test   (20%)
# ---- descriptor config (tune to your alpha range) ----
ALPHA_MODE   = "moments"          # "moments" (4-dim) | "hist" (N_BINS-dim)
N_BINS       = 10
ALPHA_RANGE  = (-25.0, 50.0)      # physical span of (A - a_hom)
THRESHOLD    = 0.0                # "strongly repulsive" cutoff for fraction term

# ==========================================================================
#  alpha processing
# ==========================================================================

def type_fractions(block_type, block_len, m):
    """phi[q] = bead fraction of type q (1-indexed types -> 0-indexed vec)."""
    phi = np.zeros(m)
    for b in range(len(block_type)):
        phi[block_type[b] - 1] += block_len[b]
    return phi / phi.sum()


def _row_descriptor(d, phi):
    """d = (A_i[t,:] - a_hom) length m; phi = type fractions. -> fixed vector."""
    if ALPHA_MODE == "moments":
        return np.array([
            np.sum(phi * d),                      # 1st moment (mean field)
            np.sum(phi * d ** 2),                 # 2nd moment (spread)
            np.max(d),                            # dominant repulsion
            np.sum(phi * (d > THRESHOLD)),        # phi-weighted repulsive fraction
        ], dtype=np.float32)
    else:  # histogram
        h, _ = np.histogram(d, bins=N_BINS, range=ALPHA_RANGE, weights=phi)
        return h.astype(np.float32)


def _global_descriptor(D, phi):
    """D = (A_i - a_hom) m x m; phi type fractions. -> fixed vector."""
    if ALPHA_MODE == "moments":
        w = np.outer(phi, phi)
        return np.array([
            np.sum(w * D),
            np.sum(w * D ** 2),
            np.max(D),
            np.sum(w * (D > THRESHOLD)),
        ], dtype=np.float32)
    else:
        h, _ = np.histogram(D.ravel(), bins=N_BINS, range=ALPHA_RANGE,
                            weights=np.outer(phi, phi).ravel())
        return h.astype(np.float32)


def build_alpha_features(A, a_hom, block_type, block_len, step_dirs, k,
                         bo_edge_index, n_junc, signed_JB):
    """Per-step alpha features from A_i = H + (i/k)(A - H)."""
    m       = A.shape[0]
    phi     = type_fractions(block_type, block_len, m)
    n_steps = len(step_dirs)
    n_blocks = len(block_type)
    D_desc  = 4 if ALPHA_MODE == "moments" else N_BINS

    E_bo = bo_edge_index.shape[1]
    edge_alpha_ps  = np.zeros((n_steps, E_bo, 1), dtype=np.float32)     # block-only
    junc_alpha_ps  = np.zeros((n_steps, n_junc, 1), dtype=np.float32)   # bipartite
    block_feat_ps  = np.zeros((n_steps, n_blocks, D_desc), dtype=np.float32)
    u_global_ps    = np.zeros((n_steps, D_desc), dtype=np.float32)

    # --- Deep Sets Pair Representations ---
    total_len = float(np.sum(block_len))

    # Covalent junction contact counts between monomer types
    cov_junc_counts = np.zeros((m, m), dtype=np.float32)
    for j in range(n_junc):
        blks = np.where(signed_JB[j] != 0)[0]
        if len(blks) > 1:
            tvals = [block_type[b] - 1 for b in blks]
            for a_idx in range(len(tvals)):
                for b_idx in range(a_idx + 1, len(tvals)):
                    ta, tb = min(tvals[a_idx], tvals[b_idx]), max(tvals[a_idx], tvals[b_idx])
                    cov_junc_counts[ta, tb] += 1.0

    global_pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
    N_gp = len(global_pairs)
    # Shape: [n_steps, N_gp, 7]
    global_pair_ps = np.zeros((n_steps, N_gp, 7), dtype=np.float32)

    # Incident block pairs per junction
    junc_pairs = []  # tuples of (junc_id, block_a, block_b)
    for j in range(n_junc):
        blks = np.where(signed_JB[j] != 0)[0]
        if len(blks) > 1:
            for a_idx in range(len(blks)):
                for b_idx in range(a_idx + 1, len(blks)):
                    junc_pairs.append((j, blks[a_idx], blks[b_idx]))

    N_jp = len(junc_pairs)
    # Shape: [n_steps, N_jp, 7]
    junc_pair_ps = np.zeros((n_steps, N_jp, 7), dtype=np.float32)
    junc_pair_target = np.array([jp[0] for jp in junc_pairs], dtype=np.int64) if N_jp > 0 else np.zeros((0,), dtype=np.int64)

    for si, (i, _) in enumerate(step_dirs):
        frac = i / k
        Ai   = a_hom + frac * (A - a_hom)          # = H + (i/k)(A - H)
        Da   = Ai - a_hom                           # step-i alpha matrix

        # block-only edge alpha (raw pairwise, exact)
        for e in range(E_bo):
            ta = block_type[bo_edge_index[0, e]] - 1
            tb = block_type[bo_edge_index[1, e]] - 1
            edge_alpha_ps[si, e, 0] = Da[ta, tb]

        # junction alpha (pooled incident pairwise)
        for j in range(n_junc):
            blks = np.where(signed_JB[j] != 0)[0]
            if len(blks) > 1:
                tvals = [block_type[b] - 1 for b in blks]
                pairs = [Da[tvals[a], tvals[b]]
                         for a in range(len(tvals)) for b in range(a + 1, len(tvals))]
                junc_alpha_ps[si, j, 0] = float(np.mean(pairs))

        # per-block node descriptor + global descriptor
        for b in range(n_blocks):
            t = block_type[b] - 1
            block_feat_ps[si, b] = _row_descriptor(Da[t], phi)
        u_global_ps[si] = _global_descriptor(Da, phi)

        # Global Deep Sets pairs: [D_ab, phi_a, phi_b, phi_a*phi_b, n_cov, is_cov, frac_cov]
        for p_idx, (ta, tb) in enumerate(global_pairs):
            D_ab = Da[ta, tb]
            phi_a = phi[ta]
            phi_b = phi[tb]
            phi_prod = phi_a * phi_b
            n_cov = cov_junc_counts[ta, tb]
            is_cov = 1.0 if n_cov > 0 else 0.0
            frac_cov = n_cov / max(1.0, float(n_junc))
            global_pair_ps[si, p_idx] = [D_ab, phi_a, phi_b, phi_prod, n_cov, is_cov, frac_cov]

        # Junction Deep Sets incident pairs: [D_pair, La_norm, Lb_norm, ratio, sign_a, sign_b, same_type]
        for p_idx, (j, ba, bb) in enumerate(junc_pairs):
            ta = block_type[ba] - 1
            tb = block_type[bb] - 1
            D_pair = Da[ta, tb]
            La = float(block_len[ba])
            Lb = float(block_len[bb])
            La_norm = La / max(1.0, total_len)
            Lb_norm = Lb / max(1.0, total_len)
            ratio = La / max(1.0, La + Lb)
            sa = float(np.sign(signed_JB[j, ba]))
            sb = float(np.sign(signed_JB[j, bb]))
            same_t = 1.0 if ta == tb else 0.0
            junc_pair_ps[si, p_idx] = [D_pair, La_norm, Lb_norm, ratio, sa, sb, same_t]

    return edge_alpha_ps, junc_alpha_ps, block_feat_ps, u_global_ps, global_pair_ps, junc_pair_ps, junc_pair_target

# ==========================================================================
#  small parsers
# ==========================================================================
def read_interaction_matrix(path):
    A = np.loadtxt(path, delimiter=",", ndmin=2)
    a_hom = float(np.mean(np.diag(A)))
    return A, a_hom


def read_bead_block_map(path, N):
    """Return block id (0-indexed) per bead, length N, in bead order.

    CSV has a header row 'bead block' and 1-indexed block ids.
    """
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)  # skip 'bead block' header
    if arr.shape[1] >= 2:                    # (bead, block) columns
        order = np.argsort(arr[:, 0])
        blk = arr[order, -1].astype(int)
    else:                                    # single column of block ids
        blk = arr[:, 0].astype(int)
    blk = blk - 1                            # 1-indexed CSV -> 0-indexed internal
    assert blk.min() == 0, f"expected 1-indexed blocks; got min {blk.min()+1}"
    assert len(blk) == N, f"bead_block_map length {len(blk)} != N {N}"
    return blk


def read_parameters(path):
    """row0=block_len, row1=block_type, rows2..=JB (junc x block)."""
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append([float(x) for x in re.split(r"[,\s]+", ln)])
    block_len  = np.array(rows[0], dtype=int)
    block_type = np.array(rows[1], dtype=int)
    JB         = np.array(rows[2:], dtype=int)     # (n_junc, n_blocks)
    return block_len, block_type, JB


def read_first_poly_bonds(dat_path, N):
    """Interblock+intrablock bonds of the FIRST polymer (atom ids 1..N)."""
    with open(dat_path) as f:
        lines = f.readlines()
    nbonds = None
    for ln in lines:
        s = ln.split()
        if len(s) == 2 and s[1] == "bonds":
            nbonds = int(s[0]); break
    bi = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Bonds"))
    i = bi + 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    bonds = []
    for _ in range(nbonds):
        p = lines[i].split()
        a1, a2 = int(p[2]), int(p[3])
        if a1 <= N and a2 <= N:          # first polymer only (ids 1..N)
            bonds.append((a1 - 1, a2 - 1))   # -> 0-indexed bead ids
        i += 1
    return bonds


def infer_N_Np(step_dir):
    """N (beads/chain) and N_p (chains) from one mean csv in the step dir."""
    f = glob.glob(os.path.join(step_dir, "Ehom_mean.csv"))[0]
    arr = np.loadtxt(f, delimiter=",", ndmin=2)
    return arr.shape[1], arr.shape[0]      # N, N_p


def discover_steps(bcp_dir, base):
    step_dirs = []
    for d in glob.glob(os.path.join(bcp_dir, f"{base}_step*")):
        if os.path.isdir(d):
            m = re.search(r"_step(\d+)$", os.path.basename(d))
            if m:
                step_dirs.append((int(m.group(1)), d))
    step_dirs.sort(key=lambda t: t[0])
    return step_dirs


# ==========================================================================
#  STAGE 0 -- orientation: sign the JB rows of parameters.csv (in place)
# ==========================================================================
def block_bead_ranges(block_of_bead, n_blocks):
    """lo/hi bead index (0-indexed) for each block, in bead-index space."""
    lo = np.full(n_blocks, -1, dtype=int)
    hi = np.full(n_blocks, -1, dtype=int)
    for b in range(n_blocks):
        idx = np.where(block_of_bead == b)[0]
        lo[b], hi[b] = idx.min(), idx.max()
    return lo, hi


def already_signed(JB):
    return np.any(JB < 0)


def sign_parameters(param_path, dat_path, block_of_bead, block_len, block_type, JB, N):
    """Assign +1 (head/lo-end) / -1 (tail/hi-end) to each block's two junctions.

    For every block b, its two incident junctions are distinguished by which
    end bead (lo vs hi) carries the interblock bond to that junction.  A cap
    (degree-1 junction) has no interblock bond; the block still has a lo and a
    hi end, so the cap is assigned to whichever end is NOT used by the real
    junction (for a fully-terminal block with two caps, lo->+1, hi->-1).
    """
    if already_signed(JB):
        return JB                                   # idempotent

    n_junc, n_blocks = JB.shape
    lo, hi = block_bead_ranges(block_of_bead, n_blocks)

    # interblock bonds of first polymer -> which (block, end) touches which block
    bonds = read_first_poly_bonds(dat_path, N)
    # bead -> block, and per-block set of end beads that are bonded across blocks
    # For each block, map: end-bead -> the OTHER block it bonds to (interblock)
    block_end_partner = {b: {} for b in range(n_blocks)}   # end_bead -> other block
    for a, c in bonds:
        ba, bc = block_of_bead[a], block_of_bead[c]
        if ba != bc:                                # interblock bond
            block_end_partner[ba][a] = bc
            block_end_partner[bc][c] = ba

    signed = JB.copy()
    for b in range(n_blocks):
        juncs = np.where(JB[:, b] != 0)[0]
        assert len(juncs) == 2, f"block {b} touches {len(juncs)} junctions (expected 2)"

        # which junction sits at lo end, which at hi end?
        # a junction j is at end e if the interblock bond from end e leads to a
        # block that shares junction j.
        lo_junc = hi_junc = None
        for e, other in block_end_partner[b].items():
            # junction shared by block b and 'other'
            shared = np.where((JB[:, b] != 0) & (JB[:, other] != 0))[0]
            j = shared[0] if len(shared) else None
            if e == lo[b]:
                lo_junc = j
            elif e == hi[b]:
                hi_junc = j

        # assign remaining (cap) junctions to the unused end
        remaining = [j for j in juncs if j not in (lo_junc, hi_junc)]
        if lo_junc is None and remaining:
            lo_junc = remaining.pop(0)
        if hi_junc is None and remaining:
            hi_junc = remaining.pop(0)

        signed[lo_junc, b] = +1
        signed[hi_junc, b] = -1

    # invariant: sum(abs(column)) == 2
    assert np.all(np.abs(signed).sum(axis=0) == 2), "JB column |sum| != 2 after signing"

    # rewrite parameters.csv in place (row0 len, row1 type, rows2.. signed JB)
    with open(param_path, "w") as f:
        f.write(",".join(map(str, block_len.tolist()))  + "\n")
        f.write(",".join(map(str, block_type.tolist())) + "\n")
        for r in signed:
            f.write(",".join(map(str, r.tolist())) + "\n")
    return signed


# ==========================================================================
#  STAGE 1 -- topology (both views) from signed parameters.csv + A
# ==========================================================================
def build_topologies(signed_JB, block_len, block_type, block_of_bead):
    n_junc, n_blocks = signed_JB.shape

    # ---------- bipartite: block <-> junction ----------
    edge_src, edge_dst, edge_orient = [], [], []      # block, junction, sign
    for b in range(n_blocks):
        for j in np.where(signed_JB[:, b] != 0)[0]:
            edge_src.append(b); edge_dst.append(j)
            edge_orient.append(int(np.sign(signed_JB[j, b])))
    bip_edge_index = np.array([edge_src, edge_dst], dtype=int)   # [2,E]
    bip_orient     = np.array(edge_orient, dtype=int)

    # junction degree (real incidences) -> alpha (0 for caps, degree==1)
    junc_deg = (signed_JB != 0).sum(axis=1)
    for j in range(n_junc):
        blks = np.where(signed_JB[j] != 0)[0]
        if len(blks) > 1:                              # real interface
            tvals = [block_type[b] for b in blks]
        # cap (len<=1) stays 0

    node_kind = np.concatenate([np.zeros(n_blocks, int), np.ones(n_junc, int)])

    # ---------- block-only: clique expansion (= physical interblock bonds) ----------
    bo_src, bo_dst, bo_orient = [], [], []
    for j in range(n_junc):
        blks = np.where(signed_JB[j] != 0)[0]
        if len(blks) <= 1:
            continue                                   # cap -> no edge
        for a in range(len(blks)):
            for b in range(a + 1, len(blks)):
                ba, bb = blks[a], blks[b]
                bo_src.append(ba); bo_dst.append(bb)
                # per-endpoint sign w.r.t. each block
                bo_orient.append([int(np.sign(signed_JB[j, ba])),
                                  int(np.sign(signed_JB[j, bb]))])
    bo_edge_index = np.array([bo_src, bo_dst], dtype=int) if bo_src else np.zeros((2, 0), int)
    bo_orient = np.array(bo_orient, dtype=int).reshape(-1, 2)


    bipartite = dict(
        n_blocks=n_blocks, n_junctions=n_junc,
        edge_index=bip_edge_index, edge_orient=bip_orient,
        block_of_bead=block_of_bead, block_len=block_len,
        block_type=block_type, node_kind=node_kind)

    blockonly = dict(
        edge_index=bo_edge_index, edge_orient=bo_orient,
        block_of_bead=block_of_bead, block_len=block_len,
        block_type=block_type)

    return bipartite, blockonly


# ==========================================================================
#  STAGE 2 -- per-bead features (mean/std) over steps  ->  features.h5
# ==========================================================================
def pad_to_blocks(mat, block_of_bead, n_blocks):
    """Insert -1 sentinels between blocks so each block is contiguous+padded.

    Kept minimal: here beads are already in bead order and blocks contiguous,
    so we just carry -1 for any (rare) trailing pad if requested downstream.
    We store the raw N-length rows and rely on block_of_bead for gather;
    -1 sentinel is applied only where a block is shorter than max within its
    own gather (handled at model time).  So no reshaping is needed here.
    No masking is applied; the model learns directly that the -1 sentinel
    indicates the absence of a bead (no bead).
    """
    return mat


def build_features(bcp_dir, base, step_dirs, N, N_p, k):
    n_steps = len(step_dirs)
    bead_mean = np.full((n_steps, N_p, N, 3), -1.0, dtype=np.float16)
    bead_std  = np.full((n_steps, N_p, N, 3), -1.0, dtype=np.float16)
    tags = ["Ehom", "Ehet", "Ek"]
    for si, (i, sd) in enumerate(step_dirs):
        for ci, tag in enumerate(tags):
            m = np.loadtxt(os.path.join(sd, f"{tag}_mean.csv"), delimiter=",", ndmin=2)
            s = np.loadtxt(os.path.join(sd, f"{tag}_std.csv"),  delimiter=",", ndmin=2)
            bead_mean[si, :, :, ci] = m.astype(np.float16)
            bead_std[si,  :, :, ci] = s.astype(np.float16)
    return bead_mean, bead_std


# ==========================================================================
#  STAGE 3 -- targets  ->  targets.h5
# ==========================================================================
def build_targets(bcp_dir):
    cum  = np.loadtxt(os.path.join(bcp_dir, "cumulative_dF.csv"), delimiter=",", ndmin=2)
    # step = np.loadtxt(os.path.join(bcp_dir, "stepwise_dF.csv"),   delimiter=",", ndmin=2)
    return cum.T.astype(np.float32) #, step.T.astype(np.float32)   # -> [n_steps, N_p]


# ==========================================================================
#  per-bcp driver
# ==========================================================================
def convert_bcp(bcp_dir, out_dir):
    base = os.path.basename(bcp_dir)
    os.makedirs(out_dir, exist_ok=True)

    A, a_hom = read_interaction_matrix(os.path.join(bcp_dir, "bcp_interaction_matrix.csv"))
    block_len, block_type, JB = read_parameters(os.path.join(bcp_dir, f"{base}_parameters.csv"))

    step_dirs = discover_steps(bcp_dir, base)
    N, N_p = infer_N_Np(step_dirs[0][1])
    k = step_dirs[-1][0]

    block_of_bead = read_bead_block_map(os.path.join(bcp_dir, f"{base}_bead_block_map.csv"), N)
    # cross-check against block_len cumsum (contiguous layout)
    cs = np.concatenate(([0], np.cumsum(block_len)))
    expect = np.concatenate([np.full(block_len[b], b) for b in range(len(block_len))])
    if not np.array_equal(block_of_bead, expect):
        print(f"  [warn] {base}: bead_block_map disagrees with block_len cumsum; using map")

    # Stage 0: sign parameters.csv in place
    signed_JB = sign_parameters(os.path.join(bcp_dir, f"{base}_parameters.csv"),
                                os.path.join(bcp_dir, f"{base}.dat"),
                                block_of_bead, block_len, block_type, JB, N)

    # Stage 1
    bip, bo = build_topologies(signed_JB, block_len, block_type, block_of_bead)
    np.savez(os.path.join(out_dir, "topology_bipartite.npz"), **bip)
    np.savez(os.path.join(out_dir, "topology_blockonly.npz"), **bo)

    # Stage 2
    bmean, bstd = build_features(bcp_dir, base, step_dirs, N, N_p, k)
    ea_ps, ja_ps, bf_ps, ug_ps, gp_ps, jp_ps, jp_tgt = build_alpha_features(
            A, a_hom, block_type, block_len, step_dirs, k,
            bo["edge_index"], bip["n_junctions"], signed_JB)

    with h5py.File(os.path.join(out_dir, "features.h5"), "w") as f:
        f.create_dataset("bead_mean",  data=bmean, compression="gzip")
        f.create_dataset("bead_std",   data=bstd,  compression="gzip")
        f.create_dataset("edge_alpha",  data=ea_ps)     # [n_steps, E_bo, 1]
        f.create_dataset("junc_alpha",  data=ja_ps)     # [n_steps, n_junc, 1]
        f.create_dataset("block_alpha", data=bf_ps)     # [n_steps, n_blocks, D]
        f.create_dataset("u_global",    data=ug_ps)     # [n_steps, D]
        f.create_dataset("global_pair_feat", data=gp_ps) # [n_steps, N_gp, 7]
        f.create_dataset("junc_pair_feat",   data=jp_ps) # [n_steps, N_jp, 7]
        f.create_dataset("junc_pair_junc",   data=jp_tgt)# [N_jp]
        f.attrs["alpha_mode"] = ALPHA_MODE
        f.attrs["alpha_desc_dim"] = (4 if ALPHA_MODE == "moments" else N_BINS)

    # Stage 3
    cum = build_targets(bcp_dir)
    with h5py.File(os.path.join(out_dir, "targets.h5"), "w") as f:
        f.create_dataset("cumulative_dF", data=cum)

    print(f"  {base}: N={N} N_p={N_p} steps={len(step_dirs)} k={k} "
          f"blocks={bip['n_blocks']} junc={bip['n_junctions']}")


def write_split(out_root):
    split = {"train": list(range(0, TRAIN_END)),
             "val":   list(range(TRAIN_END, VAL_END)),
             "test":  list(range(VAL_END, N_BCP))}
    with open(os.path.join(out_root, "split.json"), "w") as f:
        json.dump(split, f, indent=2)


def main():
    if len(sys.argv) < 3:
        print("usage: python convert_to_graph.py <root_dir> <out_root>")
        sys.exit(1)
    root, out_root = sys.argv[1], sys.argv[2]
    os.makedirs(out_root, exist_ok=True)

    bcp_dirs = {}
    for d in glob.glob(os.path.join(root, "bcp*")):
        m = re.search(r"bcp(\d+)$", os.path.basename(d))
        if m and os.path.isdir(d):
            bcp_dirs[int(m.group(1))] = d

    missing = [i for i in range(N_BCP) if i not in bcp_dirs]
    assert not missing, f"missing bcp indices: {missing}"

    for i in range(N_BCP):
        print(f"[{i}] converting")
        convert_bcp(bcp_dirs[i], os.path.join(out_root, f"bcp{i}"))

    write_split(out_root)
    print(f"\ndone -> {out_root} (split.json written)")


if __name__ == "__main__":
    main()