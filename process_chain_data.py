"""
Post-processing pipeline for PURE nonlinear block-copolymer simulations.

Layout (per parent dir):
    <root>/bcp<num>/
        ├── bcp<num>.dat                     (LAMMPS 'full' topology w/ Bonds)
        ├── bcp_interaction_matrix.csv       (m x m final-step a_ij, 1-indexed)
        ├── bcp<num>_bead_block_map.csv      (not used here)
        ├── bcp<num>_parameters.csv          (not used here)
        └── bcp<num>_step<i>/                (i = 0..k, step0 = disordered ref)
            ├── in.bcp<num>
            └── <step>k.dat                  (write_data checkpoints)

Interaction matrix at step i:   A_i = H + (i/k)(A - H),   H = a_hom (=75/rho = 25.0).
"""

import os, sys, glob, json
import numpy as np
from multiprocessing import Pool

from FastMBAR import FastMBAR

# --------------------------------------------------------------------------
CUT      = 1.0     # nonbonded analysis cutoff (r_c = 1.0)
R0       = 1.0     # reference distance / equilibrium bond length (r_0 = 1.0)
# Note: Manuscript writes U_bond(r) = (1/2) * K * (r - r_0)^2 with K = 100.
# In LAMMPS 'bond_style harmonic', the 1/2 factor is absorbed into K_SPRING = 50.0.
K_SPRING = 50.0    # E_bond = K_SPRING * (r - R0)^2 = (1/2) * 100 * (r - 1.0)^2
N_LAST   = 200     # number of trailing dump files assumed equilibrated
# --------------------------------------------------------------------------


# ==========================================================================
#  LAMMPS data-file parsing
# ==========================================================================
def parse_lammps(path, want_bonds=True):
    """Parse a LAMMPS 'full' data/checkpoint file.

    Returns atoms (natoms,7) [id mol type q x y z], box (3,), bonds (nb,2)|None.
    """
    with open(path) as f:
        lines = f.readlines()

    natoms = nbonds = None
    box = [None, None, None]
    for ln in lines:
        s = ln.split()
        if len(s) == 2 and s[1] == "atoms":
            natoms = int(s[0])
        elif len(s) == 2 and s[1] == "bonds":
            nbonds = int(s[0])
        elif len(s) >= 4 and s[2] == "xlo" and s[3] == "xhi":
            box[0] = float(s[1]) - float(s[0])
        elif len(s) >= 4 and s[2] == "ylo":
            box[1] = float(s[1]) - float(s[0])
        elif len(s) >= 4 and s[2] == "zlo":
            box[2] = float(s[1]) - float(s[0])

    def section(name):
        for i, ln in enumerate(lines):
            if ln.strip().startswith(name):
                return i
        return None

    # ---- Atoms ----
    ai = section("Atoms")
    i = ai + 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    atoms = []
    for _ in range(natoms):
        atoms.append([float(x) for x in lines[i].split()[:7]])
        i += 1
    atoms = np.array(atoms)

    # ---- Bonds ----
    bonds = None
    if want_bonds:
        bi = section("Bonds")
        if bi is not None:
            i = bi + 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            b = []
            for _ in range(nbonds):
                p = lines[i].split()
                b.append([int(p[2]), int(p[3])])   # atom1 atom2
                i += 1
            bonds = np.array(b, dtype=int)

    return atoms, np.array(box, dtype=float), bonds


def order_by_chain(atoms):
    """Reorder atoms by (mol, id) and return the reordered arrays + topology.

    Returns coords, types, ids, N_p, N, id2pos (id -> row).
    """
    ids = atoms[:, 0].astype(int)
    mol = atoms[:, 1].astype(int)
    idx = np.lexsort((ids, mol))          # primary mol, secondary id
    atoms = atoms[idx]
    ids   = atoms[:, 0].astype(int)
    mol   = atoms[:, 1].astype(int)

    _, counts = np.unique(mol, return_counts=True)
    if not np.all(counts == counts[0]):
        raise ValueError("Chains are not all equal length (expected pure BCP).")
    N_p = len(counts)
    N   = int(counts[0])

    id2pos = {int(v): p for p, v in enumerate(ids)}
    return atoms[:, 4:7], atoms[:, 2].astype(int), ids, N_p, N, id2pos


# ==========================================================================
#  STAGE 1 -- per-dump energy computation (PARALLEL)
# ==========================================================================
def _compute_one_dump(task):
    (dump, i, k, A_mat, a_hom, bonds) = task

    atoms, box, dump_bonds = parse_lammps(dump, want_bonds=(bonds is None))
    if bonds is None:
        bonds = dump_bonds
    coords, types, ids, N_p, N, id2pos = order_by_chain(atoms)
    n = coords.shape[0]
    frac = i / k

    Ehom = np.zeros(n); Ehet = np.zeros(n)
    S0   = np.zeros(n); S1   = np.zeros(n)
    Ek   = np.zeros(n)

    # ---- nonbonded (naive O(n^2), matches reference approach) ----
    for p in range(n):
        d = coords - coords[p]
        d -= box * np.round(d / box)
        dist   = np.linalg.norm(d, axis=1)
        within = (dist > 0) & (dist < CUT)
        geom   = 0.25 * (R0 - dist) ** 2 * within        # geometric factor

        a_final = A_mat[types[p] - 1, types - 1]         # final-step a_ij
        same    = types == types[p]
        astep   = a_hom + frac * (a_final - a_hom)        # a_ij at this step

        Ehom[p] = np.sum(geom[same] * a_hom)             # same-type: a = a_hom
        Ehet[p] = np.sum(geom[~same] * astep[~same])
        S0[p]   = np.sum(geom)
        S1[p]   = np.sum(geom * (a_final - a_hom))

    # ---- bonded spring energy (half to each bonded bead) ----
    for a1, a2 in bonds:
        p1, p2 = id2pos[int(a1)], id2pos[int(a2)]
        dd = coords[p1] - coords[p2]
        dd -= box * np.round(dd / box)
        r  = np.linalg.norm(dd)
        e  = K_SPRING * (r - R0) ** 2
        Ek[p1] += 0.5 * e
        Ek[p2] += 0.5 * e

    base = dump[:-4]

    # ---- per-bead N_p x N matrices ----
    np.savetxt(base + "_Ehom.csv", Ehom.reshape(N_p, N), delimiter=",")
    np.savetxt(base + "_Ehet.csv", Ehet.reshape(N_p, N), delimiter=",")
    np.savetxt(base + "_Ek.csv",   Ek.reshape(N_p, N),   delimiter=",")

    # ---- per-chain totals + neighbour-Hamiltonian swaps ----
    Ek_ch = Ek.reshape(N_p, N).sum(1)
    S0c   = S0.reshape(N_p, N).sum(1)
    S1c   = S1.reshape(N_p, N).sum(1)

    def E_step(j):
        return a_hom * S0c + (j / k) * S1c + Ek_ch

    np.savetxt(base + "_Et.csv", E_step(i), delimiter=",")            # own
    if i < k:
        np.savetxt(base + "_Et_swap_fwd.csv", E_step(i + 1), delimiter=",")
    if i > 0:
        np.savetxt(base + "_Et_swap_bwd.csv", E_step(i - 1), delimiter=",")

    return dump


def run_energy_stage(step_dirs, k, A_mat, a_hom, bonds, nproc):
    tasks = []
    for i, sd in step_dirs:
        for dump in last_dumps(sd):
            tasks.append((dump, i, k, A_mat, a_hom, bonds))
    if not tasks:
        return
    if nproc > 1:
        with Pool(nproc) as pool:
            for _ in pool.imap_unordered(_compute_one_dump, tasks):
                pass
    else:
        for t in tasks:
            _compute_one_dump(t)


# ==========================================================================
#  STAGE 2 -- per-step mean / std of per-bead energies (over last 200 dumps)
# ==========================================================================
def run_stats_stage(step_dirs):
    for i, sd in step_dirs:
        dumps = last_dumps(sd)
        for tag in ("Ehom", "Ehet", "Ek"):
            stack = np.array([np.loadtxt(f"{d[:-4]}_{tag}.csv", delimiter=",")
                              for d in dumps])            # (n_dumps, N_p, N)
            np.savetxt(os.path.join(sd, f"{tag}_mean.csv"),
                       stack.mean(axis=0), delimiter=",")
            np.savetxt(os.path.join(sd, f"{tag}_std.csv"),
                       stack.std(axis=0), delimiter=",")


# ==========================================================================
#  STAGE 3 -- per-chain stepwise BAR free energies
# ==========================================================================
def _stack(paths):
    return np.column_stack([np.loadtxt(p, delimiter=",") for p in paths])


def _per_chain_dG(comp):
    """comp = [U_i(x_i), U_{i+1}(x_i), U_{i+1}(x_{i+1}), U_i(x_{i+1})].

    Returns signed stepwise free energy difference F_{i+1} - F_i per chain
    (negative for attractive transitions where U_{i+1} < U_i, positive for
    repulsive transitions).
    """
    n_chains = comp[0].shape[0]
    dG = np.empty(n_chains)
    n0, n1 = comp[0].shape[1], comp[2].shape[1]
    for c in range(n_chains):
        A = np.hstack((np.vstack((comp[0][c], comp[1][c])),    # state-0 row (step i)
                       np.vstack((comp[3][c], comp[2][c]))))   # state-1 row (step i+1)
        fm = FastMBAR(energy=A, num_conf=np.array([n0, n1]),
                      cuda=False, bootstrap=False, verbose=False)
        dG[c] = float(fm.F[1] - fm.F[0])
    return dG


def run_bar_stage(bcp_dir, step_dirs, k):
    def ets(sd, suffix=""):
        return [f"{d[:-4]}_Et{suffix}.csv" for d in last_dumps(sd)]

    sd_by_i = dict(step_dirs)
    stepwise = []   # list of (N_p,) arrays for transitions 0->1, ..., (k-1)->k
    for i in range(k):
        s0, s1 = sd_by_i[i], sd_by_i[i + 1]
        comp = [
            _stack(ets(s0)),               # U_i (x_i)
            _stack(ets(s0, "_swap_fwd")),  # U_{i+1}(x_i)
            _stack(ets(s1)),               # U_{i+1}(x_{i+1})
            _stack(ets(s1, "_swap_bwd")),  # U_i (x_{i+1})
        ]
        stepwise.append(_per_chain_dG(comp))
        print(f"  [BAR] step {i} -> {i+1}")

    stepwise = np.column_stack(stepwise)                       # (N_p, k)
    np.savetxt(os.path.join(bcp_dir, "stepwise_dF.csv"), stepwise, delimiter=",")

    # cumulative step0 -> step j  (col 0 == 0 reference)
    cumulative = np.column_stack([np.zeros(stepwise.shape[0]),
                                  np.cumsum(stepwise, axis=1)])  # (N_p, k+1)
    np.savetxt(os.path.join(bcp_dir, "cumulative_dF.csv"), cumulative, delimiter=",")


# ==========================================================================
#  helpers + drivers
# ==========================================================================
def last_dumps(step_dir):
    """Return the last N_LAST '<step>k.dat' files sorted by step number."""
    files = glob.glob(os.path.join(step_dir, "*k.dat"))
    def step_num(f):
        name = os.path.basename(f)[:-len("k.dat")]
        return int(name)
    files = sorted(files, key=step_num)
    return files[-N_LAST:]


def discover_steps(bcp_dir, base):
    """Return sorted [(i, step_dir)] and k (== max index)."""
    step_dirs = []
    for d in glob.glob(os.path.join(bcp_dir, f"{base}_step*")):
        if os.path.isdir(d):
            try:
                i = int(os.path.basename(d)[len(base) + len("_step"):])
            except ValueError:
                continue
            step_dirs.append((i, d))
    step_dirs.sort(key=lambda t: t[0])
    k = step_dirs[-1][0] if step_dirs else 0
    return step_dirs, k


def cleanup_swap_files(step_dirs):
    """Delete per-dump fwd/bwd swap energy files (only needed for the BAR stage)."""
    removed = 0
    for _, sd in step_dirs:
        for pat in ("*_Et_swap_fwd.csv", "*_Et_swap_bwd.csv"):
            for f in glob.glob(os.path.join(sd, pat)):
                try:
                    os.remove(f)
                    removed += 1
                except OSError:
                    pass
    return removed


def process_bcp(bcp_dir, nproc=1, force=False):
    base = os.path.basename(bcp_dir)
    print(f"\n=== {bcp_dir} ===")

    # ---- skip if free-energy results already exist (unless --force) ----
    done = [os.path.join(bcp_dir, "stepwise_dF.csv"),
            os.path.join(bcp_dir, "cumulative_dF.csv")]
    if not force and all(os.path.isfile(f) for f in done):
        print("  (skipping: free-energy results already present; pass --force to recompute)")
        return

    A_mat = np.loadtxt(os.path.join(bcp_dir, "bcp_interaction_matrix.csv"),
                       delimiter=",")
    a_hom = float(np.mean(np.diag(A_mat)))          # = 75/rho (= 25.0)

    step_dirs, k = discover_steps(bcp_dir, base)
    if k < 1:
        print("  (skipping: need at least 2 step folders)"); return

    # bonds read once from the topology file (constant connectivity)
    _, _, bonds = parse_lammps(os.path.join(bcp_dir, f"{base}.dat"),
                               want_bonds=True)

    print(f"  a_hom={a_hom}  steps={len(step_dirs)}  k={k}")
    run_energy_stage(step_dirs, k, A_mat, a_hom, bonds, nproc)  # PARALLEL
    run_stats_stage(step_dirs)                                  # serial
    run_bar_stage(bcp_dir, step_dirs, k)                        # serial
    n = cleanup_swap_files(step_dirs)                           # tidy up
    print(f"  removed {n} swap files.")
    print("  done.")


def main():
    args = sys.argv[1:]
    force = False
    if "--force" in args:
        force = True
        args = [a for a in args if a != "--force"]

    if len(args) < 1:
        print("usage: python process_chain_data.py <root_dir> [nproc] [--force]")
        sys.exit(1)
    root  = args[0]
    nproc = int(args[1]) if len(args) > 1 else os.cpu_count()

    for bcp_dir in sorted(glob.glob(os.path.join(root, "bcp*"))):
        if os.path.isdir(bcp_dir) and \
           os.path.isfile(os.path.join(bcp_dir, "bcp_interaction_matrix.csv")):
            process_bcp(bcp_dir, nproc=nproc, force=force)


if __name__ == "__main__":
    main()
