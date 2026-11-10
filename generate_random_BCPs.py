"""
generate_random_BCPs.py

Generates candidate variable-architecture block copolymer (BCP) topologies,
block length sequences, monomer chemical species assignments, and symmetric
pairwise DPD interaction matrices.

For each generated polymer architecture bcp{i}:
  - Samples number of blocks N_b in [2, 5] and block lengths L_b in [3, 20].
  - Assigns monomer chemical identities from up to 5 species (relabeled canonically).
  - Samples a symmetric pairwise interaction matrix A with diagonal entries a_ii = a_ref
    and off-diagonal entries a_ij ~ Uniform(0.6 * a_ref, 2.0 * a_ref).
  - Constructs a random tree-structured junction-block incidence matrix JB_matrix
    via sequential junction attachment.
  - Exports bcp{i}_parameters.csv, bcp_interaction_matrix.csv, and bcp{i}_bead_block_map.csv.
"""

import os
import csv
import numpy as np


def generate_random_BCP(num_blocks: int, min_block: int, max_block: int, num_chemistries: int, ref_param: float):
    """
    Samples a random tree-structured block copolymer architecture and interaction matrix.

    Returns:
        block_lengths (list[int]): Constituent bead counts per block.
        block_chemistries (np.ndarray): Canonical 1-indexed monomer species per block.
        JB_matrix (np.ndarray): (num_blocks + 1, num_blocks) junction-block incidence matrix.
        pair_matrix (np.ndarray): (m, m) symmetric pairwise DPD interaction matrix.
    """
    block_lengths = [np.random.randint(min_block, max_block + 1) for _ in range(num_blocks)]

    while True:
        block_chemistries = np.array([np.random.randint(1, num_chemistries + 1) for _ in range(num_blocks)])
        _, inverse = np.unique(block_chemistries, return_inverse=True)
        block_chemistries = inverse + 1

        true_num_chemistries = np.max(block_chemistries)
        if true_num_chemistries > 1:
            break

    # --- Generate symmetric pair interaction matrix ---
    pair_matrix = np.zeros((true_num_chemistries, true_num_chemistries))

    for row in range(true_num_chemistries):
        for col in range(row, true_num_chemistries):
            if row == col:
                pair_matrix[row, col] = ref_param
            else:
                coeff = np.random.uniform(0.6 * ref_param, 2.0 * ref_param)
                pair_matrix[row, col] = coeff
                pair_matrix[col, row] = coeff

    # --- Construct tree topology via junction-block incidence matrix ---
    JB_matrix = np.zeros((num_blocks + 1, num_blocks), dtype=int)

    available_junctions = [0]
    new_junctions = list(range(1, num_blocks + 1))
    for i in range(num_blocks):
        sel_junction = np.random.choice(available_junctions)
        new_junction = np.random.choice(new_junctions)

        JB_matrix[sel_junction, i] = 1
        JB_matrix[new_junction, i] = 1

        available_junctions.append(new_junction)
        new_junctions.remove(new_junction)

    return block_lengths, block_chemistries, JB_matrix, pair_matrix


def write_bead_block_map(block_lengths, filename):
    """Writes 1-indexed bead-to-block mapping CSV for a single polymer chain."""
    bead_idx = 1
    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["bead", "block"])
        for block_idx, L in enumerate(block_lengths, start=1):
            for _ in range(L):
                writer.writerow([bead_idx, block_idx])
                bead_idx += 1


def main(num_bcp_types: int = 300, density: float = 3.0, output_root: str = "generated_BCPs"):
    ref_param = 75.0 / density
    os.makedirs(output_root, exist_ok=True)

    for i in range(num_bcp_types):
        bcp_dir = os.path.join(output_root, f"bcp{i}")
        os.makedirs(bcp_dir, exist_ok=True)

        block_lengths, block_chemistries, JB_matrix, pair_matrix = generate_random_BCP(
            num_blocks=np.random.randint(2, 6),
            min_block=3,
            max_block=20,
            num_chemistries=5,
            ref_param=ref_param,
        )

        # Save interaction matrix
        matrix_path = os.path.join(bcp_dir, "bcp_interaction_matrix.csv")
        np.savetxt(matrix_path, pair_matrix, delimiter=",", fmt="%.6f")

        # Save topological parameters (row 0: lengths, row 1: types, rows 2+: JB incidence)
        param_path = os.path.join(bcp_dir, f"bcp{i}_parameters.csv")
        np.savetxt(param_path, np.vstack([block_lengths, block_chemistries, JB_matrix]), delimiter=",", fmt="%d")

        # Save bead-to-block mapping
        map_path = os.path.join(bcp_dir, f"bcp{i}_bead_block_map.csv")
        write_bead_block_map(block_lengths, map_path)

    print(f"Generated {num_bcp_types} random BCP architectures in '{output_root}/'.")


if __name__ == "__main__":
    main()
