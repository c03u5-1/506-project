
import argparse
import os
import time
import numpy as np
import h5py
import matplotlib.pyplot as plt

# ==================================================
# Configuration
# ==================================================

TRAIN_FILE = "Challenge1.2_blk_train.h5"

GLOBAL_FILE = "output_pod_global/POD_baseline.npz"

parser = argparse.ArgumentParser(description="Run a square-block POD sweep.")
parser.add_argument("--standard", action="store_true",
                    help="Run the 128, 64, and 32 point block sweep.")
args = parser.parse_args()
if args.standard:
    OUTPUT_DIR = "output_pod_local"
    BLOCK_SIZES = [128, 64, 32]
else:
    OUTPUT_DIR = "output_pod_local_extended"
    BLOCK_SIZES = [16, 8]

COEFFICIENT_BUDGETS = [
    256, 512, 1024, 2048, 4096,
    8192, 16384, 32768, 65536,
    131072, 262144
]

CHUNK_Z = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)

start = time.perf_counter()

all_results = []

# ==================================================
# 1. Load global POD baseline
# ==================================================

global_data = np.load(GLOBAL_FILE)

global_error = global_data["err_val"]

# ==================================================
# 2. Open dataset
# ==================================================

with h5py.File(TRAIN_FILE, "r") as f:

    U = f["U"]

    ns, nz, ny, nx = U.shape

    npts = nz * ny * nx

    val_idx = f["val_idx"][:]

    train_idx = np.setdiff1d(
        np.arange(ns), val_idx
    )

    nt = len(train_idx)
    nv = len(val_idx)

    y = f["y"][:].ravel()

    dy = np.diff(y)
    dy = np.append(dy, dy[-1])

    sqrt_w = np.sqrt(dy)[None, None, :, None]

    print("Training snapshots:", nt)
    print("Validation snapshots:", nv)
    print("Spatial dimensions:", (nz, ny, nx))

    # ==============================================
    # 3. Evaluate each spatial decomposition
    # ==============================================

    for bs in BLOCK_SIZES:

        config_start = time.perf_counter()

        assert nz % bs == 0
        assert nx % bs == 0

        nblocks = (nz // bs) * (nx // bs)

        print("\n" + "=" * 60)
        print(f"Block size: {bs} x {ny} x {bs}")
        print(f"Number of blocks: {nblocks}")
        print("=" * 60)

        # Error curves for equal modes per block
        residual = np.zeros(nt)

        total_denominator = 0.0

        block_eigenvalues = []
        block_energy = []
        block_val_gain = []

        block_id = 0

        # ==========================================
        # 4. Loop over spatial blocks
        # ==========================================

        for bz in range(0, nz, bs):

            for bx in range(0, nx, bs):

                block_id += 1

                G = np.zeros(
                    (ns, ns),
                    dtype=np.float64
                )

                # ==================================
                # 5. Construct local Gram matrix
                # ==================================

                for z0 in range(
                    bz, bz + bs, CHUNK_Z
                ):

                    z1 = min(
                        z0 + CHUNK_Z, bz + bs
                    )

                    block = U[
                        :, z0:z1, :, bx:bx+bs
                    ].astype(np.float64)

                    block *= sqrt_w

                    Q = block.reshape(ns, -1)

                    G += Q @ Q.T

                # ==================================
                # 6. Center using training mean
                # ==================================

                mean_inner = G[:, train_idx].mean(
                    axis=1
                )

                mean_norm = mean_inner[
                    train_idx
                ].mean()

                C = (
                    G
                    - mean_inner[:, None]
                    - mean_inner[None, :]
                    + mean_norm
                )

                C_train = C[
                    np.ix_(train_idx, train_idx)
                ]

                # ==================================
                # 7. Local POD eigendecomposition
                # ==================================

                eigenvalues, V = np.linalg.eigh(
                    C_train
                )

                order = np.argsort(
                    eigenvalues
                )[::-1]

                eigenvalues = eigenvalues[order]
                V = V[:, order]

                keep = (
                    eigenvalues
                    > eigenvalues[0] * 1e-10
                )

                eigenvalues = eigenvalues[keep]
                V = V[:, keep]

                rank = len(eigenvalues)

                # ==================================
                # 8. Validation POD coefficients
                # ==================================

                cross = C[
                    np.ix_(val_idx, train_idx)
                ]

                A = (
                    cross @ V
                    / np.sqrt(eigenvalues)[None, :]
                )

                # Energy recovered by each mode
                gain = np.sum(A**2, axis=0)

                captured = np.concatenate([
                    [0.0],
                    np.cumsum(gain)
                ])

                # Validation fluctuation energy
                initial_error = np.trace(
                    C[np.ix_(val_idx, val_idx)]
                )

                local_residual = np.maximum(
                    initial_error - captured,
                    0.0
                )

                # Pad if numerical rank is reduced
                if len(local_residual) < nt:

                    local_residual = np.pad(
                        local_residual,
                        (0, nt-len(local_residual)),
                        mode="edge"
                    )

                residual += local_residual

                # Uncentered normalization
                total_denominator += np.trace(
                    G[np.ix_(val_idx, val_idx)]
                )

                # Save training energy spectrum
                padded_eig = np.zeros(nt-1)
                padded_eig[:rank] = eigenvalues

                block_eigenvalues.append(
                    padded_eig
                )

                block_energy.append(
                    np.cumsum(padded_eig)
                    / padded_eig.sum()
                )

                padded_gain = np.zeros(nt-1)
                padded_gain[:rank] = gain

                block_val_gain.append(
                    padded_gain
                )

                elapsed = (
                    time.perf_counter()
                    - config_start
                )

                print(
                    f"Block {block_id:3d}/{nblocks}"
                    f" | Rank: {rank}"
                    f" | {elapsed:.1f} seconds",
                    flush=True
                )

        # ==========================================
        # 9. Aggregate validation error
        # ==========================================

        rmse = np.sqrt(
            residual / total_denominator
        )

        modes_per_block = np.arange(nt)

        total_coefficients = (
            modes_per_block * nblocks
        )

        compression = (
            npts / total_coefficients[1:]
        )

        # ==========================================
        # 10. Save configuration results
        # ==========================================

        np.savez(
            f"{OUTPUT_DIR}/local_{bs}.npz",
            block_size=bs,
            nblocks=nblocks,
            modes_per_block=modes_per_block,
            total_coefficients=total_coefficients,
            compression=compression,
            rmse=rmse,
            eigenvalues=np.array(
                block_eigenvalues
            ),
            energy=np.array(block_energy),
            validation_gain=np.array(
                block_val_gain
            )
        )

        all_results.append({
            "block_size": bs,
            "nblocks": nblocks,
            "coefficients": total_coefficients,
            "rmse": rmse
        })

        print("\nVALIDATION PERFORMANCE")

        print(
            "Modes/block | Total coefficients | "
            "Compression | RMSE"
        )

        for budget in COEFFICIENT_BUDGETS:

            r = budget // nblocks

            if r < 1 or r >= nt:
                continue

            actual = r * nblocks

            print(
                f"{r:11d} | "
                f"{actual:18d} | "
                f"{npts/actual:11.0f} | "
                f"{100*rmse[r]:7.3f}%"
            )

        print(
            f"\nConfiguration time: "
            f"{time.perf_counter()-config_start:.2f} s"
        )

# ==================================================
# 11. Compare global and local POD
# ==================================================

plt.figure(figsize=(10, 6))

plt.semilogx(
    np.arange(1, len(global_error)),
    100 * global_error[1:],
    label="Global POD",
    linewidth=2,
    color="black"
)

for result in all_results:

    plt.semilogx(
        result["coefficients"][1:],
        100 * result["rmse"][1:],
        label=(
            f'Local POD: {result["nblocks"]} blocks'
        ),
        linewidth=2
    )

plt.xlabel("Total Coefficients per Snapshot")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Global vs Local POD")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/global_vs_local.png",
    dpi=300
)

plt.close()

# ==================================================
# 12. Error versus compression ratio
# ==================================================

plt.figure(figsize=(10, 6))

plt.semilogx(
    npts / np.arange(1, len(global_error)),
    100 * global_error[1:],
    label="Global POD",
    linewidth=2,
    color="black"
)

for result in all_results:

    plt.semilogx(
        npts / result["coefficients"][1:],
        100 * result["rmse"][1:],
        label=(
            f'Local POD: {result["nblocks"]} blocks'
        ),
        linewidth=2
    )

plt.xlabel("Coefficient Compression Ratio")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Local POD Compression Performance")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/local_error_vs_compression.png",
    dpi=300
)

plt.close()

# ==================================================
# 13. Final comparison at matched budgets
# ==================================================

print("\n" + "=" * 75)
print("GLOBAL VS LOCAL POD — VALIDATION RMSE")
print("=" * 75)

print(
    "Budget | Global POD | "
    + " | ".join(
        f'{result["nblocks"]} blocks'
        for result in all_results
    )
)

for budget in COEFFICIENT_BUDGETS:

    values = []

    if budget < len(global_error):

        values.append(
            f"{100*global_error[budget]:.3f}%"
        )

    else:
        values.append("N/A")

    for result in all_results:

        r = budget // result["nblocks"]

        if r < 1 or r >= len(result["rmse"]):

            values.append("N/A")

        else:

            values.append(
                f'{100*result["rmse"][r]:.3f}%'
            )

    print(
        f"{budget:6d} | "
        + " | ".join(
            f"{v:>10s}" for v in values
        )
    )

print(
    f"\nTotal runtime: "
    f"{time.perf_counter()-start:.2f} seconds"
)

print("LOCAL POD BASELINE COMPLETE")
print("Results saved to:", OUTPUT_DIR)
