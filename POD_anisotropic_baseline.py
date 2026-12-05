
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
OUTPUT_DIR = "output_pod_anisotropic"

# Block shapes: (z, x)
BLOCK_SHAPES = [
    (16, 64),
    (8, 128),
    (64, 16),
    (128, 8),
    (8, 32),
    (4, 64),
    (32, 8),
    (64, 4)
]

COEFFICIENT_BUDGETS = [
    16, 32, 64, 128, 256, 384, 512,
    1024, 2048, 4096, 8192, 16384,
    32768, 65536, 131072, 262144
]

CHUNK_Z = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)

start = time.perf_counter()
all_results = []

# ==================================================
# 1. Load global POD baseline
# ==================================================

with np.load(GLOBAL_FILE) as global_data:
    global_error = global_data["err_val"].copy()

# ==================================================
# 2. Load previous square-block results
# ==================================================

for bs in [128, 64, 32, 16, 8]:

    if bs >= 32:
        folder = "output_pod_local"
    else:
        folder = "output_pod_local_extended"

    filename = f"{folder}/local_{bs}.npz"

    if os.path.exists(filename):

        with np.load(filename) as data:

            all_results.append({
                "block_size": (bs, bs),
                "nblocks": int(data["nblocks"]),
                "coefficients": data["total_coefficients"].copy(),
                "rmse": data["rmse"].copy(),
                "type": "square"
            })

        print(f"Loaded existing results: {bs}x{bs}")

    else:
        print(f"Warning: Could not find {filename}")

# ==================================================
# 3. Open training and validation dataset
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

    print("\nTraining snapshots:", nt)
    print("Validation snapshots:", nv)
    print("Spatial dimensions:", (nz, ny, nx))

    # ==============================================
    # 4. Evaluate each anisotropic decomposition
    # ==============================================

    for bz_size, bx_size in BLOCK_SHAPES:

        config_start = time.perf_counter()

        assert nz % bz_size == 0
        assert nx % bx_size == 0

        nblocks = (
            (nz // bz_size) *
            (nx // bx_size)
        )

        filename = (
            f"{OUTPUT_DIR}/"
            f"local_{bz_size}x{bx_size}.npz"
        )

        print("\n" + "=" * 65)

        print(
            f"Block size: "
            f"{bz_size} x {ny} x {bx_size}"
        )

        print("Number of blocks:", nblocks)

        print(
            f"Grid aspect ratio x/z: "
            f"{bx_size/bz_size:.2f}"
        )

        print("=" * 65)

        # Reuse completed configurations
        # if the script is restarted.

        if os.path.exists(filename):

            with np.load(filename) as data:

                all_results.append({
                    "block_size": (bz_size, bx_size),
                    "nblocks": nblocks,
                    "coefficients": data[
                        "total_coefficients"
                    ].copy(),
                    "rmse": data["rmse"].copy(),
                    "type": "anisotropic"
                })

            print("Existing results loaded.")
            continue

        residual = np.zeros(nt)

        total_denominator = 0.0

        block_eigenvalues = []
        block_energy = []
        block_val_gain = []

        block_id = 0

        # ==========================================
        # 5. Loop over spatial blocks
        # ==========================================

        for bz in range(0, nz, bz_size):

            for bx in range(0, nx, bx_size):

                block_id += 1

                G = np.zeros(
                    (ns, ns),
                    dtype=np.float64
                )

                # ==================================
                # 6. Construct local Gram matrix
                # ==================================

                for z0 in range(
                    bz, bz + bz_size, CHUNK_Z
                ):

                    z1 = min(
                        z0 + CHUNK_Z,
                        bz + bz_size
                    )

                    block = U[
                        :,
                        z0:z1,
                        :,
                        bx:bx+bx_size
                    ].astype(np.float64)

                    block *= sqrt_w

                    Q = block.reshape(ns, -1)

                    G += Q @ Q.T

                # ==================================
                # 7. Center using training mean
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
                # 8. POD eigendecomposition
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
                # 9. Validation POD coefficients
                # ==================================

                cross = C[
                    np.ix_(val_idx, train_idx)
                ]

                A = (
                    cross @ V
                    / np.sqrt(eigenvalues)[None, :]
                )

                gain = np.sum(A**2, axis=0)

                captured = np.concatenate([
                    [0.0],
                    np.cumsum(gain)
                ])

                initial_error = np.trace(
                    C[np.ix_(val_idx, val_idx)]
                )

                local_residual = np.maximum(
                    initial_error - captured,
                    0.0
                )

                if len(local_residual) < nt:

                    local_residual = np.pad(
                        local_residual,
                        (0, nt-len(local_residual)),
                        mode="edge"
                    )

                residual += local_residual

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

                if (
                    block_id % 8 == 0
                    or block_id == 1
                    or block_id == nblocks
                ):

                    print(
                        f"Block {block_id:4d}/{nblocks}"
                        f" | Rank: {rank}"
                        f" | {elapsed:.1f} seconds",
                        flush=True
                    )

        # ==========================================
        # 10. Aggregate validation error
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
        # 11. Save configuration results
        # ==========================================

        np.savez(
            filename,
            block_size=np.array([
                bz_size, bx_size
            ]),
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
            "block_size": (bz_size, bx_size),
            "nblocks": nblocks,
            "coefficients": total_coefficients,
            "rmse": rmse,
            "type": "anisotropic"
        })

        # ==========================================
        # 12. Print configuration performance
        # ==========================================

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
# 13. Compare all architectures
# ==================================================

plt.figure(figsize=(13, 8))

plt.semilogx(
    np.arange(1, len(global_error)),
    100 * global_error[1:],
    label="Global POD",
    linewidth=2.5,
    color="black"
)

for result in all_results:

    bz, bx = result["block_size"]

    linestyle = (
        "-" if result["type"] == "square"
        else "--"
    )

    plt.semilogx(
        result["coefficients"][1:],
        100 * result["rmse"][1:],
        label=(
            f'{bz}x{bx} '
            f'({result["nblocks"]} blocks)'
        ),
        linewidth=1.8,
        linestyle=linestyle
    )

plt.xlabel("Total Coefficients per Snapshot")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Global, Square, and Anisotropic POD")
plt.grid(True, which="both", alpha=0.3)
plt.legend(fontsize=9, ncol=2)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/all_architectures.png",
    dpi=300
)

plt.close()

# ==================================================
# 14. Compare 64-block architectures
# ==================================================

plt.figure(figsize=(10, 6))

for result in all_results:

    if result["nblocks"] != 64:
        continue

    bz, bx = result["block_size"]

    plt.semilogx(
        result["coefficients"][1:],
        100 * result["rmse"][1:],
        label=f"{bz}x{ny}x{bx}",
        linewidth=2
    )

plt.xlabel("Total Coefficients per Snapshot")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Effect of Block Geometry: 64 Blocks")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/geometry_64_blocks.png",
    dpi=300
)

plt.close()

# ==================================================
# 15. Compare 256-block architectures
# ==================================================

plt.figure(figsize=(10, 6))

for result in all_results:

    if result["nblocks"] != 256:
        continue

    bz, bx = result["block_size"]

    plt.semilogx(
        result["coefficients"][1:],
        100 * result["rmse"][1:],
        label=f"{bz}x{ny}x{bx}",
        linewidth=2
    )

plt.xlabel("Total Coefficients per Snapshot")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Effect of Block Geometry: 256 Blocks")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/geometry_256_blocks.png",
    dpi=300
)

plt.close()

# ==================================================
# 16. Error versus compression ratio
# ==================================================

plt.figure(figsize=(13, 8))

plt.semilogx(
    npts / np.arange(1, len(global_error)),
    100 * global_error[1:],
    label="Global POD",
    linewidth=2.5,
    color="black"
)

for result in all_results:

    bz, bx = result["block_size"]

    linestyle = (
        "-" if result["type"] == "square"
        else "--"
    )

    plt.semilogx(
        npts / result["coefficients"][1:],
        100 * result["rmse"][1:],
        label=(
            f'{bz}x{bx} '
            f'({result["nblocks"]} blocks)'
        ),
        linewidth=1.8,
        linestyle=linestyle
    )

plt.xlabel("Coefficient Compression Ratio")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("POD Compression Performance")
plt.grid(True, which="both", alpha=0.3)
plt.legend(fontsize=9, ncol=2)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/all_error_vs_compression.png",
    dpi=300
)

plt.close()

# ==================================================
# 17. Find best architecture at each budget
# ==================================================

print("\n" + "=" * 95)
print("BEST POD ARCHITECTURE AT EACH COEFFICIENT BUDGET")
print("=" * 95)

print(
    "Budget | Actual Coeffs | Block Shape | "
    "Blocks | Modes/Block | Compression | RMSE"
)

best_results = []

for budget in COEFFICIENT_BUDGETS:

    candidates = []

    # Global POD candidate
    # Use at most the available global rank.

    r_global = min(
        budget,
        len(global_error)-1
    )

    if r_global >= 1:

        candidates.append({
            "shape": "Global",
            "blocks": 1,
            "modes": r_global,
            "coefficients": r_global,
            "rmse": global_error[r_global]
        })

    # Local POD candidates

    for result in all_results:

        r = min(
            budget // result["nblocks"],
            len(result["rmse"])-1
        )

        if r < 1:
            continue

        bz, bx = result["block_size"]

        candidates.append({
            "shape": f"{bz}x{bx}",
            "blocks": result["nblocks"],
            "modes": r,
            "coefficients": (
                r * result["nblocks"]
            ),
            "rmse": result["rmse"][r]
        })

    if not candidates:
        continue

    best = min(
        candidates,
        key=lambda item: item["rmse"]
    )

    actual = best["coefficients"]

    ratio = npts / actual

    best_results.append([
        budget,
        actual,
        best["shape"],
        best["blocks"],
        best["modes"],
        ratio,
        best["rmse"]
    ])

    print(
        f'{budget:6d} | '
        f'{actual:13d} | '
        f'{best["shape"]:11s} | '
        f'{best["blocks"]:6d} | '
        f'{best["modes"]:11d} | '
        f'{ratio:11.0f} | '
        f'{100*best["rmse"]:7.3f}%'
    )

# ==================================================
# 18. Save best architecture table
# ==================================================

import csv

with open(
    f"{OUTPUT_DIR}/best_architectures.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "CoefficientBudget",
        "ActualCoefficients",
        "BlockShape_ZxX",
        "NumberOfBlocks",
        "ModesPerBlock",
        "CompressionRatio",
        "ValidationRMSE"
    ])

    writer.writerows(best_results)

# ==================================================
# 19. Plot best architecture performance
# ==================================================

best_coefficients = np.array([
    row[1] for row in best_results
])

best_rmse = np.array([
    row[6] for row in best_results
])

plt.figure(figsize=(10, 6))

plt.semilogx(
    best_coefficients,
    100 * best_rmse,
    "o-",
    linewidth=2
)

plt.xlabel("Actual Coefficients per Snapshot")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Best POD Architecture by Coefficient Budget")
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/best_architecture_curve.png",
    dpi=300
)

plt.close()

# ==================================================
# 20. Final summary
# ==================================================

print("\n" + "=" * 65)
print("ANISOTROPIC POD BASELINE COMPLETE")
print("=" * 65)

print(
    "Total architectures compared:",
    len(all_results) + 1
)

print(
    f"Total runtime: "
    f"{time.perf_counter()-start:.2f} seconds"
)

print("Results saved to:", OUTPUT_DIR)
