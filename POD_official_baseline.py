import time
import csv
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = "Challenge1.2_blk_train.h5"
TEST_FILE = "Challenge1.2_blk_test.h5"

N_TRAIN = 385
N_VAL = 45

MODE_COUNTS = [
    1, 10, 20, 50, 100, 150, 200, 300, 384
]

PLANES_PER_CHUNK = 4

OUTPUT_DIR = Path("output_pod_official")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

start_time = time.perf_counter()

with h5py.File(TRAIN_FILE, "r") as f:
    _, nz, ny, nx = f["U"].shape
    y = np.asarray(f["y"]).ravel().astype(np.float64)

with h5py.File(TEST_FILE, "r") as f:
    n_test = f["U"].shape[0]

n_space = nz * ny * nx

# Official MATLAB wall-normal integration weights.
dy = np.diff(y)
dy = np.append(dy, dy[-1])

if len(dy) != ny or np.any(dy <= 0):
    raise ValueError("Invalid wall-normal integration weights.")

print("=" * 75)
print("OFFICIAL GLOBAL POD BASELINE")
print("=" * 75)
print(f"Training snapshots:   {N_TRAIN}")
print(f"Validation snapshots: {N_VAL}")
print(f"Testing snapshots:    {n_test}")
print(f"Spatial dimensions:   {(nz, ny, nx)}")
print(f"Values per snapshot:  {n_space:,}")

# ============================================================
# TRAINING AND EVALUATION FUNCTION
# ============================================================

def run_pod(weighted_training):

    method = (
        "Weighted POD"
        if weighted_training
        else "Official unweighted POD"
    )

    print("\n" + "=" * 75)
    print(method)
    print("=" * 75)

    model_start = time.perf_counter()

    # Snapshot correlation matrix.
    G = np.zeros((N_TRAIN, N_TRAIN), dtype=np.float64)

    # --------------------------------------------------------
    # PASS 1: Construct training Gram matrix.
    # --------------------------------------------------------

    print("\nConstructing training Gram matrix...")

    with h5py.File(TRAIN_FILE, "r") as f:

        U = f["U"]

        for z0 in range(0, nz, PLANES_PER_CHUNK):

            z1 = min(z0 + PLANES_PER_CHUNK, nz)

            X = np.asarray(
                U[:N_TRAIN, z0:z1, :, :],
                dtype=np.float64
            ).reshape(N_TRAIN, -1)

            mean = X.mean(axis=0)
            X -= mean

            if weighted_training:

                w = np.broadcast_to(
                    dy[None, :, None],
                    (z1 - z0, ny, nx)
                ).ravel()

                X *= np.sqrt(w)[None, :]

            G += X @ X.T

            if z1 % 32 == 0 or z1 == nz:
                print(f"  Completed {z1}/{nz} planes")

    # --------------------------------------------------------
    # EIGENDECOMPOSITION
    # --------------------------------------------------------

    G = 0.5 * (G + G.T)

    eigenvalues, V = np.linalg.eigh(G)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    V = V[:, order]

    tolerance = (
        np.finfo(np.float64).eps
        * N_TRAIN
        * eigenvalues[0]
    )

    valid = eigenvalues > tolerance

    eigenvalues = eigenvalues[valid]
    V = V[:, valid]

    rank = len(eigenvalues)

    modes = [k for k in MODE_COUNTS if k <= rank]
    max_modes = max(modes)

    transform = (
        V[:, :max_modes]
        / np.sqrt(eigenvalues[:max_modes])[None, :]
    )

    energy = (
        np.cumsum(eigenvalues)
        / np.sum(eigenvalues)
    )

    print(f"\nAvailable modes: {rank}")

    for target in [0.90, 0.95, 0.99]:

        k = np.searchsorted(energy, target) + 1

        print(
            f"{100 * target:.0f}% training energy: "
            f"{k} modes"
        )

    # --------------------------------------------------------
    # PASS 2: Construct spatial modes and encode snapshots.
    # --------------------------------------------------------

    print("\nConstructing spatial modes and encoding...")

    model_name = (
        "weighted_model.h5"
        if weighted_training
        else "unweighted_model.h5"
    )

    model_path = OUTPUT_DIR / model_name

    val_coeffs = np.zeros(
        (N_VAL, max_modes),
        dtype=np.float64
    )

    test_coeffs = np.zeros(
        (n_test, max_modes),
        dtype=np.float64
    )

    encode_val = np.zeros(len(modes))
    encode_test = np.zeros(len(modes))

    orthogonality = np.zeros(
        (max_modes, max_modes),
        dtype=np.float64
    )

    with (
        h5py.File(TRAIN_FILE, "r") as f_train,
        h5py.File(TEST_FILE, "r") as f_test,
        h5py.File(model_path, "w") as f_model
    ):

        U_train = f_train["U"]
        U_test = f_test["U"]

        basis = f_model.create_dataset(
            "modes",
            shape=(nz, ny, nx, max_modes),
            dtype="float64",
            chunks=(1, ny, nx, max_modes)
        )

        mean_ds = f_model.create_dataset(
            "mean",
            shape=(nz, ny, nx),
            dtype="float64"
        )

        f_model.create_dataset("y", data=y)
        f_model.create_dataset("dy", data=dy)
        f_model.create_dataset(
            "eigenvalues",
            data=eigenvalues
        )

        f_model.attrs["weighted_training"] = weighted_training

        for z0 in range(0, nz, PLANES_PER_CHUNK):

            z1 = min(z0 + PLANES_PER_CHUNK, nz)

            shape = (z1 - z0, ny, nx)

            X = np.asarray(
                U_train[:N_TRAIN, z0:z1, :, :],
                dtype=np.float64
            ).reshape(N_TRAIN, -1)

            mean = X.mean(axis=0)
            X -= mean

            # Physical spatial POD modes.
            Phi = X.T @ transform

            del X

            w = np.broadcast_to(
                dy[None, :, None],
                shape
            ).ravel()

            if weighted_training:
                projection = Phi * w[:, None]
            else:
                projection = Phi

            orthogonality += Phi.T @ projection

            basis[z0:z1] = Phi.reshape(
                *shape, max_modes
            )

            mean_ds[z0:z1] = mean.reshape(shape)

            X_val = np.asarray(
                U_train[
                    N_TRAIN:N_TRAIN + N_VAL,
                    z0:z1, :, :
                ],
                dtype=np.float64
            ).reshape(N_VAL, -1)

            X_test = np.asarray(
                U_test[:, z0:z1, :, :],
                dtype=np.float64
            ).reshape(n_test, -1)

            # Match MATLAB timing convention:
            # mean subtraction occurs outside timed projection.
            X_val -= mean
            X_test -= mean

            for i, k in enumerate(modes):

                P = np.ascontiguousarray(
                    projection[:, :k]
                )

                t0 = time.perf_counter()
                av = X_val @ P
                encode_val[i] += time.perf_counter() - t0

                t0 = time.perf_counter()
                at = X_test @ P
                encode_test[i] += time.perf_counter() - t0

                if k == max_modes:
                    val_coeffs += av
                    test_coeffs += at

            if z1 % 32 == 0 or z1 == nz:
                print(f"  Completed {z1}/{nz} planes")

        f_model.create_dataset(
            "validation_coefficients",
            data=val_coeffs
        )

        f_model.create_dataset(
            "test_coefficients",
            data=test_coeffs
        )

    ortho_error = np.max(
        np.abs(
            orthogonality - np.eye(max_modes)
        )
    )

    training_time = time.perf_counter() - model_start

    print(f"\nOrthogonality error: {ortho_error:.6e}")
    print(f"Model construction time: {training_time:.2f} s")

    # --------------------------------------------------------
    # PASS 3: Decode and evaluate actual reconstructions.
    # --------------------------------------------------------

    print("\nDecoding and evaluating reconstruction error...")

    val_num = np.zeros(len(modes))
    test_num = np.zeros(len(modes))

    val_den = 0.0
    test_den = 0.0

    decode_val = np.zeros(len(modes))
    decode_test = np.zeros(len(modes))

    with (
        h5py.File(TRAIN_FILE, "r") as f_train,
        h5py.File(TEST_FILE, "r") as f_test,
        h5py.File(model_path, "r") as f_model
    ):

        for z0 in range(0, nz, PLANES_PER_CHUNK):

            z1 = min(z0 + PLANES_PER_CHUNK, nz)

            shape = (z1 - z0, ny, nx)

            Phi = np.asarray(
                f_model["modes"][z0:z1]
            ).reshape(-1, max_modes)

            mean = np.asarray(
                f_model["mean"][z0:z1]
            ).ravel()

            w = np.broadcast_to(
                dy[None, :, None],
                shape
            ).ravel()

            X_val = np.asarray(
                f_train["U"][
                    N_TRAIN:N_TRAIN + N_VAL,
                    z0:z1, :, :
                ],
                dtype=np.float64
            ).reshape(N_VAL, -1)

            X_test = np.asarray(
                f_test["U"][:, z0:z1, :, :],
                dtype=np.float64
            ).reshape(n_test, -1)

            # Official denominator: original field energy.
            val_den += np.sum(
                X_val**2 * w[None, :]
            )

            test_den += np.sum(
                X_test**2 * w[None, :]
            )

            for i, k in enumerate(modes):

                P = np.ascontiguousarray(Phi[:, :k])

                av = np.ascontiguousarray(
                    val_coeffs[:, :k]
                )

                at = np.ascontiguousarray(
                    test_coeffs[:, :k]
                )

                # Validation reconstruction.
                t0 = time.perf_counter()

                R = av @ P.T + mean

                decode_val[i] += (
                    time.perf_counter() - t0
                )

                R -= X_val

                val_num[i] += np.sum(
                    R**2 * w[None, :]
                )

                del R

                # Test reconstruction.
                t0 = time.perf_counter()

                R = at @ P.T + mean

                decode_test[i] += (
                    time.perf_counter() - t0
                )

                R -= X_test

                test_num[i] += np.sum(
                    R**2 * w[None, :]
                )

                del R

            if z1 % 32 == 0 or z1 == nz:
                print(f"  Completed {z1}/{nz} planes")

    val_rmse = np.sqrt(val_num / val_den)
    test_rmse = np.sqrt(test_num / test_den)

    compression = n_space / np.asarray(modes)

    results = []

    print("\n" + "=" * 90)
    print(method.upper())
    print("=" * 90)

    print(
        "Modes | Compression | Val RMSE | Test RMSE "
        "| Encode ms | Decode ms"
    )

    for i, k in enumerate(modes):

        row = {
            "method": method,
            "modes": k,
            "compression": compression[i],
            "training_energy_pct": 100 * energy[k - 1],
            "validation_rmse_pct": 100 * val_rmse[i],
            "test_rmse_pct": 100 * test_rmse[i],
            "encode_total_s": encode_test[i],
            "decode_total_s": decode_test[i],
            "encode_ms_per_snapshot":
                1000 * encode_test[i] / n_test,
            "decode_ms_per_snapshot":
                1000 * decode_test[i] / n_test,
            "orthogonality_error": ortho_error
        }

        results.append(row)

        print(
            f"{k:5d} | "
            f"{compression[i]:11.0f} | "
            f"{100 * val_rmse[i]:8.3f}% | "
            f"{100 * test_rmse[i]:9.3f}% | "
            f"{row['encode_ms_per_snapshot']:9.3f} | "
            f"{row['decode_ms_per_snapshot']:9.3f}"
        )

    # --------------------------------------------------------
    # Official-format HDF5 performance file.
    # --------------------------------------------------------

    performance_name = (
        "weighted_performance.h5"
        if weighted_training
        else "Challenge1_2_POD_performance.h5"
    )

    with h5py.File(
        OUTPUT_DIR / performance_name, "w"
    ) as f:

        f.create_dataset("rmse", data=test_rmse)

        f.create_dataset(
            "compTime",
            data=encode_test
        )

        f.create_dataset(
            "decompTime",
            data=decode_test
        )

        f.create_dataset(
            "compRatio",
            data=compression
        )

        # Supplemental information.
        f.create_dataset("modes", data=modes)
        f.create_dataset(
            "validation_rmse",
            data=val_rmse
        )

        f.attrs["dataset"] = "internal_blocked_split"
        f.attrs["training_snapshots"] = N_TRAIN
        f.attrs["testing_snapshots"] = n_test

    return results


# ============================================================
# RUN BOTH METHODS
# ============================================================

unweighted = run_pod(weighted_training=False)
weighted = run_pod(weighted_training=True)

all_results = unweighted + weighted

# ============================================================
# SAVE CSV
# ============================================================

csv_path = OUTPUT_DIR / "baseline_comparison.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)

# ============================================================
# DIRECT COMPARISON
# ============================================================

print("\n" + "=" * 95)
print("WEIGHTED VS OFFICIAL UNWEIGHTED POD")
print("=" * 95)

print(
    "Modes | Compression | Unweighted Test RMSE "
    "| Weighted Test RMSE | Improvement"
)

weighted_by_mode = {
    r["modes"]: r for r in weighted
}

for u in unweighted:

    k = u["modes"]

    if k not in weighted_by_mode:
        continue

    w = weighted_by_mode[k]

    improvement = (
        u["test_rmse_pct"]
        - w["test_rmse_pct"]
    )

    print(
        f"{k:5d} | "
        f"{u['compression']:11.0f} | "
        f"{u['test_rmse_pct']:19.3f}% | "
        f"{w['test_rmse_pct']:17.3f}% | "
        f"{improvement:+.3f} pp"
    )

# ============================================================
# PLOTTING
# ============================================================

plt.rcParams.update({
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3
})

datasets = [
    (unweighted, "Official unweighted POD", "black"),
    (weighted, "Weighted POD", "tab:blue")
]

# Plot 1: Test error vs mode count.

fig, ax = plt.subplots(figsize=(10, 6))

for rows, label, color in datasets:

    ax.plot(
        [r["modes"] for r in rows],
        [r["test_rmse_pct"] for r in rows],
        "o-",
        color=color,
        label=label
    )

ax.set_xscale("log")
ax.set_xlabel("Number of POD modes")
ax.set_ylabel("Test RRMSE (%)")
ax.set_title("Weighted vs Unweighted Global POD")
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "error_vs_modes.png",
    dpi=200
)
plt.close(fig)

# Plot 2: Test error vs compression ratio.

fig, ax = plt.subplots(figsize=(10, 6))

for rows, label, color in datasets:

    ax.plot(
        [r["compression"] for r in rows],
        [r["test_rmse_pct"] for r in rows],
        "o-",
        color=color,
        label=label
    )

ax.set_xscale("log")
ax.set_xlabel("Coefficient compression ratio")
ax.set_ylabel("Test RRMSE (%)")
ax.set_title("Global POD Compression Performance")
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "error_vs_compression.png",
    dpi=200
)
plt.close(fig)

# Plot 3: Captured training energy.
# Each method uses its own training inner product.

fig, ax = plt.subplots(figsize=(10, 6))

for rows, label, color in datasets:

    ax.plot(
        [r["modes"] for r in rows],
        [r["training_energy_pct"] for r in rows],
        "o-",
        color=color,
        label=label
    )

ax.set_xlabel("Number of POD modes")
ax.set_ylabel("Captured training energy (%)")
ax.set_title("POD Energy Convergence")
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "energy_comparison.png",
    dpi=200
)
plt.close(fig)

# Plot 4: Normalized computational timing.

reference = next(
    r for r in unweighted if r["modes"] == 100
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

for rows, label, color in datasets:

    error = [
        r["test_rmse_pct"] for r in rows
    ]

    axes[0].plot(
        error,
        [
            r["encode_total_s"]
            / reference["encode_total_s"]
            for r in rows
        ],
        "o-",
        color=color,
        label=label
    )

    axes[1].plot(
        error,
        [
            r["decode_total_s"]
            / reference["decode_total_s"]
            for r in rows
        ],
        "o-",
        color=color,
        label=label
    )

axes[0].set_title("Compression Time")
axes[1].set_title("Reconstruction Time")

for ax in axes:

    ax.set_xlabel("Test RRMSE (%)")
    ax.set_ylabel("Normalized computational time")
    ax.set_yscale("log")
    ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "normalized_timing.png",
    dpi=200
)
plt.close(fig)

# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 75)
print("OFFICIAL BASELINE COMPARISON COMPLETE")
print("=" * 75)

print(
    f"Total runtime: "
    f"{time.perf_counter() - start_time:.2f} seconds"
)

print(f"Results saved to: {OUTPUT_DIR}")