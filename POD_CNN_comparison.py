
"""
Challenge 1.2
Matched-compression comparison: Local POD vs CNN-AE

Run from the repository root.

No retraining.
No interface regularization.
Architecture selection on validation data only.
Final evaluation on the internal test set.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import csv
import gc
import time
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

TRAIN_FILE = Path("Challenge1.2_blk_train.h5")
TEST_FILE = Path("Challenge1.2_blk_test.h5")

MODEL_DIR = Path("output_pod_local_models")
OUTPUT_DIR = Path("output_pod_cnn_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHAPE = (256, 64, 256)
N_VALUES = int(np.prod(SHAPE))

# CNN-AE benchmark published with the partner's final results.
CNN_PERFORMANCE = Path("output_bzfc120/Challenge1_2_AE_performance.h5")
with h5py.File(CNN_PERFORMANCE, "r") as performance:
    ratios = np.asarray(performance["compRatio"]).reshape(-1)
    errors = np.asarray(performance["rmse"]).reshape(-1)
    if (ratios.size == 0 or ratios.shape != errors.shape
            or not np.all(np.isfinite(ratios) & (ratios > 0))
            or not np.all(np.isfinite(errors) & (errors >= 0))):
        raise ValueError(f"Invalid comparison metrics in {CNN_PERFORMANCE}")
    budgets = np.rint(N_VALUES / ratios).astype(int)
    if np.any(budgets < 1) or len(set(budgets)) != len(budgets):
        raise ValueError(f"Invalid coefficient budgets in {CNN_PERFORMANCE}")
    CNN_RESULTS = dict(zip(budgets.tolist(), (100 * errors).tolist()))

BUDGETS = sorted(CNN_RESULTS)

DTYPE = np.float32

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 15,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# 2. LOAD DATA AND VALIDATION INDICES
# ============================================================

def load_validation_indices(train_h5):

    # Prefer explicit validation indices.
    for key in (
        "val_idx",
        "validation_idx",
        "val_indices",
        "validation_indices",
    ):
        if key in train_h5:
            idx = np.asarray(train_h5[key]).ravel()

            if len(idx) == 45:
                return idx.astype(int)

    # Separate validation dataset.
    for key in ("U_val", "val/U", "validation/U"):
        if key in train_h5:
            if train_h5[key].shape == (45, *SHAPE):
                return None

    # Do not guess the split.
    raise RuntimeError(
        "Could not identify the validation split. "
        "Inspect the training HDF5 datasets and "
        "provide the original validation indices."
    )


def load_validation_data():

    with h5py.File(TRAIN_FILE, "r") as f:

        for key in ("U_val", "val/U", "validation/U"):

            if key in f:
                if f[key].shape == (45, *SHAPE):
                    return np.asarray(
                        f[key], dtype=DTYPE
                    )

        idx = load_validation_indices(f)

        if "U" not in f:
            raise RuntimeError(
                "Training file has no U dataset."
            )

        if np.min(idx) < 0 or np.max(idx) >= len(f["U"]):
            raise RuntimeError(
                "Validation indices are not local "
                "indices into the U dataset."
            )

        return np.stack([
            np.asarray(f["U"][int(i)], dtype=DTYPE)
            for i in idx
        ])


def load_test_data():

    with h5py.File(TEST_FILE, "r") as f:

        data = np.asarray(f["U"], dtype=DTYPE)
        y = np.asarray(f["y"]).ravel()

    if data.shape != (50, *SHAPE):
        raise ValueError(
            f"Unexpected test shape: {data.shape}"
        )

    # Original development POD weighting convention.
    dy = np.diff(y).astype(np.float64)
    dy = np.append(dy, dy[-1])

    if len(dy) != SHAPE[1] or np.any(dy <= 0):
        raise ValueError("Invalid wall-normal weights.")

    return data, dy


print("\nLoading validation and test data...")

VAL = load_validation_data()
TEST, DY = load_test_data()

print("Validation:", VAL.shape)
print("Test:", TEST.shape)


# ============================================================
# 3. WEIGHTED ENERGY
# ============================================================

def energy(field):

    return float(np.einsum(
        "zyx,zyx,y->",
        field,
        field,
        DY,
        dtype=np.float64,
        optimize=True,
    ))


def dataset_energy(data):

    return sum(energy(q) for q in data)


VAL_ENERGY = dataset_energy(VAL)
TEST_ENERGY = dataset_energy(TEST)


# ============================================================
# 4. DISCOVER EXISTING POD MODELS
# ============================================================

def inspect_model(path):

    with h5py.File(path, "r") as f:

        required = (
            "block_locations",
            "mean",
            "modes",
        )

        if not all(key in f for key in required):
            return None

        locations = np.asarray(
            f["block_locations"], dtype=int
        )

        if locations.ndim != 2:
            return None

        if locations.shape[1] != 4:
            return None

        nblocks = len(locations)

        if nblocks == 0:
            return None

        z0, z1, x0, x1 = locations[0]

        bz = int(z1 - z0)
        bx = int(x1 - x0)

        block_values = bz * SHAPE[1] * bx

        mode_shape = f["modes"].shape

        if len(mode_shape) != 3:
            return None

        if mode_shape[0] != nblocks:
            return None

        if mode_shape[2] != block_values:
            return None

        max_rank = mode_shape[1]

        coverage = np.zeros(
            (SHAPE[0], SHAPE[2]),
            dtype=np.int32
        )

        for za, zb, xa, xb in locations:

            if not (
                0 <= za < zb <= SHAPE[0]
                and 0 <= xa < xb <= SHAPE[2]
            ):
                return None

            if zb - za != bz or xb - xa != bx:
                return None

            coverage[za:zb, xa:xb] += 1

        if not np.all(coverage == 1):
            return None

        # Exclude models explicitly identified as
        # having been trained on all 500 snapshots.
        ntrain = f.attrs.get(
            "training_snapshots", None
        )

        if ntrain is not None and int(ntrain) != 385:
            return None

        if "dy" in f:
            saved_dy = np.asarray(f["dy"]).ravel()

            if not np.allclose(
                saved_dy, DY,
                rtol=1e-6, atol=1e-12
            ):
                return None

    return {
        "path": path,
        "bz": bz,
        "bx": bx,
        "blocks": nblocks,
        "max_rank": max_rank,
        "locations": locations,
    }


MODELS = []

for path in sorted(MODEL_DIR.rglob("*.h5")):

    info = inspect_model(path)

    if info is not None:
        MODELS.append(info)

if not MODELS:
    raise RuntimeError(
        "No compatible local POD models found."
    )

print("\nAvailable models:")

for model in MODELS:

    print(
        f"  {model['path'].name}: "
        f"{model['bz']}x{model['bx']}, "
        f"{model['blocks']} blocks, "
        f"max rank {model['max_rank']}"
    )


# ============================================================
# 5. LOCAL POD ENCODER AND DECODER
# ============================================================

class LocalPOD:

    def __init__(self, info, rank):

        self.info = info
        self.rank = rank
        self.locations = info["locations"]
        self.nblocks = info["blocks"]

        bz = info["bz"]
        bx = info["bx"]

        block_shape = (bz, SHAPE[1], bx)
        self.block_shape = block_shape

        with h5py.File(info["path"], "r") as f:

            self.mean = np.asarray(
                f["mean"], dtype=DTYPE
            ).reshape(self.nblocks, -1)

            self.modes = np.asarray(
                f["modes"][:, :rank, :],
                dtype=DTYPE,
            )

        weights = np.broadcast_to(
            DY[None, :, None],
            block_shape,
        ).ravel().astype(DTYPE)

        self.weighted_modes = (
            self.modes * weights[None, None, :]
        )

        # Check compatibility with the original
        # development weighting convention.
        for b in range(self.nblocks):

            gram = (
                self.weighted_modes[b]
                @ self.modes[b].T
            )

            err = np.max(np.abs(
                gram - np.eye(rank)
            ))

            if err > 1e-3:
                raise ValueError(
                    f"Incompatible weighted modes: "
                    f"{info['path'].name}, "
                    f"block {b}, error {err:.3e}"
                )

    def encode(self, q):

        coefficients = np.empty(
            (self.nblocks, self.rank),
            dtype=DTYPE,
        )

        for b, (z0, z1, x0, x1) in enumerate(
            self.locations
        ):

            block = q[
                z0:z1, :, x0:x1
            ].ravel()

            centered = block - self.mean[b]

            coefficients[b] = (
                self.weighted_modes[b] @ centered
            )

        return coefficients

    def decode(self, coefficients):

        reconstructed = np.empty(
            SHAPE, dtype=DTYPE
        )

        for b, (z0, z1, x0, x1) in enumerate(
            self.locations
        ):

            block = (
                coefficients[b] @ self.modes[b]
                + self.mean[b]
            )

            reconstructed[
                z0:z1, :, x0:x1
            ] = block.reshape(self.block_shape)

        return reconstructed


# ============================================================
# 6. EVALUATE A CONFIGURATION
# ============================================================

def evaluate(model, data, denominator, timing=False):

    residual_energy = 0.0
    encode_times = []
    decode_times = []

    if timing:

        for _ in range(3):
            model.decode(model.encode(data[0]))

    for q in data:

        t0 = time.perf_counter()
        coefficients = model.encode(q)
        t1 = time.perf_counter()

        reconstructed = model.decode(coefficients)
        t2 = time.perf_counter()

        residual = (
            q.astype(np.float64)
            - reconstructed.astype(np.float64)
        )

        residual_energy += energy(residual)

        if timing:
            encode_times.append((t1 - t0) * 1000)
            decode_times.append((t2 - t1) * 1000)

    result = {
        "rrmse_pct": (
            100 * np.sqrt(
                residual_energy / denominator
            )
        )
    }

    if timing:

        result["encode_ms"] = float(
            np.median(encode_times)
        )

        result["decode_ms"] = float(
            np.median(decode_times)
        )

        result["total_ms"] = float(
            np.median(
                np.asarray(encode_times)
                + np.asarray(decode_times)
            )
        )

    return result


# ============================================================
# 7. VALIDATION-BASED ARCHITECTURE SELECTION
# ============================================================

validation_results = []
selected = {}

for budget in BUDGETS:

    print("\n" + "=" * 65)
    print(f"COEFFICIENT BUDGET: {budget}")
    print(f"Compression: {N_VALUES / budget:,.2f}:1")
    print("=" * 65)

    candidates = []

    for info in MODELS:

        nblocks = info["blocks"]

        if nblocks <= 1:
            continue

        if budget % nblocks != 0:
            continue

        rank = budget // nblocks

        if rank < 1 or rank > info["max_rank"]:
            continue

        candidates.append((info, rank))

    if not candidates:
        raise RuntimeError(
            f"No saved model supports budget {budget}."
        )

    best_error = np.inf

    for info, rank in candidates:

        print(
            f"Testing {info['bz']}x{info['bx']}, "
            f"{info['blocks']} blocks, "
            f"rank {rank}..."
        )

        model = LocalPOD(info, rank)

        result = evaluate(
            model, VAL, VAL_ENERGY
        )

        error = result["rrmse_pct"]

        validation_results.append({
            "coefficients": budget,
            "compression_ratio": N_VALUES / budget,
            "block_z": info["bz"],
            "block_x": info["bx"],
            "blocks": info["blocks"],
            "modes_per_block": rank,
            "validation_rrmse_pct": error,
            "model_file": str(info["path"]),
        })

        print(f"  Validation error: {error:.6f}%")

        if error < best_error:

            best_error = error

            selected[budget] = {
                "info": info,
                "rank": rank,
                "validation_error": error,
            }

        del model
        gc.collect()

    winner = selected[budget]

    print(
        f"SELECTED: "
        f"{winner['info']['bz']}x"
        f"{winner['info']['bx']}, "
        f"rank {winner['rank']}, "
        f"validation error {best_error:.6f}%"
    )


# ============================================================
# 8. FINAL INTERNAL TEST EVALUATION
# ============================================================

comparison = []

for budget in BUDGETS:

    winner = selected[budget]
    info = winner["info"]
    rank = winner["rank"]

    print("\nEvaluating selected configuration:")
    print(
        f"{budget} coefficients, "
        f"{info['bz']}x{info['bx']} blocks, "
        f"rank {rank}"
    )

    model = LocalPOD(info, rank)

    result = evaluate(
        model,
        TEST,
        TEST_ENERGY,
        timing=True,
    )

    pod_error = result["rrmse_pct"]
    cnn_error = CNN_RESULTS[budget]

    row = {
        "coefficients": budget,
        "compression_ratio": N_VALUES / budget,
        "block_z": info["bz"],
        "block_x": info["bx"],
        "blocks": info["blocks"],
        "modes_per_block": rank,
        "validation_rrmse_pct":
            winner["validation_error"],
        "pod_test_rrmse_pct": pod_error,
        "cnn_test_rrmse_pct": cnn_error,
        "pod_minus_cnn_pp": pod_error - cnn_error,
        "cnn_relative_error_reduction_pct":
            100 * (pod_error - cnn_error) / pod_error,
        "pod_encode_ms": result["encode_ms"],
        "pod_decode_ms": result["decode_ms"],
        "pod_total_ms": result["total_ms"],
    }

    comparison.append(row)

    print(f"  POD error: {pod_error:.6f}%")
    print(f"  CNN error: {cnn_error:.6f}%")
    print(
        f"  POD encode: "
        f"{result['encode_ms']:.4f} ms"
    )
    print(
        f"  POD decode: "
        f"{result['decode_ms']:.4f} ms"
    )

    del model
    gc.collect()


# ============================================================
# 9. SAVE RESULTS
# ============================================================

def save_csv(filename, rows):

    with open(
        OUTPUT_DIR / filename,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "validation_architecture_selection.csv",
    validation_results,
)

save_csv(
    "pod_cnn_comparison.csv",
    comparison,
)


# ============================================================
# 10. FIGURE 1: COMPRESSION PERFORMANCE
# ============================================================

rows = sorted(
    comparison,
    key=lambda row: row["compression_ratio"],
)

cr = np.array([
    row["compression_ratio"] for row in rows
])

pod = np.array([
    row["pod_test_rrmse_pct"] for row in rows
])

cnn = np.array([
    row["cnn_test_rrmse_pct"] for row in rows
])

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.semilogx(
    cr, pod, "o-",
    color="#3979b9",
    linewidth=2.5,
    markersize=8,
    label="Anisotropic local POD",
)

ax.semilogx(
    cr, cnn, "s-",
    color="#d97706",
    linewidth=2.5,
    markersize=8,
    label="CNN-AE",
)

for x, yp, yc in zip(cr, pod, cnn):

    ax.annotate(
        f"{yp:.2f}%",
        (x, yp),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color="#3979b9",
    )

    ax.annotate(
        f"{yc:.2f}%",
        (x, yc),
        xytext=(0, -17),
        textcoords="offset points",
        ha="center",
        color="#d97706",
    )

ax.set_xlabel("Compression ratio")
ax.set_ylabel("Test root-NMSE (%)")
ax.set_title("Local POD vs. CNN-AE")
ax.set_xticks(cr)
ax.set_xticklabels([
    f"{v:,.0f}:1" for v in cr
])
ax.set_ylim(0, max(pod.max(), cnn.max()) * 1.2)
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

for ext in ("png", "pdf"):
    fig.savefig(
        OUTPUT_DIR / f"01_compression_comparison.{ext}",
        bbox_inches="tight",
    )

plt.close(fig)


# ============================================================
# 11. FIGURE 2: MATCHED COMPRESSION BAR CHART
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(rows))
width = 0.34

bars1 = ax.bar(
    x - width / 2,
    pod,
    width,
    color="#3979b9",
    label="Local POD",
)

bars2 = ax.bar(
    x + width / 2,
    cnn,
    width,
    color="#d97706",
    label="CNN-AE",
)

ax.bar_label(bars1, fmt="%.2f%%", padding=4)
ax.bar_label(bars2, fmt="%.2f%%", padding=4)

ax.set_xticks(x)
ax.set_xticklabels([
    f"{row['compression_ratio']:,.0f}:1\n"
    f"{row['coefficients']:,} coefficients"
    for row in rows
])

ax.set_ylabel("Test root-NMSE (%)")
ax.set_title("Matched-Compression Reconstruction Error")
ax.set_ylim(0, max(pod.max(), cnn.max()) * 1.2)
ax.grid(axis="y", alpha=0.2)
ax.legend()

fig.tight_layout()

for ext in ("png", "pdf"):
    fig.savefig(
        OUTPUT_DIR / f"02_matched_compression.{ext}",
        bbox_inches="tight",
    )

plt.close(fig)


# ============================================================
# 12. FIGURE 3: POD COMPUTATIONAL PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

encode = np.array([
    row["pod_encode_ms"] for row in rows
])

decode = np.array([
    row["pod_decode_ms"] for row in rows
])

ax.bar(
    x, encode,
    color="#3979b9",
    label="Encoding",
)

ax.bar(
    x, decode,
    bottom=encode,
    color="#8bb8dc",
    label="Decoding",
)

ax.set_xticks(x)
ax.set_xticklabels([
    f"{row['compression_ratio']:,.0f}:1"
    for row in rows
])

ax.set_ylabel("Median operation time (ms)")
ax.set_xlabel("Compression ratio")
ax.set_title("Local POD Computational Performance")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

for ext in ("png", "pdf"):
    fig.savefig(
        OUTPUT_DIR / f"03_pod_timing.{ext}",
        bbox_inches="tight",
    )

plt.close(fig)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("FINAL MATCHED-COMPRESSION COMPARISON")
print("=" * 100)

print(
    f"{'Compression':>14}"
    f"{'Coefficients':>14}"
    f"{'Block':>12}"
    f"{'Rank':>8}"
    f"{'POD (%)':>12}"
    f"{'CNN (%)':>12}"
    f"{'Gap (pp)':>12}"
)

for row in comparison:

    block = (
        f"{row['block_z']}x"
        f"{row['block_x']}"
    )

    print(
        f"{row['compression_ratio']:>14,.2f}"
        f"{row['coefficients']:>14,}"
        f"{block:>12}"
        f"{row['modes_per_block']:>8}"
        f"{row['pod_test_rrmse_pct']:>12.4f}"
        f"{row['cnn_test_rrmse_pct']:>12.4f}"
        f"{row['pod_minus_cnn_pp']:>12.4f}"
    )

print("\nResults saved to:")
print(OUTPUT_DIR.resolve())

print("\nImportant:")
print("- Architecture selected using validation data.")
print("- No interface regularization applied.")
print("- Compression excludes model storage.")
print("- CNN errors are partner-reported values.")
print("- Confirm identical CNN/POD evaluation metrics.")
print("- Confirm saved POD models used training data only.")
print("- Do not compare timings across different hardware.")
