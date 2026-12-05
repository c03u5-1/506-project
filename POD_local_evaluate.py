
import os

# Set BLAS thread counts before importing NumPy.
N_THREADS = 4

os.environ["OMP_NUM_THREADS"] = str(N_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(N_THREADS)
os.environ["MKL_NUM_THREADS"] = str(N_THREADS)
os.environ["BLIS_NUM_THREADS"] = str(N_THREADS)

import csv
import time
from pathlib import Path

import numpy as np
import h5py
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = "Challenge1.2_blk_train.h5"
TEST_FILE = "Challenge1.2_blk_test.h5"

MODEL_DIR = Path("output_pod_local_models")
GLOBAL_DIR = Path("output_pod_official")
OUTPUT_DIR = Path("output_pod_local_evaluation")

OUTPUT_DIR.mkdir(exist_ok=True)

# Block Z, Block X, stored modes, evaluated modes,
# expected validation RRMSE in percent.

CONFIGURATIONS = [
    (128, 128, 16, 16, 30.410),
    (64, 64, 16, 16, 27.648),
    (16, 64, 16, 6, 26.670),
    (16, 64, 16, 16, 23.785),
    (8, 32, 128, 16, 19.795),
    (8, 32, 128, 64, 14.918),
    (8, 32, 128, 128, 12.827),
    (8, 8, 256, 64, 10.420),
    (8, 8, 256, 128, 8.064),
    (8, 8, 256, 256, 6.052)
]

GLOBAL_MODES = [
    1, 10, 20, 50, 100, 150, 200, 300, 384
]

N_REPEATS = 3
N_WARMUP = 1

# Use identical arithmetic precision for all methods.
DTYPE = np.float32

# Validation agreement tolerance, percentage points.
VALIDATION_TOL = 0.02

VIS_SNAPSHOT = 0
VIS_Y_INDEX = 16

overall_start = time.perf_counter()

# ============================================================
# 1. LOAD DATASET METADATA
# ============================================================

with h5py.File(TRAIN_FILE, "r") as f:

    ns, nz, ny, nx = f["U"].shape

    val_idx = np.sort(
        np.asarray(f["val_idx"][:], dtype=int)
    )

    train_idx = np.setdiff1d(
        np.arange(ns),
        val_idx
    )

    x = np.asarray(f["x"][:]).ravel()
    y = np.asarray(f["y"][:]).ravel()
    z = np.asarray(f["z"][:]).ravel()

with h5py.File(TEST_FILE, "r") as f:

    n_test = f["U"].shape[0]

    assert f["U"].shape[1:] == (nz, ny, nx)

n_val = len(val_idx)
n_space = nz * ny * nx

dy = np.diff(y)
dy = np.append(dy, dy[-1]).astype(np.float64)

assert len(dy) == ny
assert np.all(dy > 0)
assert len(train_idx) == 385
assert n_val == 45
assert n_test == 50

print("=" * 80)
print("PHYSICAL POD EVALUATION")
print("=" * 80)

print("Training snapshots:", len(train_idx))
print("Validation snapshots:", n_val)
print("Testing snapshots:", n_test)
print("Spatial dimensions:", (nz, ny, nx))
print("BLAS thread target:", N_THREADS)
print("Timing repetitions:", N_REPEATS)
print("Evaluation precision:", DTYPE)

# ============================================================
# 2. BENCHMARK MATRIX OPERATIONS
# ============================================================

def benchmark(operation):

    """
    Return operation result and repeated timings.

    Input arrays and model parameters are already loaded.
    Disk I/O is excluded.
    """

    for _ in range(N_WARMUP):
        result = operation()

    timings = np.empty(
        N_REPEATS,
        dtype=np.float64
    )

    for i in range(N_REPEATS):

        t0 = time.perf_counter()

        result = operation()

        timings[i] = time.perf_counter() - t0

    return result, timings


# ============================================================
# 3. LOCAL POD ENCODER AND DECODER
# ============================================================

def encode_block(centered, weighted_modes):

    return centered @ weighted_modes.T


def decode_block(coefficients, modes, mean):

    return coefficients @ modes + mean


def weighted_energy(field, weights):

    field64 = np.asarray(
        field,
        dtype=np.float64
    )

    return np.sum(
        field64**2 * weights[None, :],
        dtype=np.float64
    )


# ============================================================
# 4. RECONSTRUCTION VISUALIZATION
# ============================================================

def plot_reconstruction(
    original,
    reconstructed,
    label,
    compression,
    rmse,
    filename
):

    j = min(VIS_Y_INDEX, ny - 1)

    original_slice = original[:, j, :]
    reconstructed_slice = reconstructed[:, j, :]

    residual = (
        original_slice
        - reconstructed_slice
    )

    vmax = np.percentile(
        np.abs(original_slice),
        99
    )

    vmax = max(vmax, 1e-12)

    residual_max = max(
        np.percentile(np.abs(residual), 99),
        1e-12
    )

    extent = [
        x.min(),
        x.max(),
        z.min(),
        z.max()
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5),
        constrained_layout=True
    )

    im0 = axes[0].imshow(
        original_slice,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    im1 = axes[1].imshow(
        reconstructed_slice,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    im2 = axes[2].imshow(
        residual,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-residual_max,
        vmax=residual_max
    )

    axes[0].set_title("Original DNS")
    axes[1].set_title("POD reconstruction")
    axes[2].set_title("Residual")

    for ax in axes:

        ax.set_xlabel("Streamwise coordinate x")
        ax.set_ylabel("Spanwise coordinate z")

    fig.colorbar(
        im0,
        ax=axes[:2],
        shrink=0.8,
        label="Streamwise velocity"
    )

    fig.colorbar(
        im2,
        ax=axes[2],
        shrink=0.8,
        label="Reconstruction residual"
    )

    fig.suptitle(
        f"{label} | Compression {compression:,.0f}:1\n"
        f"Test RRMSE {100 * rmse:.3f}% "
        f"| y = {y[j]:.5g}"
    )

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200
    )

    plt.close(fig)


# ============================================================
# 5. EVALUATE LOCAL POD MODEL
# ============================================================

def evaluate_local(
    bz,
    bx,
    stored_modes,
    evaluated_modes,
    expected_rmse
):

    config_start = time.perf_counter()

    model_path = MODEL_DIR / (
        f"POD_local_{bz}x{bx}"
        f"_r{stored_modes}.h5"
    )

    if not model_path.exists():

        raise FileNotFoundError(model_path)

    label = (
        f"Local POD {bz}x{bx}, "
        f"r={evaluated_modes}"
    )

    nblocks = (nz // bz) * (nx // bx)

    total_coefficients = (
        nblocks * evaluated_modes
    )

    compression = (
        n_space / total_coefficients
    )

    print("\n" + "=" * 80)
    print(label)
    print("=" * 80)

    print("Blocks:", nblocks)
    print("Modes/block:", evaluated_modes)
    print("Total coefficients:", total_coefficients)
    print(f"Compression: {compression:,.1f}:1")

    val_num = 0.0
    val_den = 0.0

    test_num = 0.0
    test_den = 0.0

    encode_times = np.zeros(N_REPEATS)
    decode_times = np.zeros(N_REPEATS)

    block_points = bz * ny * bx

    weights = np.broadcast_to(
        dy[None, :, None],
        (bz, ny, bx)
    ).reshape(-1).copy()

    weights32 = weights.astype(DTYPE)

    compressed = np.empty(
        (
            n_test,
            nblocks,
            evaluated_modes
        ),
        dtype=DTYPE
    )

    reconstructed_snapshot = np.empty(
        (nz, ny, nx),
        dtype=DTYPE
    )

    snapshot_num = np.zeros(n_test)
    snapshot_den = np.zeros(n_test)

    with (
        h5py.File(TRAIN_FILE, "r") as f_val,
        h5py.File(TEST_FILE, "r") as f_test,
        h5py.File(model_path, "r") as model
    ):

        assert bool(model.attrs["complete"])

        assert int(model.attrs["nblocks"]) == nblocks

        assert evaluated_modes <= int(
            model.attrs["max_modes"]
        )

        assert np.array_equal(
            model["train_idx"][:],
            train_idx
        )

        assert np.array_equal(
            model["val_idx"][:],
            val_idx
        )

        assert np.allclose(
            model["dy"][:],
            dy
        )

        locations = model["block_locations"][:]

        for b in range(nblocks):

            z0, z1, x0, x1 = map(
                int,
                locations[b]
            )

            mean = np.asarray(
                model["mean"][b],
                dtype=DTYPE
            )

            Phi = np.ascontiguousarray(
                model["modes"][
                    b,
                    :evaluated_modes,
                    :
                ],
                dtype=DTYPE
            )

            weighted_modes = np.ascontiguousarray(
                Phi * weights32[None, :]
            )

            # ----------------------------------------
            # Validation data
            # ----------------------------------------

            V = np.asarray(
                f_val["U"][
                    val_idx,
                    z0:z1,
                    :,
                    x0:x1
                ],
                dtype=DTYPE
            ).reshape(n_val, block_points)

            Vc = V - mean

            av = encode_block(
                Vc,
                weighted_modes
            )

            Vrec = decode_block(
                av,
                Phi,
                mean
            )

            val_num += weighted_energy(
                Vrec - V,
                weights
            )

            val_den += weighted_energy(
                V,
                weights
            )

            del V, Vc, av, Vrec

            # ----------------------------------------
            # Independent internal test data
            # ----------------------------------------

            T = np.asarray(
                f_test["U"][
                    :,
                    z0:z1,
                    :,
                    x0:x1
                ],
                dtype=DTYPE
            ).reshape(n_test, block_points)

            Tc = T - mean

            # Mean subtraction and weight preparation
            # are outside the timed projection.

            at, enc = benchmark(
                lambda: encode_block(
                    Tc,
                    weighted_modes
                )
            )

            Trec, dec = benchmark(
                lambda: decode_block(
                    at,
                    Phi,
                    mean
                )
            )

            encode_times += enc
            decode_times += dec

            compressed[:, b, :] = at

            error = (
                Trec.astype(np.float64)
                - T.astype(np.float64)
            )

            numerator = np.sum(
                error**2 * weights[None, :],
                axis=1
            )

            denominator = np.sum(
                T.astype(np.float64)**2
                * weights[None, :],
                axis=1
            )

            snapshot_num += numerator
            snapshot_den += denominator

            test_num += numerator.sum()
            test_den += denominator.sum()

            reconstructed_snapshot[
                z0:z1,
                :,
                x0:x1
            ] = Trec[VIS_SNAPSHOT].reshape(
                bz,
                ny,
                bx
            )

            del T, Tc, at, Trec, error

            progress_interval = max(
                1,
                nblocks // 10
            )

            if (
                (b + 1) % progress_interval == 0
                or b + 1 == nblocks
            ):

                print(
                    f"Block {b+1:4d}/{nblocks}"
                    f" | "
                    f"{100*(b+1)/nblocks:5.1f}%"
                    f" | "
                    f"{time.perf_counter()-config_start:.1f} s",
                    flush=True
                )

        original_snapshot = np.asarray(
            f_test["U"][VIS_SNAPSHOT],
            dtype=DTYPE
        )

    # --------------------------------------------
    # Final error calculations
    # --------------------------------------------

    val_rmse = np.sqrt(
        val_num / val_den
    )

    test_rmse = np.sqrt(
        test_num / test_den
    )

    individual_rmse = np.sqrt(
        snapshot_num / snapshot_den
    )

    difference = abs(
        100 * val_rmse - expected_rmse
    )

    passed = difference <= VALIDATION_TOL

    # --------------------------------------------
    # Storage accounting
    # --------------------------------------------

    coefficient_bytes = compressed.nbytes

    raw_bytes = (
        n_test
        * n_space
        * np.dtype(DTYPE).itemsize
    )

    # Storage of only the modes needed at this rank.
    effective_model_bytes = (
        n_space
        * (evaluated_modes + 1)
        * np.dtype(DTYPE).itemsize
    )

    actual_model_bytes = (
        model_path.stat().st_size
    )

    effective_storage_ratio = (
        raw_bytes
        / (
            coefficient_bytes
            + effective_model_bytes
        )
    )

    actual_storage_ratio = (
        raw_bytes
        / (
            coefficient_bytes
            + actual_model_bytes
        )
    )

    # --------------------------------------------
    # Save compressed coefficients
    # --------------------------------------------

    tag = (
        f"{bz}x{bx}_r{evaluated_modes}"
    )

    coefficient_path = OUTPUT_DIR / (
        f"coefficients_{tag}.h5"
    )

    with h5py.File(
        coefficient_path,
        "w"
    ) as f:

        f.create_dataset(
            "coefficients",
            data=compressed
        )

        f.create_dataset(
            "block_locations",
            data=locations
        )

        f.attrs["model_file"] = str(
            model_path
        )

        f.attrs["modes_per_block"] = (
            evaluated_modes
        )

        f.attrs["compression_ratio"] = (
            compression
        )

        f.attrs["dataset"] = (
            "internal_blocked_test"
        )

    # --------------------------------------------
    # Save representative reconstruction
    # --------------------------------------------

    np.savez_compressed(
        OUTPUT_DIR / (
            f"reconstruction_{tag}.npz"
        ),

        original=original_snapshot,

        reconstructed=reconstructed_snapshot,

        snapshot_index=VIS_SNAPSHOT,

        snapshot_rmse=individual_rmse,

        x=x,
        y=y,
        z=z
    )

    plot_reconstruction(
        original_snapshot,
        reconstructed_snapshot,
        label,
        compression,
        test_rmse,
        f"reconstruction_{tag}.png"
    )

    # --------------------------------------------
    # Collect results
    # --------------------------------------------

    result = {

        "method": "Weighted local POD",

        "block_z": bz,
        "block_x": bx,

        "blocks": nblocks,

        "modes_per_block": evaluated_modes,

        "coefficients": total_coefficients,

        "compression_ratio": compression,

        "validation_rmse": val_rmse,

        "expected_validation_rmse":
            expected_rmse / 100,

        "validation_difference_pp":
            difference,

        "validation_pass": passed,

        "test_rmse": test_rmse,

        "snapshot_rmse_std":
            individual_rmse.std(ddof=1),

        "encode_total_s":
            encode_times.mean(),

        "encode_std_s":
            encode_times.std(ddof=1),

        "decode_total_s":
            decode_times.mean(),

        "decode_std_s":
            decode_times.std(ddof=1),

        "encode_ms_per_snapshot":
            1000 * encode_times.mean() / n_test,

        "decode_ms_per_snapshot":
            1000 * decode_times.mean() / n_test,

        "effective_model_gib":
            effective_model_bytes / 1024**3,

        "actual_model_gib":
            actual_model_bytes / 1024**3,

        "coefficient_mib":
            coefficient_bytes / 1024**2,

        "effective_storage_ratio":
            effective_storage_ratio,

        "actual_storage_ratio":
            actual_storage_ratio
    }

    print("\nRESULTS")

    print(
        f"Validation RRMSE: "
        f"{100*val_rmse:.4f}%"
    )

    print(
        f"Expected validation RRMSE: "
        f"{expected_rmse:.4f}%"
    )

    print(
        f"Difference: {difference:.6f} pp"
    )

    print(
        "Validation verification:",
        "PASS" if passed else "FAIL"
    )

    print(
        f"Test RRMSE: "
        f"{100*test_rmse:.4f}%"
    )

    print(
        f"Encode time/snapshot: "
        f"{result['encode_ms_per_snapshot']:.3f} ms"
    )

    print(
        f"Decode time/snapshot: "
        f"{result['decode_ms_per_snapshot']:.3f} ms"
    )

    print(
        f"Storage ratio including effective model: "
        f"{effective_storage_ratio:.3f}:1"
    )

    return result


# ============================================================
# 6. STANDARDIZED GLOBAL POD BENCHMARK
# ============================================================

def evaluate_global(weighted):

    model_name = (
        "weighted_model.h5"
        if weighted
        else "unweighted_model.h5"
    )

    method = (
        "Weighted global POD"
        if weighted
        else "Official unweighted POD"
    )

    model_path = GLOBAL_DIR / model_name

    print("\n" + "=" * 80)
    print("REBENCHMARKING:", method)
    print("=" * 80)

    with h5py.File(model_path, "r") as model:

        available = model["modes"].shape[-1]

    ranks = [
        r for r in GLOBAL_MODES
        if r <= available
    ]

    max_rank = max(ranks)

    n_ranks = len(ranks)

    coefficients = np.zeros(
        (n_test, max_rank),
        dtype=DTYPE
    )

    enc_times = np.zeros(
        (n_ranks, N_REPEATS)
    )

    dec_times = np.zeros(
        (n_ranks, N_REPEATS)
    )

    numerators = np.zeros(n_ranks)
    denominator = 0.0

    # Global basis must be processed in chunks.
    chunk_z = 4

    # --------------------------------------------
    # Encoding
    # --------------------------------------------

    with (
        h5py.File(model_path, "r") as model,
        h5py.File(TEST_FILE, "r") as test
    ):

        for z0 in range(0, nz, chunk_z):

            z1 = min(z0 + chunk_z, nz)

            shape = (z1-z0, ny, nx)

            weights = np.broadcast_to(
                dy[None, :, None],
                shape
            ).reshape(-1).copy()

            mean = np.asarray(
                model["mean"][z0:z1],
                dtype=DTYPE
            ).reshape(-1)

            Phi = np.asarray(
                model["modes"][
                    z0:z1,
                    :,
                    :,
                    :max_rank
                ],
                dtype=DTYPE
            ).reshape(-1, max_rank)

            T = np.asarray(
                test["U"][:, z0:z1, :, :],
                dtype=DTYPE
            ).reshape(n_test, -1)

            Tc = T - mean

            denominator += weighted_energy(
                T,
                weights
            )

            if weighted:

                P = (
                    Phi
                    * weights.astype(DTYPE)[:, None]
                )

            else:

                P = Phi

            for i, r in enumerate(ranks):

                projection = np.ascontiguousarray(
                    P[:, :r]
                )

                def encode_operation():

                    return Tc @ projection

                a, timings = benchmark(
                    encode_operation
                )

                # Include accumulation across spatial
                # chunks in the encoding timing.

                accumulator = np.zeros_like(a)

                _, add_times = benchmark(
                    lambda: accumulator + a
                )

                enc_times[i] += (
                    timings + add_times
                )

                if r == max_rank:

                    coefficients += a

            if z1 % 64 == 0:

                print(
                    f"Encoding: {z1}/{nz} planes"
                )

        # ----------------------------------------
        # Decoding
        # ----------------------------------------

        for z0 in range(0, nz, chunk_z):

            z1 = min(z0 + chunk_z, nz)

            shape = (z1-z0, ny, nx)

            weights = np.broadcast_to(
                dy[None, :, None],
                shape
            ).reshape(-1).copy()

            mean = np.asarray(
                model["mean"][z0:z1],
                dtype=DTYPE
            ).reshape(-1)

            Phi = np.asarray(
                model["modes"][
                    z0:z1,
                    :,
                    :,
                    :max_rank
                ],
                dtype=DTYPE
            ).reshape(-1, max_rank)

            T = np.asarray(
                test["U"][:, z0:z1, :, :],
                dtype=DTYPE
            ).reshape(n_test, -1)

            for i, r in enumerate(ranks):

                P = np.ascontiguousarray(
                    Phi[:, :r]
                )

                a = np.ascontiguousarray(
                    coefficients[:, :r]
                )

                reconstructed, timings = benchmark(
                    lambda: a @ P.T + mean
                )

                dec_times[i] += timings

                numerators[i] += weighted_energy(
                    reconstructed - T,
                    weights
                )

            if z1 % 64 == 0:

                print(
                    f"Decoding: {z1}/{nz} planes"
                )

    rmse = np.sqrt(
        numerators / denominator
    )

    results = []

    for i, r in enumerate(ranks):

        results.append({

            "method": method,

            "block_z": nz,
            "block_x": nx,

            "blocks": 1,

            "modes_per_block": r,

            "coefficients": r,

            "compression_ratio":
                n_space / r,

            "test_rmse":
                rmse[i],

            "encode_total_s":
                enc_times[i].mean(),

            "encode_std_s":
                enc_times[i].std(ddof=1),

            "decode_total_s":
                dec_times[i].mean(),

            "decode_std_s":
                dec_times[i].std(ddof=1),

            "encode_ms_per_snapshot":
                1000 * enc_times[i].mean() / n_test,

            "decode_ms_per_snapshot":
                1000 * dec_times[i].mean() / n_test
        })

        print(
            f"Modes {r:3d}"
            f" | RMSE {100*rmse[i]:.4f}%"
            f" | Encode "
            f"{1000*enc_times[i].mean()/n_test:.3f} ms"
            f" | Decode "
            f"{1000*dec_times[i].mean()/n_test:.3f} ms"
        )

    return results


# ============================================================
# 7. RUN ALL EVALUATIONS
# ============================================================

local_results = []

for configuration in CONFIGURATIONS:

    result = evaluate_local(
        *configuration
    )

    local_results.append(result)

    # Stop if the physical reconstruction does not
    # reproduce the theoretical validation baseline.

    if not result["validation_pass"]:

        raise RuntimeError(
            "Validation verification failed. "
            "Check basis construction and weighting."
        )

unweighted_results = evaluate_global(
    weighted=False
)

weighted_results = evaluate_global(
    weighted=True
)

all_results = (
    unweighted_results
    + weighted_results
    + local_results
)

# ============================================================
# 8. NORMALIZE TIMINGS
# ============================================================

reference = next(

    r for r in unweighted_results

    if r["modes_per_block"] == 100
)

reference_encode = reference["encode_total_s"]
reference_decode = reference["decode_total_s"]

for r in all_results:

    r["normalized_encode_time"] = (
        r["encode_total_s"]
        / reference_encode
    )

    r["normalized_decode_time"] = (
        r["decode_total_s"]
        / reference_decode
    )

    r["normalized_encode_std"] = (
        r["encode_std_s"]
        / reference_encode
    )

    r["normalized_decode_std"] = (
        r["decode_std_s"]
        / reference_decode
    )

# ============================================================
# 9. SAVE CSV RESULTS
# ============================================================

def save_csv(filename, rows):

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with open(
        OUTPUT_DIR / filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "local_pod_results.csv",
    local_results
)

save_csv(
    "all_pod_results.csv",
    all_results
)

# ============================================================
# 10. OFFICIAL-FORMAT PERFORMANCE FILES
# ============================================================

def save_performance(filename, rows):

    with h5py.File(
        OUTPUT_DIR / filename,
        "w"
    ) as f:

        f.create_dataset(
            "rmse",
            data=[
                r["test_rmse"]
                for r in rows
            ]
        )

        f.create_dataset(
            "compTime",
            data=[
                r["encode_total_s"]
                for r in rows
            ]
        )

        f.create_dataset(
            "decompTime",
            data=[
                r["decode_total_s"]
                for r in rows
            ]
        )

        f.create_dataset(
            "compRatio",
            data=[
                r["compression_ratio"]
                for r in rows
            ]
        )

        # Supplemental metadata.

        f.create_dataset(
            "coefficients",
            data=[
                r["coefficients"]
                for r in rows
            ]
        )

        f.create_dataset(
            "normalizedCompTime",
            data=[
                r["normalized_encode_time"]
                for r in rows
            ]
        )

        f.create_dataset(
            "normalizedDecompTime",
            data=[
                r["normalized_decode_time"]
                for r in rows
            ]
        )

        f.attrs["dataset"] = (
            "internal_blocked_test"
        )

        f.attrs["training_snapshots"] = 385
        f.attrs["testing_snapshots"] = 50

        f.attrs["precision"] = "float32"

        f.attrs["thread_target"] = N_THREADS

        f.attrs["timing_repetitions"] = (
            N_REPEATS
        )


save_performance(
    "Challenge1_2_LocalPOD_internal_performance.h5",
    local_results
)

save_performance(
    "Challenge1_2_WeightedPOD_internal_performance.h5",
    weighted_results
)

save_performance(
    "Challenge1_2_UnweightedPOD_internal_performance.h5",
    unweighted_results
)

# ============================================================
# 11. CHALLENGE PERFORMANCE FIGURES
# ============================================================

plt.rcParams.update({

    "font.size": 12,

    "axes.grid": True,

    "grid.alpha": 0.3,

    "legend.fontsize": 10
})

datasets = [

    (
        unweighted_results,
        "Official unweighted POD",
        "black",
        "o"
    ),

    (
        weighted_results,
        "Weighted global POD",
        "tab:blue",
        "s"
    ),

    (
        local_results,
        "Weighted anisotropic local POD",
        "tab:red",
        "^"
    )
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 11)
)

for rows, label, color, marker in datasets:

    error = np.array([
        100*r["test_rmse"]
        for r in rows
    ])

    coeff = np.array([
        r["coefficients"]
        for r in rows
    ])

    compression = np.array([
        r["compression_ratio"]
        for r in rows
    ])

    enc = np.array([
        r["normalized_encode_time"]
        for r in rows
    ])

    dec = np.array([
        r["normalized_decode_time"]
        for r in rows
    ])

    enc_std = np.array([
        r["normalized_encode_std"]
        for r in rows
    ])

    dec_std = np.array([
        r["normalized_decode_std"]
        for r in rows
    ])

    order = np.argsort(error)

    axes[0, 0].plot(
        error[order],
        coeff[order],
        marker=marker,
        color=color,
        label=label
    )

    axes[0, 1].plot(
        error[order],
        compression[order],
        marker=marker,
        color=color,
        label=label
    )

    axes[1, 0].errorbar(
        error[order],
        enc[order],
        yerr=enc_std[order],
        marker=marker,
        color=color,
        capsize=3,
        label=label
    )

    axes[1, 1].errorbar(
        error[order],
        dec[order],
        yerr=dec_std[order],
        marker=marker,
        color=color,
        capsize=3,
        label=label
    )

axes[0, 0].set_ylabel(
    "Number of coefficients"
)

axes[0, 1].set_ylabel(
    "Compression ratio"
)

axes[1, 0].set_ylabel(
    "Normalized compression time"
)

axes[1, 1].set_ylabel(
    "Normalized reconstruction time"
)

axes[0, 0].set_title(
    "(a) Latent dimension"
)

axes[0, 1].set_title(
    "(b) Compression ratio"
)

axes[1, 0].set_title(
    "(c) Compression time"
)

axes[1, 1].set_title(
    "(d) Reconstruction time"
)

for ax in axes.ravel():

    ax.set_xlabel(
        "Test root-NMSE (%)"
    )

    ax.set_yscale("log")

    ax.legend()

fig.suptitle(
    "Challenge 1.2 — POD Performance Comparison\n"
    "Internal blocked test dataset",
    fontsize=16
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "challenge_performance.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 12. VALIDATION VS TEST PERFORMANCE
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

compression = [
    r["compression_ratio"]
    for r in local_results
]

ax.semilogx(

    compression,

    [
        100*r["validation_rmse"]
        for r in local_results
    ],

    "o-",

    label="Validation"
)

ax.semilogx(

    compression,

    [
        100*r["test_rmse"]
        for r in local_results
    ],

    "s-",

    label="Internal test"
)

ax.set_xlabel(
    "Coefficient compression ratio"
)

ax.set_ylabel(
    "Relative RMSE (%)"
)

ax.set_title(
    "Local POD Generalization"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "validation_vs_test.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 13. PRACTICAL STORAGE ANALYSIS
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.loglog(

    compression,

    [
        r["effective_storage_ratio"]
        for r in local_results
    ],

    "o-",

    label="Including truncated POD basis"
)

ax.loglog(

    compression,

    [
        r["actual_storage_ratio"]
        for r in local_results
    ],

    "s-",

    label="Including stored model file"
)

ax.axhline(
    1,
    color="black",
    linestyle="--",
    label="Storage break-even"
)

ax.set_xlabel(
    "Coefficient-only compression ratio"
)

ax.set_ylabel(
    "Storage compression ratio"
)

ax.set_title(
    "Storage Including Model Overhead\n"
    "50 test snapshots"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "storage_analysis.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 14. FINAL LOCAL POD RESULTS
# ============================================================

print("\n" + "=" * 120)

print("FINAL LOCAL POD PERFORMANCE")

print("=" * 120)

print(
    "Shape   | Modes | Coefficients | Compression "
    "| Val RMSE | Test RMSE | Encode ms "
    "| Decode ms | Verified"
)

for r in local_results:

    shape = (
        f"{r['block_z']}x{r['block_x']}"
    )

    print(

        f"{shape:7s} | "

        f"{r['modes_per_block']:5d} | "

        f"{r['coefficients']:12d} | "

        f"{r['compression_ratio']:11.0f} | "

        f"{100*r['validation_rmse']:8.3f}% | "

        f"{100*r['test_rmse']:9.3f}% | "

        f"{r['encode_ms_per_snapshot']:9.3f} | "

        f"{r['decode_ms_per_snapshot']:9.3f} | "

        f"{'PASS' if r['validation_pass'] else 'FAIL'}"
    )

# ============================================================
# 15. NORMALIZED COMPUTATIONAL PERFORMANCE
# ============================================================

print("\n" + "=" * 100)

print("NORMALIZED COMPUTATIONAL PERFORMANCE")

print("Reference: unweighted global POD, 100 modes")

print("=" * 100)

print(
    "Shape   | Modes | Compression | Test RMSE "
    "| Normalized Encode | Normalized Decode"
)

for r in local_results:

    shape = (
        f"{r['block_z']}x{r['block_x']}"
    )

    print(

        f"{shape:7s} | "

        f"{r['modes_per_block']:5d} | "

        f"{r['compression_ratio']:11.0f} | "

        f"{100*r['test_rmse']:9.3f}% | "

        f"{r['normalized_encode_time']:17.4f} | "

        f"{r['normalized_decode_time']:17.4f}"
    )

# ============================================================
# 16. STORAGE PERFORMANCE
# ============================================================

print("\n" + "=" * 100)

print("PRACTICAL STORAGE PERFORMANCE")

print("=" * 100)

print(
    "Shape   | Modes | Model GiB | Coeff MiB "
    "| Effective Storage Ratio"
)

for r in local_results:

    shape = (
        f"{r['block_z']}x{r['block_x']}"
    )

    print(

        f"{shape:7s} | "

        f"{r['modes_per_block']:5d} | "

        f"{r['effective_model_gib']:9.3f} | "

        f"{r['coefficient_mib']:9.3f} | "

        f"{r['effective_storage_ratio']:10.3f}:1"
    )

print("\n" + "=" * 80)

print("PHYSICAL LOCAL POD EVALUATION COMPLETE")

print("=" * 80)

print(
    "Validation checks passed:",
    sum(
        r["validation_pass"]
        for r in local_results
    ),
    "/",
    len(local_results)
)

print(
    f"Total runtime: "
    f"{time.perf_counter()-overall_start:.2f} seconds"
)

print("Results saved to:", OUTPUT_DIR)
