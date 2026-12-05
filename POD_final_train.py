
"""
Challenge 1.2 — Final IR-ALPOD Training
=====================================

Train the frozen anisotropic local POD architecture using
all 500 publicly available DNS snapshots.

No hyperparameter optimization is performed.

Spatial ordering: (z, y, x)
Block dimensions: (16, 64, 64)
Number of blocks: 64
Modes per block: 6
Compressed coefficients: 384

The interface correction is stored as frozen metadata.
It is applied during decoding, not basis training.
"""

import os

# Set before importing NumPy.
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import csv
import json
import time
from pathlib import Path

import h5py
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path("Challenge1.2_train-001.h5")

OUTPUT_DIR = Path("output_pod_final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = OUTPUT_DIR / "POD_final_IR_ALPOD.h5"
TEMP_FILE = OUTPUT_DIR / "POD_final_IR_ALPOD.partial.h5"

EXPECTED_SNAPSHOTS = 500
EXPECTED_SHAPE = (256, 64, 256)

BZ = 16
BX = 64
R = 6

READ_BATCH = 16

CORRECTION = {
    "alpha": 1.0,
    "width": 4,
    "taper": "linear",
    "direction": "xz",
    "method": "zero_jump",
}

REFERENCE_TEST_RRMSE = 27.5773246

ORTHOGONALITY_TOL = 1e-5


# ============================================================
# UTILITIES
# ============================================================

def banner(message):
    print("\n" + "=" * 88)
    print(message)
    print("=" * 88)


def find_velocity_dataset(h5):
    """
    Locate the original volumetric velocity dataset.

    Prefer the existing project convention, U.
    Otherwise require a unique dataset matching the expected
    snapshot and spatial dimensions.
    """

    if "U" in h5:
        if h5["U"].shape == (
            EXPECTED_SNAPSHOTS,
            *EXPECTED_SHAPE,
        ):
            return h5["U"]

    candidates = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            if obj.shape == (
                EXPECTED_SNAPSHOTS,
                *EXPECTED_SHAPE,
            ):
                candidates.append(name)

    h5.visititems(visitor)

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely identify the velocity dataset. "
            f"Matching datasets: {candidates}. "
            "Inspect the original HDF5 structure."
        )

    return h5[candidates[0]]


def read_coordinate(h5, name, expected_size):
    """
    Read a one-dimensional coordinate vector.
    """

    candidates = []

    def visitor(path, obj):
        if isinstance(obj, h5py.Dataset):
            if path.split("/")[-1].lower() == name.lower():
                if obj.size == expected_size:
                    candidates.append(path)

    h5.visititems(visitor)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Could not uniquely locate coordinate {name}: "
            f"{candidates}"
        )

    coordinate = np.asarray(
        h5[candidates[0]][:],
        dtype=np.float64,
    ).reshape(-1)

    if not np.all(np.isfinite(coordinate)):
        raise ValueError(f"Nonfinite {name} coordinates.")

    if not np.all(np.diff(coordinate) > 0):
        raise ValueError(
            f"{name} coordinates are not strictly increasing."
        )

    return coordinate


def trapezoidal_weights(y):
    """
    Wall-normal quadrature weights.

    Constant streamwise and spanwise grid factors cancel
    in relative errors and weighted projections.
    """

    dy = np.empty_like(y)

    dy[0] = 0.5 * (y[1] - y[0])
    dy[-1] = 0.5 * (y[-1] - y[-2])

    dy[1:-1] = 0.5 * (y[2:] - y[:-2])

    if np.any(dy <= 0):
        raise ValueError("Nonpositive wall-normal weights.")

    return dy


def read_block(dataset, z0, z1, x0, x1):
    """
    Load one spatial block across all training snapshots.
    """

    ns, _, ny, _ = dataset.shape

    points = (z1 - z0) * ny * (x1 - x0)

    X = np.empty(
        (ns, points),
        dtype=np.float64,
    )

    for start in range(0, ns, READ_BATCH):

        stop = min(start + READ_BATCH, ns)

        values = dataset[
            start:stop,
            z0:z1,
            :,
            x0:x1,
        ]

        X[start:stop] = values.reshape(
            stop - start,
            points,
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            f"Nonfinite velocity values in block "
            f"z={z0}:{z1}, x={x0}:{x1}"
        )

    return X


# ============================================================
# WEIGHTED METHOD OF SNAPSHOTS
# ============================================================

def train_block(X, weights, rank):
    """
    X:
        (number of snapshots, spatial points)

    weights:
        Spatial quadrature weights.

    Returns a physical-space weighted-orthonormal POD basis.
    """

    ns, npoints = X.shape

    mean = np.mean(X, axis=0)

    # Original-field energy, before temporal mean subtraction.
    original_energy = float(
        np.einsum(
            "ij,j,ij->",
            X,
            weights,
            X,
            optimize=True,
        )
    )

    # Center snapshots in place.
    X -= mean[None, :]

    sqrt_w = np.sqrt(weights)

    # Weighted snapshot matrix.
    X *= sqrt_w[None, :]

    centered_energy = float(
        np.einsum("ij,ij->", X, X)
    )

    # Snapshot covariance matrix.
    gram = (X @ X.T) / (ns - 1)

    eigenvalues, eigenvectors = np.linalg.eigh(gram)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    eigenvalues = np.maximum(eigenvalues, 0.0)

    tolerance = (
        eigenvalues[0]
        * np.finfo(np.float64).eps
        * max(gram.shape)
    )

    numerical_rank = int(
        np.count_nonzero(eigenvalues > tolerance)
    )

    if numerical_rank < rank:
        raise RuntimeError(
            f"Block numerical rank {numerical_rank} "
            f"is below requested rank {rank}."
        )

    retained_eigenvalues = eigenvalues[:rank]

    V = eigenvectors[:, :rank]

    singular_values = np.sqrt(
        retained_eigenvalues * (ns - 1)
    )

    # Weighted-space POD modes.
    weighted_modes = (
        V.T @ X
    ) / singular_values[:, None]

    # Convert back to physical coordinates.
    modes = weighted_modes / sqrt_w[None, :]

    # Verify Phi W Phi^T = I.
    weighted_gram = (
        modes * weights[None, :]
    ) @ modes.T

    orthogonality_error = float(
        np.max(
            np.abs(
                weighted_gram - np.eye(rank)
            )
        )
    )

    if orthogonality_error > ORTHOGONALITY_TOL:
        raise RuntimeError(
            "Weighted orthogonality verification failed: "
            f"{orthogonality_error:.6e}"
        )

    # Retained centered fluctuation energy.
    captured_energy = float(
        np.sum(singular_values ** 2)
    )

    residual_energy = max(
        centered_energy - captured_energy,
        0.0,
    )

    energy_fraction = (
        captured_energy / centered_energy
        if centered_energy > 0
        else 1.0
    )

    # Verify the basis after float32 storage conversion.
    mean32 = mean.astype(np.float32)
    modes32 = modes.astype(np.float32)

    stored_modes64 = modes32.astype(np.float64)

    stored_gram = (
        stored_modes64 * weights[None, :]
    ) @ stored_modes64.T

    stored_orthogonality_error = float(
        np.max(
            np.abs(
                stored_gram - np.eye(rank)
            )
        )
    )

    if stored_orthogonality_error > ORTHOGONALITY_TOL:
        raise RuntimeError(
            "Stored basis orthogonality verification failed: "
            f"{stored_orthogonality_error:.6e}"
        )

    return {
        "mean": mean32,
        "modes": modes32,
        "eigenvalues": eigenvalues,
        "rank": numerical_rank,
        "original_energy": original_energy,
        "centered_energy": centered_energy,
        "captured_energy": captured_energy,
        "residual_energy": residual_energy,
        "energy_fraction": energy_fraction,
        "orthogonality_error": orthogonality_error,
        "stored_orthogonality_error":
            stored_orthogonality_error,
    }


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    total_start = time.perf_counter()

    banner("FINAL IR-ALPOD TRAINING")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {DATA_FILE.resolve()}"
        )

    if MODEL_FILE.exists():
        raise FileExistsError(
            f"Final model already exists: {MODEL_FILE}. "
            "Rename it before retraining."
        )

    if TEMP_FILE.exists():
        raise FileExistsError(
            f"Partial training file exists: {TEMP_FILE}. "
            "Inspect or remove it before restarting."
        )

    with h5py.File(DATA_FILE, "r") as source:

        U = find_velocity_dataset(source)

        ns, nz, ny, nx = U.shape

        assert ns == EXPECTED_SNAPSHOTS
        assert (nz, ny, nx) == EXPECTED_SHAPE

        x = read_coordinate(source, "x", nx)
        y = read_coordinate(source, "y", ny)
        z = read_coordinate(source, "z", nz)

        dy = trapezoidal_weights(y)

        if nz % BZ != 0 or nx % BX != 0:
            raise ValueError(
                "Block dimensions do not divide the domain."
            )

        blocks = []

        for z0 in range(0, nz, BZ):
            for x0 in range(0, nx, BX):

                blocks.append(
                    (z0, z0 + BZ, x0, x0 + BX)
                )

        nblocks = len(blocks)

        block_points = BZ * ny * BX

        total_points = nz * ny * nx

        coefficients = nblocks * R

        compression_ratio = (
            total_points / coefficients
        )

        weights = np.broadcast_to(
            dy[None, :, None],
            (BZ, ny, BX),
        ).reshape(-1).copy()

        print(f"Source file: {DATA_FILE}")
        print(f"Velocity dataset: {U.name}")
        print(f"Training snapshots: {ns}")
        print(f"Spatial shape: {(nz, ny, nx)}")
        print(f"Spatial values: {total_points:,}")
        print(f"Block shape: {(BZ, ny, BX)}")
        print(f"Blocks: {nblocks}")
        print(f"Modes per block: {R}")
        print(f"Coefficients: {coefficients}")
        print(f"Compression ratio: {compression_ratio:.4f}:1")
        print(f"Interface correction: {CORRECTION}")
        print("Parameter optimization: NO")

        totals = {
            "original_energy": 0.0,
            "centered_energy": 0.0,
            "captured_energy": 0.0,
            "residual_energy": 0.0,
        }

        block_results = []

        banner("TRAINING LOCAL POD BASES")

        with h5py.File(TEMP_FILE, "w") as model:

            model.attrs["complete"] = False

            model.attrs["architecture"] = "IR-ALPOD"
            model.attrs["basis_type"] = (
                "weighted_physical_space"
            )

            model.attrs["bz"] = BZ
            model.attrs["bx"] = BX
            model.attrs["by"] = ny

            model.attrs["block_z"] = BZ
            model.attrs["block_x"] = BX

            model.attrs["nblocks"] = nblocks
            model.attrs["max_modes"] = R
            model.attrs["modes_per_block"] = R

            model.attrs["training_snapshots"] = ns
            model.attrs["total_coefficients"] = coefficients
            model.attrs["compression_ratio"] = compression_ratio

            model.attrs["mean_centered"] = True
            model.attrs["weighted"] = True

            model.attrs["weighting"] = (
                "wall_normal_trapezoidal"
            )

            model.attrs["spatial_order"] = "zyx"

            model.attrs["interface_correction"] = (
                json.dumps(CORRECTION)
            )

            model.attrs["internal_test_reference_rrmse"] = (
                REFERENCE_TEST_RRMSE
            )

            model.attrs["reference_test_is_independent"] = False

            model.create_dataset(
                "spatial_shape",
                data=np.array(
                    [nz, ny, nx],
                    dtype=np.int32,
                ),
            )

            model.create_dataset("x", data=x)
            model.create_dataset("y", data=y)
            model.create_dataset("z", data=z)
            model.create_dataset("dy", data=dy)

            model.create_dataset(
                "train_idx",
                data=np.arange(ns, dtype=np.int32),
            )

            model.create_dataset(
                "val_idx",
                data=np.empty(0, dtype=np.int32),
            )

            model.create_dataset(
                "block_locations",
                data=np.asarray(
                    blocks,
                    dtype=np.int32,
                ),
            )

            means_ds = model.create_dataset(
                "mean",
                shape=(nblocks, block_points),
                dtype=np.float32,
                chunks=(1, block_points),
            )

            modes_ds = model.create_dataset(
                "modes",
                shape=(nblocks, R, block_points),
                dtype=np.float32,
                chunks=(1, R, block_points),
            )

            eigenvalues_ds = model.create_dataset(
                "eigenvalues",
                shape=(nblocks, ns),
                dtype=np.float64,
            )

            energy_ds = model.create_dataset(
                "block_captured_energy",
                shape=(nblocks,),
                dtype=np.float64,
            )

            rank_ds = model.create_dataset(
                "block_rank",
                shape=(nblocks,),
                dtype=np.int32,
            )

            ortho_ds = model.create_dataset(
                "orthogonality_error",
                shape=(nblocks,),
                dtype=np.float64,
            )

            stored_ortho_ds = model.create_dataset(
                "stored_orthogonality_error",
                shape=(nblocks,),
                dtype=np.float64,
            )

            correction_group = model.create_group(
                "interface_correction"
            )

            for key, value in CORRECTION.items():
                correction_group.attrs[key] = value

            for b, location in enumerate(blocks):

                block_start = time.perf_counter()

                z0, z1, x0, x1 = location

                X = read_block(
                    U,
                    z0,
                    z1,
                    x0,
                    x1,
                )

                result = train_block(
                    X,
                    weights,
                    R,
                )

                means_ds[b] = result["mean"]
                modes_ds[b] = result["modes"]

                eigenvalues_ds[b] = result["eigenvalues"]

                energy_ds[b] = result["energy_fraction"]

                rank_ds[b] = result["rank"]

                ortho_ds[b] = (
                    result["orthogonality_error"]
                )

                stored_ortho_ds[b] = (
                    result["stored_orthogonality_error"]
                )

                for key in totals:
                    totals[key] += result[key]

                block_time = (
                    time.perf_counter() - block_start
                )

                block_results.append({
                    "block": b,
                    "z0": z0,
                    "z1": z1,
                    "x0": x0,
                    "x1": x1,
                    "rank": result["rank"],
                    "captured_energy_percent":
                        100 * result["energy_fraction"],
                    "orthogonality_error":
                        result["orthogonality_error"],
                    "stored_orthogonality_error":
                        result["stored_orthogonality_error"],
                    "training_time_s": block_time,
                })

                print(
                    f"Block {b + 1:02d}/{nblocks} | "
                    f"z={z0:03d}:{z1:03d} | "
                    f"x={x0:03d}:{x1:03d} | "
                    f"Energy="
                    f"{100 * result['energy_fraction']:.3f}% | "
                    f"Rank={result['rank']} | "
                    f"Orth="
                    f"{result['stored_orthogonality_error']:.2e} | "
                    f"{block_time:.2f} s",
                    flush=True,
                )

                del X
                del result

                if (b + 1) % 8 == 0:
                    model.flush()

            # Analytical training error before interface
            # correction, using the float64 POD projection.
            training_rrmse = 100 * np.sqrt(
                totals["residual_energy"]
                / totals["original_energy"]
            )

            centered_energy_fraction = (
                totals["captured_energy"]
                / totals["centered_energy"]
            )

            original_energy_fraction = (
                1.0
                - totals["residual_energy"]
                / totals["original_energy"]
            )

            max_ortho = float(
                np.max(ortho_ds[:])
            )

            max_stored_ortho = float(
                np.max(stored_ortho_ds[:])
            )

            training_time = (
                time.perf_counter() - total_start
            )

            model.attrs["training_rrmse_uncorrected"] = (
                training_rrmse
            )

            model.attrs["centered_energy_fraction"] = (
                centered_energy_fraction
            )

            model.attrs["original_energy_fraction"] = (
                original_energy_fraction
            )

            model.attrs["training_time_s"] = training_time

            model.attrs["max_orthogonality_error"] = (
                max_ortho
            )

            model.attrs["max_stored_orthogonality_error"] = (
                max_stored_ortho
            )

            model.attrs["complete"] = True

            model.flush()

    # Promote the completed temporary file.
    TEMP_FILE.rename(MODEL_FILE)

    # ========================================================
    # STORAGE ACCOUNTING
    # ========================================================

    bytes_per_value = np.dtype(np.float32).itemsize

    raw_snapshot_bytes = (
        total_points * bytes_per_value
    )

    compressed_snapshot_bytes = (
        coefficients * bytes_per_value
    )

    model_bytes = MODEL_FILE.stat().st_size

    raw_training_bytes = raw_snapshot_bytes * ns

    compressed_training_bytes = (
        compressed_snapshot_bytes * ns
    )

    effective_training_compression = (
        raw_training_bytes
        / (model_bytes + compressed_training_bytes)
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    summary = {
        "architecture": "IR-ALPOD",
        "training_snapshots": ns,
        "spatial_shape": [nz, ny, nx],
        "block_shape": [BZ, ny, BX],
        "number_of_blocks": nblocks,
        "modes_per_block": R,
        "coefficients": coefficients,
        "compression_ratio": compression_ratio,
        "training_rrmse_uncorrected_percent":
            float(training_rrmse),
        "centered_energy_captured_percent":
            float(100 * centered_energy_fraction),
        "original_energy_retained_percent":
            float(100 * original_energy_fraction),
        "max_orthogonality_error": max_ortho,
        "max_stored_orthogonality_error":
            max_stored_ortho,
        "training_time_s": training_time,
        "model_bytes": model_bytes,
        "model_MiB": model_bytes / 1024 ** 2,
        "raw_snapshot_bytes": raw_snapshot_bytes,
        "compressed_snapshot_bytes":
            compressed_snapshot_bytes,
        "effective_training_compression_including_model":
            effective_training_compression,
        "interface_correction": CORRECTION,
        "additional_correction_coefficients": 0,
        "development_model_internal_test_rrmse_percent":
            REFERENCE_TEST_RRMSE,
        "final_model_official_test_rrmse_percent": None,
        "hyperparameter_optimization_performed": False,
    }

    with open(
        OUTPUT_DIR / "final_training_summary.json",
        "w",
    ) as f:
        json.dump(summary, f, indent=4)

    with open(
        OUTPUT_DIR / "final_training_summary.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["metric", "value"])

        for key, value in summary.items():

            if isinstance(value, (dict, list)):
                value = json.dumps(value)

            writer.writerow([key, value])

    with open(
        OUTPUT_DIR / "final_block_training.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(block_results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(block_results)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    banner("FINAL TRAINING RESULTS")

    print(f"Training snapshots: {ns}")
    print(f"Blocks: {nblocks}")
    print(f"Modes per block: {R}")
    print(f"Coefficients: {coefficients}")

    print(
        f"Compression ratio: "
        f"{compression_ratio:,.4f}:1"
    )

    print(
        f"Training RRMSE (uncorrected): "
        f"{training_rrmse:.6f}%"
    )

    print(
        f"Centered fluctuation energy captured: "
        f"{100 * centered_energy_fraction:.6f}%"
    )

    print(
        f"Original-field energy retained: "
        f"{100 * original_energy_fraction:.6f}%"
    )

    print(
        f"Maximum orthogonality error: "
        f"{max_ortho:.6e}"
    )

    print(
        f"Maximum stored basis orthogonality error: "
        f"{max_stored_ortho:.6e}"
    )

    print(
        f"Training runtime: "
        f"{training_time:.2f} s "
        f"({training_time / 60:.2f} min)"
    )

    banner("MODEL STORAGE")

    print(
        f"Raw snapshot: "
        f"{raw_snapshot_bytes / 1024 ** 2:.3f} MiB"
    )

    print(
        f"Compressed snapshot: "
        f"{compressed_snapshot_bytes / 1024:.3f} KiB"
    )

    print(
        f"Final model size: "
        f"{model_bytes / 1024 ** 2:.3f} MiB"
    )

    print(
        "Effective compression for 500 snapshots "
        "(including model storage): "
        f"{effective_training_compression:.3f}:1"
    )

    banner("FROZEN INTERFACE CONFIGURATION")

    for key, value in CORRECTION.items():
        print(f"{key}: {value}")

    print("Additional compressed coefficients: 0")

    banner("GENERALIZATION STATUS")

    print(
        "Development model internal test RRMSE: "
        f"{REFERENCE_TEST_RRMSE:.6f}%"
    )

    print(
        "Final model official withheld test RRMSE: "
        "NOT YET AVAILABLE"
    )

    print(
        "The previous internal test snapshots are now "
        "included in final training."
    )

    print("Hyperparameter optimization performed: NO")

    banner("FINAL TRAINING COMPLETE")

    print(f"Model: {MODEL_FILE}")
    print(f"Results: {OUTPUT_DIR}")
    print("Weighted orthogonality verification: PASS")

    print(
        "Total runtime: "
        f"{time.perf_counter() - total_start:.2f} s"
    )


if __name__ == "__main__":
    main()
