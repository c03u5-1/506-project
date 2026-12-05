
import os
import csv
import time
import shutil
import numpy as np
import h5py

# ==================================================
# Configuration
# ==================================================

TRAIN_FILE = "Challenge1.2_blk_train.h5"
OUTPUT_DIR = "output_pod_local_models"

# Block dimensions: (z, x)
# Maximum number of modes per block

CONFIGURATIONS = [
    (128, 128, 16),
    (64, 64, 16),
    (16, 64, 16),
    (8, 32, 128),
    (8, 8, 256)
]

MODEL_DTYPE = np.float32
EIGENVALUE_TOL = 1e-10

os.makedirs(OUTPUT_DIR, exist_ok=True)

overall_start = time.perf_counter()

summary = []

# ==================================================
# 1. Open training dataset
# ==================================================

with h5py.File(TRAIN_FILE, "r") as f:

    U = f["U"]

    ns, nz, ny, nx = U.shape

    val_idx = f["val_idx"][:]

    train_idx = np.setdiff1d(
        np.arange(ns),
        val_idx
    )

    nt = len(train_idx)

    assert nt == 385, (
        f"Expected 385 training snapshots, got {nt}"
    )

    assert (nz, ny, nx) == (256, 64, 256)

    npts = nz * ny * nx

    x = f["x"][:]
    y = f["y"][:].ravel()
    z = f["z"][:]

    # Match previous baseline weighting

    dy = np.diff(y)
    dy = np.append(dy, dy[-1])

    assert np.all(dy > 0)

    sqrt_dy = np.sqrt(dy)

    print("Training snapshots:", nt)
    print("Validation snapshots excluded:", len(val_idx))
    print("Spatial dimensions:", (nz, ny, nx))

    # ==============================================
    # 2. Train selected configurations
    # ==============================================

    for bz_size, bx_size, max_modes in CONFIGURATIONS:

        config_start = time.perf_counter()

        assert nz % bz_size == 0
        assert nx % bx_size == 0

        nbz = nz // bz_size
        nbx = nx // bx_size

        nblocks = nbz * nbx

        block_points = bz_size * ny * bx_size

        total_coefficients = nblocks * max_modes

        compression = npts / total_coefficients

        model_name = (
            f"POD_local_{bz_size}x{bx_size}"
            f"_r{max_modes}.h5"
        )

        model_path = os.path.join(
            OUTPUT_DIR,
            model_name
        )

        temporary_path = model_path + ".tmp"

        print("\n" + "=" * 70)

        print(
            f"Block dimensions: "
            f"{bz_size} x {ny} x {bx_size}"
        )

        print("Number of blocks:", nblocks)
        print("Maximum modes/block:", max_modes)
        print("Total coefficients:", total_coefficients)

        print(
            f"Coefficient compression: "
            f"{compression:,.1f}:1"
        )

        print("=" * 70)

        # ==========================================
        # 3. Reuse completed models
        # ==========================================

        if os.path.exists(model_path):

            with h5py.File(model_path, "r") as existing:

                complete = bool(
                    existing.attrs.get("complete", False)
                )

                if complete:

                    model_size = (
                        os.path.getsize(model_path)
                        / 1024**3
                    )

                    summary.append([
                        bz_size,
                        bx_size,
                        nblocks,
                        max_modes,
                        total_coefficients,
                        compression,
                        float(existing.attrs["captured_energy"]),
                        float(existing.attrs["orthogonality_error"]),
                        float(existing.attrs["training_time"]),
                        model_size,
                        model_name
                    ])

                    print("Completed model already exists.")
                    print("Skipping configuration.")

                    continue

        # ==========================================
        # 4. Check available disk space
        # ==========================================

        estimated_bytes = (
            npts * (max_modes + 1) * 4
        )

        free_bytes = shutil.disk_usage(
            OUTPUT_DIR
        ).free

        print(
            f"Estimated model size: "
            f"{estimated_bytes / 1024**3:.3f} GiB"
        )

        if free_bytes < estimated_bytes * 1.1:

            raise OSError(
                "Insufficient disk space for model."
            )

        if os.path.exists(temporary_path):
            os.remove(temporary_path)

        total_energy = 0.0
        captured_energy = 0.0

        max_orthogonality_error = 0.0

        block_id = 0

        # ==========================================
        # 5. Create model file
        # ==========================================

        with h5py.File(temporary_path, "w") as model:

            model.attrs["complete"] = False

            model.attrs["block_z"] = bz_size
            model.attrs["block_x"] = bx_size
            model.attrs["ny"] = ny

            model.attrs["nblocks"] = nblocks
            model.attrs["max_modes"] = max_modes

            model.attrs["training_snapshots"] = nt

            model.attrs["total_coefficients"] = (
                total_coefficients
            )

            model.attrs["compression_ratio"] = (
                compression
            )

            model.attrs["basis_type"] = (
                "physical_weighted_orthonormal"
            )

            model.create_dataset(
                "spatial_shape",
                data=np.array([nz, ny, nx])
            )

            model.create_dataset("x", data=x)
            model.create_dataset("y", data=y)
            model.create_dataset("z", data=z)

            model.create_dataset("dy", data=dy)

            model.create_dataset(
                "train_idx",
                data=train_idx
            )

            model.create_dataset(
                "val_idx",
                data=val_idx
            )

            means = model.create_dataset(
                "mean",
                shape=(nblocks, block_points),
                dtype=MODEL_DTYPE,
                chunks=(1, block_points)
            )

            modes = model.create_dataset(
                "modes",
                shape=(
                    nblocks,
                    max_modes,
                    block_points
                ),
                dtype=MODEL_DTYPE,
                chunks=(1, 1, block_points)
            )

            eig_store = model.create_dataset(
                "eigenvalues",
                shape=(nblocks, nt - 1),
                dtype=np.float64
            )

            locations = model.create_dataset(
                "block_locations",
                shape=(nblocks, 4),
                dtype=np.int32
            )

            energy_store = model.create_dataset(
                "block_captured_energy",
                shape=(nblocks,),
                dtype=np.float64
            )

            rank_store = model.create_dataset(
                "block_rank",
                shape=(nblocks,),
                dtype=np.int32
            )

            ortho_store = model.create_dataset(
                "orthogonality_error",
                shape=(nblocks,),
                dtype=np.float64
            )

            # Flattened quadrature weights

            weights = np.broadcast_to(
                dy[None, :, None],
                (bz_size, ny, bx_size)
            ).reshape(-1).copy()

            sqrt_weights = np.sqrt(weights)

            # ======================================
            # 6. Process each spatial block
            # ======================================

            for bz in range(0, nz, bz_size):

                for bx in range(0, nx, bx_size):

                    z1 = bz + bz_size
                    x1 = bx + bx_size

                    # ==================================
                    # 7. Construct training mean
                    # and weighted Gram matrix
                    # ==================================

                    G = np.zeros(
                        (nt, nt),
                        dtype=np.float64
                    )

                    mean_block = np.empty(
                        (bz_size, ny, bx_size),
                        dtype=np.float32
                    )

                    CHUNK_Z = min(4, bz_size)

                    for z0 in range(bz, z1, CHUNK_Z):

                        ze = min(z0 + CHUNK_Z, z1)

                        data = U[
                            train_idx,
                            z0:ze,
                            :,
                            bx:x1
                        ].astype(np.float64)

                        mean_chunk = data.mean(axis=0)

                        mean_block[
                            z0-bz:ze-bz
                        ] = mean_chunk

                        data -= mean_chunk[None, ...]

                        data *= sqrt_dy[
                            None, None, :, None
                        ]

                        Q = data.reshape(nt, -1)

                        G += Q @ Q.T

                        del data, Q

                    # ==================================
                    # 8. Solve snapshot POD
                    # ==================================

                    eigenvalues, V = np.linalg.eigh(G)

                    order = np.argsort(
                        eigenvalues
                    )[::-1]

                    eigenvalues = eigenvalues[order]
                    V = V[:, order]

                    keep = (
                        eigenvalues
                        > eigenvalues[0] * EIGENVALUE_TOL
                    )

                    eigenvalues = eigenvalues[keep]
                    V = V[:, keep]

                    rank = len(eigenvalues)

                    if rank < max_modes:

                        raise ValueError(
                            f"Block {block_id}: "
                            f"rank {rank} is below "
                            f"requested {max_modes} modes."
                        )

                    # Snapshot-to-spatial transformation

                    transform = (
                        V[:, :max_modes]
                        / np.sqrt(
                            eigenvalues[:max_modes]
                        )[None, :]
                    )

                    # ==================================
                    # 9. Construct physical POD modes
                    # ==================================

                    Phi = np.empty(
                        (max_modes, block_points),
                        dtype=MODEL_DTYPE
                    )

                    for z0 in range(bz, z1, CHUNK_Z):

                        ze = min(z0 + CHUNK_Z, z1)

                        data = U[
                            train_idx,
                            z0:ze,
                            :,
                            bx:x1
                        ].astype(np.float64)

                        # Recompute the mean in float64
                        # to match the Gram matrix.

                        data -= data.mean(
                            axis=0,
                            keepdims=True
                        )

                        Q = data.reshape(nt, -1)

                        physical_modes = (
                            transform.T @ Q
                        )

                        p0 = (
                            (z0 - bz) * ny * bx_size
                        )

                        p1 = (
                            (ze - bz) * ny * bx_size
                        )

                        Phi[:, p0:p1] = (
                            physical_modes.astype(
                                MODEL_DTYPE
                            )
                        )

                        del data, Q, physical_modes

                    # ==================================
                    # 10. Verify weighted orthogonality
                    # ==================================

                    # Accumulate in chunks to avoid
                    # excessive temporary memory.

                    orthogonality = np.zeros(
                        (max_modes, max_modes),
                        dtype=np.float64
                    )

                    POINT_CHUNK = 16384

                    for p0 in range(
                        0, block_points, POINT_CHUNK
                    ):

                        p1 = min(
                            p0 + POINT_CHUNK,
                            block_points
                        )

                        weighted_phi = (
                            Phi[:, p0:p1].astype(
                                np.float64
                            )
                            * sqrt_weights[
                                None, p0:p1
                            ]
                        )

                        orthogonality += (
                            weighted_phi
                            @ weighted_phi.T
                        )

                    ortho_error = np.max(
                        np.abs(
                            orthogonality
                            - np.eye(max_modes)
                        )
                    )

                    max_orthogonality_error = max(
                        max_orthogonality_error,
                        ortho_error
                    )

                    if ortho_error > 1e-5:

                        raise ValueError(
                            f"Orthogonality check failed "
                            f"for block {block_id}: "
                            f"{ortho_error:.3e}"
                        )

                    # ==================================
                    # 11. Calculate captured energy
                    # ==================================

                    block_total_energy = (
                        eigenvalues.sum()
                    )

                    block_retained_energy = (
                        eigenvalues[:max_modes].sum()
                    )

                    block_energy_fraction = (
                        block_retained_energy
                        / block_total_energy
                    )

                    total_energy += block_total_energy

                    captured_energy += (
                        block_retained_energy
                    )

                    # ==================================
                    # 12. Save block model
                    # ==================================

                    means[block_id] = (
                        mean_block.reshape(-1)
                    )

                    modes[block_id] = Phi

                    padded_eigenvalues = np.zeros(
                        nt - 1,
                        dtype=np.float64
                    )

                    padded_eigenvalues[:rank] = (
                        eigenvalues
                    )

                    eig_store[block_id] = (
                        padded_eigenvalues
                    )

                    locations[block_id] = [
                        bz, z1, bx, x1
                    ]

                    energy_store[block_id] = (
                        block_energy_fraction
                    )

                    rank_store[block_id] = rank

                    ortho_store[block_id] = (
                        ortho_error
                    )

                    block_id += 1

                    del Phi, G, V, transform

                    # ==================================
                    # 13. Print progress
                    # ==================================

                    progress_interval = max(
                        1,
                        nblocks // 20
                    )

                    if (
                        block_id == 1
                        or block_id % progress_interval == 0
                        or block_id == nblocks
                    ):

                        elapsed = (
                            time.perf_counter()
                            - config_start
                        )

                        print(
                            f"Block {block_id:4d}"
                            f"/{nblocks}"
                            f" | "
                            f"{100*block_id/nblocks:5.1f}%"
                            f" | Energy: "
                            f"{100*block_energy_fraction:6.2f}%"
                            f" | Ortho: "
                            f"{ortho_error:.2e}"
                            f" | {elapsed:.1f} s",
                            flush=True
                        )

            # ======================================
            # 14. Final model metadata
            # ======================================

            energy_fraction = (
                captured_energy / total_energy
            )

            training_time = (
                time.perf_counter() - config_start
            )

            model.attrs["captured_energy"] = (
                energy_fraction
            )

            model.attrs["orthogonality_error"] = (
                max_orthogonality_error
            )

            model.attrs["training_time"] = (
                training_time
            )

            model.attrs["complete"] = True

            model.flush()

        # Only publish fully completed models

        os.replace(
            temporary_path,
            model_path
        )

        model_size = (
            os.path.getsize(model_path)
            / 1024**3
        )

        summary.append([
            bz_size,
            bx_size,
            nblocks,
            max_modes,
            total_coefficients,
            compression,
            energy_fraction,
            max_orthogonality_error,
            training_time,
            model_size,
            model_name
        ])

        print("\nCONFIGURATION COMPLETE")

        print(
            f"Captured training energy: "
            f"{100*energy_fraction:.3f}%"
        )

        print(
            f"Maximum orthogonality error: "
            f"{max_orthogonality_error:.3e}"
        )

        print(
            f"Training time: "
            f"{training_time:.2f} seconds"
        )

        print(
            f"Model size: "
            f"{model_size:.3f} GiB"
        )

        print("Saved to:", model_path)

# ==================================================
# 15. Save training summary
# ==================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "training_summary.csv"
)

with open(
    summary_path,
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "BlockZ",
        "BlockX",
        "NumberOfBlocks",
        "MaxModesPerBlock",
        "TotalCoefficients",
        "CoefficientCompression",
        "CapturedTrainingEnergy",
        "MaxOrthogonalityError",
        "TrainingTimeSeconds",
        "ModelSizeGiB",
        "ModelFile"
    ])

    writer.writerows(summary)

# ==================================================
# 16. Final results
# ==================================================

print("\n" + "=" * 100)

print("LOCAL POD TRAINING SUMMARY")

print("=" * 100)

print(
    "Shape     | Blocks | Modes | "
    "Energy   | Orthogonality | Time (s) | Size (GiB)"
)

for row in summary:

    bz, bx, nb, r, coeff, cr, energy, ortho, sec, size, name = row

    print(
        f"{bz:3d}x{bx:<3d}   | "
        f"{nb:6d} | "
        f"{r:5d} | "
        f"{100*energy:7.3f}% | "
        f"{ortho:13.3e} | "
        f"{sec:8.2f} | "
        f"{size:10.3f}"
    )

print("\n" + "=" * 65)

print("PHYSICAL LOCAL POD TRAINING COMPLETE")

print("=" * 65)

print("Models constructed:", len(summary))

print(
    f"Total model storage: "
    f"{sum(row[9] for row in summary):.3f} GiB"
)

print(
    f"Total runtime: "
    f"{time.perf_counter()-overall_start:.2f} seconds"
)

print("Results saved to:", OUTPUT_DIR)
