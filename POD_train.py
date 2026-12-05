
import os
import time
import h5py
import numpy as np

# --------------------------------------------------
# Configuration
# --------------------------------------------------

TRAIN_FILE = "Challenge1.2_blk_train.h5"
BASELINE_FILE = "output_pod_global/POD_baseline.npz"
MODEL_FILE = "output_pod_global/POD_model.h5"

MAX_MODES = 384
CHUNK_Z = 4

os.makedirs("output_pod_global", exist_ok=True)

start = time.perf_counter()

# --------------------------------------------------
# 1. Load existing POD eigenvalues and eigenvectors
# --------------------------------------------------

baseline = np.load(BASELINE_FILE)

eigenvalues = baseline["eigenvalues"][:MAX_MODES]
V = baseline["eigenvectors"][:, :MAX_MODES]
energy = baseline["energy"][:MAX_MODES]

MAX_MODES = len(eigenvalues)

# Transformation matrix
B = V / np.sqrt(eigenvalues)[None, :]

print("Constructing", MAX_MODES, "POD modes")

# --------------------------------------------------
# 2. Load training dataset
# --------------------------------------------------

with h5py.File(TRAIN_FILE, "r") as f:

    U = f["U"]
    ns, nz, ny, nx = U.shape

    val_idx = f["val_idx"][:]

    train_idx = np.setdiff1d(
        np.arange(ns), val_idx
    )

    # Confirm eigenvectors match training snapshots
    np.testing.assert_array_equal(
        f["orig_idx"][:][train_idx],
        baseline["train_orig_idx"]
    )

    y = f["y"][:].ravel()

    dy = np.diff(y)
    dy = np.append(dy, dy[-1])

    print("Training snapshots:", len(train_idx))
    print("Spatial dimensions:", (nz, ny, nx))

    # Used to verify weighted orthogonality
    orthogonality = np.zeros(
        (MAX_MODES, MAX_MODES),
        dtype=np.float64
    )

    # ----------------------------------------------
    # 3. Create output HDF5 model
    # ----------------------------------------------

    with h5py.File(MODEL_FILE, "w") as out:

        mean_ds = out.create_dataset(
            "mean",
            shape=(nz, ny, nx),
            dtype=np.float32
        )

        modes_ds = out.create_dataset(
            "modes",
            shape=(MAX_MODES, nz, ny, nx),
            dtype=np.float32,
            chunks=(1, CHUNK_Z, ny, nx)
        )

        # ------------------------------------------
        # 4. Construct modes in spatial chunks
        # ------------------------------------------

        for z0 in range(0, nz, CHUNK_Z):

            z1 = min(z0 + CHUNK_Z, nz)

            # Load training snapshots
            block = U[
                train_idx, z0:z1, :, :
            ].astype(np.float64)

            # Calculate training mean
            mean = block.mean(axis=0)

            # Subtract mean
            block -= mean

            # Flatten spatial dimensions
            Q = block.reshape(
                len(train_idx), -1
            )

            # Calculate physical POD modes
            phi = B.T @ Q

            phi = phi.reshape(
                MAX_MODES, z1-z0, ny, nx
            ).astype(np.float32)

            # Save mean and modes
            mean_ds[z0:z1] = mean
            modes_ds[:, z0:z1] = phi

            # --------------------------------------
            # 5. Check weighted orthogonality
            # --------------------------------------

            weighted_phi = (
                phi.astype(np.float64)
                * np.sqrt(dy)[None, None, :, None]
            )

            P = weighted_phi.reshape(
                MAX_MODES, -1
            )

            orthogonality += P @ P.T

            elapsed = time.perf_counter() - start

            print(
                f"Completed {z1:3d}/{nz} planes "
                f"({100*z1/nz:5.1f}%) "
                f"| {elapsed:.1f} seconds",
                flush=True
            )

        # ------------------------------------------
        # 6. Save model metadata
        # ------------------------------------------

        out["eigenvalues"] = eigenvalues
        out["energy"] = energy
        out["train_idx"] = train_idx
        out["dy"] = dy

        for name in ["x", "y", "z"]:
            out[name] = f[name][()]

        out["orthogonality"] = orthogonality

# --------------------------------------------------
# 7. Verify results
# --------------------------------------------------

I = np.eye(MAX_MODES)

ortho_error = np.max(
    np.abs(orthogonality - I)
)

elapsed = time.perf_counter() - start

size_gib = os.path.getsize(MODEL_FILE) / 1024**3

print("\nPOD TRAINING COMPLETE")
print("-" * 50)
print("Modes constructed:", MAX_MODES)
print(f"Captured energy: {100*energy[-1]:.3f}%")
print(f"Orthogonality error: {ortho_error:.6e}")
print(f"Training time: {elapsed:.2f} seconds")
print(f"Model size: {size_gib:.3f} GiB")
print("Model saved to:", MODEL_FILE)
