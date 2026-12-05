
import os
import time
import h5py
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# Configuration
# ==================================================

MODEL_FILE = "output_pod_global/POD_model.h5"
TEST_FILE = "Challenge1.2_blk_test.h5"
BASELINE_FILE = "output_pod_global/POD_baseline.npz"

OUTPUT_DIR = "output_pod_global"

MODE_COUNTS = [
    1, 2, 5, 10, 20, 25, 50, 75,
    100, 125, 150, 175, 200, 250,
    274, 300, 326, 350, 372, 384
]

CHUNK_Z = 4
EXAMPLE_IDX = 19

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 1. Load baseline results
# ==================================================

baseline = np.load(BASELINE_FILE)
expected_rmse = baseline["err_test"]

results = []

# ==================================================
# 2. Load trained model and testing data
# ==================================================

with h5py.File(MODEL_FILE, "r") as model, \
     h5py.File(TEST_FILE, "r") as test:

    U = test["U"]

    ns, nz, ny, nx = U.shape

    npts = nz * ny * nx

    mean_ds = model["mean"]
    modes_ds = model["modes"]

    dy = model["dy"][:].astype(np.float32)

    weights = dy[None, None, :, None]

    max_modes = modes_ds.shape[0]

    # Confirm test snapshots match baseline
    np.testing.assert_array_equal(
        test["orig_idx"][:],
        baseline["test_orig_idx"]
    )

    print("Testing snapshots:", ns)
    print("Available modes:", max_modes)
    print("Spatial dimensions:", (nz, ny, nx))

    # Original example for visualization
    original = U[EXAMPLE_IDX].astype(np.float32)

    reconstructions = []

    # ==============================================
    # 3. Evaluate each mode count
    # ==============================================

    for r in MODE_COUNTS:

        if r > max_modes:
            continue

        print(f"\nEvaluating {r} POD modes...")

        coefficients = np.zeros(
            (ns, r),
            dtype=np.float32
        )

        encode_time = 0.0
        decode_time = 0.0

        numerator = 0.0
        denominator = 0.0

        example_rec = np.zeros(
            (nz, ny, nx),
            dtype=np.float32
        )

        # ==========================================
        # 4. Compression
        # ==========================================

        for z0 in range(0, nz, CHUNK_Z):

            z1 = min(z0 + CHUNK_Z, nz)

            # Load data and model outside timer
            block = U[:, z0:z1].astype(np.float32)

            mean = mean_ds[z0:z1]

            phi = modes_ds[:r, z0:z1]

            t0 = time.perf_counter()

            # Subtract mean
            q = block - mean

            # Apply spatial weighting
            q_weighted = q * weights

            # Flatten arrays
            Q = q_weighted.reshape(ns, -1)
            P = phi.reshape(r, -1)

            # Accumulate POD coefficients
            coefficients += Q @ P.T

            encode_time += time.perf_counter() - t0

        # ==========================================
        # 5. Decompression
        # ==========================================

        for z0 in range(0, nz, CHUNK_Z):

            z1 = min(z0 + CHUNK_Z, nz)

            mean = mean_ds[z0:z1]

            phi = modes_ds[:r, z0:z1]

            P = phi.reshape(r, -1)

            t0 = time.perf_counter()

            # Reconstruct velocity fluctuations
            reconstructed = coefficients @ P

            reconstructed = reconstructed.reshape(
                ns, z1-z0, ny, nx
            )

            # Add mean field
            reconstructed += mean

            decode_time += time.perf_counter() - t0

            # ======================================
            # 6. Calculate weighted error
            # ======================================

            block = U[:, z0:z1].astype(np.float32)

            error = reconstructed - block

            numerator += np.sum(
                error**2 * weights,
                dtype=np.float64
            )

            denominator += np.sum(
                block**2 * weights,
                dtype=np.float64
            )

            # Save example reconstruction
            example_rec[z0:z1] = (
                reconstructed[EXAMPLE_IDX]
            )

        # ==========================================
        # 7. Calculate performance metrics
        # ==========================================

        rmse = np.sqrt(numerator / denominator)

        ratio = npts / r

        encode_per_snapshot = encode_time / ns
        decode_per_snapshot = decode_time / ns

        expected = expected_rmse[r]

        difference = abs(rmse - expected)

        results.append([
            r,
            ratio,
            rmse,
            encode_per_snapshot,
            decode_per_snapshot,
            expected
        ])

        reconstructions.append(example_rec)

        print(f"Compression ratio: {ratio:,.1f}:1")
        print(f"Measured RMSE:     {100*rmse:.4f}%")
        print(f"Expected RMSE:     {100*expected:.4f}%")
        print(f"Absolute difference: {difference:.6e}")

        print(
            f"Encode time/snapshot: "
            f"{1000*encode_per_snapshot:.3f} ms"
        )

        print(
            f"Decode time/snapshot: "
            f"{1000*decode_per_snapshot:.3f} ms"
        )

        if difference < 1e-4:
            print("Baseline verification: PASS")
        else:
            print("Baseline verification: CHECK")

        # Save compressed coefficients
        np.save(
            f"{OUTPUT_DIR}/coefficients_{r}.npy",
            coefficients
        )

# ==================================================
# 8. Save numerical performance results
# ==================================================

results = np.array(results)

modes = results[:, 0].astype(int)
compRatio = results[:, 1]
rmse = results[:, 2]
compTime = results[:, 3]
decompTime = results[:, 4]

with h5py.File(
    f"{OUTPUT_DIR}/POD_performance.h5", "w"
) as f:

    f["modes"] = modes
    f["rmse"] = rmse.reshape(-1, 1)
    f["compRatio"] = compRatio.reshape(-1, 1)
    f["compTime"] = compTime.reshape(-1, 1)
    f["decompTime"] = decompTime.reshape(-1, 1)

np.savetxt(
    f"{OUTPUT_DIR}/POD_performance.csv",
    results,
    delimiter=",",
    header=(
        "Modes,CompressionRatio,RMSE,"
        "EncodeSecondsPerSnapshot,"
        "DecodeSecondsPerSnapshot,"
        "ExpectedRMSE"
    ),
    comments=""
)

# ==================================================
# 9. Save example reconstructions
# ==================================================

with h5py.File(
    f"{OUTPUT_DIR}/POD_reconstructions.h5", "w"
) as f:

    f["original"] = original
    f["modes"] = modes

    for r, rec in zip(modes, reconstructions):
        f[f"reconstruction_{r}"] = rec

# ==================================================
# 10. Plot reconstruction comparison
# ==================================================

y_idx = ny // 4

fig, axes = plt.subplots(
    2, 3, figsize=(15, 10),
    constrained_layout=True
)

display_modes = [1, 10, 50, 100, 384]

fields = [original]
titles = ["Original"]

for r in display_modes:
    idx = np.where(modes == r)[0][0]
    fields.append(reconstructions[idx])
    titles.append(f"POD: {r} modes")

vmin = original[:, y_idx, :].min()
vmax = original[:, y_idx, :].max()

for ax, field, title in zip(
    axes.flat, fields, titles
):

    im = ax.imshow(
        field[:, y_idx, :],
        origin="lower",
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        aspect="equal"
    )

    ax.set_title(title)
    ax.set_xlabel("x index")
    ax.set_ylabel("z index")

for ax in list(axes.flat)[len(fields):]:
    ax.set_visible(False)

fig.colorbar(
    im, ax=axes.ravel().tolist(),
    label="Streamwise velocity"
)

fig.suptitle(
    f"POD Reconstruction at y index {y_idx}"
)

plt.savefig(
    f"{OUTPUT_DIR}/reconstruction_comparison.png",
    dpi=300
)

plt.close()

# ==================================================
# 11. Plot error vs compression ratio
# ==================================================

plt.figure(figsize=(8, 5))

plt.semilogx(
    compRatio,
    100 * rmse,
    "o-",
    label="Measured POD"
)

plt.semilogx(
    compRatio,
    100 * results[:, 5],
    "x--",
    label="Gram matrix prediction"
)

plt.xlabel("Compression Ratio")
plt.ylabel("Relative RMSE (%)")
plt.title("POD Compression Performance")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/error_vs_compression.png",
    dpi=300
)

plt.close()

# ==================================================
# 12. Plot computational performance
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    modes,
    1000 * compTime,
    "o-",
    label="Compression"
)

plt.plot(
    modes,
    1000 * decompTime,
    "s-",
    label="Decompression"
)

plt.xlabel("Number of POD Modes")
plt.ylabel("Milliseconds per Snapshot")
plt.title("POD Computational Performance")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/computational_performance.png",
    dpi=300
)

plt.close()

# ==================================================
# 13. Print final summary
# ==================================================

print("\nPOD EVALUATION COMPLETE")
print("-" * 75)

print(
    "Modes | Compression | RMSE | "
    "Encode (ms) | Decode (ms)"
)

for row in results:

    r, ratio, error, enc, dec, expected = row

    print(
        f"{int(r):5d} | "
        f"{ratio:11.0f} | "
        f"{100*error:6.3f}% | "
        f"{1000*enc:11.3f} | "
        f"{1000*dec:11.3f}"
    )

print("\nResults saved to output_pod_global/")
