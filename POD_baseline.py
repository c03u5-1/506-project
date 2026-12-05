
import numpy as np
import h5py
import matplotlib.pyplot as plt
import os

from data_diagnostics import centered, pod_test_error

os.makedirs("output_pod_global", exist_ok=True)

# --------------------------------------------------
# 1. Load existing weighted Gram matrix
# --------------------------------------------------

G = np.load("output/data_diagnostics.npz")["G"]

# --------------------------------------------------
# 2. Load training, validation, and testing indices
# --------------------------------------------------

with h5py.File("Challenge1.2_blk_train.h5", "r") as f:
    orig_idx = f["orig_idx"][:]
    val_idx = f["val_idx"][:]

    train_idx = np.setdiff1d(
        np.arange(len(orig_idx)), val_idx
    )

    S = orig_idx[train_idx]
    V = orig_idx[val_idx]

    npts = np.prod(f["U"].shape[1:])

with h5py.File("Challenge1.2_blk_test.h5", "r") as f:
    T = f["orig_idx"][:]

print("Training snapshots:", len(S))
print("Validation snapshots:", len(V))
print("Testing snapshots:", len(T))

# --------------------------------------------------
# 3. Center Gram matrix using training mean
# --------------------------------------------------

C = centered(G, S)
C_train = C[np.ix_(S, S)]

# --------------------------------------------------
# 4. Solve POD eigenvalue problem
# --------------------------------------------------

eigenvalues, eigenvectors = np.linalg.eigh(C_train)

order = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

keep = eigenvalues > eigenvalues[0] * 1e-10

eigenvalues = eigenvalues[keep]
eigenvectors = eigenvectors[:, keep]

print("\nAvailable POD modes:", len(eigenvalues))

# --------------------------------------------------
# 5. Calculate cumulative energy
# --------------------------------------------------

energy = np.cumsum(eigenvalues) / eigenvalues.sum()

for threshold in [0.90, 0.95, 0.99]:
    r = np.searchsorted(energy, threshold) + 1
    print(f"{threshold*100:.0f}% energy: {r} modes")

# --------------------------------------------------
# 6. Calculate reconstruction errors
# --------------------------------------------------

D_train = np.diag(G)[S].sum()
D_val = np.diag(G)[V].sum()
D_test = np.diag(G)[T].sum()

err_train = pod_test_error(G, S, S, D_train)
err_val = pod_test_error(G, S, V, D_val)
err_test = pod_test_error(G, S, T, D_test)

# --------------------------------------------------
# 7. Print performance table
# --------------------------------------------------

print("\nPOD PERFORMANCE")
print("-" * 75)
print("Modes | Compression | Train RMSE | Val RMSE | Test RMSE")

for r in [1, 10, 20, 50, 100, 150, 200, 300, 384]:

    if r >= len(err_test):
        continue

    print(
        f"{r:5d} | "
        f"{npts/r:11.0f} | "
        f"{100*err_train[r]:9.3f}% | "
        f"{100*err_val[r]:7.3f}% | "
        f"{100*err_test[r]:8.3f}%"
    )

# --------------------------------------------------
# 8. Plot eigenvalue spectrum
# --------------------------------------------------

modes = np.arange(1, len(eigenvalues) + 1)

plt.figure(figsize=(8, 5))
plt.semilogy(modes, eigenvalues)
plt.xlabel("POD Mode")
plt.ylabel("Eigenvalue")
plt.title("POD Eigenvalue Spectrum")
plt.grid(True)
plt.tight_layout()
plt.savefig("output_pod_global/eigenvalues.png", dpi=300)
plt.close()

# --------------------------------------------------
# 9. Plot cumulative energy
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(modes, 100 * energy)

for threshold in [90, 95, 99]:
    plt.axhline(threshold, linestyle="--", alpha=0.5)

plt.xlabel("Number of POD Modes")
plt.ylabel("Captured Fluctuation Energy (%)")
plt.title("POD Cumulative Energy")
plt.grid(True)
plt.tight_layout()
plt.savefig("output_pod_global/cumulative_energy.png", dpi=300)
plt.close()

# --------------------------------------------------
# 10. Plot reconstruction error
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(100 * err_train, label="Training")
plt.plot(100 * err_val, label="Validation")
plt.plot(100 * err_test, label="Testing")

plt.xlabel("Number of POD Modes")
plt.ylabel("Relative RMSE (%)")
plt.title("POD Reconstruction Error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("output_pod_global/reconstruction_error.png", dpi=300)
plt.close()

# --------------------------------------------------
# 11. Save numerical results
# --------------------------------------------------

np.savez(
    "output_pod_global/POD_baseline.npz",
    eigenvalues=eigenvalues,
    eigenvectors=eigenvectors,
    energy=energy,
    err_train=err_train,
    err_val=err_val,
    err_test=err_test,
    train_orig_idx=S,
    val_orig_idx=V,
    test_orig_idx=T
)

print("\nPOD baseline complete.")
print("Results saved to output_pod_global/")
