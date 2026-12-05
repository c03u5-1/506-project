
"""
Challenge 1.2
Final POD performance figures

All reported test results refer to the development models
evaluated on the internal blocked test dataset.

The final model trained on all 500 snapshots has not yet
been evaluated on the official withheld test dataset.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# CONFIGURATION
# ==========================================================

OUT = Path("output_pod_final_figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.8,
})

BLUE = "#2166AC"
RED = "#B2182B"
GREEN = "#238B45"
GRAY = "#666666"
ORANGE = "#E08214"

N = 256 * 64 * 256

# ==========================================================
# VERIFIED DEVELOPMENT MODEL RESULTS
# ==========================================================

shapes = [
    "128x128", "64x64", "16x64", "16x64",
    "8x32", "8x32", "8x32",
    "8x8", "8x8", "8x8"
]

modes = np.array([
    16, 16, 6, 16, 16,
    64, 128, 64, 128, 256
])

coefficients = np.array([
    64, 256, 384, 1024, 4096,
    16384, 32768, 65536, 131072, 262144
])

compression = N / coefficients

val_error = np.array([
    30.410, 27.648, 26.670, 23.785,
    19.795, 14.918, 12.827, 10.420,
    8.064, 6.052
])

test_error = np.array([
    31.996, 29.033, 27.828986, 24.806,
    20.636, 15.583, 13.413, 10.936,
    8.487, 6.387
])

encode_norm = np.array([
    0.3578, 0.3154, 0.2558, 0.3347,
    0.3520, 0.7300, 1.0279, 0.8791,
    1.2674, 2.2069
])

decode_norm = np.array([
    0.7426, 0.6690, 0.6686, 0.6760,
    0.7148, 1.0465, 1.2682, 0.5359,
    1.0407, 1.7034
])

# Matched-compression operating point

K = 384
CR = N / K

global_unweighted = 32.735
global_weighted = 32.420
local_original = 27.828986
local_corrected = 27.5773246

corrected_val = 26.4847422

# Final production model storage

model_mib = 112.272
raw_mib = 16.0
latent_mib = 384 * 4 / 1024**2

# ==========================================================
# SAVE HELPER
# ==========================================================

def save(fig, name):
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight",
        dpi=300
    )
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Saved: {name}")

# ==========================================================
# FIGURE 1: COMPRESSION AND LATENT DIMENSION
# ==========================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, y, matched_y, ylabel in [
    (
        axes[0],
        compression,
        CR,
        "Compression ratio"
    ),
    (
        axes[1],
        coefficients,
        K,
        "Number of coefficients"
    )
]:
    ax.semilogy(
        test_error, y,
        "^-", color=RED,
        label="Anisotropic local POD"
    )

    ax.scatter(
        global_unweighted, matched_y,
        color=GRAY, marker="o", s=75,
        label="Global unweighted POD (384)",
        zorder=5
    )

    ax.scatter(
        global_weighted, matched_y,
        color=BLUE, marker="s", s=75,
        label="Global weighted POD (384)",
        zorder=5
    )

    ax.scatter(
        local_corrected, matched_y,
        color=GREEN, marker="*", s=220,
        label="IR-ALPOD (384)",
        zorder=6
    )

    ax.set_xlabel("Internal test root-NMSE (%)")
    ax.set_ylabel(ylabel)
    ax.legend()

axes[0].set_title("(a) Compression performance")
axes[1].set_title("(b) Latent dimensionality")

fig.suptitle(
    "Challenge 1.2: POD Compression Performance",
    fontsize=15
)

save(fig, "01_compression_performance")

# ==========================================================
# FIGURE 2: NORMALIZED COMPUTATIONAL PERFORMANCE
# ==========================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

for ax, values, title in [
    (axes[0], encode_norm, "(a) Encoding"),
    (axes[1], decode_norm, "(b) Decoding")
]:
    ax.semilogy(
        test_error, values,
        "^-", color=RED,
        label="Anisotropic local POD"
    )

    ax.axhline(
        1.0, color="black",
        linestyle="--",
        label="100-mode global POD reference"
    )

    ax.set_xlabel("Internal test root-NMSE (%)")
    ax.set_ylabel("Normalized computation time")
    ax.set_title(title)
    ax.legend()

fig.suptitle(
    "Normalized Computational Performance\n"
    "Original architecture evaluation benchmark",
    fontsize=14
)

save(fig, "02_normalized_computational_performance")

# ==========================================================
# FIGURE 3: MATCHED COMPRESSION ABLATION
# ==========================================================

labels = [
    "Global\nunweighted",
    "Global\nweighted",
    "Anisotropic\nlocal",
    "Interface-\nregularized local"
]

errors = np.array([
    global_unweighted,
    global_weighted,
    local_original,
    local_corrected
])

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    labels, errors,
    color=[GRAY, BLUE, RED, GREEN],
    width=0.68
)

ax.bar_label(
    bars,
    labels=[f"{v:.3f}%" for v in errors],
    padding=5
)

ax.set_ylim(0, 37)
ax.set_ylabel("Internal test root-NMSE (%)")

ax.set_title(
    "Matched Compression Ablation\n"
    "384 coefficients | 10,923:1 compression"
)

improvement = (
    100 * (global_unweighted - local_corrected)
    / global_unweighted
)

ax.text(
    0.98, 0.96,
    f"Relative error reduction: {improvement:.2f}%",
    transform=ax.transAxes,
    ha="right", va="top"
)

save(fig, "03_matched_compression_ablation")

# ==========================================================
# FIGURE 4: PRACTICAL STORAGE PERFORMANCE
# ==========================================================

snapshot_counts = np.logspace(0, 6, 500)

effective_cr = (
    snapshot_counts * raw_mib
    / (model_mib + snapshot_counts * latent_mib)
)

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.loglog(
    snapshot_counts,
    effective_cr,
    color=GREEN,
    label="Including final model storage"
)

ax.axhline(
    CR, color=GRAY, linestyle="--",
    label="Coefficient-only compression"
)

ax.axhline(
    1, color="black", linestyle=":",
    label="Storage break-even"
)

for n in [50, 500, 10000, 100000]:
    ratio = n * raw_mib / (
        model_mib + n * latent_mib
    )

    ax.scatter(n, ratio, color=GREEN, zorder=5)

    ax.annotate(
        f"{n:,} snapshots\n{ratio:,.1f}:1",
        (n, ratio),
        xytext=(8, -23),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel("Number of stored snapshots")
ax.set_ylabel("Effective storage compression ratio")

ax.set_title(
    "Practical Storage Performance\n"
    "112.272 MiB production model"
)

ax.legend(loc="lower right")

save(fig, "04_practical_storage")

# ==========================================================
# FIGURE 5: INTERFACE REGULARIZATION
# ==========================================================

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

interface_results = [
    (
        axes[0],
        [0.0387943, 0.0124693],
        [0.0124300, 0.0125068],
        "(a) Streamwise"
    ),
    (
        axes[1],
        [0.0510069, 0.0401332],
        [0.0397097, 0.0400077],
        "(b) Spanwise"
    )
]

x = np.arange(2)
width = 0.34

for ax, original, corrected, title in interface_results:

    ax.bar(
        x - width/2, original,
        width, color=BLUE,
        label="Original local POD"
    )

    ax.bar(
        x + width/2, corrected,
        width, color=GREEN,
        label="IR-ALPOD"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["Interface", "Interior"])
    ax.set_ylabel("Weighted jump-error RMS")
    ax.set_title(title)
    ax.legend()

fig.suptitle(
    "Effect of Frozen Interface Regularization",
    fontsize=15
)

save(fig, "05_interface_regularization")

# ==========================================================
# FIGURE 6: DIRECTLY MATCHED TIMING COMPARISON
# ==========================================================

timing_labels = [
    "Encoding",
    "Original\ndecoding",
    "Corrected\ndecoding"
]

timing_means = [
    5.5761, 6.7033, 8.9438
]

timing_std = [
    0.7055, 0.5347, 0.9192
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    timing_labels,
    timing_means,
    yerr=timing_std,
    capsize=6,
    color=[GRAY, BLUE, GREEN],
    width=0.65
)

ax.set_ylabel("Time per snapshot (ms)")
ax.set_title(
    "Interface Regularization Computational Cost\n"
    "Identical hardware and timing conditions"
)

ax.set_ylim(0, 11)

for bar, mean, std in zip(
    bars, timing_means, timing_std
):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        mean + std + 0.15,
        f"{mean:.2f} ms",
        ha="center"
    )

save(fig, "06_matched_timing")

# ==========================================================
# FIGURE 7: VALIDATION AND TEST GENERALIZATION
# ==========================================================

fig, ax = plt.subplots(figsize=(8.5, 5.5))

ax.semilogx(
    coefficients, val_error,
    "o--", color=BLUE,
    label="Validation"
)

ax.semilogx(
    coefficients, test_error,
    "^-", color=RED,
    label="Internal test"
)

ax.scatter(
    K, corrected_val,
    marker="*", s=180,
    color=GREEN,
    label="IR-ALPOD validation",
    zorder=5
)

ax.scatter(
    K, local_corrected,
    marker="*", s=180,
    facecolors="none",
    edgecolors=GREEN,
    linewidths=1.8,
    label="IR-ALPOD internal test",
    zorder=5
)

ax.set_xlabel("Number of coefficients")
ax.set_ylabel("Root-NMSE (%)")

ax.set_title(
    "Validation and Internal Test Generalization"
)

ax.legend()

save(fig, "07_validation_test_generalization")

# ==========================================================
# FIGURE 8: INTERFACE CORRECTION TRADEOFFS
# ==========================================================

metrics = [
    "Reconstruction error",
    "Streamwise interface error",
    "Spanwise interface error",
    "Excess high-k energy (x)",
    "Integrated energy ratio",
    "Streamwise spectral error",
    "Spanwise spectral error",
    "Median decoding time"
]

changes = np.array([
    -0.904,
    -67.959,
    -22.148,
    -97.141,
    -0.437,
    3.717,
    5.215,
    32.643
])

colors = [
    GREEN, GREEN, GREEN, GREEN,
    ORANGE, RED, RED, RED
]

fig, ax = plt.subplots(figsize=(10, 5.8))

bars = ax.barh(
    metrics, changes,
    color=colors
)

ax.axvline(0, color="black", linewidth=1)
ax.invert_yaxis()
ax.set_xlim(-115, 50)

ax.set_xlabel("Relative change from original local POD (%)")
ax.set_title("Interface Regularization: Benefits and Tradeoffs")

for bar, value in zip(bars, changes):

    ax.text(
        value + (1.5 if value >= 0 else -1.5),
        bar.get_y() + bar.get_height()/2,
        f"{value:+.2f}%",
        ha="left" if value >= 0 else "right",
        va="center",
        fontsize=10
    )

save(fig, "08_regularization_tradeoffs")

# ==========================================================
# FINAL NUMERICAL SUMMARY
# ==========================================================

nmse_reduction = 100 * (
    1 - (local_corrected / global_unweighted)**2
)

break_even = model_mib / (raw_mib - latent_mib)

effective_500 = (
    500 * raw_mib
    / (model_mib + 500 * latent_mib)
)

print("\n" + "=" * 80)
print("FINAL POD PERFORMANCE SUMMARY")
print("=" * 80)

print(f"Original dimensions:       {N:,}")
print(f"Compressed dimensions:     {K:,}")
print(f"Compression ratio:         {CR:,.4f}:1")
print(f"Global unweighted RRMSE:   {global_unweighted:.4f}%")
print(f"Global weighted RRMSE:     {global_weighted:.4f}%")
print(f"Original local RRMSE:      {local_original:.4f}%")
print(f"IR-ALPOD RRMSE:            {local_corrected:.4f}%")
print(f"Relative RRMSE reduction:  {improvement:.4f}%")
print(f"Relative NMSE reduction:   {nmse_reduction:.4f}%")
print(f"Final model size:          {model_mib:.3f} MiB")
print(f"Storage break-even:        {break_even:.3f} snapshots")
print(f"Effective CR at 500:       {effective_500:.3f}:1")
print("Improved test snapshots:   50/50")
print("Official withheld error:   NOT YET AVAILABLE")

print("\n" + "=" * 80)
print("FINAL FIGURE GENERATION COMPLETE")
print("=" * 80)
print(f"Output directory: {OUT.resolve()}")
print(f"PNG files: {len(list(OUT.glob('*.png')))}")
print(f"PDF files: {len(list(OUT.glob('*.pdf')))}")
