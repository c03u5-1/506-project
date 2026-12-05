
import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import csv
import time
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

TEST_FILE = Path("Challenge1.2_blk_test.h5")

MODEL_FILE = Path(
    "output_pod_local_models/"
    "POD_local_16x64_r16.h5"
)

CORRECTION_FILE = Path(
    "output_pod_interface_optimization/"
    "selected_correction.h5"
)

OUTPUT_DIR = Path(
    "output_pod_interface_evaluation"
)

OUTPUT_DIR.mkdir(exist_ok=True)

BZ = 16
BX = 64
RANK = 6

DTYPE = np.float32

TIMING_REPEATS = 3
WARMUP_REPEATS = 3

EXPECTED_BASELINE = 27.829
BASELINE_TOLERANCE_PP = 0.05

GLOBAL_UNWEIGHTED_RMSE = 32.735
GLOBAL_WEIGHTED_RMSE = 32.420

START = time.perf_counter()

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25
})


# ============================================================
# 1. LOAD FROZEN CONFIGURATION
# ============================================================

with h5py.File(CORRECTION_FILE, "r") as f:

    def read_attr(key):

        value = f.attrs[key]

        if isinstance(value, bytes):
            value = value.decode()

        return value

    CONFIG = {
        "alpha": float(read_attr("alpha")),
        "width": int(read_attr("width")),
        "taper": str(read_attr("taper")),
        "direction": str(read_attr("direction")),
        "method": str(read_attr("method"))
    }

    assert int(read_attr("block_z")) == BZ
    assert int(read_attr("block_x")) == BX
    assert int(read_attr("rank")) == RANK

    decision = str(
        read_attr("selection_decision")
    )

assert CONFIG == {
    "alpha": 1.0,
    "width": 4,
    "taper": "linear",
    "direction": "xz",
    "method": "zero_jump"
}, "Unexpected frozen correction configuration."

print("=" * 80)
print("FROZEN INTERFACE CORRECTION EVALUATION")
print("=" * 80)

print("Selection decision:", decision)
print("Frozen parameters:", CONFIG)


# ============================================================
# 2. LOAD DATA AND MODEL
# ============================================================

with h5py.File(TEST_FILE, "r") as f:

    nt, nz, ny, nx = f["U"].shape

    x = np.asarray(f["x"]).ravel()
    y = np.asarray(f["y"]).ravel()
    z = np.asarray(f["z"]).ravel()

assert nt == 50
assert (nz, ny, nx) == (256, 64, 256)

dy = np.diff(y).astype(np.float64)
dy = np.append(dy, dy[-1])

assert np.all(dy > 0)

dx = float(np.mean(np.diff(x)))
dz = float(np.mean(np.diff(z)))

assert np.allclose(np.diff(x), dx, rtol=1e-3)
assert np.allclose(np.diff(z), dz, rtol=1e-3)

nblocks = (nz // BZ) * (nx // BX)
ncoeff = nblocks * RANK

compression = nz * ny * nx / ncoeff

local_weights = np.broadcast_to(
    dy[None, :, None],
    (BZ, ny, BX)
).reshape(-1).astype(DTYPE)

with h5py.File(MODEL_FILE, "r") as f:

    LOCATIONS = np.asarray(
        f["block_locations"],
        dtype=int
    )

    MEANS = np.asarray(
        f["mean"],
        dtype=DTYPE
    ).reshape(nblocks, -1)

    MODES = np.asarray(
        f["modes"][:, :RANK, :],
        dtype=DTYPE
    )

assert len(LOCATIONS) == nblocks

coverage = np.zeros(
    (nz, nx),
    dtype=int
)

for z0, z1, x0, x1 in LOCATIONS:

    assert z1 - z0 == BZ
    assert x1 - x0 == BX

    coverage[z0:z1, x0:x1] += 1

assert np.all(coverage == 1)

# Precompute weighted projection matrices.
# This is performed once during model loading.

WEIGHTED_MODES = (
    MODES * local_weights[None, None, :]
)

print("Test snapshots:", nt)
print("Grid:", (nz, ny, nx))
print("Blocks:", nblocks)
print("Coefficients:", ncoeff)
print("Compression:", compression)


# ============================================================
# 3. STANDALONE ENCODER AND DECODER
# ============================================================

def encode(snapshot):

    coefficients = np.empty(
        (nblocks, RANK),
        dtype=DTYPE
    )

    for b, location in enumerate(LOCATIONS):

        z0, z1, x0, x1 = location

        block = snapshot[
            z0:z1, :, x0:x1
        ].reshape(-1)

        centered = block - MEANS[b]

        coefficients[b] = (
            WEIGHTED_MODES[b] @ centered
        )

    return coefficients


def decode(coefficients):

    reconstructed = np.empty(
        (nz, ny, nx),
        dtype=DTYPE
    )

    for b, location in enumerate(LOCATIONS):

        z0, z1, x0, x1 = location

        block = (
            coefficients[b] @ MODES[b]
            + MEANS[b]
        )

        reconstructed[
            z0:z1, :, x0:x1
        ] = block.reshape(BZ, ny, BX)

    return reconstructed


# ============================================================
# 4. FROZEN INTERFACE CORRECTION
# ============================================================

def taper_weights(width, taper):

    if width == 1:
        return np.ones(1, dtype=DTYPE)

    distance = (
        np.arange(width, dtype=DTYPE)
        / width
    )

    if taper == "linear":
        return 1.0 - distance

    if taper == "cosine":
        return 0.5 * (
            1.0 + np.cos(np.pi * distance)
        )

    raise ValueError(taper)


TAPER = taper_weights(
    CONFIG["width"],
    CONFIG["taper"]
)


def correct_axis_inplace(
    field,
    axis,
    block_size
):

    A = np.moveaxis(field, axis, -1)

    alpha = CONFIG["alpha"]
    width = CONFIG["width"]
    method = CONFIG["method"]

    assert width <= block_size // 2

    for interface in range(
        block_size,
        A.shape[-1],
        block_size
    ):

        left = interface - 1
        right = interface

        jump = (
            A[..., right]
            - A[..., left]
        )

        if method == "zero_jump":

            target_jump = 0.0

        elif method == "gradient_aware":

            target_jump = 0.5 * (
                A[..., left]
                - A[..., left-1]
                + A[..., right+1]
                - A[..., right]
            )

        else:

            raise ValueError(method)

        delta = (
            0.5 * alpha
            * (jump - target_jump)
        )

        for d in range(width):

            correction = delta * TAPER[d]

            A[..., left-d] += correction
            A[..., right+d] -= correction


def correct_inplace(field):

    if CONFIG["direction"] in ["x", "xz"]:

        correct_axis_inplace(
            field,
            axis=2,
            block_size=BX
        )

    if CONFIG["direction"] == "xz":

        correct_axis_inplace(
            field,
            axis=0,
            block_size=BZ
        )

    return field


def decode_corrected(coefficients):

    # Decode into a new array and correct it
    # directly. No unnecessary full-field copy.

    reconstructed = decode(coefficients)

    return correct_inplace(reconstructed)


# ============================================================
# 5. METRIC FUNCTIONS
# ============================================================

def energy(field):

    return float(
        np.einsum(
            "zyx,zyx,y->",
            field,
            field,
            dy,
            dtype=np.float64,
            optimize=True
        )
    )


def cross_energy(a, b):

    return float(
        np.einsum(
            "zyx,zyx,y->",
            a,
            b,
            dy,
            dtype=np.float64,
            optimize=True
        )
    )


def boundary_statistics(
    original,
    reconstructed,
    direction
):

    axis = 2 if direction == "x" else 0

    block_size = (
        BX if direction == "x" else BZ
    )

    n = original.shape[axis]

    boundary_indices = np.arange(
        block_size-1,
        n-1,
        block_size
    )

    interior_indices = np.setdiff1d(
        np.arange(n-1),
        boundary_indices
    )

    dns_jump = np.diff(
        original,
        axis=axis
    )

    rec_jump = np.diff(
        reconstructed,
        axis=axis
    )

    error = rec_jump - dns_jump

    boundary_error = np.take(
        error,
        boundary_indices,
        axis=axis
    )

    interior_error = np.take(
        error,
        interior_indices,
        axis=axis
    )

    dns_boundary = np.take(
        dns_jump,
        boundary_indices,
        axis=axis
    )

    rec_boundary = np.take(
        rec_jump,
        boundary_indices,
        axis=axis
    )

    return {
        "boundary_sse": energy(boundary_error),
        "interior_sse": energy(interior_error),
        "dns_jump_sse": energy(dns_boundary),
        "rec_jump_sse": energy(rec_boundary),
        "boundary_weight":
            boundary_error.shape[0]
            * boundary_error.shape[2]
            * dy.sum(),
        "interior_weight":
            interior_error.shape[0]
            * interior_error.shape[2]
            * dy.sum()
    }


def directional_spectrum(field, direction):

    if direction == "x":

        axis = 2
        n = nx
        spacing = dx
        window_shape = (1, 1, nx)

    else:

        axis = 0
        n = nz
        spacing = dz
        window_shape = (nz, 1, 1)

    centered = field.astype(np.float64)

    centered -= centered.mean(
        axis=axis,
        keepdims=True
    )

    window = np.hanning(n)

    centered *= window.reshape(
        window_shape
    )

    transform = np.fft.rfft(
        centered,
        axis=axis
    )

    power = (
        np.abs(transform)**2
        / (n**2 * np.mean(window**2))
    )

    multiplier = np.ones(n//2 + 1)

    if n % 2 == 0:
        multiplier[1:-1] = 2
    else:
        multiplier[1:] = 2

    if direction == "x":

        power *= multiplier[None, None, :]

        spectrum = np.sum(
            power * dy[None, :, None],
            axis=(0, 1)
        ) / (nz * dy.sum())

    else:

        power *= multiplier[:, None, None]

        spectrum = np.sum(
            power * dy[None, :, None],
            axis=(1, 2)
        ) / (nx * dy.sum())

    k = (
        2*np.pi
        * np.fft.rfftfreq(n, d=spacing)
    )

    return k[1:], spectrum[1:]


def spectral_error(reference, prediction):

    return (
        np.sum(np.abs(prediction-reference))
        / max(np.sum(reference), 1e-30)
    )


def excess_high_k(reference, prediction):

    start = int(0.75 * len(reference))

    return (
        np.sum(
            np.maximum(
                prediction[start:]
                - reference[start:],
                0.0
            )
        )
        / max(np.sum(reference), 1e-30)
    )


# ============================================================
# 6. INITIALIZE METRIC ACCUMULATORS
# ============================================================

METHODS = [
    "uncorrected",
    "corrected"
]


def new_accumulator():

    return {
        "sse": 0.0,
        "rec_energy": 0.0,
        "cross_energy": 0.0,
        "x": {},
        "z": {},
        "sx": np.zeros(nx//2),
        "sz": np.zeros(nz//2),
        "wall_sse": np.zeros(ny),
        "wall_energy": np.zeros(ny)
    }


ACC = {
    method: new_accumulator()
    for method in METHODS
}

DNS_ENERGY = 0.0

DNS_SX = np.zeros(nx//2)
DNS_SZ = np.zeros(nz//2)

DNS_WALL_ENERGY = np.zeros(ny)

snapshot_results = []

encode_times = []
decode_times = []
corrected_decode_times = []

representative = {}


# ============================================================
# 7. WARM UP COMPUTATIONAL ROUTINES
# ============================================================

with h5py.File(TEST_FILE, "r") as f:

    warmup = np.asarray(
        f["U"][0],
        dtype=DTYPE
    )

for _ in range(WARMUP_REPEATS):

    a = encode(warmup)

    temp = decode(a)

    temp = decode_corrected(a)

del warmup, temp, a

print("\nWarmup complete.")


# ============================================================
# 8. EVALUATE ALL 50 TEST SNAPSHOTS
# ============================================================

with h5py.File(TEST_FILE, "r") as f:

    for i in range(nt):

        original = np.asarray(
            f["U"][i],
            dtype=DTYPE
        )

        coefficients = encode(original)

        uncorrected = decode(coefficients)

        corrected = decode_corrected(
            coefficients
        )

        # Benchmark complete operations.
        # Alternate decoder order to reduce
        # systematic cache-order bias.

        for repeat in range(TIMING_REPEATS):

            t0 = time.perf_counter()

            a = encode(original)

            encode_times.append(
                1000*(time.perf_counter()-t0)
            )

            if (i + repeat) % 2 == 0:

                order = [
                    ("uncorrected", decode),
                    ("corrected", decode_corrected)
                ]

            else:

                order = [
                    ("corrected", decode_corrected),
                    ("uncorrected", decode)
                ]

            for name, decoder in order:

                t0 = time.perf_counter()

                temp = decoder(a)

                elapsed = (
                    1000*(time.perf_counter()-t0)
                )

                if name == "uncorrected":

                    decode_times.append(elapsed)

                else:

                    corrected_decode_times.append(
                        elapsed
                    )

                del temp

        # Original DNS statistics.

        dns_energy = energy(original)

        DNS_ENERGY += dns_energy

        kx, sx = directional_spectrum(
            original, "x"
        )

        kz, sz = directional_spectrum(
            original, "z"
        )

        DNS_SX += sx
        DNS_SZ += sz

        DNS_WALL_ENERGY += np.sum(
            original.astype(np.float64)**2,
            axis=(0, 2)
        )

        row = {
            "snapshot": i,
            "dns_energy": dns_energy
        }

        for name, reconstructed in [
            ("uncorrected", uncorrected),
            ("corrected", corrected)
        ]:

            acc = ACC[name]

            residual = (
                reconstructed - original
            )

            sse = energy(residual)

            acc["sse"] += sse

            acc["rec_energy"] += energy(
                reconstructed
            )

            acc["cross_energy"] += cross_energy(
                original,
                reconstructed
            )

            row[f"{name}_sse"] = sse

            row[f"{name}_rrmse_pct"] = (
                100*np.sqrt(
                    sse / max(dns_energy, 1e-30)
                )
            )

            for direction in ["x", "z"]:

                stats = boundary_statistics(
                    original,
                    reconstructed,
                    direction
                )

                for key, value in stats.items():

                    acc[direction][key] = (
                        acc[direction].get(key, 0.0)
                        + value
                    )

            _, sx = directional_spectrum(
                reconstructed, "x"
            )

            _, sz = directional_spectrum(
                reconstructed, "z"
            )

            acc["sx"] += sx
            acc["sz"] += sz

            acc["wall_sse"] += np.sum(
                residual.astype(np.float64)**2,
                axis=(0, 2)
            )

            acc["wall_energy"] += np.sum(
                reconstructed.astype(np.float64)**2,
                axis=(0, 2)
            )

        row["improvement_pp"] = (
            row["uncorrected_rrmse_pct"]
            - row["corrected_rrmse_pct"]
        )

        snapshot_results.append(row)

        if i == 0:

            j = 25

            representative = {
                "DNS": original[:, j, :].copy(),
                "Uncorrected":
                    uncorrected[:, j, :].copy(),
                "Corrected":
                    corrected[:, j, :].copy()
            }

        print(
            f"Snapshot {i+1:2d}/{nt} | "
            f"Original="
            f"{row['uncorrected_rrmse_pct']:.4f}% | "
            f"Corrected="
            f"{row['corrected_rrmse_pct']:.4f}% | "
            f"Improvement="
            f"{row['improvement_pp']:+.4f} pp",
            flush=True
        )


# ============================================================
# 9. AGGREGATE TEST METRICS
# ============================================================

DNS_SX /= nt
DNS_SZ /= nt

results = {}

for name in METHODS:

    acc = ACC[name]

    acc["sx"] /= nt
    acc["sz"] /= nt

    result = {
        "method": name,
        "coefficients": ncoeff,
        "compression_ratio": compression,
        "rrmse_pct":
            100*np.sqrt(
                acc["sse"] / DNS_ENERGY
            ),
        "energy_ratio":
            acc["rec_energy"] / DNS_ENERGY,
        "weighted_cosine_similarity":
            acc["cross_energy"]
            / np.sqrt(
                DNS_ENERGY * acc["rec_energy"]
            ),
        "spectral_error_x":
            spectral_error(DNS_SX, acc["sx"]),
        "spectral_error_z":
            spectral_error(DNS_SZ, acc["sz"]),
        "excess_high_k_x":
            excess_high_k(DNS_SX, acc["sx"]),
        "excess_high_k_z":
            excess_high_k(DNS_SZ, acc["sz"])
    }

    for direction in ["x", "z"]:

        stats = acc[direction]

        boundary_error = np.sqrt(
            stats["boundary_sse"]
            / stats["boundary_weight"]
        )

        interior_error = np.sqrt(
            stats["interior_sse"]
            / stats["interior_weight"]
        )

        jump_ratio = np.sqrt(
            stats["rec_jump_sse"]
            / max(stats["dns_jump_sse"], 1e-30)
        )

        result.update({
            f"{direction}_boundary_error":
                boundary_error,
            f"{direction}_interior_error":
                interior_error,
            f"{direction}_amplification":
                boundary_error
                / max(interior_error, 1e-30),
            f"{direction}_jump_ratio":
                jump_ratio
        })

    results[name] = result


BASE = results["uncorrected"]
CORR = results["corrected"]

print("\nBaseline verification:")

print(
    f"Expected: {EXPECTED_BASELINE:.3f}%"
)

print(
    f"Obtained: {BASE['rrmse_pct']:.6f}%"
)

if abs(
    BASE["rrmse_pct"] - EXPECTED_BASELINE
) > BASELINE_TOLERANCE_PP:

    raise RuntimeError(
        "Baseline verification failed. "
        "Check model, test split, weights, "
        "and projection implementation."
    )

print("Baseline verification: PASS")


# ============================================================
# 10. COMPUTATIONAL PERFORMANCE
# ============================================================

def timing_statistics(values):

    values = np.asarray(values)

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "std_ms": float(np.std(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": len(values)
    }


TIMING = {
    "encode": timing_statistics(encode_times),
    "decode": timing_statistics(decode_times),
    "decode_corrected": timing_statistics(
        corrected_decode_times
    )
}

BASE["encode_median_ms"] = (
    TIMING["encode"]["median_ms"]
)

CORR["encode_median_ms"] = (
    TIMING["encode"]["median_ms"]
)

BASE["decode_median_ms"] = (
    TIMING["decode"]["median_ms"]
)

CORR["decode_median_ms"] = (
    TIMING["decode_corrected"]["median_ms"]
)

decode_overhead = (
    CORR["decode_median_ms"]
    / BASE["decode_median_ms"]
    - 1
) * 100

improvements = np.asarray([
    row["improvement_pp"]
    for row in snapshot_results
])

improved_count = int(
    np.sum(improvements > 0)
)


# ============================================================
# 11. SAVE CSV RESULTS
# ============================================================

def save_csv(filename, rows):

    with open(
        OUTPUT_DIR / filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "test_summary.csv",
    list(results.values())
)

save_csv(
    "snapshot_results.csv",
    snapshot_results
)

save_csv(
    "timing_results.csv",
    [
        {"operation": name, **stats}
        for name, stats in TIMING.items()
    ]
)

comparison = [
    {
        "method": "Global unweighted POD",
        "coefficients": ncoeff,
        "compression_ratio": compression,
        "test_rrmse_pct":
            GLOBAL_UNWEIGHTED_RMSE
    },
    {
        "method": "Global weighted POD",
        "coefficients": ncoeff,
        "compression_ratio": compression,
        "test_rrmse_pct":
            GLOBAL_WEIGHTED_RMSE
    },
    {
        "method": "Anisotropic local POD",
        "coefficients": ncoeff,
        "compression_ratio": compression,
        "test_rrmse_pct": BASE["rrmse_pct"]
    },
    {
        "method": "Interface-regularized local POD",
        "coefficients": ncoeff,
        "compression_ratio": compression,
        "test_rrmse_pct": CORR["rrmse_pct"]
    }
]

save_csv(
    "matched_compression_comparison.csv",
    comparison
)


# ============================================================
# 12. MATCHED-COMPRESSION FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)

labels = [
    "Global\nunweighted",
    "Global\nweighted",
    "Anisotropic\nlocal",
    "Interface-regularized\nlocal"
]

values = [
    row["test_rrmse_pct"]
    for row in comparison
]

bars = ax.bar(
    labels,
    values,
    color=[
        "0.45",
        "tab:blue",
        "tab:red",
        "tab:green"
    ]
)

ax.bar_label(
    bars,
    fmt="%.3f%%",
    padding=4
)

ax.set_ylim(
    0,
    max(values)*1.15
)

ax.set_ylabel("Test root-NMSE (%)")

ax.set_title(
    "Matched Compression Comparison\n"
    "384 coefficients | 10,923:1 compression"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "matched_compression.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 13. SNAPSHOT GENERALIZATION
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 8),
    sharex=True
)

indices = np.arange(nt)

axes[0].plot(
    indices,
    [
        r["uncorrected_rrmse_pct"]
        for r in snapshot_results
    ],
    "o-",
    markersize=3,
    label="Original local POD"
)

axes[0].plot(
    indices,
    [
        r["corrected_rrmse_pct"]
        for r in snapshot_results
    ],
    "o-",
    markersize=3,
    label="Interface-regularized POD"
)

axes[0].set_ylabel(
    "Snapshot RRMSE (%)"
)

axes[0].legend()

axes[1].bar(
    indices,
    improvements,
    color=np.where(
        improvements >= 0,
        "tab:green",
        "tab:red"
    )
)

axes[1].axhline(
    0,
    color="black",
    linewidth=1
)

axes[1].set_ylabel(
    "Error reduction (percentage points)"
)

axes[1].set_xlabel(
    "Internal test snapshot"
)

fig.suptitle(
    "Generalization of Frozen Interface Correction"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "snapshot_generalization.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 14. BOUNDARY PERFORMANCE
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

positions = np.arange(2)
width = 0.35

for ax, direction in zip(
    axes,
    ["x", "z"]
):

    old = [
        BASE[f"{direction}_boundary_error"],
        BASE[f"{direction}_interior_error"]
    ]

    new = [
        CORR[f"{direction}_boundary_error"],
        CORR[f"{direction}_interior_error"]
    ]

    ax.bar(
        positions-width/2,
        old,
        width,
        label="Original"
    )

    ax.bar(
        positions+width/2,
        new,
        width,
        label="Corrected"
    )

    ax.set_xticks(
        positions,
        ["Interface", "Interior"]
    )

    ax.set_ylabel(
        "Weighted jump-error RMS"
    )

    ax.set_title(
        "Streamwise" if direction == "x"
        else "Spanwise"
    )

    ax.legend()

fig.suptitle(
    "Internal Test Interface Error"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "boundary_performance.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 15. SPECTRAL PRESERVATION
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for c, (
    k, dns_s, key, direction
) in enumerate([
    (kx, DNS_SX, "sx", "Streamwise"),
    (kz, DNS_SZ, "sz", "Spanwise")
]):

    axes[0, c].loglog(
        k, dns_s,
        "k--",
        linewidth=2,
        label="DNS"
    )

    mask = (
        dns_s > 1e-8*np.max(dns_s)
    )

    for name, label in [
        ("uncorrected", "Original local POD"),
        ("corrected", "Regularized local POD")
    ]:

        spectrum = ACC[name][key]

        axes[0, c].loglog(
            k,
            spectrum,
            label=label
        )

        axes[1, c].loglog(
            k[mask],
            spectrum[mask]/dns_s[mask],
            label=label
        )

    axes[1, c].axhline(
        1,
        color="black",
        linestyle="--"
    )

    axes[0, c].set_title(
        f"{direction} energy spectrum"
    )

    axes[1, c].set_title(
        f"{direction} energy ratio"
    )

    axes[0, c].set_ylabel(
        "Energy per Fourier mode"
    )

    axes[1, c].set_ylabel(
        "Reconstructed / DNS energy"
    )

    for ax in axes[:, c]:

        ax.set_xlabel(
            "Angular wavenumber"
        )

axes[0, 0].legend()

fig.suptitle(
    "Spectral Preservation Across All Test Snapshots"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "test_spectra.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 16. WALL-NORMAL PHYSICAL PRESERVATION
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 6)
)

normalization = nt * nz * nx

dns_rms = np.sqrt(
    DNS_WALL_ENERGY / normalization
)

axes[0].plot(
    dns_rms,
    y,
    "k--",
    linewidth=2,
    label="DNS"
)

mask = DNS_WALL_ENERGY > (
    1e-12*np.max(DNS_WALL_ENERGY)
)

for name, label in [
    ("uncorrected", "Original local POD"),
    ("corrected", "Regularized local POD")
]:

    acc = ACC[name]

    rms = np.sqrt(
        acc["wall_energy"] / normalization
    )

    relative_error = 100*np.sqrt(
        acc["wall_sse"][mask]
        / DNS_WALL_ENERGY[mask]
    )

    energy_ratio = (
        acc["wall_energy"][mask]
        / DNS_WALL_ENERGY[mask]
    )

    axes[0].plot(
        rms, y,
        label=label
    )

    axes[1].plot(
        relative_error,
        y[mask],
        label=label
    )

    axes[2].plot(
        energy_ratio,
        y[mask],
        label=label
    )

axes[2].axvline(
    1,
    color="black",
    linestyle="--"
)

axes[0].set_xlabel(
    "Streamwise fluctuation RMS"
)

axes[1].set_xlabel(
    "Local relative error (%)"
)

axes[2].set_xlabel(
    "Reconstructed / DNS energy"
)

for ax in axes:

    ax.set_ylabel(
        "Wall-normal coordinate y"
    )

axes[0].legend()

fig.suptitle(
    "Wall-Normal Physical Preservation"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "wall_normal_preservation.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 17. REPRESENTATIVE TEST FLOW
# ============================================================

original = representative["DNS"]

vmax = max(
    np.percentile(np.abs(original), 99),
    1e-12
)

rmax = max(
    np.percentile(
        np.abs(
            original-representative["Uncorrected"]
        ),
        99
    ),
    np.percentile(
        np.abs(
            original-representative["Corrected"]
        ),
        99
    ),
    1e-12
)

extent = [
    x.min(), x.max(),
    z.min(), z.max()
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10),
    constrained_layout=True
)

for c, (label, field) in enumerate(
    representative.items()
):

    im = axes[0, c].imshow(
        field,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    axes[0, c].set_title(label)

    if c > 0:

        err = axes[1, c].imshow(
            original-field,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-rmax,
            vmax=rmax
        )

        axes[1, c].set_title(
            "Reconstruction residual"
        )

        for boundary in range(BX, nx, BX):

            location = 0.5 * (
                x[boundary-1]+x[boundary]
            )

            for ax in axes[:, c]:

                ax.axvline(
                    location,
                    color="black",
                    linestyle="--",
                    linewidth=0.5
                )

axes[1, 0].axis("off")

for ax in axes.ravel():

    if ax.axison:

        ax.set_xlabel("x")
        ax.set_ylabel("z")

fig.colorbar(
    im,
    ax=axes[0, :],
    shrink=0.8,
    label="Streamwise velocity"
)

fig.colorbar(
    err,
    ax=axes[1, 1:],
    shrink=0.8,
    label="Residual"
)

fig.suptitle(
    "Frozen Decoder: Internal Test Reconstruction"
)

fig.savefig(
    OUTPUT_DIR / "test_flow_comparison.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 18. COMPUTATIONAL PERFORMANCE FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.boxplot(
    [
        encode_times,
        decode_times,
        corrected_decode_times
    ],
    showfliers=False
)

ax.set_xticks(
    [1, 2, 3],
    [
        "Encoding",
        "Original decoding",
        "Corrected decoding"
    ]
)

ax.set_ylabel(
    "Time per snapshot (ms)"
)

ax.set_title(
    "Measured Computational Performance\n"
    "Identical hardware and timing conditions"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "computational_performance.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 19. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "="*100)
print("FROZEN CORRECTION TEST PERFORMANCE")
print("="*100)

metrics = [
    ("Test RRMSE (%)", "rrmse_pct"),
    ("Integrated energy ratio", "energy_ratio"),
    (
        "Weighted cosine similarity",
        "weighted_cosine_similarity"
    ),
    ("Streamwise boundary error", "x_boundary_error"),
    ("Streamwise interior error", "x_interior_error"),
    ("Streamwise amplification", "x_amplification"),
    ("Streamwise jump ratio", "x_jump_ratio"),
    ("Spanwise boundary error", "z_boundary_error"),
    ("Spanwise interior error", "z_interior_error"),
    ("Spanwise amplification", "z_amplification"),
    ("Spanwise jump ratio", "z_jump_ratio"),
    ("Streamwise spectral error", "spectral_error_x"),
    ("Spanwise spectral error", "spectral_error_z"),
    ("Excess high-k energy X", "excess_high_k_x"),
    ("Excess high-k energy Z", "excess_high_k_z"),
    ("Median encode time (ms)", "encode_median_ms"),
    ("Median decode time (ms)", "decode_median_ms")
]

print(
    f"{'Metric':32s} | "
    f"{'Original':>13s} | "
    f"{'Corrected':>13s} | "
    f"{'Change %':>10s}"
)

for label, key in metrics:

    old = BASE[key]
    new = CORR[key]

    change = (
        100*(new-old)/abs(old)
        if abs(old) > 1e-30
        else np.nan
    )

    print(
        f"{label:32s} | "
        f"{old:13.7f} | "
        f"{new:13.7f} | "
        f"{change:10.3f}"
    )

print("\n" + "="*80)
print("COMPUTATIONAL PERFORMANCE")
print("="*80)

print(
    f"{'Operation':20s} | "
    f"{'Mean ms':>10s} | "
    f"{'Median ms':>10s} | "
    f"{'Std ms':>10s} | "
    f"{'P95 ms':>10s}"
)

for name, stats in TIMING.items():

    print(
        f"{name:20s} | "
        f"{stats['mean_ms']:10.4f} | "
        f"{stats['median_ms']:10.4f} | "
        f"{stats['std_ms']:10.4f} | "
        f"{stats['p95_ms']:10.4f}"
    )

print(
    f"\nCorrected decoder overhead: "
    f"{decode_overhead:+.2f}%"
)

print("\n" + "="*80)
print("MATCHED COMPRESSION COMPARISON")
print("="*80)

for row in comparison:

    print(
        f"{row['method']:36s} | "
        f"{row['test_rrmse_pct']:9.4f}%"
    )

relative_improvement = (
    100 * (
        GLOBAL_UNWEIGHTED_RMSE
        - CORR["rrmse_pct"]
    )
    / GLOBAL_UNWEIGHTED_RMSE
)

print(
    "\nRelative improvement versus "
    "unweighted global POD:"
)

print(
    f"{relative_improvement:.4f}%"
)

print("\n" + "="*80)
print("SNAPSHOT GENERALIZATION")
print("="*80)

print(
    f"Improved snapshots: "
    f"{improved_count}/{nt}"
)

print(
    f"Mean snapshot improvement: "
    f"{np.mean(improvements):+.6f} pp"
)

print(
    f"Worst snapshot improvement: "
    f"{np.min(improvements):+.6f} pp"
)

print(
    f"Best snapshot improvement: "
    f"{np.max(improvements):+.6f} pp"
)

print("\n" + "="*80)
print("FROZEN TEST EVALUATION COMPLETE")
print("="*80)

print("Coefficients:", ncoeff)

print(
    f"Compression ratio: {compression:.4f}:1"
)

print("Additional coefficients: 0")

print(
    "Parameter optimization performed: NO"
)

print(
    f"Runtime: "
    f"{time.perf_counter()-START:.2f} seconds"
)

print(
    "Results saved to:",
    OUTPUT_DIR
)
