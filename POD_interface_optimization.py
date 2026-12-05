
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

TRAIN_FILE = Path("Challenge1.2_blk_train.h5")

VAL_FILE = None
VAL_INDICES = None

MODEL_FILE = Path(
    "output_pod_local_models/"
    "POD_local_16x64_r16.h5"
)

OUTPUT_DIR = Path(
    "output_pod_interface_optimization"
)

OUTPUT_DIR.mkdir(exist_ok=True)

BZ = 16
BX = 64
RANK = 6

DTYPE = np.float32

N_SWEEP_SNAPSHOTS = 8

ALPHAS = [0.25, 0.50, 0.75, 1.00]
WIDTHS = [1, 2, 4, 8]
TAPERS = ["linear", "cosine"]
DIRECTIONS = ["x", "xz"]
METHODS = ["zero_jump", "gradient_aware"]

N_FINALISTS = 8

# Maximum allowed relative increase in validation
# reconstruction error when selecting a correction.
RMSE_TOLERANCE = 0.0

START = time.perf_counter()

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25
})


# ============================================================
# 1. LOCATE VALIDATION DATA
# ============================================================

def locate_validation():

    if VAL_FILE is not None:

        path = Path(VAL_FILE)

        if not path.exists():
            raise FileNotFoundError(path)

        return path, VAL_INDICES

    candidates = [
        Path("Challenge1.2_blk_val.h5"),
        Path("Challenge1.2_blk_validation.h5"),
        Path("Challenge1.2_val.h5")
    ]

    for path in candidates:

        if path.exists():
            return path, VAL_INDICES

    if VAL_INDICES is not None:

        return TRAIN_FILE, VAL_INDICES

    with h5py.File(TRAIN_FILE, "r") as f:

        for key in [
            "val_indices",
            "validation_indices",
            "val_idx",
            "idx_val",
            "validation_idx"
        ]:

            if key in f:

                return (
                    TRAIN_FILE,
                    np.asarray(
                        f[key],
                        dtype=int
                    ).ravel()
                )

        print("Training file datasets:")

        f.visititems(
            lambda name, obj:
            print(name, obj.shape)
            if isinstance(obj, h5py.Dataset)
            else None
        )

    raise RuntimeError(
        "\nCould not identify validation snapshots.\n"
        "Set VAL_FILE or VAL_INDICES at the top "
        "of the script using the exact validation "
        "split from the earlier POD experiments.\n"
        "Do not substitute the test dataset."
    )


validation_path, validation_indices = (
    locate_validation()
)

with h5py.File(validation_path, "r") as f:

    ns, nz, ny, nx = f["U"].shape

    x = np.asarray(f["x"]).ravel()
    y = np.asarray(f["y"]).ravel()
    z = np.asarray(f["z"]).ravel()

    if validation_indices is None:

        validation_indices = np.arange(ns)

    validation_indices = np.unique(
        np.asarray(
            validation_indices,
            dtype=int
        )
    )

    assert validation_indices.min() >= 0
    assert validation_indices.max() < ns

    DNS = np.asarray(
        f["U"][validation_indices],
        dtype=DTYPE
    )

nval = len(DNS)

dy = np.diff(y).astype(np.float64)
dy = np.append(dy, dy[-1])

assert np.all(dy > 0)

weights = dy[None, None, :, None]

dx = float(np.mean(np.diff(x)))
dz = float(np.mean(np.diff(z)))

assert np.allclose(
    np.diff(x), dx, rtol=1e-3
)

assert np.allclose(
    np.diff(z), dz, rtol=1e-3
)

nblocks = (nz // BZ) * (nx // BX)
ncoeff = nblocks * RANK

compression = nz * ny * nx / ncoeff

print("=" * 80)
print("LOCAL POD INTERFACE OPTIMIZATION")
print("=" * 80)

print("Validation file:", validation_path)
print("Validation snapshots:", nval)
print("Validation indices:", validation_indices)
print("Grid:", (nz, ny, nx))
print("Blocks:", nblocks)
print("Modes per block:", RANK)
print("Coefficients:", ncoeff)
print("Compression ratio:", compression)


# ============================================================
# 2. ENCODE AND RECONSTRUCT VALIDATION DATA
# ============================================================

def reconstruct_validation():

    reconstructed = np.empty_like(DNS)

    coefficients = np.empty(
        (nval, nblocks, RANK),
        dtype=DTYPE
    )

    with h5py.File(MODEL_FILE, "r") as model:

        locations = model["block_locations"][:]

        assert len(locations) == nblocks

        coverage = np.zeros(
            (nz, nx),
            dtype=np.int32
        )

        for b, location in enumerate(locations):

            z0, z1, x0, x1 = map(
                int, location
            )

            assert z1 - z0 == BZ
            assert x1 - x0 == BX

            coverage[z0:z1, x0:x1] += 1

            mean = np.asarray(
                model["mean"][b],
                dtype=DTYPE
            ).reshape(-1)

            Phi = np.asarray(
                model["modes"][b, :RANK, :],
                dtype=DTYPE
            )

            local_weights = np.broadcast_to(
                dy[None, :, None],
                (BZ, ny, BX)
            ).reshape(-1).astype(DTYPE)

            original = DNS[
                :,
                z0:z1,
                :,
                x0:x1
            ].reshape(nval, -1)

            centered = original - mean

            # Weighted POD projection.
            a = (
                centered * local_weights
            ) @ Phi.T

            coefficients[:, b, :] = a

            rec = a @ Phi + mean

            reconstructed[
                :,
                z0:z1,
                :,
                x0:x1
            ] = rec.reshape(
                nval, BZ, ny, BX
            )

            if (
                (b+1) % 8 == 0
                or b+1 == nblocks
            ):

                print(
                    f"Validation reconstruction: "
                    f"{b+1}/{nblocks} blocks",
                    flush=True
                )

        assert np.all(coverage == 1)

    return reconstructed, coefficients


BASE, COEFFICIENTS = reconstruct_validation()


# ============================================================
# 3. RECONSTRUCTION ERROR
# ============================================================

def weighted_energy(field):

    return float(
        np.einsum(
            "tzyx,tzyx,y->",
            field,
            field,
            dy,
            dtype=np.float64,
            optimize=True
        )
    )


def weighted_rrmse(original, reconstructed):

    numerator = weighted_energy(
        reconstructed - original
    )

    denominator = weighted_energy(original)

    return np.sqrt(
        numerator / max(denominator, 1e-30)
    )


base_full_rmse = weighted_rrmse(
    DNS, BASE
)

print("\nBaseline validation RRMSE:")
print(f"{100*base_full_rmse:.6f}%")

# The previously verified validation result
# for this architecture was 26.670%.

EXPECTED_BASELINE = 26.670
BASELINE_TOLERANCE_PP = 0.05

if abs(
    100*base_full_rmse - EXPECTED_BASELINE
) > BASELINE_TOLERANCE_PP:

    raise RuntimeError(
        "\nBaseline verification failed.\n"
        f"Expected approximately "
        f"{EXPECTED_BASELINE:.3f}%.\n"
        f"Obtained "
        f"{100*base_full_rmse:.3f}%.\n"
        "Check validation indices, POD weights, "
        "and model basis normalization before "
        "continuing."
    )

print("Baseline verification: PASS")


# ============================================================
# 4. INTERFACE CORRECTION
# ============================================================

def taper_weights(width, taper):

    if width == 1:

        return np.ones(
            1, dtype=DTYPE
        )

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


def correct_axis(
    field,
    axis,
    block_size,
    alpha,
    width,
    taper,
    method
):

    if width > block_size // 2:

        raise ValueError(
            "Correction regions overlap."
        )

    if alpha == 0:

        return

    # Move the correction direction to the
    # last axis for consistent indexing.
    A = np.moveaxis(
        field, axis, -1
    )

    n = A.shape[-1]

    w = taper_weights(
        width, taper
    )

    for interface in range(
        block_size,
        n,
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

            # Estimate a physically plausible
            # interface increment from the
            # reconstructed neighboring gradients.

            left_gradient = (
                A[..., left]
                - A[..., left-1]
            )

            right_gradient = (
                A[..., right+1]
                - A[..., right]
            )

            target_jump = 0.5 * (
                left_gradient
                + right_gradient
            )

        else:

            raise ValueError(method)

        delta = (
            0.5 * alpha
            * (jump - target_jump)
        )

        for d in range(width):

            correction = delta * w[d]

            A[..., left-d] += correction
            A[..., right+d] -= correction


def apply_correction(
    reconstructed,
    alpha,
    width,
    taper,
    direction,
    method
):

    corrected = reconstructed.copy()

    if alpha == 0:

        return corrected

    if direction in ["x", "xz"]:

        correct_axis(
            corrected,
            axis=3,
            block_size=BX,
            alpha=alpha,
            width=width,
            taper=taper,
            method=method
        )

    if direction == "xz":

        correct_axis(
            corrected,
            axis=1,
            block_size=BZ,
            alpha=alpha,
            width=width,
            taper=taper,
            method=method
        )

    return corrected


# ============================================================
# 5. BOUNDARY METRICS
# ============================================================

def boundary_metrics(
    original,
    reconstructed,
    direction
):

    axis = 3 if direction == "x" else 1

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

    original_jump = np.diff(
        original, axis=axis
    )

    reconstructed_jump = np.diff(
        reconstructed, axis=axis
    )

    jump_error = (
        reconstructed_jump - original_jump
    )

    def rms(A):

        denominator = (
            A.shape[0]
            * A.shape[1]
            * A.shape[3]
            * dy.sum()
        )

        return np.sqrt(
            weighted_energy(A)
            / denominator
        )

    boundary_error = rms(
        np.take(
            jump_error,
            boundary_indices,
            axis=axis
        )
    )

    interior_error = rms(
        np.take(
            jump_error,
            interior_indices,
            axis=axis
        )
    )

    dns_jump = rms(
        np.take(
            original_jump,
            boundary_indices,
            axis=axis
        )
    )

    rec_jump = rms(
        np.take(
            reconstructed_jump,
            boundary_indices,
            axis=axis
        )
    )

    return {
        "boundary_error": boundary_error,
        "interior_error": interior_error,
        "amplification":
            boundary_error
            / max(interior_error, 1e-30),
        "jump_ratio":
            rec_jump
            / max(dns_jump, 1e-30)
    }


# ============================================================
# 6. DIRECTIONAL SPECTRA
# ============================================================

def directional_spectrum(
    field,
    direction
):

    if direction == "x":

        axis = 3
        n = nx
        spacing = dx
        window_shape = (1, 1, 1, nx)

    else:

        axis = 1
        n = nz
        spacing = dz
        window_shape = (1, nz, 1, 1)

    centered = field.astype(
        np.float64
    )

    centered -= np.mean(
        centered,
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

    multiplier = np.ones(
        n//2 + 1
    )

    if n % 2 == 0:

        multiplier[1:-1] = 2

    else:

        multiplier[1:] = 2

    if direction == "x":

        power *= multiplier[
            None, None, None, :
        ]

        spectrum = np.sum(
            power * weights,
            axis=(0, 1, 2)
        ) / (
            len(field)
            * nz
            * dy.sum()
        )

    else:

        power *= multiplier[
            None, :, None, None
        ]

        spectrum = np.sum(
            power * weights,
            axis=(0, 2, 3)
        ) / (
            len(field)
            * nx
            * dy.sum()
        )

    k = (
        2*np.pi
        * np.fft.rfftfreq(
            n, d=spacing
        )
    )

    return k[1:], spectrum[1:]


def spectrum_error(reference, prediction):

    return (
        np.sum(
            np.abs(prediction-reference)
        )
        / max(np.sum(reference), 1e-30)
    )


def excess_high_k_energy(
    reference,
    prediction
):

    # Highest 25% of resolved wavenumbers.
    start = int(
        0.75 * len(reference)
    )

    excess = np.maximum(
        prediction[start:]
        - reference[start:],
        0.0
    )

    # Normalize by total reference energy,
    # avoiding division by tiny spectral bins.
    return (
        np.sum(excess)
        / max(np.sum(reference), 1e-30)
    )


# ============================================================
# 7. PARAMETER SWEEP
# ============================================================

sample_idx = np.unique(
    np.linspace(
        0,
        nval-1,
        min(N_SWEEP_SNAPSHOTS, nval),
        dtype=int
    )
)

DNS_SWEEP = DNS[sample_idx]
BASE_SWEEP = BASE[sample_idx]

base_sweep_rmse = weighted_rrmse(
    DNS_SWEEP,
    BASE_SWEEP
)

print("\nSweep snapshots:", sample_idx)

print(
    "Sweep baseline RRMSE:",
    f"{100*base_sweep_rmse:.5f}%"
)

base_x = boundary_metrics(
    DNS_SWEEP,
    BASE_SWEEP,
    "x"
)

base_z = boundary_metrics(
    DNS_SWEEP,
    BASE_SWEEP,
    "z"
)

configs = [
    {
        "alpha": 0.0,
        "width": 1,
        "taper": "cosine",
        "direction": "x",
        "method": "zero_jump"
    }
]

for method in METHODS:

    for direction in DIRECTIONS:

        for taper in TAPERS:

            for width in WIDTHS:

                # Width 1 gives identical
                # linear and cosine corrections.
                if (
                    width == 1
                    and taper == "linear"
                ):

                    continue

                for alpha in ALPHAS:

                    configs.append({
                        "alpha": alpha,
                        "width": width,
                        "taper": taper,
                        "direction": direction,
                        "method": method
                    })

print(
    "\nTotal sweep configurations:",
    len(configs)
)

sweep_results = []

for i, config in enumerate(configs):

    t0 = time.perf_counter()

    corrected = apply_correction(
        BASE_SWEEP,
        **config
    )

    correction_ms = (
        1000
        * (time.perf_counter()-t0)
        / len(BASE_SWEEP)
    )

    rmse = weighted_rrmse(
        DNS_SWEEP,
        corrected
    )

    bx_metrics = boundary_metrics(
        DNS_SWEEP,
        corrected,
        "x"
    )

    bz_metrics = boundary_metrics(
        DNS_SWEEP,
        corrected,
        "z"
    )

    row = dict(config)

    row.update({
        "rrmse_pct": 100*rmse,
        "rmse_change_pp":
            100*(rmse-base_sweep_rmse),
        "x_boundary_error":
            bx_metrics["boundary_error"],
        "x_interior_error":
            bx_metrics["interior_error"],
        "x_amplification":
            bx_metrics["amplification"],
        "x_jump_ratio":
            bx_metrics["jump_ratio"],
        "z_boundary_error":
            bz_metrics["boundary_error"],
        "z_interior_error":
            bz_metrics["interior_error"],
        "z_amplification":
            bz_metrics["amplification"],
        "z_jump_ratio":
            bz_metrics["jump_ratio"],
        "correction_ms": correction_ms
    })

    sweep_results.append(row)

    if (
        (i+1) % 10 == 0
        or i+1 == len(configs)
    ):

        print(
            f"{i+1:3d}/{len(configs)} | "
            f"RMSE={100*rmse:.4f}% | "
            f"X amp="
            f"{bx_metrics['amplification']:.3f}",
            flush=True
        )

    del corrected


# ============================================================
# 8. SELECT FINALISTS
# ============================================================

# Select candidates using only validation
# reconstruction and boundary metrics.

corrected_rows = [
    r for r in sweep_results
    if r["alpha"] > 0
]

eligible = [
    r for r in corrected_rows
    if r["rrmse_pct"]
    <= 100*base_sweep_rmse
    * (1+RMSE_TOLERANCE)
]

# Prioritize absolute boundary jump error,
# not amplification alone. Amplification
# can decrease if interior errors increase.

by_boundary = sorted(
    eligible,
    key=lambda r: (
        r["x_boundary_error"],
        r["rrmse_pct"]
    )
)

by_accuracy = sorted(
    corrected_rows,
    key=lambda r: r["rrmse_pct"]
)

finalists = [sweep_results[0]]

for row in (
    by_boundary[:N_FINALISTS]
    + by_accuracy[:N_FINALISTS]
):

    if row not in finalists:

        finalists.append(row)

print(
    "\nEligible sweep corrections:",
    len(eligible)
)

print(
    "Full validation finalists:",
    len(finalists)
)


# ============================================================
# 9. FULL VALIDATION EVALUATION
# ============================================================

kx, dns_sx = directional_spectrum(
    DNS_SWEEP, "x"
)

kz, dns_sz = directional_spectrum(
    DNS_SWEEP, "z"
)

full_results = []

config_keys = [
    "alpha",
    "width",
    "taper",
    "direction",
    "method"
]

for i, row in enumerate(finalists):

    config = {
        k: row[k]
        for k in config_keys
    }

    corrected = apply_correction(
        BASE,
        **config
    )

    rmse = weighted_rrmse(
        DNS, corrected
    )

    mx = boundary_metrics(
        DNS, corrected, "x"
    )

    mz = boundary_metrics(
        DNS, corrected, "z"
    )

    _, sx = directional_spectrum(
        corrected[sample_idx], "x"
    )

    _, sz = directional_spectrum(
        corrected[sample_idx], "z"
    )

    # Repeat correction timing on individual
    # snapshots, excluding metric evaluation.

    timings = []

    for j in range(15):

        snapshot = BASE[
            j % nval:j % nval + 1
        ]

        t0 = time.perf_counter()

        temp = apply_correction(
            snapshot,
            **config
        )

        timings.append(
            1000*(time.perf_counter()-t0)
        )

        del temp

    result = dict(config)

    result.update({
        "rrmse_pct": 100*rmse,
        "rmse_change_pp":
            100*(rmse-base_full_rmse),
        "x_boundary_error":
            mx["boundary_error"],
        "x_interior_error":
            mx["interior_error"],
        "x_amplification":
            mx["amplification"],
        "x_jump_ratio":
            mx["jump_ratio"],
        "z_boundary_error":
            mz["boundary_error"],
        "z_interior_error":
            mz["interior_error"],
        "z_amplification":
            mz["amplification"],
        "z_jump_ratio":
            mz["jump_ratio"],
        "spectral_error_x":
            spectrum_error(dns_sx, sx),
        "spectral_error_z":
            spectrum_error(dns_sz, sz),
        "excess_high_k_x":
            excess_high_k_energy(
                dns_sx, sx
            ),
        "excess_high_k_z":
            excess_high_k_energy(
                dns_sz, sz
            ),
        "energy_ratio":
            weighted_energy(corrected)
            / weighted_energy(DNS),
        "correction_ms":
            float(np.median(timings)),
        "correction_std_ms":
            float(np.std(timings))
    })

    full_results.append(result)

    print(
        f"Finalist {i+1}/{len(finalists)} | "
        f"{config['method']} | "
        f"a={config['alpha']:.2f} | "
        f"h={config['width']} | "
        f"RMSE={100*rmse:.5f}% | "
        f"X amp={mx['amplification']:.3f}",
        flush=True
    )

    del corrected


# ============================================================
# 10. FINAL MODEL SELECTION
# ============================================================

baseline = full_results[0]

eligible_full = [
    r for r in full_results[1:]
    if (
        r["rrmse_pct"]
        <= baseline["rrmse_pct"]
        * (1+RMSE_TOLERANCE)
        and r["x_boundary_error"]
        < baseline["x_boundary_error"]
        and r["excess_high_k_x"]
        <= baseline["excess_high_k_x"]
        and r["z_boundary_error"]
        <= baseline["z_boundary_error"]
        * 1.05
    )
]

if eligible_full:

    best = min(
        eligible_full,
        key=lambda r: (
            r["x_boundary_error"],
            r["rrmse_pct"]
        )
    )

    decision = "ACCEPT CORRECTION"

else:

    best = baseline

    decision = "RETAIN ORIGINAL POD"

best_config = {
    k: best[k]
    for k in config_keys
}

BEST = apply_correction(
    BASE,
    **best_config
)

print("\n" + "="*80)
print("FINAL MODEL SELECTION")
print("="*80)

print(decision)

for key, value in best_config.items():

    print(f"{key}: {value}")


# ============================================================
# 11. SAVE RESULTS
# ============================================================

def save_csv(filename, rows):

    with open(
        OUTPUT_DIR / filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "interface_parameter_sweep.csv",
    sweep_results
)

save_csv(
    "interface_full_validation.csv",
    full_results
)

save_csv(
    "selected_interface_configuration.csv",
    [best]
)

with h5py.File(
    OUTPUT_DIR / "selected_correction.h5",
    "w"
) as f:

    for key, value in best_config.items():

        f.attrs[key] = value

    f.attrs["block_z"] = BZ
    f.attrs["block_x"] = BX
    f.attrs["rank"] = RANK
    f.attrs["coefficients"] = ncoeff
    f.attrs["compression_ratio"] = compression
    f.attrs["selection_decision"] = decision


# ============================================================
# 12. PARAMETER SWEEP VISUALIZATION
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

colors = {
    "zero_jump": "tab:blue",
    "gradient_aware": "tab:orange"
}

for method in METHODS:

    rows = [
        r for r in corrected_rows
        if r["method"] == method
    ]

    axes[0].scatter(
        [r["rrmse_pct"] for r in rows],
        [r["x_amplification"] for r in rows],
        s=22,
        alpha=0.6,
        color=colors[method],
        label=method
    )

    axes[1].scatter(
        [r["rrmse_pct"] for r in rows],
        [r["x_boundary_error"] for r in rows],
        s=22,
        alpha=0.6,
        color=colors[method],
        label=method
    )

for ax in axes:

    ax.axvline(
        100*base_sweep_rmse,
        color="black",
        linestyle="--",
        label="Baseline RRMSE"
    )

    ax.set_xlabel(
        "Validation RRMSE (%)"
    )

axes[0].axhline(
    base_x["amplification"],
    color="gray",
    linestyle=":"
)

axes[1].axhline(
    base_x["boundary_error"],
    color="gray",
    linestyle=":"
)

axes[0].set_ylabel(
    "Streamwise boundary amplification"
)

axes[1].set_ylabel(
    "Streamwise boundary jump-error RMS"
)

axes[0].set_title(
    "(a) Relative interface error"
)

axes[1].set_title(
    "(b) Absolute interface error"
)

axes[0].legend()

fig.suptitle(
    "Interface Correction Parameter Sweep"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "parameter_sweep.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 13. CORRECTED SPECTRAL COMPARISON
# ============================================================

_, base_sx = directional_spectrum(
    BASE_SWEEP, "x"
)

_, base_sz = directional_spectrum(
    BASE_SWEEP, "z"
)

_, best_sx = directional_spectrum(
    BEST[sample_idx], "x"
)

_, best_sz = directional_spectrum(
    BEST[sample_idx], "z"
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

for c, (
    k,
    dns_s,
    base_s,
    best_s,
    direction
) in enumerate([
    (
        kx,
        dns_sx,
        base_sx,
        best_sx,
        "Streamwise"
    ),
    (
        kz,
        dns_sz,
        base_sz,
        best_sz,
        "Spanwise"
    )
]):

    axes[0, c].loglog(
        k, dns_s,
        "k--",
        linewidth=2,
        label="DNS"
    )

    axes[0, c].loglog(
        k, base_s,
        label="Original local POD"
    )

    axes[0, c].loglog(
        k, best_s,
        label="Selected decoder"
    )

    # Mask bins where DNS energy is
    # less than 1e-8 of its peak.
    mask = (
        dns_s
        > 1e-8*np.max(dns_s)
    )

    axes[1, c].loglog(
        k[mask],
        base_s[mask]/dns_s[mask],
        label="Original local POD"
    )

    axes[1, c].loglog(
        k[mask],
        best_s[mask]/dns_s[mask],
        label="Selected decoder"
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
        f"{direction} spectral energy ratio"
    )

    for ax in axes[:, c]:

        ax.set_xlabel(
            "Angular wavenumber"
        )

    axes[0, c].set_ylabel(
        "Energy per Fourier mode"
    )

    axes[1, c].set_ylabel(
        "Reconstructed / DNS energy"
    )

axes[0, 0].legend()

fig.suptitle(
    "Effect of Interface Correction on "
    "Spatial Spectral Preservation"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "corrected_spectra.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 14. PHYSICAL FLOW COMPARISON
# ============================================================

j = int(0.40*(ny-1))

original = DNS[0, :, j, :]
uncorrected = BASE[0, :, j, :]
corrected = BEST[0, :, j, :]

extent = [
    x.min(), x.max(),
    z.min(), z.max()
]

vmax = max(
    np.percentile(
        np.abs(original), 99
    ),
    1e-12
)

rmax = max(
    np.percentile(
        np.abs(original-uncorrected), 99
    ),
    np.percentile(
        np.abs(original-corrected), 99
    ),
    1e-12
)

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10),
    constrained_layout=True
)

for c, (field, label) in enumerate([
    (original, "Original DNS"),
    (uncorrected, "Original local POD"),
    (corrected, "Selected decoder")
]):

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

        for boundary in range(
            BX, nx, BX
        ):

            location = 0.5 * (
                x[boundary-1]
                + x[boundary]
            )

            for ax in axes[:, c]:

                ax.axvline(
                    location,
                    color="black",
                    linestyle="--",
                    linewidth=0.6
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
    "Interface Correction at Identical "
    "Compression Ratio"
)

fig.savefig(
    OUTPUT_DIR / "corrected_flow.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 15. STREAMWISE INTERFACE PROFILE
# ============================================================

# Select a representative line containing
# the largest original reconstructed jump.

interface = BX

jumps = np.abs(
    uncorrected[:, interface]
    - uncorrected[:, interface-1]
)

z_index = int(np.argmax(jumps))

left = max(
    0, interface-12
)

right = min(
    nx, interface+12
)

fig, ax = plt.subplots(
    figsize=(11, 5)
)

ax.plot(
    x[left:right],
    original[z_index, left:right],
    "k--",
    linewidth=2,
    label="DNS"
)

ax.plot(
    x[left:right],
    uncorrected[z_index, left:right],
    "o-",
    markersize=3,
    label="Original local POD"
)

ax.plot(
    x[left:right],
    corrected[z_index, left:right],
    "o-",
    markersize=3,
    label="Selected decoder"
)

ax.axvline(
    0.5*(
        x[interface-1]
        + x[interface]
    ),
    color="gray",
    linestyle=":"
)

ax.set_xlabel(
    "Streamwise coordinate x"
)

ax.set_ylabel(
    "Streamwise velocity"
)

ax.set_title(
    "Representative Streamwise Interface"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "interface_profile.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 16. FINAL PERFORMANCE SUMMARY
# ============================================================

print("\n" + "="*110)
print("FULL VALIDATION FINALISTS")
print("="*110)

print(
    f"{'Method':16s} | "
    f"{'Alpha':>5s} | "
    f"{'Width':>5s} | "
    f"{'Taper':>6s} | "
    f"{'Dir':>3s} | "
    f"{'RMSE %':>8s} | "
    f"{'X amp':>7s} | "
    f"{'X error':>9s} | "
    f"{'Spec X':>8s} | "
    f"{'Time ms':>8s}"
)

for r in sorted(
    full_results,
    key=lambda r: r["rrmse_pct"]
):

    print(
        f"{r['method']:16s} | "
        f"{r['alpha']:5.2f} | "
        f"{r['width']:5d} | "
        f"{r['taper']:6s} | "
        f"{r['direction']:>3s} | "
        f"{r['rrmse_pct']:8.4f} | "
        f"{r['x_amplification']:7.3f} | "
        f"{r['x_boundary_error']:9.6f} | "
        f"{r['spectral_error_x']:8.5f} | "
        f"{r['correction_ms']:8.3f}"
    )

print("\n" + "="*90)
print("BASELINE VS SELECTED INTERFACE CORRECTION")
print("="*90)

metrics = [
    ("Validation RRMSE (%)", "rrmse_pct"),
    ("Streamwise boundary error", "x_boundary_error"),
    ("Streamwise interior error", "x_interior_error"),
    ("Streamwise amplification", "x_amplification"),
    ("Streamwise jump ratio", "x_jump_ratio"),
    ("Spanwise boundary error", "z_boundary_error"),
    ("Spanwise amplification", "z_amplification"),
    ("Spanwise jump ratio", "z_jump_ratio"),
    ("Streamwise spectral error", "spectral_error_x"),
    ("Spanwise spectral error", "spectral_error_z"),
    ("Excess high-k energy X", "excess_high_k_x"),
    ("Excess high-k energy Z", "excess_high_k_z"),
    ("Integrated energy ratio", "energy_ratio"),
    ("Correction time (ms)", "correction_ms")
]

print(
    f"{'Metric':32s} | "
    f"{'Baseline':>13s} | "
    f"{'Selected':>13s} | "
    f"{'Change %':>10s}"
)

for label, key in metrics:

    old = baseline[key]
    new = best[key]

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

print("\nDecision:", decision)

print(
    "Selected configuration:",
    best_config
)

print("Coefficients:", ncoeff)
print("Compression ratio:", compression)

print(
    "Additional compressed coefficients: 0"
)

print("\n" + "="*80)
print("INTERFACE OPTIMIZATION COMPLETE")
print("="*80)

print(
    f"Runtime: "
    f"{time.perf_counter()-START:.2f} seconds"
)

print(
    "Results saved to:",
    OUTPUT_DIR
)
