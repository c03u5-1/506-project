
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

TEST_FILE = "Challenge1.2_blk_test.h5"

GLOBAL_DIR = Path("output_pod_official")
LOCAL_DIR = Path("output_pod_local_models")
EVAL_DIR = Path("output_pod_local_evaluation")

OUTPUT_DIR = Path("output_pod_physical_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

DTYPE = np.float32

N_ANALYSIS_SNAPSHOTS = 5
GLOBAL_CHUNK_Z = 4
GLOBAL_RANK = 384

# Block Z, Block X, stored modes, evaluated modes
LOCAL_CONFIGS = [
    (16, 64, 16, 6),
    (8, 32, 128, 16),
    (8, 8, 256, 64),
    (8, 8, 256, 256)
]

START = time.perf_counter()

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.fontsize": 9
})

# ============================================================
# 1. LOAD TEST DATA
# ============================================================

with h5py.File(TEST_FILE, "r") as f:

    ns, nz, ny, nx = f["U"].shape

    x = np.asarray(f["x"]).ravel()
    y = np.asarray(f["y"]).ravel()
    z = np.asarray(f["z"]).ravel()

    sample_idx = np.unique(
        np.linspace(
            0,
            ns - 1,
            N_ANALYSIS_SNAPSHOTS,
            dtype=int
        )
    )

    DNS = np.asarray(
        f["U"][sample_idx],
        dtype=DTYPE
    )

n_samples = len(sample_idx)
n_space = nx * ny * nz

dy = np.diff(y).astype(np.float64)
dy = np.append(dy, dy[-1])

assert len(dy) == ny
assert np.all(dy > 0)

weights = dy[None, None, :, None]

dx = float(np.mean(np.diff(x)))
dz = float(np.mean(np.diff(z)))

assert dx > 0
assert dz > 0

if not np.allclose(
    np.diff(x), dx, rtol=1e-3
):
    raise ValueError(
        "Nonuniform x grid: FFT analysis requires "
        "resampling or another spectral method."
    )

if not np.allclose(
    np.diff(z), dz, rtol=1e-3
):
    raise ValueError(
        "Nonuniform z grid: FFT analysis requires "
        "resampling or another spectral method."
    )

print("=" * 80)
print("POD PHYSICAL ANALYSIS")
print("=" * 80)

print("Test snapshots:", ns)
print("Analysis snapshots:", sample_idx)
print("Grid:", (nz, ny, nx))
print("DNS memory:", DNS.nbytes / 1024**2, "MiB")

# ============================================================
# 2. GLOBAL POD RECONSTRUCTION
# ============================================================

def reconstruct_global(weighted):

    filename = (
        "weighted_model.h5"
        if weighted
        else "unweighted_model.h5"
    )

    path = GLOBAL_DIR / filename

    reconstructed = np.empty_like(DNS)

    with h5py.File(path, "r") as model:

        assert model["modes"].shape[-1] >= GLOBAL_RANK

        coefficients = np.asarray(
            model["test_coefficients"][
                sample_idx,
                :GLOBAL_RANK
            ],
            dtype=DTYPE
        )

        for z0 in range(0, nz, GLOBAL_CHUNK_Z):

            z1 = min(
                z0 + GLOBAL_CHUNK_Z,
                nz
            )

            Phi = np.asarray(
                model["modes"][
                    z0:z1,
                    :,
                    :,
                    :GLOBAL_RANK
                ],
                dtype=DTYPE
            ).reshape(-1, GLOBAL_RANK)

            mean = np.asarray(
                model["mean"][z0:z1],
                dtype=DTYPE
            ).reshape(-1)

            block = coefficients @ Phi.T + mean

            reconstructed[:, z0:z1] = block.reshape(
                n_samples,
                z1-z0,
                ny,
                nx
            )

            if z1 % 64 == 0 or z1 == nz:

                print(
                    f"Global reconstruction: "
                    f"{z1}/{nz} planes",
                    flush=True
                )

    return reconstructed


# ============================================================
# 3. LOCAL POD RECONSTRUCTION
# ============================================================

def reconstruct_local(bz, bx, stored_rank, rank):

    model_path = LOCAL_DIR / (
        f"POD_local_{bz}x{bx}_r{stored_rank}.h5"
    )

    coefficient_path = EVAL_DIR / (
        f"coefficients_{bz}x{bx}_r{rank}.h5"
    )

    reconstructed = np.empty_like(DNS)

    with (
        h5py.File(model_path, "r") as model,
        h5py.File(coefficient_path, "r") as compressed
    ):

        locations = model["block_locations"][:]

        assert np.array_equal(
            locations,
            compressed["block_locations"][:]
        )

        coefficients = np.asarray(
            compressed["coefficients"][sample_idx],
            dtype=DTYPE
        )

        nblocks = len(locations)

        assert coefficients.shape == (
            n_samples,
            nblocks,
            rank
        )

        coverage = np.zeros(
            (nz, nx),
            dtype=np.int32
        )

        for b, location in enumerate(locations):

            z0, z1, x0, x1 = map(
                int, location
            )

            assert z1-z0 == bz
            assert x1-x0 == bx

            coverage[z0:z1, x0:x1] += 1

            mean = np.asarray(
                model["mean"][b],
                dtype=DTYPE
            ).reshape(-1)

            Phi = np.asarray(
                model["modes"][b, :rank, :],
                dtype=DTYPE
            )

            a = coefficients[:, b, :]

            block = a @ Phi + mean

            reconstructed[
                :,
                z0:z1,
                :,
                x0:x1
            ] = block.reshape(
                n_samples,
                bz,
                ny,
                bx
            )

            if (
                (b+1) % max(1, nblocks//5) == 0
                or b+1 == nblocks
            ):

                print(
                    f"Local {bz}x{bx}, r={rank}: "
                    f"{b+1}/{nblocks} blocks",
                    flush=True
                )

        assert np.all(coverage == 1)

    return reconstructed


# ============================================================
# 4. PHYSICAL METRICS
# ============================================================

def weighted_rrmse(original, reconstructed):

    error = (
        reconstructed.astype(np.float64)
        - original.astype(np.float64)
    )

    numerator = np.sum(
        error**2 * weights
    )

    denominator = np.sum(
        original.astype(np.float64)**2 * weights
    )

    return np.sqrt(numerator / denominator)


def wall_normal_profiles(original, reconstructed):

    original64 = original.astype(np.float64)

    reconstructed64 = reconstructed.astype(
        np.float64
    )

    residual = reconstructed64 - original64

    # Average over snapshots, z, and x.
    axes = (0, 1, 3)

    dns_rms = np.sqrt(
        np.mean(original64**2, axis=axes)
    )

    reconstructed_rms = np.sqrt(
        np.mean(reconstructed64**2, axis=axes)
    )

    residual_rms = np.sqrt(
        np.mean(residual**2, axis=axes)
    )

    relative_error = np.divide(
        residual_rms,
        dns_rms,
        out=np.full_like(dns_rms, np.nan),
        where=dns_rms > 1e-12
    )

    energy_ratio = np.divide(
        reconstructed_rms**2,
        dns_rms**2,
        out=np.full_like(dns_rms, np.nan),
        where=dns_rms > 1e-12
    )

    return {
        "dns_rms": dns_rms,
        "reconstructed_rms": reconstructed_rms,
        "residual_rms": residual_rms,
        "relative_error": relative_error,
        "energy_ratio": energy_ratio
    }


def spatial_correlation(original, reconstructed):

    A = original.astype(np.float64)
    B = reconstructed.astype(np.float64)

    # Weighted spatial means.
    weight_sum = (
        n_samples * nz * nx * dy.sum()
    )

    mean_A = np.sum(A * weights) / weight_sum
    mean_B = np.sum(B * weights) / weight_sum

    A -= mean_A
    B -= mean_B

    numerator = np.sum(
        A * B * weights
    )

    denominator = np.sqrt(
        np.sum(A**2 * weights)
        * np.sum(B**2 * weights)
    )

    return numerator / max(
        denominator, 1e-30
    )


# ============================================================
# 5. STREAMWISE AND SPANWISE ENERGY SPECTRA
# ============================================================

def directional_spectrum(field, direction):

    """
    One-sided spatial energy spectrum.

    Averages over the other homogeneous sampling
    direction, wall-normal locations, and snapshots.

    Uses wall-normal quadrature weights.

    The directional mean is removed before applying
    the FFT. A Hann window reduces edge leakage.
    """

    if direction == "x":

        axis = 3
        n = nx
        spacing = dx

        window_shape = (1, 1, 1, nx)

    elif direction == "z":

        axis = 1
        n = nz
        spacing = dz

        window_shape = (1, nz, 1, 1)

    else:

        raise ValueError(direction)

    centered = field.astype(np.float64)

    centered -= np.mean(
        centered,
        axis=axis,
        keepdims=True
    )

    window = np.hanning(n)

    window_power = np.mean(window**2)

    centered *= window.reshape(window_shape)

    transform = np.fft.rfft(
        centered,
        axis=axis
    )

    power = (
        np.abs(transform)**2
        / (n**2 * window_power)
    )

    # One-sided spectrum correction.
    multiplier = np.ones(n//2 + 1)

    if n % 2 == 0:
        multiplier[1:-1] = 2
    else:
        multiplier[1:] = 2

    power *= multiplier.reshape(
        (1, 1, 1, -1)
        if direction == "x"
        else (1, -1, 1, 1)
    )

    if direction == "x":

        spectrum = np.sum(
            power * weights,
            axis=(0, 1, 2)
        ) / (
            n_samples * nz * dy.sum()
        )

    else:

        spectrum = np.sum(
            power * weights,
            axis=(0, 2, 3)
        ) / (
            n_samples * nx * dy.sum()
        )

    k = (
        2 * np.pi
        * np.fft.rfftfreq(n, d=spacing)
    )

    return k[1:], spectrum[1:]


def spectrum_error(reference, prediction):

    return (
        np.sum(np.abs(prediction-reference))
        / max(np.sum(reference), 1e-30)
    )


kx, dns_spectrum_x = directional_spectrum(
    DNS, "x"
)

kz, dns_spectrum_z = directional_spectrum(
    DNS, "z"
)

# ============================================================
# 6. BLOCK BOUNDARY DISCONTINUITIES
# ============================================================

def boundary_metrics(
    original,
    reconstructed,
    block_size,
    direction
):

    """
    Compares reconstruction jump errors at artificial
    block boundaries against jump errors elsewhere.

    The original DNS jump is subtracted so genuine
    physical velocity gradients are not automatically
    classified as reconstruction artifacts.
    """

    axis = 3 if direction == "x" else 1

    n = nx if direction == "x" else nz

    original_jump = np.diff(
        original.astype(np.float64),
        axis=axis
    )

    reconstructed_jump = np.diff(
        reconstructed.astype(np.float64),
        axis=axis
    )

    jump_error = (
        reconstructed_jump - original_jump
    )

    boundary_indices = np.arange(
        block_size-1,
        n-1,
        block_size
    )

    if len(boundary_indices) == 0:

        return None

    interior_indices = np.setdiff1d(
        np.arange(n-1),
        boundary_indices
    )

    def select(A, indices):

        return np.take(
            A,
            indices,
            axis=axis
        )

    def weighted_rms(A):

        count = (
            A.shape[0]
            * A.shape[1]
            * A.shape[3]
            * dy.sum()
        )

        return np.sqrt(
            np.sum(A**2 * weights) / count
        )

    boundary_error = weighted_rms(
        select(jump_error, boundary_indices)
    )

    interior_error = weighted_rms(
        select(jump_error, interior_indices)
    )

    dns_boundary_jump = weighted_rms(
        select(original_jump, boundary_indices)
    )

    reconstructed_boundary_jump = weighted_rms(
        select(
            reconstructed_jump,
            boundary_indices
        )
    )

    return {
        "direction": direction,
        "block_size": block_size,
        "boundary_count": len(boundary_indices),
        "boundary_jump_error_rms": boundary_error,
        "interior_jump_error_rms": interior_error,
        "boundary_amplification":
            boundary_error
            / max(interior_error, 1e-30),
        "dns_boundary_jump_rms": dns_boundary_jump,
        "reconstructed_boundary_jump_rms":
            reconstructed_boundary_jump,
        "reconstructed_to_dns_jump_ratio":
            reconstructed_boundary_jump
            / max(dns_boundary_jump, 1e-30)
    }


# ============================================================
# 7. ANALYZE EACH RECONSTRUCTION
# ============================================================

results = []
profiles = {}
spectra = {}
boundary_results = []

# Store only representative slices for visualization.
flow_slices = {}

# Near-wall, middle, and outer sampling locations.
Y_INDICES = [
    int(0.15 * (ny-1)),
    int(0.40 * (ny-1)),
    int(0.75 * (ny-1))
]

dns_energy = np.sum(
    DNS.astype(np.float64)**2 * weights
)

def analyze(
    label,
    reconstructed,
    coefficients,
    bz=None,
    bx=None
):

    print("\n" + "-" * 70)
    print(label)
    print("-" * 70)

    rmse = weighted_rrmse(
        DNS, reconstructed
    )

    correlation = spatial_correlation(
        DNS, reconstructed
    )

    profile = wall_normal_profiles(
        DNS, reconstructed
    )

    profiles[label] = profile

    _, sx = directional_spectrum(
        reconstructed, "x"
    )

    _, sz = directional_spectrum(
        reconstructed, "z"
    )

    spectra[label] = (sx, sz)

    reconstructed_energy = np.sum(
        reconstructed.astype(np.float64)**2
        * weights
    )

    energy_ratio = (
        reconstructed_energy / dns_energy
    )

    row = {
        "method": label,
        "coefficients": coefficients,
        "compression_ratio": n_space/coefficients,
        "rrmse_pct": 100*rmse,
        "spatial_correlation": correlation,
        "energy_ratio": energy_ratio,
        "streamwise_spectrum_error":
            spectrum_error(dns_spectrum_x, sx),
        "spanwise_spectrum_error":
            spectrum_error(dns_spectrum_z, sz)
    }

    results.append(row)

    flow_slices[label] = np.stack([
        reconstructed[0, :, j, :]
        for j in Y_INDICES
    ])

    # For global models, evaluate the same artificial
    # interface locations as the flagship local model.
    test_bz = 16 if bz is None else bz
    test_bx = 64 if bx is None else bx

    for direction, size in [
        ("x", test_bx),
        ("z", test_bz)
    ]:

        boundary = boundary_metrics(
            DNS,
            reconstructed,
            size,
            direction
        )

        if boundary is not None:

            boundary["method"] = label

            boundary_results.append(boundary)

            print(
                f"{direction}-boundary amplification: "
                f"{boundary['boundary_amplification']:.4f}"
            )

    print(f"Sampled RRMSE: {100*rmse:.4f}%")

    print(
        f"Spatial correlation: {correlation:.6f}"
    )

    print(
        f"Reconstructed/DNS energy: "
        f"{energy_ratio:.6f}"
    )

    print(
        f"Streamwise spectral error: "
        f"{row['streamwise_spectrum_error']:.6f}"
    )

    print(
        f"Spanwise spectral error: "
        f"{row['spanwise_spectrum_error']:.6f}"
    )


# ============================================================
# 8. RUN ANALYSIS
# ============================================================

GLOBAL_UNWEIGHTED = "Global unweighted, K=384"
GLOBAL_WEIGHTED = "Global weighted, K=384"
FLAGSHIP = "Local 16x64, r=6"

for weighted, label in [
    (False, GLOBAL_UNWEIGHTED),
    (True, GLOBAL_WEIGHTED)
]:

    reconstructed = reconstruct_global(weighted)

    analyze(
        label,
        reconstructed,
        GLOBAL_RANK
    )

    del reconstructed

for bz, bx, stored_rank, rank in LOCAL_CONFIGS:

    label = f"Local {bz}x{bx}, r={rank}"

    reconstructed = reconstruct_local(
        bz, bx, stored_rank, rank
    )

    coefficients = (
        (nz//bz) * (nx//bx) * rank
    )

    analyze(
        label,
        reconstructed,
        coefficients,
        bz=bz,
        bx=bx
    )

    del reconstructed


# ============================================================
# 9. SAVE NUMERICAL RESULTS
# ============================================================

def save_csv(filename, rows):

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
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
    "physical_metrics.csv",
    results
)

save_csv(
    "boundary_metrics.csv",
    boundary_results
)

profile_rows = []

for label, profile in profiles.items():

    for j in range(ny):

        profile_rows.append({
            "method": label,
            "y": y[j],
            "dns_rms": profile["dns_rms"][j],
            "reconstructed_rms":
                profile["reconstructed_rms"][j],
            "residual_rms":
                profile["residual_rms"][j],
            "relative_error":
                profile["relative_error"][j],
            "energy_ratio":
                profile["energy_ratio"][j]
        })

save_csv(
    "wall_normal_profiles.csv",
    profile_rows
)

with h5py.File(
    OUTPUT_DIR / "physical_analysis_data.h5",
    "w"
) as f:

    f.create_dataset(
        "sample_indices",
        data=sample_idx
    )

    f.create_dataset("x", data=x)
    f.create_dataset("y", data=y)
    f.create_dataset("z", data=z)

    f.create_dataset("kx", data=kx)
    f.create_dataset("kz", data=kz)

    f.create_dataset(
        "dns_spectrum_x",
        data=dns_spectrum_x
    )

    f.create_dataset(
        "dns_spectrum_z",
        data=dns_spectrum_z
    )

    for i, label in enumerate(spectra):

        group = f.create_group(
            f"method_{i}"
        )

        group.attrs["label"] = label

        group.create_dataset(
            "spectrum_x",
            data=spectra[label][0]
        )

        group.create_dataset(
            "spectrum_z",
            data=spectra[label][1]
        )


# ============================================================
# 10. WALL-NORMAL PROFILES
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 6)
)

dns_profile = next(
    iter(profiles.values())
)["dns_rms"]

axes[0].plot(
    dns_profile,
    y,
    "k--",
    linewidth=2,
    label="DNS"
)

for label, profile in profiles.items():

    axes[0].plot(
        profile["reconstructed_rms"],
        y,
        label=label
    )

    axes[1].plot(
        100*profile["relative_error"],
        y,
        label=label
    )

    axes[2].plot(
        profile["energy_ratio"],
        y,
        label=label
    )

axes[0].set_xlabel(
    "Streamwise fluctuation RMS"
)

axes[1].set_xlabel(
    "Local relative reconstruction error (%)"
)

axes[2].set_xlabel(
    "Reconstructed / DNS fluctuation energy"
)

axes[2].axvline(
    1,
    color="black",
    linestyle="--"
)

for ax in axes:

    ax.set_ylabel(
        "Wall-normal coordinate y"
    )

axes[0].set_title(
    "(a) RMS velocity profile"
)

axes[1].set_title(
    "(b) Wall-normal error distribution"
)

axes[2].set_title(
    "(c) Energy preservation"
)

axes[0].legend()

fig.suptitle(
    "Physical Preservation Across the Boundary Layer"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "wall_normal_analysis.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 11. ENERGY SPECTRA
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

axes[0, 0].loglog(
    kx,
    dns_spectrum_x,
    "k--",
    linewidth=2,
    label="DNS"
)

axes[0, 1].loglog(
    kz,
    dns_spectrum_z,
    "k--",
    linewidth=2,
    label="DNS"
)

for label, (sx, sz) in spectra.items():

    axes[0, 0].loglog(
        kx, sx, label=label
    )

    axes[0, 1].loglog(
        kz, sz, label=label
    )

    ratio_x = np.divide(
        sx,
        dns_spectrum_x,
        out=np.full_like(sx, np.nan),
        where=dns_spectrum_x > 1e-30
    )

    ratio_z = np.divide(
        sz,
        dns_spectrum_z,
        out=np.full_like(sz, np.nan),
        where=dns_spectrum_z > 1e-30
    )

    axes[1, 0].semilogx(
        kx, ratio_x, label=label
    )

    axes[1, 1].semilogx(
        kz, ratio_z, label=label
    )

axes[0, 0].set_title(
    "(a) Streamwise energy spectrum"
)

axes[0, 1].set_title(
    "(b) Spanwise energy spectrum"
)

axes[1, 0].set_title(
    "(c) Streamwise spectral energy retention"
)

axes[1, 1].set_title(
    "(d) Spanwise spectral energy retention"
)

for ax in axes[:, 0]:

    ax.set_xlabel(
        "Streamwise angular wavenumber"
    )

for ax in axes[:, 1]:

    ax.set_xlabel(
        "Spanwise angular wavenumber"
    )

for ax in axes[0]:

    ax.set_ylabel(
        "Energy per Fourier mode"
    )

for ax in axes[1]:

    ax.set_ylabel(
        "Reconstructed / DNS spectral energy"
    )

    ax.axhline(
        1,
        color="black",
        linestyle="--"
    )

axes[0, 0].legend()

fig.suptitle(
    "Spatial Spectral Preservation"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "energy_spectra.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 12. MATCHED-COMPRESSION FLOW VISUALIZATION
# ============================================================

comparison = [
    GLOBAL_UNWEIGHTED,
    GLOBAL_WEIGHTED,
    FLAGSHIP
]

extent = [
    x.min(), x.max(),
    z.min(), z.max()
]

for p, j in enumerate(Y_INDICES):

    original = DNS[0, :, j, :]

    vmax = max(
        np.percentile(
            np.abs(original), 99
        ),
        1e-12
    )

    residual_max = max(
        np.percentile(
            np.abs(
                flow_slices[label][p] - original
            ),
            99
        )
        for label in comparison
    )

    residual_max = max(
        residual_max, 1e-12
    )

    fig, axes = plt.subplots(
        2, 4,
        figsize=(19, 9),
        constrained_layout=True
    )

    im = axes[0, 0].imshow(
        original,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    axes[0, 0].set_title("Original DNS")
    axes[1, 0].axis("off")

    for c, label in enumerate(
        comparison, start=1
    ):

        rec = flow_slices[label][p]

        axes[0, c].imshow(
            rec,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax
        )

        axes[0, c].set_title(label)

        im_error = axes[1, c].imshow(
            original-rec,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-residual_max,
            vmax=residual_max
        )

        axes[1, c].set_title(
            "Reconstruction residual"
        )

    for ax in axes.ravel():

        if ax.axison:

            ax.set_xlabel("x")
            ax.set_ylabel("z")

    fig.colorbar(
        im,
        ax=axes[0, :],
        shrink=0.75,
        label="Streamwise velocity"
    )

    fig.colorbar(
        im_error,
        ax=axes[1, 1:],
        shrink=0.75,
        label="Residual"
    )

    fig.suptitle(
        "Matched Compression Comparison — "
        "384 Coefficients\n"
        f"Snapshot {sample_idx[0]}, "
        f"y index {j}, y={y[j]:.5g}"
    )

    fig.savefig(
        OUTPUT_DIR / (
            f"matched_compression_y{j}.png"
        ),
        dpi=250
    )

    plt.close(fig)


# ============================================================
# 13. BLOCK BOUNDARY ARTIFACT VISUALIZATION
# ============================================================

j = Y_INDICES[1]
p = 1

original = DNS[0, :, j, :]
local = flow_slices[FLAGSHIP][p]

residual = original-local

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5),
    constrained_layout=True
)

vmax = max(
    np.percentile(np.abs(original), 99),
    1e-12
)

rmax = max(
    np.percentile(np.abs(residual), 99),
    1e-12
)

for ax, field, title, limit in [
    (axes[0], original, "Original DNS", vmax),
    (axes[1], local, "Local POD reconstruction", vmax),
    (axes[2], residual, "Residual with block interfaces", rmax)
]:

    im = ax.imshow(
        field,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit
    )

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("z")

    fig.colorbar(
        im,
        ax=ax,
        shrink=0.75
    )

for ax in axes[1:]:

    for i in range(64, nx, 64):

        ax.axvline(
            0.5*(x[i-1]+x[i]),
            color="black",
            linewidth=0.6,
            linestyle="--",
            alpha=0.7
        )

    for i in range(16, nz, 16):

        ax.axhline(
            0.5*(z[i-1]+z[i]),
            color="black",
            linewidth=0.6,
            linestyle="--",
            alpha=0.7
        )

fig.suptitle(
    "Flagship Local POD — Block Interface Inspection"
)

fig.savefig(
    OUTPUT_DIR / "block_boundary_visualization.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 14. QUANTITATIVE BOUNDARY COMPARISON
# ============================================================

labels = [r["method"] for r in results]

x_amplification = []
z_amplification = []

for label in labels:

    for direction, values in [
        ("x", x_amplification),
        ("z", z_amplification)
    ]:

        value = next(
            r["boundary_amplification"]
            for r in boundary_results
            if r["method"] == label
            and r["direction"] == direction
        )

        values.append(value)

positions = np.arange(len(labels))

fig, ax = plt.subplots(
    figsize=(13, 6)
)

ax.bar(
    positions-0.18,
    x_amplification,
    width=0.36,
    label="Streamwise interfaces"
)

ax.bar(
    positions+0.18,
    z_amplification,
    width=0.36,
    label="Spanwise interfaces"
)

ax.axhline(
    1,
    color="black",
    linestyle="--",
    label="Equal boundary/interior error"
)

ax.set_xticks(positions)

ax.set_xticklabels(
    labels,
    rotation=25,
    ha="right"
)

ax.set_ylabel(
    "Boundary / interior jump-error RMS"
)

ax.set_title(
    "Artificial Block Interface Error Amplification"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "boundary_amplification.png",
    dpi=300
)

plt.close(fig)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 110)
print("PHYSICAL PRESERVATION RESULTS")
print("=" * 110)

print(
    f"{'Method':30s} | "
    f"{'RMSE %':>8s} | "
    f"{'Corr.':>8s} | "
    f"{'Energy':>8s} | "
    f"{'Spec X err':>10s} | "
    f"{'Spec Z err':>10s}"
)

for r in results:

    print(
        f"{r['method']:30s} | "
        f"{r['rrmse_pct']:8.3f} | "
        f"{r['spatial_correlation']:8.5f} | "
        f"{r['energy_ratio']:8.5f} | "
        f"{r['streamwise_spectrum_error']:10.5f} | "
        f"{r['spanwise_spectrum_error']:10.5f}"
    )

print("\n" + "=" * 110)
print("BLOCK BOUNDARY ANALYSIS")
print("=" * 110)

print(
    f"{'Method':30s} | "
    f"{'Axis':4s} | "
    f"{'Boundary err':>12s} | "
    f"{'Interior err':>12s} | "
    f"{'Amplification':>13s} | "
    f"{'Rec/DNS jump':>12s}"
)

for r in boundary_results:

    print(
        f"{r['method']:30s} | "
        f"{r['direction']:4s} | "
        f"{r['boundary_jump_error_rms']:12.6f} | "
        f"{r['interior_jump_error_rms']:12.6f} | "
        f"{r['boundary_amplification']:13.5f} | "
        f"{r['reconstructed_to_dns_jump_ratio']:12.5f}"
    )

print("\n" + "=" * 80)
print("PHYSICAL ANALYSIS COMPLETE")
print("=" * 80)

print("Analyzed snapshot indices:", sample_idx)

print(
    f"Runtime: "
    f"{time.perf_counter()-START:.2f} seconds"
)

print("Results saved to:", OUTPUT_DIR)
