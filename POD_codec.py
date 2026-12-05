
"""
Challenge 1.2 — Production IR-ALPOD Codec
========================================

Standalone encoder and decoder for interface-regularized
anisotropic local proper orthogonal decomposition.

Spatial ordering: (z, y, x)
Input dimensions: (256, 64, 256)
Compressed dimensions: (384,)
Coefficient dtype: float32

Dependencies:
    numpy
    h5py

No training dataset is required during inference.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np


DEFAULT_MODEL = (
    Path(__file__).resolve().parent
    / "output_pod_final"
    / "POD_final_IR_ALPOD.h5"
)

DTYPE = np.float32

EXPECTED_CONFIG = {
    "alpha": 1.0,
    "width": 4,
    "taper": "linear",
    "direction": "xz",
    "method": "zero_jump",
}


class IRALPODCodec:

    def __init__(self, model_path=DEFAULT_MODEL):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        start = time.perf_counter()

        with h5py.File(self.model_path, "r") as f:

            if not bool(f.attrs["complete"]):
                raise RuntimeError("Model is incomplete.")

            self.architecture = str(
                f.attrs["architecture"]
            )

            self.spatial_order = str(
                f.attrs["spatial_order"]
            )

            self.shape = tuple(
                int(v) for v in f["spatial_shape"][:]
            )

            self.nz, self.ny, self.nx = self.shape

            self.bz = int(f.attrs["bz"])
            self.bx = int(f.attrs["bx"])
            self.rank = int(f.attrs["modes_per_block"])
            self.nblocks = int(f.attrs["nblocks"])

            self.ncoeff = int(
                f.attrs["total_coefficients"]
            )

            self.training_snapshots = int(
                f.attrs["training_snapshots"]
            )

            self.locations = np.asarray(
                f["block_locations"],
                dtype=np.int32,
            )

            self.means = np.asarray(
                f["mean"],
                dtype=DTYPE,
            )

            self.modes = np.asarray(
                f["modes"],
                dtype=DTYPE,
            )

            # IMPORTANT:
            # Use the actual quadrature weights employed
            # during final model training.
            self.dy = np.asarray(
                f["dy"],
                dtype=np.float64,
            )

            self.config = json.loads(
                f.attrs["interface_correction"]
            )

        self.block_points = (
            self.bz * self.ny * self.bx
        )

        self.original_dimensions = int(
            np.prod(self.shape)
        )

        self.compression_ratio = (
            self.original_dimensions / self.ncoeff
        )

        self.validate_model()

        self.weights = np.broadcast_to(
            self.dy[None, :, None],
            (self.bz, self.ny, self.bx),
        ).reshape(-1).astype(DTYPE)

        # Precompute weighted projection matrices.
        self.weighted_modes = (
            self.modes
            * self.weights[None, None, :]
        )

        self.taper = (
            1.0
            - np.arange(
                self.config["width"],
                dtype=DTYPE,
            ) / self.config["width"]
        )

        self.load_time_ms = (
            1000 * (time.perf_counter() - start)
        )

    # ========================================================
    # MODEL VALIDATION
    # ========================================================

    def validate_model(self):

        if self.architecture != "IR-ALPOD":
            raise ValueError("Unexpected architecture.")

        if self.spatial_order != "zyx":
            raise ValueError("Unexpected spatial ordering.")

        if self.shape != (256, 64, 256):
            raise ValueError("Unexpected spatial dimensions.")

        if (self.bz, self.bx) != (16, 64):
            raise ValueError("Unexpected block dimensions.")

        if self.nblocks != 64 or self.rank != 6:
            raise ValueError("Unexpected model architecture.")

        if self.ncoeff != self.nblocks * self.rank:
            raise ValueError("Invalid coefficient count.")

        if self.config != EXPECTED_CONFIG:
            raise ValueError(
                "Unexpected interface configuration."
            )

        if self.locations.shape != (self.nblocks, 4):
            raise ValueError("Invalid block locations.")

        if self.means.shape != (
            self.nblocks,
            self.block_points,
        ):
            raise ValueError("Invalid mean dimensions.")

        if self.modes.shape != (
            self.nblocks,
            self.rank,
            self.block_points,
        ):
            raise ValueError("Invalid basis dimensions.")

        if self.dy.shape != (self.ny,):
            raise ValueError("Invalid quadrature dimensions.")

        if not np.all(np.isfinite(self.dy)):
            raise ValueError("Nonfinite quadrature weights.")

        if np.any(self.dy <= 0):
            raise ValueError("Nonpositive quadrature weights.")

        if not np.all(np.isfinite(self.means)):
            raise ValueError("Nonfinite model means.")

        if not np.all(np.isfinite(self.modes)):
            raise ValueError("Nonfinite POD modes.")

        coverage = np.zeros(
            (self.nz, self.nx),
            dtype=np.int32,
        )

        for z0, z1, x0, x1 in self.locations:

            if not (
                0 <= z0 < z1 <= self.nz
                and 0 <= x0 < x1 <= self.nx
            ):
                raise ValueError("Block outside domain.")

            if z1 - z0 != self.bz:
                raise ValueError("Invalid block height.")

            if x1 - x0 != self.bx:
                raise ValueError("Invalid block width.")

            if z0 % self.bz or x0 % self.bx:
                raise ValueError("Misaligned block.")

            coverage[z0:z1, x0:x1] += 1

        if not np.all(coverage == 1):
            raise ValueError(
                "Blocks do not uniquely cover the domain."
            )

    def verify_orthogonality(self):

        weights64 = np.broadcast_to(
            self.dy[None, :, None],
            (self.bz, self.ny, self.bx),
        ).reshape(-1)

        identity = np.eye(self.rank)

        maximum_error = 0.0

        for b in range(self.nblocks):

            phi = self.modes[b].astype(np.float64)

            gram = (
                phi * weights64[None, :]
            ) @ phi.T

            error = np.max(
                np.abs(gram - identity)
            )

            maximum_error = max(
                maximum_error,
                float(error),
            )

        return maximum_error

    # ========================================================
    # ENCODER
    # ========================================================

    def encode(self, snapshot):

        snapshot = np.asarray(
            snapshot,
            dtype=DTYPE,
        )

        if snapshot.shape != self.shape:
            raise ValueError(
                f"Expected snapshot shape {self.shape}; "
                f"received {snapshot.shape}."
            )

        if not np.all(np.isfinite(snapshot)):
            raise ValueError(
                "Snapshot contains nonfinite values."
            )

        coefficients = np.empty(
            (self.nblocks, self.rank),
            dtype=DTYPE,
        )

        for b, location in enumerate(self.locations):

            z0, z1, x0, x1 = location

            block = snapshot[
                z0:z1, :, x0:x1
            ].reshape(-1)

            centered = block - self.means[b]

            coefficients[b] = (
                self.weighted_modes[b] @ centered
            )

        return coefficients.reshape(-1)

    # ========================================================
    # UNCORRECTED DECODER
    # ========================================================

    def decode_uncorrected(self, coefficients):

        coefficients = np.asarray(
            coefficients,
            dtype=DTYPE,
        )

        if coefficients.shape != (self.ncoeff,):
            raise ValueError(
                f"Expected {self.ncoeff} coefficients; "
                f"received shape {coefficients.shape}."
            )

        if not np.all(np.isfinite(coefficients)):
            raise ValueError(
                "Coefficients contain nonfinite values."
            )

        coefficients = coefficients.reshape(
            self.nblocks,
            self.rank,
        )

        reconstructed = np.empty(
            self.shape,
            dtype=DTYPE,
        )

        for b, location in enumerate(self.locations):

            z0, z1, x0, x1 = location

            block = (
                coefficients[b] @ self.modes[b]
                + self.means[b]
            )

            reconstructed[
                z0:z1, :, x0:x1
            ] = block.reshape(
                self.bz,
                self.ny,
                self.bx,
            )

        return reconstructed

    # ========================================================
    # FROZEN INTERFACE REGULARIZATION
    # ========================================================

    def correct_axis_inplace(
        self,
        field,
        axis,
        block_size,
    ):

        A = np.moveaxis(field, axis, -1)

        alpha = self.config["alpha"]
        width = self.config["width"]

        if width > block_size // 2:
            raise ValueError("Correction width too large.")

        for interface in range(
            block_size,
            A.shape[-1],
            block_size,
        ):

            left = interface - 1
            right = interface

            jump = (
                A[..., right]
                - A[..., left]
            )

            # Frozen zero-jump correction.
            delta = 0.5 * alpha * jump

            for d in range(width):

                correction = delta * self.taper[d]

                A[..., left - d] += correction
                A[..., right + d] -= correction

    def correct_inplace(self, field):

        # Preserve the development implementation's
        # correction ordering: streamwise, then spanwise.

        self.correct_axis_inplace(
            field,
            axis=2,
            block_size=self.bx,
        )

        self.correct_axis_inplace(
            field,
            axis=0,
            block_size=self.bz,
        )

        return field

    # ========================================================
    # PRODUCTION DECODER
    # ========================================================

    def decode(self, coefficients, corrected=True):

        reconstructed = self.decode_uncorrected(
            coefficients
        )

        if corrected:
            self.correct_inplace(reconstructed)

        return reconstructed

    # ========================================================
    # BATCH OPERATIONS
    # ========================================================

    def encode_batch(self, snapshots):

        snapshots = np.asarray(snapshots)

        if (
            snapshots.ndim != 4
            or snapshots.shape[1:] != self.shape
        ):
            raise ValueError(
                "Expected batch shape "
                f"(N, {self.nz}, {self.ny}, {self.nx})."
            )

        result = np.empty(
            (len(snapshots), self.ncoeff),
            dtype=DTYPE,
        )

        for i, snapshot in enumerate(snapshots):
            result[i] = self.encode(snapshot)

        return result

    def decode_batch(
        self,
        coefficients,
        corrected=True,
    ):

        coefficients = np.asarray(coefficients)

        if (
            coefficients.ndim != 2
            or coefficients.shape[1] != self.ncoeff
        ):
            raise ValueError(
                f"Expected batch shape (N, {self.ncoeff})."
            )

        result = np.empty(
            (len(coefficients), *self.shape),
            dtype=DTYPE,
        )

        for i, row in enumerate(coefficients):

            result[i] = self.decode(
                row,
                corrected=corrected,
            )

        return result

    # ========================================================
    # METRICS
    # ========================================================

    def energy(self, field):

        field = np.asarray(
            field,
            dtype=np.float64,
        )

        if field.shape != self.shape:
            raise ValueError("Invalid field shape.")

        return float(
            np.einsum(
                "zyx,zyx,y->",
                field,
                field,
                self.dy,
                optimize=True,
            )
        )

    def rrmse(self, original, reconstructed):

        original = np.asarray(
            original,
            dtype=np.float64,
        )

        reconstructed = np.asarray(
            reconstructed,
            dtype=np.float64,
        )

        if (
            original.shape != self.shape
            or reconstructed.shape != self.shape
        ):
            raise ValueError("Invalid field dimensions.")

        denominator = self.energy(original)

        if denominator <= 0:
            raise ValueError(
                "Relative error undefined for zero energy."
            )

        return 100 * np.sqrt(
            self.energy(reconstructed - original)
            / denominator
        )

    def maximum_interface_jump(self, field):

        jump_x = 0.0
        jump_z = 0.0

        for x in range(self.bx, self.nx, self.bx):

            jump_x = max(
                jump_x,
                float(np.max(np.abs(
                    field[:, :, x]
                    - field[:, :, x - 1]
                ))),
            )

        for z in range(self.bz, self.nz, self.bz):

            jump_z = max(
                jump_z,
                float(np.max(np.abs(
                    field[z, :, :]
                    - field[z - 1, :, :]
                ))),
            )

        return jump_x, jump_z

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    def info(self):

        return {
            "architecture": self.architecture,
            "model_path": str(self.model_path),
            "spatial_order": self.spatial_order,
            "spatial_shape": self.shape,
            "block_shape": (
                self.bz,
                self.ny,
                self.bx,
            ),
            "training_snapshots":
                self.training_snapshots,
            "blocks": self.nblocks,
            "modes_per_block": self.rank,
            "original_dimensions":
                self.original_dimensions,
            "compressed_dimensions": self.ncoeff,
            "compression_ratio":
                self.compression_ratio,
            "coefficient_dtype": "float32",
            "compressed_payload_bytes":
                self.ncoeff * 4,
            "model_size_MiB":
                self.model_path.stat().st_size / 1024**2,
            "interface_correction": self.config,
            "additional_correction_coefficients": 0,
            "model_load_time_ms": self.load_time_ms,
        }


# ============================================================
# PUBLIC LOADING FUNCTION
# ============================================================

def load_model(model_path=DEFAULT_MODEL):

    return IRALPODCodec(model_path)


# ============================================================
# STANDALONE SELF-TEST
# ============================================================

def self_test(codec):

    print("=" * 80)
    print("IR-ALPOD PRODUCTION CODEC SELF-TEST")
    print("=" * 80)

    checks = []

    def check(name, condition):

        condition = bool(condition)

        checks.append(condition)

        print(
            f"{name:<52}"
            f"{'PASS' if condition else 'FAIL'}"
        )

    # --------------------------------------------------------
    # 1. Model properties
    # --------------------------------------------------------

    check(
        "Input dimensions",
        codec.shape == (256, 64, 256),
    )

    check(
        "Compressed dimensions",
        codec.ncoeff == 384,
    )

    orth_error = codec.verify_orthogonality()

    check(
        "Weighted basis orthogonality",
        orth_error < 1e-5,
    )

    print(
        f"Maximum orthogonality error: "
        f"{orth_error:.6e}"
    )

    # --------------------------------------------------------
    # 2. Zero-coefficient reconstruction
    # --------------------------------------------------------

    zeros = np.zeros(
        codec.ncoeff,
        dtype=DTYPE,
    )

    mean_field = codec.decode(
        zeros,
        corrected=False,
    )

    mean_coefficients = codec.encode(mean_field)

    check(
        "Mean subtraction consistency",
        np.max(np.abs(mean_coefficients)) < 1e-6,
    )

    # --------------------------------------------------------
    # 3. POD subspace round trip
    # --------------------------------------------------------

    rng = np.random.default_rng(42)

    a = rng.normal(
        0.0,
        0.01,
        size=codec.ncoeff,
    ).astype(DTYPE)

    field = codec.decode(
        a,
        corrected=False,
    )

    recovered = codec.encode(field)

    relative_error = (
        np.linalg.norm(recovered - a)
        / np.linalg.norm(a)
    )

    check(
        "Uncorrected coefficient round trip",
        relative_error < 1e-4,
    )

    print(
        f"Coefficient round-trip relative error: "
        f"{relative_error:.6e}"
    )

    # --------------------------------------------------------
    # 4. Corrected reconstruction
    # --------------------------------------------------------

    corrected = codec.decode(a)

    check(
        "Reconstruction dimensions",
        corrected.shape == codec.shape,
    )

    check(
        "Reconstruction dtype",
        corrected.dtype == np.float32,
    )

    check(
        "Finite reconstruction",
        np.all(np.isfinite(corrected)),
    )

    jump_x, jump_z = (
        codec.maximum_interface_jump(corrected)
    )

    scale = max(
        float(np.max(np.abs(corrected))),
        1e-12,
    )

    check(
        "Streamwise interface continuity",
        jump_x / scale < 1e-6,
    )

    check(
        "Spanwise interface continuity",
        jump_z / scale < 1e-6,
    )

    print(f"Maximum x interface jump: {jump_x:.6e}")
    print(f"Maximum z interface jump: {jump_z:.6e}")

    # --------------------------------------------------------
    # 5. Determinism
    # --------------------------------------------------------

    a1 = codec.encode(field)
    a2 = codec.encode(field)

    check(
        "Encoder determinism",
        np.array_equal(a1, a2),
    )

    check(
        "Decoder determinism",
        np.array_equal(
            codec.decode(a1),
            codec.decode(a1),
        ),
    )

    check(
        "Coefficient dtype",
        a1.dtype == np.float32,
    )

    check(
        "Compressed payload size",
        a1.nbytes == 1536,
    )

    # --------------------------------------------------------
    # 6. Batch consistency
    # --------------------------------------------------------

    batch = np.stack([field, field])

    batch_a = codec.encode_batch(batch)

    check(
        "Batch encoder consistency",
        np.array_equal(batch_a[0], a1)
        and np.array_equal(batch_a[1], a1),
    )

    batch_fields = codec.decode_batch(batch_a)

    check(
        "Batch decoder consistency",
        np.array_equal(
            batch_fields[0],
            codec.decode(a1),
        ),
    )

    # --------------------------------------------------------
    # 7. Input validation
    # --------------------------------------------------------

    rejected = False

    try:
        codec.encode(np.zeros((10, 10)))

    except ValueError:
        rejected = True

    check(
        "Invalid snapshot rejection",
        rejected,
    )

    rejected = False

    try:
        codec.decode(np.zeros(383))

    except ValueError:
        rejected = True

    check(
        "Invalid coefficient rejection",
        rejected,
    )

    # --------------------------------------------------------
    # 8. Preliminary timing
    # --------------------------------------------------------

    encode_times = []
    decode_times = []

    for _ in range(3):
        temp = codec.encode(field)
        codec.decode(temp)

    for _ in range(10):

        t0 = time.perf_counter()

        temp = codec.encode(field)

        encode_times.append(
            1000 * (time.perf_counter() - t0)
        )

        t0 = time.perf_counter()

        codec.decode(temp)

        decode_times.append(
            1000 * (time.perf_counter() - t0)
        )

    print("\nPRELIMINARY COMPUTATIONAL PERFORMANCE")

    print(
        f"Median encode time: "
        f"{np.median(encode_times):.3f} ms"
    )

    print(
        f"Median corrected decode time: "
        f"{np.median(decode_times):.3f} ms"
    )

    print("\n" + "=" * 80)

    print(
        f"Checks passed: "
        f"{sum(checks)}/{len(checks)}"
    )

    print(
        f"Compression ratio: "
        f"{codec.compression_ratio:,.4f}:1"
    )

    print(
        f"Compressed payload: "
        f"{codec.ncoeff * 4:,} bytes"
    )

    print("Training dataset required: NO")

    print(
        "Official withheld test error: "
        "NOT YET AVAILABLE"
    )

    if not all(checks):
        raise RuntimeError(
            "Production codec self-test failed."
        )

    print("PRODUCTION CODEC SELF-TEST: PASS")
    print("=" * 80)


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Standalone IR-ALPOD codec."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser("info")
    subparsers.add_parser("self-test")

    encoder = subparsers.add_parser("encode")

    encoder.add_argument("input", type=Path)
    encoder.add_argument("output", type=Path)

    decoder = subparsers.add_parser("decode")

    decoder.add_argument("input", type=Path)
    decoder.add_argument("output", type=Path)

    decoder.add_argument(
        "--uncorrected",
        action="store_true",
    )

    args = parser.parse_args()

    codec = load_model(args.model)

    if args.command == "info":

        print(
            json.dumps(codec.info(), indent=4)
        )

    elif args.command == "self-test":

        self_test(codec)

    elif args.command == "encode":

        snapshot = np.load(
            args.input,
            allow_pickle=False,
        )

        if snapshot.ndim == 4:

            coefficients = codec.encode_batch(
                snapshot
            )

        else:

            coefficients = codec.encode(snapshot)

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("wb") as f:
            np.save(f, coefficients)

        print(f"Saved: {args.output}")
        print(f"Shape: {coefficients.shape}")
        print(f"Payload bytes: {coefficients.nbytes}")

    elif args.command == "decode":

        coefficients = np.load(
            args.input,
            allow_pickle=False,
        )

        corrected = not args.uncorrected

        if coefficients.ndim == 2:

            field = codec.decode_batch(
                coefficients,
                corrected=corrected,
            )

        else:

            field = codec.decode(
                coefficients,
                corrected=corrected,
            )

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("wb") as f:
            np.save(f, field)

        print(f"Saved: {args.output}")
        print(f"Shape: {field.shape}")
        print(f"Interface correction: {corrected}")


if __name__ == "__main__":
    main()
