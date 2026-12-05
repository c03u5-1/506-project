
from pathlib import Path

import h5py
import numpy as np

MODEL_PATH = Path(
    "output_pod_final/POD_final_IR_ALPOD.h5"
)

print("=" * 80)
print("FINAL PRODUCTION MODEL INSPECTION")
print("=" * 80)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

print(f"Model: {MODEL_PATH}")
print(
    f"File size: "
    f"{MODEL_PATH.stat().st_size / 1024**2:.3f} MiB"
)

with h5py.File(MODEL_PATH, "r") as f:

    print("\nROOT ATTRIBUTES")
    print("-" * 80)

    for key, value in f.attrs.items():
        print(f"{key}: {value}")

    print("\nHDF5 STRUCTURE")
    print("-" * 80)

    def inspect(name, obj):

        if isinstance(obj, h5py.Group):
            print(f"\nGROUP: {name}")

        elif isinstance(obj, h5py.Dataset):

            print(
                f"\nDATASET: {name}"
                f"\n  Shape: {obj.shape}"
                f"\n  Dtype: {obj.dtype}"
                f"\n  Compression: {obj.compression}"
            )

            if obj.size <= 20:
                print(f"  Values: {obj[()]}")

            elif name.split("/")[-1] in [
                "block_locations",
                "dy",
                "spatial_shape",
                "block_rank"
            ]:
                values = obj[()]
                print(f"  First entries:\n{values[:5]}")
                print(f"  Last entries:\n{values[-5:]}")

        for key, value in obj.attrs.items():
            print(f"  Attribute {key}: {value}")

    f.visititems(inspect)

print("\n" + "=" * 80)
print("MODEL INSPECTION COMPLETE")
print("=" * 80)
