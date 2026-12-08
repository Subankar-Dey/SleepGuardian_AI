# training/inspect_labelTms_rgb.py

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect labelTms_RGB.mat for SLP subject 00001."
    )
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Path to the local dataset/SLP directory",
    )
    args = parser.parse_args()

    mat_path = (
        args.dataset_root
        / "danaLab"
        / "00001"
        / "labelTms_RGB.mat"
    )

    if not mat_path.is_file():
        raise FileNotFoundError(f"MAT file not found: {mat_path}")

    print(f"MAT file: {mat_path}")

    data = loadmat(str(mat_path), squeeze_me=False, struct_as_record=False)

    print("\n=== MAT variables ===")

    for key, value in data.items():
        if key.startswith("__"):
            continue

        print(f"\nKey: {key}")
        print(f"Type: {type(value).__name__}")

        if isinstance(value, np.ndarray):
            print(f"Shape: {value.shape}")
            print(f"Dtype: {value.dtype}")
            print("Values:")
            print(value)
        else:
            print("Shape: unavailable")
            print("Dtype: unavailable")
            print("Value:")
            print(value)

    print("\nNo posture ordering or image-to-category mapping was inferred.")


if __name__ == "__main__":
    main()
