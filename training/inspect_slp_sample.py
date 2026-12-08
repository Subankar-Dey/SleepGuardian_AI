from pathlib import Path
import re

import cv2
import numpy as np
from scipy.io import loadmat


DANA_LAB = Path("dataset/SLP/danaLab")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def numeric_tokens(name: str) -> list[int]:
    return [int(value) for value in re.findall(r"\d+", name)]


def find_first_valid_subject() -> tuple[Path, Path, Path]:
    if not DANA_LAB.is_dir():
        raise FileNotFoundError(f"Missing directory: {DANA_LAB}")

    candidates = sorted(path for path in DANA_LAB.iterdir() if path.is_dir())

    for subject in candidates:
        rgb_dir = subject / "RGB"
        mat_path = subject / "joints_gt_RGB.mat"

        if (
            rgb_dir.is_dir()
            and mat_path.is_file()
            and any(
                path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
                for path in rgb_dir.iterdir()
            )
        ):
            return subject, rgb_dir, mat_path

    raise FileNotFoundError(
        f"No valid subject containing RGB/ and joints_gt_RGB.mat found in {DANA_LAB}"
    )


def print_image_info(image_files: list[Path]) -> None:
    print("\n=== RGB image filenames and dimensions ===")

    for index, image_path in enumerate(image_files):
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

        if image is None:
            dimensions = "UNREADABLE"
        else:
            height, width = image.shape[:2]
            channels = 1 if image.ndim == 2 else image.shape[2]
            dimensions = f"width={width}, height={height}, channels={channels}"

        print(
            f"[{index}] {image_path.name} | "
            f"{dimensions} | numeric_tokens={numeric_tokens(image_path.stem)}"
        )


def numeric_arrays(mat_data: dict) -> list[tuple[str, np.ndarray]]:
    return [
        (key, value)
        for key, value in mat_data.items()
        if not key.startswith("__")
        and isinstance(value, np.ndarray)
        and np.issubdtype(value.dtype, np.number)
        and value.size > 0
    ]


def select_joint_candidate(
    arrays: list[tuple[str, np.ndarray]],
) -> tuple[str, np.ndarray] | None:
    candidates = [
        (key, value)
        for key, value in arrays
        if 14 in value.shape and 2 in value.shape
    ]

    if len(candidates) != 1:
        return None

    return candidates[0]


def extract_first_sample(
    matrix: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    joint_axes = [axis for axis, size in enumerate(matrix.shape) if size in {2, 14}]

    if len(joint_axes) != 2:
        return None

    sample_axes = [
        axis for axis in range(matrix.ndim)
        if axis not in joint_axes
    ]

    if len(sample_axes) != 1:
        return None

    sample_axis = sample_axes[0]
    first = np.take(matrix, 0, axis=sample_axis)

    if first.shape == (14, 2):
        return first, matrix.shape[sample_axis]

    if first.shape == (2, 14):
        return first.T, matrix.shape[sample_axis]

    return None


def main() -> None:
    subject_path, rgb_dir, mat_path = find_first_valid_subject()

    print(f"Subject path: {subject_path}")
    print(f"RGB path: {rgb_dir}")
    print(f"MAT path: {mat_path}")

    image_files = sorted(
        path
        for path in rgb_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"\nRGB image count: {len(image_files)}")
    print_image_info(image_files[:20])

    if len(image_files) > 20:
        print(f"... {len(image_files) - 20} additional images not shown")

    mat_data = loadmat(str(mat_path))

    print("\n=== MAT keys ===")
    for key, value in mat_data.items():
        if key.startswith("__"):
            continue

        print(
            f"{key}: "
            f"shape={getattr(value, 'shape', None)}, "
            f"dtype={getattr(value, 'dtype', None)}"
        )

    arrays = numeric_arrays(mat_data)

    print("\n=== Numeric array candidates ===")
    for key, value in arrays:
        print(f"{key}: shape={value.shape}")

    selected = select_joint_candidate(arrays)

    if selected is None:
        print(
            "\nCould not uniquely identify a joint matrix with 14 joints "
            "and 2 coordinates."
        )
        print("No image-to-MAT indexing was assumed.")
        return

    joint_key, joint_matrix = selected
    print(f"\nSelected joint matrix key: {joint_key}")
    print(f"Joint matrix shape: {joint_matrix.shape}")

    first_sample_result = extract_first_sample(joint_matrix)

    if first_sample_result is None:
        print(
            "Could not unambiguously determine the sample axis or coordinate "
            "layout. No indexing was assumed."
        )
        return

    first_sample, sample_count = first_sample_result

    print("\n=== First sample's 14 joint coordinates ===")
    for joint_index, coordinate in enumerate(first_sample):
        print(
            f"joint[{joint_index}]: "
            f"x={coordinate[0]!r}, y={coordinate[1]!r}"
        )

    print("\n=== Image/MAT correspondence inspection ===")
    print(f"RGB image count: {len(image_files)}")
    print(f"MAT sample count: {sample_count}")

    if len(image_files) != sample_count:
        print(
            "Counts differ. A positional image-to-MAT mapping cannot be "
            "reported."
        )
        return

    print(
        "Counts match, but positional correspondence is not proven. "
        "The following is only a candidate mapping for inspection:"
    )

    for image_index, image_path in enumerate(image_files[:20]):
        print(
            f"image_list_index={image_index}, "
            f"filename={image_path.name}, "
            f"candidate_mat_sample_index={image_index}, "
            f"filename_numeric_tokens={numeric_tokens(image_path.stem)}"
        )

    print(
        "\nNo image-to-MAT mapping was assumed or validated. "
        "Verify it using SLP metadata or documented filename conventions."
    )


if __name__ == "__main__":
    main()
