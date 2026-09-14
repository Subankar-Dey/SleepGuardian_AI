# training/prepare_posture_dataset.py

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from modules.pose_estimation import PoseEstimator
from modules.trained_posture import FEATURE_VERSION, extract_posture_features


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
EXPECTED_COVERS = ("uncover", "cover1", "cover2")
EXPECTED_POSTURES = {"supine", "left lying", "right lying"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/SLP"),
    )
    parser.add_argument(
        "--pose-order",
        type=Path,
        required=True,
        help=(
            "JSON file containing the verified posture order for image "
            "indices 1..45."
        ),
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=Path("models/pose_landmarker_lite.task"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training/posture_dataset.npz"),
    )
    return parser.parse_args()


def load_verified_pose_order(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as stream:
        values = json.load(stream)

    if not isinstance(values, list) or len(values) != 45:
        raise ValueError(
            "The verified pose-order JSON must contain exactly 45 labels "
            "for image_000001.png through image_000045.png."
        )

    normalized = [str(value).strip().lower() for value in values]

    invalid = sorted(set(normalized) - EXPECTED_POSTURES)
    if invalid:
        raise ValueError(
            f"Unsupported posture labels in pose order: {invalid}. "
            f"Expected only: {sorted(EXPECTED_POSTURES)}"
        )

    counts = {label: normalized.count(label) for label in EXPECTED_POSTURES}
    if any(count != 15 for count in counts.values()):
        raise ValueError(
            f"The verified pose order must contain 15 samples per posture. "
            f"Observed counts: {counts}"
        )

    return normalized


def image_index(path: Path) -> int:
    try:
        value = int(path.stem.rsplit("_", 1)[-1])
    except ValueError as error:
        raise ValueError(
            f"Cannot determine SLP image index from filename: {path.name}"
        ) from error

    if not 1 <= value <= 45:
        raise ValueError(f"Image index must be between 1 and 45: {path.name}")

    return value - 1


def load_joint_matrix(path: Path) -> np.ndarray:
    mat = loadmat(str(path))

    if "joints_gt" not in mat:
        raise KeyError(f"{path} does not contain a joints_gt variable.")

    joints = np.asarray(mat["joints_gt"])

    if joints.shape != (3, 14, 45):
        raise ValueError(
            f"Unexpected joints_gt shape in {path}: {joints.shape}; "
            "expected (3, 14, 45)."
        )

    return joints


def verify_subject(
    subject_dir: Path,
    pose_order: list[str],
) -> tuple[list[Path], np.ndarray]:
    rgb_dir = subject_dir / "RGB"
    joint_path = subject_dir / "joints_gt_RGB.mat"

    if not rgb_dir.is_dir() or not joint_path.is_file():
        return [], np.empty((0,))

    joints = load_joint_matrix(joint_path)
    all_images: list[Path] = []

    for cover in EXPECTED_COVERS:
        cover_dir = rgb_dir / cover

        if not cover_dir.is_dir():
            raise FileNotFoundError(f"Missing cover directory: {cover_dir}")

        images = sorted(
            path
            for path in cover_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(images) != 45:
            raise ValueError(
                f"{cover_dir} contains {len(images)} images; expected 45."
            )

        for path in images:
            index = image_index(path)

            # The ground-truth joint array is indexed by cover condition
            # first and image index second. It is used here for verification,
            # never as a classifier feature.
            _ = joints[EXPECTED_COVERS.index(cover), :, index]

            all_images.append(path)

    return all_images, joints


def main() -> None:
    args = parse_args()
    pose_order = load_verified_pose_order(args.pose_order)

    dana_lab = args.dataset_root / "danaLab"
    if not dana_lab.is_dir():
        raise FileNotFoundError(f"Missing directory: {dana_lab}")

    estimator = PoseEstimator(args.pose_model)

    feature_rows = []
    labels = []
    subjects = []
    records = []

    total = 0
    extraction_failures = 0

    subject_dirs = sorted(path for path in dana_lab.iterdir() if path.is_dir())

    for subject_dir in subject_dirs:
        images, joints = verify_subject(subject_dir, pose_order)

        if not images:
            continue

        print(f"Verified subject: {subject_dir}")
        print(f"  joints_gt_RGB.mat shape: {joints.shape}")
        print("  posture labels assigned by verified image index order")
        print(
            "  cover folders treated only as cover conditions: "
            f"{', '.join(EXPECTED_COVERS)}"
        )

        for image_path in images:
            index = image_index(image_path)
            label = pose_order[index]

            total += 1
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

            if image_bgr is None:
                extraction_failures += 1
                continue

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            observation = estimator.detect(image_rgb)
            vector, reason = extract_posture_features(observation)

            if vector is None:
                extraction_failures += 1
                continue

            feature_rows.append(vector)
            labels.append(label)
            subjects.append(subject_dir.name)
            records.append(
                {
                    "subject": subject_dir.name,
                    "cover_condition": image_path.parent.name,
                    "image": str(image_path),
                    "image_index": index + 1,
                    "joint_sample_index": index,
                    "posture": label,
                    "feature_source": "MediaPipe runtime landmarks",
                    "ground_truth_joint_source": "SLP joints_gt_RGB.mat",
                    "quality": reason or "usable",
                }
            )

    if not feature_rows:
        raise RuntimeError("No usable MediaPipe feature vectors were extracted.")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        args.output,
        X=np.asarray(feature_rows, dtype=np.float32),
        y=np.asarray(labels),
        subjects=np.asarray(subjects),
        records=np.asarray(json.dumps(records)),
        feature_version=np.asarray(FEATURE_VERSION),
        extraction_failure_rate=np.asarray(
            extraction_failures / max(total, 1)
        ),
    )

    print(f"\nSaved prepared dataset: {args.output}")
    print(f"Usable samples: {len(feature_rows)}")
    print(f"Extraction failures: {extraction_failures}/{total}")
    print(
        f"Extraction failure rate: "
        f"{extraction_failures / max(total, 1):.4f}"
    )


if __name__ == "__main__":
    main()
