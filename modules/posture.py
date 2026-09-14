"""Posture estimation for SleepGuardian-AI.

Provides:
- Conservative geometric baseline
- Optional trained MediaPipe-feature model
- Unknown/abstention handling

This module does not infer SLP label mappings and does not treat cover
conditions as posture labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modules.pose_estimation import PoseObservation, usable
from utils import config as cfg


GEOMETRIC_BASELINE = "Geometric Baseline"
TRAINED_ML_MODEL = "Trained ML Model"

POSTURE_METHODS = (
    GEOMETRIC_BASELINE,
    TRAINED_ML_MODEL,
)


@dataclass
class PostureEstimate:
    label: str = "Unknown"
    explanation: str = ""
    features: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None
    method: str = GEOMETRIC_BASELINE


def _unknown(
    explanation: str,
    method: str = GEOMETRIC_BASELINE,
    features: dict[str, float] | None = None,
) -> PostureEstimate:
    return PostureEstimate(
        label="Unknown",
        explanation=explanation,
        features=features or {},
        confidence=None,
        method=method,
    )


def _get_landmarks(
    observation: PoseObservation,
) -> dict[int, object]:
    return {
        point.index: point
        for point in observation.landmarks
    }


def _image_position(
    observation: PoseObservation,
    index: int,
    width: int,
    height: int,
    scale: float,
) -> np.ndarray | None:
    landmarks = _get_landmarks(observation)
    point = landmarks.get(index)

    if point is None or not usable(point):
        return None

    return np.array(
        [
            point.x * width / scale,
            point.y * height / scale,
        ],
        dtype=np.float64,
    )


def estimate_geometric_posture(
    observation: PoseObservation,
    image_shape: tuple[int, ...],
    overhead_lying_confirmed: bool,
) -> PostureEstimate:
    """Estimate posture using the existing conservative geometry baseline."""

    if observation.people_detected == 0:
        return _unknown("No usable person pose detected.")

    if observation.people_detected != 1:
        return _unknown(
            "Multiple people detected; a single-person image is required."
        )

    if len(image_shape) < 2:
        return _unknown("Image dimensions are unavailable.")

    height, width = image_shape[:2]

    if height <= 0 or width <= 0:
        return _unknown("Image dimensions are invalid.")

    scale = float(max(height, width))

    required_indices = (11, 12, 23, 24)

    points = {
        index: _image_position(
            observation=observation,
            index=index,
            width=width,
            height=height,
            scale=scale,
        )
        for index in required_indices
    }

    if any(points[index] is None for index in required_indices):
        return _unknown(
            "Both shoulders and both hips need adequate visibility "
            "and presence."
        )

    left_shoulder = points[11]
    right_shoulder = points[12]
    left_hip = points[23]
    right_hip = points[24]

    shoulders = right_shoulder - left_shoulder
    hips = right_hip - left_hip

    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    hip_center = (left_hip + right_hip) / 2.0

    torso = hip_center - shoulder_center

    torso_length = float(np.linalg.norm(torso))
    shoulder_width = float(np.linalg.norm(shoulders))
    hip_width = float(np.linalg.norm(hips))

    if min(torso_length, shoulder_width, hip_width) <= 1e-8:
        return _unknown("Degenerate torso geometry.")

    left_side_length = float(
        np.linalg.norm(left_hip - left_shoulder)
    )
    right_side_length = float(
        np.linalg.norm(right_hip - right_shoulder)
    )

    bilateral_symmetry = min(
        left_side_length,
        right_side_length,
    ) / max(
        left_side_length,
        right_side_length,
        1e-8,
    )

    axis_cosine = abs(float(np.dot(shoulders, hips))) / (
        shoulder_width * hip_width
    )

    axis_difference_degrees = float(
        np.degrees(
            np.arccos(
                np.clip(axis_cosine, 0.0, 1.0)
            )
        )
    )

    torso_angle_degrees = float(
        np.degrees(
            np.arctan2(torso[1], torso[0])
        )
    )

    features = {
        "torso_length_fraction_of_longest_image_side": torso_length,
        "shoulder_width_over_torso": (
            shoulder_width / torso_length
        ),
        "hip_width_over_torso": (
            hip_width / torso_length
        ),
        "left_side_length_over_torso": (
            left_side_length / torso_length
        ),
        "right_side_length_over_torso": (
            right_side_length / torso_length
        ),
        "bilateral_torso_symmetry": bilateral_symmetry,
        "shoulder_hip_axis_difference_deg": axis_difference_degrees,
        "torso_image_angle_deg": torso_angle_degrees,
    }

    if not overhead_lying_confirmed:
        return PostureEstimate(
            label="Unknown",
            explanation=(
                "Torso geometry is available, but the overhead-camera "
                "and lying-position assumption has not been confirmed. "
                "Image-plane geometry alone does not establish sleeping "
                "posture."
            ),
            features=features,
            confidence=None,
            method=GEOMETRIC_BASELINE,
        )

    if torso_length < cfg.MIN_TORSO_LENGTH:
        return PostureEstimate(
            label="Unknown",
            explanation=(
                "The torso is too small for this geometric baseline."
            ),
            features=features,
            confidence=None,
            method=GEOMETRIC_BASELINE,
        )

    frontal_torso = (
        features["shoulder_width_over_torso"]
        >= cfg.MIN_SHOULDER_TORSO_RATIO
        and features["hip_width_over_torso"]
        >= cfg.MIN_HIP_TORSO_RATIO
        and bilateral_symmetry
        >= cfg.MIN_BILATERAL_SYMMETRY
        and axis_difference_degrees
        <= cfg.MAX_SHOULDER_HIP_AXIS_DIFFERENCE_DEG
    )

    landmarks = _get_landmarks(observation)

    face_indices = (0, 2, 5)

    face_supported = all(
        index in landmarks and usable(landmarks[index])
        for index in face_indices
    )

    if frontal_torso and face_supported:
        return PostureEstimate(
            label="Supine/Back",
            explanation=(
                "Tentative Supine/Back estimate under the confirmed "
                "overhead view. The torso is broad and approximately "
                "symmetric, the shoulder and hip axes agree, and facial "
                "landmarks are usable. This is an unvalidated research "
                "estimate, not a medical measurement."
            ),
            features=features,
            confidence=None,
            method=GEOMETRIC_BASELINE,
        )

    return PostureEstimate(
        label="Unknown",
        explanation=(
            "The conservative geometric rule did not support Supine/Back. "
            "This baseline cannot reliably separate left lying, right "
            "lying, and prone posture from the available evidence."
        ),
        features=features,
        confidence=None,
        method=GEOMETRIC_BASELINE,
    )


def estimate_trained_posture(
    observation: PoseObservation,
    model_path: str | Path,
    config_path: str | Path | None = None,
) -> PostureEstimate:
    """Run a previously trained MediaPipe-feature posture model."""

    model_path = Path(model_path)

    if not model_path.is_file():
        return _unknown(
            f"Trained posture model was not found: {model_path}",
            method=TRAINED_ML_MODEL,
        )

    try:
        from modules.trained_posture import TrainedPostureModel
    except ImportError as error:
        return _unknown(
            f"Trained posture module is unavailable: {error}",
            method=TRAINED_ML_MODEL,
        )

    try:
        model = TrainedPostureModel(
            model_path=model_path,
            config_path=config_path,
        )

        result = model.predict(observation)

    except Exception as error:
        return _unknown(
            f"Trained posture inference failed: {error}",
            method=TRAINED_ML_MODEL,
        )

    return PostureEstimate(
        label=result.label,
        explanation=result.explanation,
        features={},
        confidence=result.confidence,
        method=TRAINED_ML_MODEL,
    )


def estimate_posture(
    observation: PoseObservation,
    image_shape: tuple[int, ...],
    overhead_lying_confirmed: bool,
    method: str = GEOMETRIC_BASELINE,
    trained_model_path: str | Path | None = None,
    trained_config_path: str | Path | None = None,
) -> PostureEstimate:
    """Select the configured posture-estimation method."""

    if method == GEOMETRIC_BASELINE:
        return estimate_geometric_posture(
            observation=observation,
            image_shape=image_shape,
            overhead_lying_confirmed=overhead_lying_confirmed,
        )

    if method == TRAINED_ML_MODEL:
        if trained_model_path is None:
            return _unknown(
                "No trained posture model path was configured.",
                method=TRAINED_ML_MODEL,
            )

        return estimate_trained_posture(
            observation=observation,
            model_path=trained_model_path,
            config_path=trained_config_path,
        )

    return _unknown(
        f"Unsupported posture method: {method}",
        method=method,
    )
