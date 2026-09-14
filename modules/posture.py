"""Explainable, conservative posture screening from runtime landmarks."""

from dataclasses import dataclass, field

import numpy as np

from modules.pose_estimation import PoseObservation, usable
from utils import config as cfg


@dataclass
class PostureEstimate:
    label: str = "Unknown"
    explanation: str = ""
    features: dict[str, float] = field(default_factory=dict)


def estimate_posture(
    observation: PoseObservation,
    image_shape: tuple[int, ...],
    overhead_lying_confirmed: bool,
) -> PostureEstimate:
    if observation.people_detected == 0:
        return PostureEstimate(explanation="No usable person pose detected.")

    if observation.people_detected != 1:
        return PostureEstimate(
            explanation="Multiple people detected; a single-person image is required."
        )

    points = {point.index: point for point in observation.landmarks}
    torso_indices = (11, 12, 23, 24)

    if not all(index in points and usable(points[index])
               for index in torso_indices):
        return PostureEstimate(
            explanation=(
                "Both shoulders and both hips need adequate visibility and "
                "presence. Occlusion or uncertain landmarks prevent estimation."
            )
        )

    height, width = image_shape[:2]
    scale = float(max(height, width))

    def position(index: int) -> np.ndarray:
        point = points[index]
        # Correct for image aspect ratio before calculating distances.
        return np.array(
            [point.x * width / scale, point.y * height / scale],
            dtype=float,
        )

    left_shoulder, right_shoulder = position(11), position(12)
    left_hip, right_hip = position(23), position(24)

    shoulders = right_shoulder - left_shoulder
    hips = right_hip - left_hip
    torso = (
        (left_hip + right_hip) / 2
        - (left_shoulder + right_shoulder) / 2
    )

    torso_length = float(np.linalg.norm(torso))
    shoulder_width = float(np.linalg.norm(shoulders))
    hip_width = float(np.linalg.norm(hips))

    if min(torso_length, shoulder_width, hip_width) <= 1e-8:
        return PostureEstimate(explanation="Degenerate torso geometry.")

    left_side = float(np.linalg.norm(left_hip - left_shoulder))
    right_side = float(np.linalg.norm(right_hip - right_shoulder))
    symmetry = min(left_side, right_side) / max(
        left_side, right_side, 1e-8
    )

    # Absolute dot product makes axis agreement insensitive to direction.
    cosine = abs(float(np.dot(shoulders, hips))) / (
        shoulder_width * hip_width
    )
    axis_difference = float(
        np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
    )

    features = {
        "torso_length_fraction_of_longest_image_side": torso_length,
        "shoulder_width_over_torso": shoulder_width / torso_length,
        "hip_width_over_torso": hip_width / torso_length,
        "bilateral_torso_symmetry": symmetry,
        "shoulder_hip_axis_difference_deg": axis_difference,
        "torso_image_angle_deg": float(
            np.degrees(np.arctan2(torso[1], torso[0]))
        ),
    }

    if not overhead_lying_confirmed:
        return PostureEstimate(
            features=features,
            explanation=(
                "Geometry is available, but the camera/lying-position assumption "
                "has not been confirmed. Image-plane orientation does not establish "
                "a sleeping posture."
            ),
        )

    if torso_length < cfg.MIN_TORSO_LENGTH:
        return PostureEstimate(
            features=features,
            explanation="The torso is too small for this geometric baseline.",
        )

    frontal_torso = (
        features["shoulder_width_over_torso"]
        >= cfg.MIN_SHOULDER_TORSO_RATIO
        and features["hip_width_over_torso"] >= cfg.MIN_HIP_TORSO_RATIO
        and symmetry >= cfg.MIN_BILATERAL_SYMMETRY
        and axis_difference <= cfg.MAX_SHOULDER_HIP_AXIS_DIFFERENCE_DEG
    )

    # Facial landmarks offer supporting evidence only, not ground truth.
    face_indices = (0, 2, 5)
    face_supported = all(
        index in points and usable(points[index])
        for index in face_indices
    )

    if frontal_torso and face_supported:
        return PostureEstimate(
            label="Supine/Back",
            features=features,
            explanation=(
                "Tentative back estimate: under the confirmed overhead view, "
                "the torso is broad and approximately symmetric, shoulder/hip "
                "axes agree, and the nose and both eyes have usable landmarks. "
                "These unvalidated rules can be wrong; landmark visibility is "
                "not posture confidence."
            ),
        )

    return PostureEstimate(
        features=features,
        explanation=(
            "Evidence does not support the conservative back rule. Narrow or "
            "asymmetric geometry can arise from side posture, camera perspective, "
            "occlusion, or pose errors. This baseline cannot reliably separate "
            "left side, right side, and prone, so it returns Unknown."
        ),
    )
