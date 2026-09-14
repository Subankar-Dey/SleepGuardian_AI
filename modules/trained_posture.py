from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import joblib
import numpy as np

from modules.pose_estimation import PoseObservation, usable


FEATURE_VERSION = 1
REQUIRED_INDICES = tuple(range(33))


@dataclass
class TrainedPostureEstimate:
    label: str = "Unknown"
    confidence: float = 0.0
    explanation: str = ""


def _point(observation: PoseObservation, index: int) -> np.ndarray | None:
    if index >= len(observation.landmarks):
        return None

    landmark = observation.landmarks[index]
    if not usable(landmark):
        return None

    return np.array([landmark.x, landmark.y, landmark.z], dtype=np.float32)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    first = a - b
    second = c - b

    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator <= 1e-8:
        return 0.0

    cosine = np.dot(first, second) / denominator
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)) / np.pi)


def extract_posture_features(
    observation: PoseObservation,
) -> tuple[np.ndarray | None, str]:
    """Extract runtime MediaPipe features.

    Returns:
        (feature_vector, failure_reason)
    """
    if observation.people_detected != 1:
        return None, "expected exactly one detected person"

    points = [_point(observation, index) for index in REQUIRED_INDICES]
    valid = [point is not None for point in points]

    if not all(valid[index] for index in (11, 12, 23, 24)):
        return None, "missing shoulder or hip landmarks"

    shoulder_center = (points[11] + points[12]) / 2
    hip_center = (points[23] + points[24]) / 2
    torso_vector = hip_center - shoulder_center
    torso_scale = float(np.linalg.norm(torso_vector))

    if torso_scale <= 1e-5:
        return None, "degenerate torso scale"

    # Coordinates are translated to the shoulder center and torso-normalized.
    coordinates = []
    visibility = []
    missingness = []

    for index, point in enumerate(points):
        if point is None:
            coordinates.extend([0.0, 0.0, 0.0])
            missingness.append(1.0)
        else:
            normalized = (point - shoulder_center) / torso_scale
            coordinates.extend(normalized.tolist())
            missingness.append(0.0)

        landmark = observation.landmarks[index]
        visibility.append(
            float(landmark.visibility)
            if landmark.visibility is not None
            else 0.0
        )

    left_shoulder = points[11]
    right_shoulder = points[12]
    left_hip = points[23]
    right_hip = points[24]

    geometric = [
        np.linalg.norm(left_shoulder - right_shoulder) / torso_scale,
        np.linalg.norm(left_hip - right_hip) / torso_scale,
        np.linalg.norm(left_shoulder - left_hip) / torso_scale,
        np.linalg.norm(right_shoulder - right_hip) / torso_scale,
        np.linalg.norm(left_shoulder - right_hip) / torso_scale,
        np.linalg.norm(right_shoulder - left_hip) / torso_scale,
        float(abs(left_shoulder[2] - right_shoulder[2]) / torso_scale),
        float(abs(left_hip[2] - right_hip[2]) / torso_scale),
        _angle(points[11], points[13], points[15])
        if all(points[index] is not None for index in (11, 13, 15))
        else 0.0,
        _angle(points[12], points[14], points[16])
        if all(points[index] is not None for index in (12, 14, 16))
        else 0.0,
        _angle(points[23], points[25], points[27])
        if all(points[index] is not None for index in (23, 25, 27))
        else 0.0,
        _angle(points[24], points[26], points[28])
        if all(points[index] is not None for index in (24, 26, 28))
        else 0.0,
    ]

    features = np.asarray(
        coordinates + geometric + visibility + missingness,
        dtype=np.float32,
    )

    if not np.isfinite(features).all():
        return None, "non-finite feature value"

    return features, ""


class TrainedPostureModel:
    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
    ) -> None:
        self.model = joblib.load(model_path)

        if config_path is None:
            config_path = Path(model_path).with_name("feature_config.json")

        with Path(config_path).open("r", encoding="utf-8") as stream:
            self.config = json.load(stream)

        self.abstention_threshold = float(
            self.config.get("abstention_threshold", 0.60)
        )

    def predict(self, observation: PoseObservation) -> TrainedPostureEstimate:
        features, reason = extract_posture_features(observation)

        if features is None:
            return TrainedPostureEstimate(
                explanation=f"Unknown: {reason}.",
            )

        probabilities = self.model.predict_proba(features.reshape(1, -1))[0]
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        label = str(self.model.classes_[index])

        if confidence < self.abstention_threshold:
            return TrainedPostureEstimate(
                confidence=confidence,
                explanation=(
                    f"Unknown: maximum model probability {confidence:.3f} "
                    f"is below the abstention threshold "
                    f"{self.abstention_threshold:.3f}."
                ),
            )

        return TrainedPostureEstimate(
            label=label,
            confidence=confidence,
            explanation=(
                "Research estimate from the trained Random Forest model. "
                "This is not a medical measurement."
            ),
        )
