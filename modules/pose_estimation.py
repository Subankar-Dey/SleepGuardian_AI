"""MediaPipe Tasks image-mode pose estimation."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import config as cfg


LANDMARK_NAMES = (
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)


@dataclass(frozen=True)
class Landmark:
    index: int
    name: str
    x: float
    y: float
    z: float
    visibility: float | None
    presence: float | None


@dataclass
class PoseObservation:
    landmarks: list[Landmark]
    people_detected: int
    selected_pose_index: int | None = None


def usable(landmark: Landmark) -> bool:
    """Require finite, in-frame coordinates and actual quality values."""
    coordinates = (landmark.x, landmark.y, landmark.z)

    return bool(
        np.isfinite(coordinates).all()
        and 0.0 <= landmark.x <= 1.0
        and 0.0 <= landmark.y <= 1.0
        and landmark.visibility is not None
        and landmark.presence is not None
        and landmark.visibility >= cfg.LANDMARK_VISIBILITY_THRESHOLD
        and landmark.presence >= cfg.LANDMARK_PRESENCE_THRESHOLD
    )


class PoseEstimator:
    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Pose model not found: {model_path}. "
                "Download the model using the README instructions."
            )

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=vision.RunningMode.IMAGE,
            # Detect up to two people so the UI can reject ambiguity.
            num_poses=2,
            min_pose_detection_confidence=cfg.POSE_DETECTION_THRESHOLD,
            min_pose_presence_confidence=cfg.POSE_PRESENCE_THRESHOLD,
            output_segmentation_masks=False,
        )
        self._detector = vision.PoseLandmarker.create_from_options(options)
        self._lock = Lock()

    def detect(self, image_rgb: np.ndarray) -> PoseObservation:
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image_rgb),
        )

        # A cached resource can be shared across Streamlit sessions.
        with self._lock:
            result = self._detector.detect(image)

        count = len(result.pose_landmarks)
        if count == 0:
            return PoseObservation(landmarks=[], people_detected=0)

        # A sleeping person under bedding can produce a second weak pose
        # candidate. Previously that caused every candidate to be discarded,
        # leaving the output image unchanged. Select the candidate with the
        # strongest usable landmark evidence and retain the detection count so
        # the UI can disclose ambiguity to the reviewer.
        candidates: list[tuple[tuple[int, float], int, list[Landmark]]] = []
        for pose_index, pose in enumerate(result.pose_landmarks):
            landmarks = [
                Landmark(
                    index=index,
                    name=LANDMARK_NAMES[index],
                    x=float(point.x),
                    y=float(point.y),
                    z=float(point.z),
                    visibility=(float(point.visibility) if point.visibility is not None else None),
                    presence=(float(point.presence) if point.presence is not None else None),
                )
                for index, point in enumerate(pose)
            ]
            accepted = [point for point in landmarks if usable(point)]
            quality_values = [
                min(point.visibility or 0.0, point.presence or 0.0)
                for point in accepted
            ]
            candidates.append(((len(accepted), sum(quality_values)), pose_index, landmarks))

        _, selected_index, selected_landmarks = max(candidates, key=lambda item: item[0])
        return PoseObservation(selected_landmarks, count, selected_index)
