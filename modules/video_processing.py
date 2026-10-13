from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd

from modules.pose_estimation import PoseEstimator, usable
from modules.preprocessing import preprocess_pose_image
from modules.trained_posture import (
    PosturePrediction,
    TrainedPostureModel,
)
from modules.visualization import draw_skeleton
from utils import config as cfg


@dataclass
class VideoEvidenceFrame:
    timestamp: float
    frame_index: int
    original_rgb: np.ndarray
    annotated_rgb: np.ndarray
    posture: str
    confidence: float
    movement_score: float | None
    respiratory_motion: float | None
    skeleton_status: str
    confirmed_posture: str | None = None
    respiratory_valid: bool = False


@dataclass
class VideoAnalysis:
    frame_results: pd.DataFrame
    posture_periods: pd.DataFrame
    movement_events: pd.DataFrame
    respiratory_events: pd.DataFrame
    score: dict
    evidence_frames: list[VideoEvidenceFrame]
    confirmed_transitions: list[dict] | None = None


def save_uploaded_video(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"

    temporary = NamedTemporaryFile(
        suffix=suffix,
        delete=False,
    )

    temporary.write(uploaded_file.getbuffer())
    temporary.close()

    return Path(temporary.name)


def _flow_score(
    previous_gray: np.ndarray | None,
    current_gray: np.ndarray,
) -> float | None:
    if previous_gray is None:
        return None

    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    )

    magnitude, _ = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1],
    )

    return float(np.mean(magnitude))


def _periods(frames: pd.DataFrame) -> pd.DataFrame:
    posture_column = (
        "confirmed_posture"
        if "confirmed_posture" in frames.columns
        else "posture"
    )
    columns = [
        "posture",
        "start_seconds",
        "end_seconds",
        "duration_seconds",
    ]

    if frames.empty:
        return pd.DataFrame(columns=columns)

    periods = []
    start_index = 0
    current_posture = frames.iloc[0][posture_column]

    for index in range(1, len(frames)):
        next_posture = frames.iloc[index][posture_column]

        if next_posture == current_posture:
            continue

        start = float(
            frames.iloc[start_index]["timestamp"]
        )
        end = float(
            frames.iloc[index - 1]["timestamp"]
        )

        periods.append(
            {
                "posture": current_posture,
                "start_seconds": start,
                "end_seconds": end,
                "duration_seconds": max(0.0, end - start),
            }
        )

        start_index = index
        current_posture = next_posture

    start = float(
        frames.iloc[start_index]["timestamp"]
    )
    end = float(
        frames.iloc[-1]["timestamp"]
    )

    periods.append(
        {
            "posture": current_posture,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": max(0.0, end - start),
        }
    )

    return pd.DataFrame(periods, columns=columns)


def _overlay(
    image_rgb: np.ndarray,
    timestamp: float,
    prediction: PosturePrediction,
    skeleton_status: str,
) -> np.ndarray:
    output = image_rgb.copy()

    lines = [
        f"Time: {timestamp:.1f} s",
        f"Posture: {prediction.posture}",
        f"Confidence: {prediction.confidence * 100:.1f}%",
        skeleton_status,
    ]

    y = 28

    for line in lines:
        cv2.putText(
            output,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (40, 220, 140),
            1,
            cv2.LINE_AA,
        )
        y += 25

    return output


def _merge_events(
    rows: list[dict],
    event_type: str,
    sample_seconds: float,
    merge_gap: float,
) -> pd.DataFrame:
    """Merge consecutive qualifying samples into coherent events.
    
    Args:
        rows: List of qualifying samples with timestamp, value, baseline
        event_type: Event type label
        sample_seconds: Sampling interval
        merge_gap: Maximum gap to merge consecutive samples
    
    Returns:
        DataFrame with merged events including duration, peak/mean values, and reason
    """
    columns = [
        "event_type",
        "start_timestamp",
        "end_timestamp",
        "duration_seconds",
        "peak_movement_score",
        "mean_respiratory_motion",
        "minimum_respiratory_motion",
        "baseline",
        "reason",
    ]

    if not rows:
        return pd.DataFrame(columns=columns)

    rows = sorted(
        rows,
        key=lambda row: row["timestamp"],
    )

    events = []
    current = None

    for row in rows:
        timestamp = float(row["timestamp"])

        if current is None:
            current = {
                "start_timestamp": timestamp,
                "end_timestamp": timestamp,
                "values": [float(row["value"])],
                "baseline": row["baseline"],
            }
            continue

        gap = timestamp - current["end_timestamp"]

        if gap <= merge_gap:
            current["end_timestamp"] = timestamp
            current["values"].append(float(row["value"]))
        else:
            duration = max(
                sample_seconds,
                current["end_timestamp"]
                - current["start_timestamp"]
                + sample_seconds,
            )

            events.append(
                {
                    "event_type": event_type,
                    "start_timestamp": current[
                        "start_timestamp"
                    ],
                    "end_timestamp": current[
                        "end_timestamp"
                    ],
                    "duration_seconds": duration,
                    "peak_movement_score": (
                        max(current["values"])
                        if event_type.startswith("Excessive")
                        else None
                    ),
                    "mean_respiratory_motion": (
                        float(np.mean(current["values"]))
                        if event_type.startswith("Respiratory")
                        else None
                    ),
                    "minimum_respiratory_motion": (
                        min(current["values"])
                        if event_type.startswith("Respiratory")
                        else None
                    ),
                    "baseline": current["baseline"],
                    "reason": (
                        "Movement score exceeded the local baseline for consecutive sampled frames."
                        if event_type.startswith("Excessive")
                        else
                        "Torso respiratory-motion proxy remained substantially below the local baseline for the required duration."
                    ),
                }
            )

            current = {
                "start_timestamp": timestamp,
                "end_timestamp": timestamp,
                "values": [float(row["value"])],
                "baseline": row["baseline"],
            }

    if current is not None:
        duration = max(
            sample_seconds,
            current["end_timestamp"]
            - current["start_timestamp"]
            + sample_seconds,
        )

        events.append(
            {
                "event_type": event_type,
                "start_timestamp": current[
                    "start_timestamp"
                ],
                "end_timestamp": current[
                    "end_timestamp"
                ],
                "duration_seconds": duration,
                "peak_movement_score": (
                    max(current["values"])
                    if event_type.startswith("Excessive")
                    else None
                ),
                "mean_respiratory_motion": (
                    float(np.mean(current["values"]))
                    if event_type.startswith("Respiratory")
                    else None
                ),
                "minimum_respiratory_motion": (
                    min(current["values"])
                    if event_type.startswith("Respiratory")
                    else None
                ),
                "baseline": current["baseline"],
                "reason": (
                    "Movement score exceeded the local baseline for consecutive sampled frames."
                    if event_type.startswith("Excessive")
                    else
                    "Torso respiratory-motion proxy remained substantially below the local baseline for the required duration."
                ),
            }
        )

    return pd.DataFrame(events)


def _research_score(
    frames: pd.DataFrame,
    movement_events: pd.DataFrame,
    respiratory_events: pd.DataFrame,
) -> dict:
    posture_series = frames.get("confirmed_posture", frames["posture"])
    posture_series = posture_series.where(posture_series.notna())
    transitions = int(
        posture_series.dropna().ne(posture_series.dropna().shift()).sum() - 1
    )
    transitions = max(0, transitions)

    movement_penalty = min(
        30,
        len(movement_events) * 5,
    )

    posture_penalty = min(
        25,
        transitions * 2,
    )

    respiratory_penalty = min(
        25,
        len(respiratory_events) * 8,
    )

    final_score = max(
        0,
        min(
            100,
            100
            - movement_penalty
            - posture_penalty
            - respiratory_penalty,
        ),
    )

    return {
        "base_score": 100,
        "score": int(final_score),
        "movement_penalty": int(movement_penalty),
        "posture_penalty": int(posture_penalty),
        "respiratory_penalty": int(respiratory_penalty),
        "reasons": [
            (
                f"{len(movement_events)} excessive-movement "
                "candidate event(s)"
            ),
            (
                f"{transitions} posture transition(s)"
            ),
            (
                f"{len(respiratory_events)} continuous "
                "respiratory-pause candidate event(s)"
            ),
        ],
        "disclaimer": (
            "Score calculation is a transparent research heuristic "
            "and is not a clinical sleep-quality measurement."
        ),
    }


def analyze_video(
    video_path: str | Path,
    model: TrainedPostureModel,
    sample_seconds: float = 2.0,
    pose_estimator: PoseEstimator | None = None,
    night_pose_enhancement: bool = True,
) -> VideoAnalysis:
    if sample_seconds <= 0:
        raise ValueError(
            "sample_seconds must be greater than zero."
        )

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(
            f"Cannot open video: {video_path}"
        )

    fps = float(
        capture.get(cv2.CAP_PROP_FPS)
    )

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    frame_step = max(
        1,
        int(round(fps * sample_seconds)),
    )

    rows = []
    evidence_frames = []
    previous_gray = None
    previous_torso = None
    previous_skeleton = None
    previous_skeleton_time = None
    previous_skeleton_validity = 0

    posture_history: deque[tuple[str, float]] = deque(
        maxlen=int(getattr(cfg, "TEMPORAL_POSTURE_SMOOTHING_SAMPLES", 3))
    )
    confirmed_posture = None
    pending_posture = None
    pending_count = 0
    confirmed_transitions = []
    frame_index = 0

    reuse_seconds = float(
        getattr(
            cfg,
            "TEMPORAL_SKELETON_FALLBACK_SECONDS",
            3.0,
        )
    )

    try:
        while True:
            readable, frame_bgr = capture.read()

            if not readable or frame_bgr is None:
                break

            if frame_index % frame_step != 0:
                frame_index += 1
                continue

            timestamp = frame_index / fps

            frame_rgb = cv2.cvtColor(
                frame_bgr,
                cv2.COLOR_BGR2RGB,
            )

            gray = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2GRAY,
            )

            movement = _flow_score(
                previous_gray,
                gray,
            )

            prediction = model.predict(frame_rgb)
            raw_posture = prediction.posture
            raw_confidence = float(prediction.confidence)
            posture_history.append((raw_posture, raw_confidence))

            min_confidence = float(getattr(cfg, "TEMPORAL_POSTURE_MIN_CONFIDENCE", 0.45))
            confirmation_samples = int(getattr(cfg, "TEMPORAL_POSTURE_CONFIRMATION_SAMPLES", 2))
            candidate_posture = raw_posture if raw_confidence >= min_confidence else confirmed_posture

            if confirmed_posture is None:
                confirmed_posture = candidate_posture
            elif candidate_posture == confirmed_posture:
                pending_posture = None
                pending_count = 0
            elif candidate_posture is not None:
                if pending_posture == candidate_posture:
                    pending_count += 1
                else:
                    pending_posture = candidate_posture
                    pending_count = 1
                if pending_count >= confirmation_samples:
                    previous_confirmed = confirmed_posture
                    confirmed_posture = candidate_posture
                    confirmed_transitions.append({
                        "timestamp": timestamp,
                        "previous_posture": previous_confirmed,
                        "new_posture": confirmed_posture,
                        "support_confidence": raw_confidence,
                        "reason": "Candidate posture persisted for the required number of samples before confirmation.",
                    })
                    pending_posture = None
                    pending_count = 0

            annotated = frame_rgb.copy()
            skeleton_status = "Skeleton: unavailable"
            fresh_pose_valid = False
            current_observation = None

            if pose_estimator is not None:
                try:
                    inference_rgb = preprocess_pose_image(
                        frame_rgb,
                        enabled=night_pose_enhancement,
                    )

                    observation = pose_estimator.detect(
                        inference_rgb
                    )

                    current_observation = observation
                    valid_landmarks = sum(usable(point) for point in observation.landmarks)
                    fresh_pose_valid = bool(
                        observation.people_detected == 1
                        and valid_landmarks >= int(getattr(cfg, "POSTURE_MIN_REQUIRED_LANDMARKS", 8))
                    )

                    if fresh_pose_valid:
                        annotated = draw_skeleton(frame_rgb, observation)
                        previous_skeleton = observation
                        previous_skeleton_time = timestamp
                        previous_skeleton_validity = valid_landmarks
                        skeleton_status = "Skeleton: detected"
                    elif (
                        movement is not None
                        and movement > float(getattr(cfg, "MOVEMENT_BURST_THRESHOLD", 0.01))
                    ):
                        previous_skeleton = None
                        previous_skeleton_time = None
                        skeleton_status = "Skeleton: unavailable"
                    elif (
                        previous_skeleton is not None
                        and previous_skeleton_time is not None
                        and timestamp - previous_skeleton_time
                        <= reuse_seconds
                    ):
                        annotated = draw_skeleton(frame_rgb, previous_skeleton)
                        skeleton_status = "Skeleton: previous valid pose overlay"

                except Exception:
                    if (
                        previous_skeleton is not None
                        and previous_skeleton_time is not None
                        and timestamp - previous_skeleton_time
                        <= reuse_seconds
                    ):
                        annotated = draw_skeleton(frame_rgb, previous_skeleton)
                        skeleton_status = "Skeleton: previous valid pose overlay"

            annotated = _overlay(
                annotated,
                timestamp,
                prediction,
                skeleton_status,
            )

            height, width = gray.shape

            x0 = int(width * 0.25)
            x1 = int(width * 0.75)
            y0 = int(height * 0.25)
            y1 = int(height * 0.80)

            torso = gray[y0:y1, x0:x1]
            respiratory_motion = None
            respiratory_valid = False

            if torso.size and fresh_pose_valid:
                current_torso = cv2.resize(
                    torso,
                    (64, 64),
                    interpolation=cv2.INTER_AREA,
                )

                if previous_torso is not None:
                    respiratory_motion = float(
                        np.mean(
                            np.abs(
                                current_torso.astype(
                                    np.float32
                                )
                                - previous_torso.astype(
                                    np.float32
                                )
                            )
                        )
                        / 255.0
                    )

                previous_torso = current_torso
                respiratory_valid = respiratory_motion is not None
            else:
                # Invalid pose observations break respiratory continuity.
                previous_torso = None

            rows.append(
                {
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "posture": prediction.posture,
                    "confidence": prediction.confidence,
                    "posture_raw": raw_posture,
                    "posture_raw_confidence": raw_confidence,
                    "confirmed_posture": confirmed_posture,
                    "posture_transition": bool(
                        confirmed_transitions
                        and confirmed_transitions[-1]["timestamp"] == timestamp
                    ),
                    "movement": movement,
                    "respiratory_motion": respiratory_motion,
                    "respiratory_valid": respiratory_valid,
                    "skeleton_status": skeleton_status,
                    "probabilities": prediction.probabilities,
                }
            )

            evidence_frames.append(
                VideoEvidenceFrame(
                    timestamp=timestamp,
                    frame_index=frame_index,
                    original_rgb=frame_rgb,
                    annotated_rgb=annotated,
                    posture=prediction.posture,
                    confidence=prediction.confidence,
                    movement_score=movement,
                    respiratory_motion=respiratory_motion,
                    skeleton_status=skeleton_status,
                    confirmed_posture=confirmed_posture,
                    respiratory_valid=respiratory_valid,
                )
            )

            previous_gray = gray
            frame_index += 1

    finally:
        capture.release()

    frames = pd.DataFrame(rows)

    if frames.empty:
        raise ValueError(
            "No sampled frames were extracted."
        )

    posture_periods = _periods(frames)

    movement_values = frames["movement"].dropna()

    if len(movement_values):
        movement_baseline = float(
            movement_values.median()
        )
        movement_threshold = movement_baseline * 2.0
    else:
        movement_baseline = None
        movement_threshold = None

    movement_rows = []

    if movement_threshold is not None:
        for _, row in frames.iterrows():
            value = row["movement"]

            if (
                value is not None
                and np.isfinite(value)
                and value > movement_threshold
            ):
                movement_rows.append(
                    {
                        "timestamp": row["timestamp"],
                        "value": value,
                        "baseline": movement_baseline,
                    }
                )

    movement_events = _merge_events(
        movement_rows,
        "Excessive Movement Candidate",
        sample_seconds,
        sample_seconds * 1.5,
    )

    respiratory_values = frames[
        "respiratory_motion"
    ].dropna()

    respiratory_event_columns = [
        "event_type",
        "start_timestamp",
        "end_timestamp",
        "duration_seconds",
        "peak_movement_score",
        "mean_respiratory_motion",
        "minimum_respiratory_motion",
        "baseline",
        "reason",
    ]
    respiratory_events = pd.DataFrame(columns=respiratory_event_columns)

    minimum_duration = float(
        getattr(
            cfg,
            "TEMPORAL_RESPIRATORY_MIN_DURATION_SECONDS",
            10.0,
        )
    )

    if len(respiratory_values) >= 4:
        respiratory_baseline = float(
            respiratory_values.median()
        )

        respiratory_threshold = (
            respiratory_baseline * float(
                getattr(cfg, "TEMPORAL_RESPIRATORY_LOW_MOTION_FACTOR", 0.5)
            )
        )

        low_rows = []

        for _, row in frames.iterrows():
            value = row["respiratory_motion"]

            if (
                value is not None
                and np.isfinite(value)
                and value < respiratory_threshold
            ):
                low_rows.append(
                    {
                        "timestamp": row["timestamp"],
                        "value": value,
                        "baseline": respiratory_baseline,
                    }
                )

        grouped = _merge_events(
            low_rows,
            "Respiratory-Pause Candidate",
            sample_seconds,
            sample_seconds,
        )

        if not grouped.empty:
            respiratory_events = grouped.loc[
                grouped["duration_seconds"]
                >= minimum_duration
            ].copy()

    score = _research_score(
        frames,
        movement_events,
        respiratory_events,
    )

    return VideoAnalysis(
        frame_results=frames,
        posture_periods=posture_periods,
        movement_events=movement_events,
        respiratory_events=respiratory_events,
        score=score,
        evidence_frames=evidence_frames,
        confirmed_transitions=confirmed_transitions,
    )
