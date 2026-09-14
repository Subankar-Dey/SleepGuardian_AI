"""Bounded RGB video analysis with pose, movement and posture transitions."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Callable, Iterator
import math
from modules.temporal_analysis import analyze_temporal_events

import cv2
import numpy as np
import pandas as pd

from modules.motion import (
    calculate_flow,
    finalize_temporal_results,
    posture_transition,
)
from modules.pose_estimation import PoseEstimator, usable
from modules.posture import estimate_posture
from modules.preprocessing import preprocess_image
from modules.visualization import draw_skeleton
from utils import config as cfg


ProgressCallback = Callable[[float | None, str], None]


class VideoAnalysisError(ValueError):
    """A video could not be safely decoded or analyzed."""


@dataclass(frozen=True)
class VideoMetadata:
    source_fps: float | None
    total_frames: int | None
    width: int | None
    height: int | None
    estimated_duration_seconds: float | None


@dataclass
class RepresentativeFrame:
    sample_index: int
    timestamp_seconds: float
    frame_index: int
    posture: str
    image_rgb: np.ndarray
    selection_reason: str = "overview"


@dataclass
class VideoAnalysis:
    metadata: VideoMetadata
    frame_results: pd.DataFrame
    representative_frames: list[RepresentativeFrame]
    decoded_frames: int
    analyzed_span_seconds: float
    stop_reason: str
    warnings: list[str]
    motion_summary: dict = field(default_factory=dict)


def _positive_number(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def _positive_integer(value: float) -> int | None:
    number = _positive_number(value)
    return int(number) if number is not None and number >= 1 else None


def _read_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    fps = _positive_number(capture.get(cv2.CAP_PROP_FPS))
    count = _positive_integer(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = _positive_integer(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = _positive_integer(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    return VideoMetadata(
        source_fps=fps,
        total_frames=count,
        width=width,
        height=height,
        estimated_duration_seconds=(
            count / fps if count is not None and fps is not None else None
        ),
    )


@contextmanager
def temporary_video(
    upload: BinaryIO,
    filename: str,
) -> Iterator[Path]:
    suffix = Path(filename).suffix.lower()
    if suffix not in cfg.VIDEO_EXTENSIONS:
        raise VideoAnalysisError("Upload an MP4, AVI, or MOV file.")

    limit = int(cfg.MAX_VIDEO_MB * 1024 * 1024)

    with TemporaryDirectory(prefix="sleepguardian_") as directory:
        path = Path(directory) / f"input{suffix}"
        written = 0

        upload.seek(0)
        try:
            with path.open("wb") as destination:
                while True:
                    chunk = upload.read(cfg.VIDEO_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > limit:
                        raise VideoAnalysisError(
                            f"Video exceeds the {cfg.MAX_VIDEO_MB} MB limit."
                        )
                    destination.write(chunk)
        finally:
            upload.seek(0)

        if written == 0:
            raise VideoAnalysisError("The uploaded video is empty.")

        yield path


def _timestamp(
    capture: cv2.VideoCapture,
    frame_index: int,
    source_fps: float | None,
    previous_timestamp: float | None,
) -> tuple[float, str]:
    raw_seconds = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
    epsilon = cfg.VIDEO_TIMESTAMP_EPSILON

    if (
        math.isfinite(raw_seconds)
        and raw_seconds >= 0
        and (
            previous_timestamp is None
            or raw_seconds > previous_timestamp + epsilon
        )
    ):
        return raw_seconds, "opencv_pos_msec"

    if source_fps is not None:
        derived = frame_index / source_fps
        if (
            previous_timestamp is None
            or derived > previous_timestamp + epsilon
        ):
            return derived, "frame_index/source_fps"

    raise VideoAnalysisError(
        "Video timestamps are unavailable or non-increasing, and a valid "
        "source-FPS fallback is unavailable. Try a supported "
        "constant-frame-rate export."
    )


def _prepare_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    if (
        frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.size == 0
    ):
        raise VideoAnalysisError("The decoder returned an invalid color frame.")

    height, width = frame_bgr.shape[:2]

    if height * width > cfg.VIDEO_MAX_FRAME_PIXELS:
        raise VideoAnalysisError(
            "Video frame resolution exceeds the configured safety limit."
        )

    max_side = cfg.VIDEO_MAX_SIDE
    if max_side is not None:
        if max_side <= 0:
            raise VideoAnalysisError("VIDEO_MAX_SIDE must be positive or None.")
        if max(height, width) > max_side:
            factor = max_side / max(height, width)
            frame_bgr = cv2.resize(
                frame_bgr,
                (max(1, round(width * factor)), max(1, round(height * factor))),
                interpolation=cv2.INTER_AREA,
            )

    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

# modules/video_processing.py
# Add this function after _prepare_rgb().

def calculate_respiratory_roi_motion(
    previous_rgb: np.ndarray | None,
    current_rgb: np.ndarray,
    previous_roi_gray: np.ndarray | None,
    observation,
) -> dict:
    """Calculate research-only MediaPipe torso ROI motion."""
    unavailable = {
        "respiratory_motion_valid": False,
        "respiratory_motion_proxy": np.nan,
        "respiratory_motion_status": "unavailable",
        "respiratory_roi_gray": None,
    }

    if previous_rgb is None:
        unavailable["respiratory_motion_status"] = (
            "no_previous_frame"
        )
        return unavailable

    if (
        current_rgb is None
        or current_rgb.ndim != 3
        or current_rgb.shape[2] != 3
        or current_rgb.size == 0
    ):
        unavailable["respiratory_motion_status"] = (
            "invalid_current_frame"
        )
        return unavailable

    if observation.people_detected != 1:
        unavailable["respiratory_motion_status"] = (
            "person_detection_unavailable"
        )
        return unavailable

    landmarks = {
        point.index: point
        for point in observation.landmarks
    }

    required = (11, 12, 23, 24)

    if not all(
        index in landmarks and usable(landmarks[index])
        for index in required
    ):
        unavailable["respiratory_motion_status"] = (
            "required_torso_landmarks_unusable"
        )
        return unavailable

    height, width = current_rgb.shape[:2]

    points = {
        index: np.array(
            [
                landmarks[index].x * width,
                landmarks[index].y * height,
            ],
            dtype=np.float32,
        )
        for index in required
    }

    shoulder_center = (
        points[11] + points[12]
    ) / 2.0

    hip_center = (
        points[23] + points[24]
    ) / 2.0

    torso_length = float(
        np.linalg.norm(hip_center - shoulder_center)
    )

    if not np.isfinite(torso_length) or torso_length <= 2.0:
        unavailable["respiratory_motion_status"] = (
            "invalid_torso_geometry"
        )
        return unavailable

    center = (
        shoulder_center * 0.40
        + hip_center * 0.60
    )

    roi_width = max(8, int(torso_length * 0.90))
    roi_height = max(8, int(torso_length * 0.70))

    x0 = max(0, int(center[0] - roi_width / 2))
    y0 = max(0, int(center[1] - roi_height / 2))
    x1 = min(width, int(center[0] + roi_width / 2))
    y1 = min(height, int(center[1] + roi_height / 2))

    if x1 <= x0 or y1 <= y0:
        unavailable["respiratory_motion_status"] = (
            "roi_outside_frame"
        )
        return unavailable

    try:
        roi = current_rgb[y0:y1, x0:x1]

        if roi.size == 0:
            unavailable["respiratory_motion_status"] = (
                "empty_roi"
            )
            return unavailable

        current_gray = cv2.cvtColor(
            np.ascontiguousarray(roi),
            cv2.COLOR_RGB2GRAY,
        )

        current_gray = cv2.resize(
            current_gray,
            (
                cfg.TEMPORAL_ROI_SIZE,
                cfg.TEMPORAL_ROI_SIZE,
            ),
            interpolation=cv2.INTER_AREA,
        )
    except cv2.error:
        unavailable["respiratory_motion_status"] = (
            "roi_preprocessing_failed"
        )
        return unavailable

    if (
        previous_roi_gray is None
        or previous_roi_gray.shape != current_gray.shape
    ):
        return {
            "respiratory_motion_valid": False,
            "respiratory_motion_proxy": np.nan,
            "respiratory_motion_status": "no_previous_roi",
            "respiratory_roi_gray": current_gray,
        }

    previous_float = previous_roi_gray.astype(np.float32)
    current_float = current_gray.astype(np.float32)

    if not (
        np.isfinite(previous_float).all()
        and np.isfinite(current_float).all()
    ):
        unavailable["respiratory_motion_status"] = (
            "nonfinite_roi"
        )
        return unavailable

    proxy = float(
        np.mean(
            np.abs(current_float - previous_float)
        ) / 255.0
    )

    if not np.isfinite(proxy):
        unavailable["respiratory_motion_status"] = (
            "nonfinite_motion_proxy"
        )
        return unavailable

    return {
        "respiratory_motion_valid": True,
        "respiratory_motion_proxy": proxy,
        "respiratory_motion_status": "valid",
        "respiratory_roi_gray": current_gray,
    }


def analyze_video(
    path: Path,
    estimator: PoseEstimator,
    analysis_fps: float,
    enhance_contrast: bool = False,
    overhead_lying_confirmed: bool = False,
    progress: ProgressCallback | None = None,
) -> VideoAnalysis:
    if not math.isfinite(analysis_fps) or not (
        cfg.VIDEO_MIN_ANALYSIS_FPS
        <= analysis_fps
        <= cfg.VIDEO_MAX_ANALYSIS_FPS
    ):
        raise VideoAnalysisError("Analysis FPS is outside the configured range.")

    if (
        cfg.VIDEO_MAX_DURATION_SECONDS <= 0
        or cfg.VIDEO_MAX_PROCESSED_FRAMES < 1
        or cfg.VIDEO_MAX_DECODED_FRAMES < 1
        or cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES < 2
        or cfg.VIDEO_MAX_HIGHLIGHT_FRAMES < 2
        or cfg.FLOW_MAX_SIDE < cfg.FLOW_POLY_N
        or cfg.FLOW_MAX_INTERVAL_SECONDS <= 0
        or cfg.MOVEMENT_BURST_THRESHOLD <= 0
        or cfg.MOVEMENT_BURST_MIN_DURATION_SECONDS <= 0
    ):
        raise VideoAnalysisError("Invalid video/motion limits in config.")

    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            raise VideoAnalysisError(
                "OpenCV cannot open this video. It may be corrupt or "
                "use an unsupported codec."
            )

        metadata = _read_metadata(capture)

        if (
            metadata.width is not None
            and metadata.height is not None
            and metadata.width * metadata.height > cfg.VIDEO_MAX_FRAME_PIXELS
        ):
            raise VideoAnalysisError("Reported video resolution is too large.")

        rows: list[dict] = []
        representatives: list[RepresentativeFrame] = []
        highlights: deque[RepresentativeFrame] = deque(
            maxlen=cfg.VIDEO_MAX_HIGHLIGHT_FRAMES
        )

        representative_stride = 1
        previous_rgb: np.ndarray | None = None
        previous_row: dict | None = None
        previous_display: RepresentativeFrame | None = None

        previous_respiratory_roi_gray = None

        first_timestamp: float | None = None
        previous_decoded_timestamp: float | None = None
        next_sample_time: float | None = None
        decoded = 0
        fallback_used = False
        warnings: list[str] = []
        stop_reason = "Decoder reached end of stream or stopped reading."

        high_duration = 0.0
        high_before: RepresentativeFrame | None = None
        high_highlighted = False

        budget = cfg.VIDEO_MAX_DURATION_SECONDS
        if metadata.estimated_duration_seconds is not None:
            budget = min(budget, metadata.estimated_duration_seconds)

        def report(elapsed: float) -> None:
            if progress is not None:
                fraction = max(
                    elapsed / budget,
                    len(rows) / cfg.VIDEO_MAX_PROCESSED_FRAMES,
                    decoded / cfg.VIDEO_MAX_DECODED_FRAMES,
                )
                progress(
                    min(max(fraction, 0.0), 0.99),
                    f"Decoded {decoded:,} frames · "
                    f"Analyzed {len(rows):,} samples · "
                    f"Elapsed video time {elapsed:.1f} s",
                )

        def highlight(
            before: RepresentativeFrame | None,
            after: RepresentativeFrame,
            reason: str,
        ) -> None:
            if before is not None:
                highlights.append(
                    replace(before, selection_reason=f"before {reason}")
                )
            highlights.append(
                replace(after, selection_reason=reason)
            )

        while decoded < cfg.VIDEO_MAX_DECODED_FRAMES:
            readable, frame_bgr = capture.read()

            if not readable or frame_bgr is None:
                if decoded == 0:
                    raise VideoAnalysisError(
                        "The video contains zero readable frames."
                    )
                if (
                    metadata.total_frames is not None
                    and decoded < metadata.total_frames - 1
                ):
                    warnings.append(
                        "Decoding stopped before the reported frame count. "
                        "The file may be truncated/corrupt or have inaccurate "
                        "metadata. Results cover readable frames only."
                    )
                break

            frame_index = decoded
            decoded += 1

            timestamp, timestamp_source = _timestamp(
                capture,
                frame_index,
                metadata.source_fps,
                previous_decoded_timestamp,
            )
            previous_decoded_timestamp = timestamp
            fallback_used |= timestamp_source == "frame_index/source_fps"

            if first_timestamp is None:
                first_timestamp = timestamp
                next_sample_time = timestamp

            elapsed = timestamp - first_timestamp

            if elapsed >= cfg.VIDEO_MAX_DURATION_SECONDS:
                stop_reason = "Configured video-duration limit reached."
                break

            if decoded % cfg.VIDEO_PROGRESS_EVERY_DECODED_FRAMES == 0:
                report(elapsed)

            if timestamp + cfg.VIDEO_TIMESTAMP_EPSILON < next_sample_time:
                continue

            rgb = _prepare_rgb(frame_bgr)

            # Optical flow uses the original resized RGB, not CLAHE output
            # or a skeleton image. Missing pose does not imply missing flow.
            motion = calculate_flow(
                previous_rgb,
                rgb,
                (
                    previous_row["timestamp_seconds"]
                    if previous_row is not None else None
                ),
                timestamp,
            )

            processed = preprocess_image(rgb, enhance_contrast)
            observation = estimator.detect(processed)

            respiratory_motion = calculate_respiratory_roi_motion(
                previous_rgb=previous_rgb,
                current_rgb=rgb,
                previous_roi_gray=previous_respiratory_roi_gray,
                observation=observation,
            )

            current_respiratory_roi_gray = respiratory_motion.pop(
             "respiratory_roi_gray",
            None,
            )

            posture = estimate_posture(
                observation, rgb.shape, overhead_lying_confirmed
            )

            points = {point.index: point for point in observation.landmarks}
            torso_usable = all(
                index in points and usable(points[index])
                for index in (11, 12, 23, 24)
            )
            posture_usable = bool(
                observation.people_detected == 1
                and torso_usable
                and posture.label in cfg.POSTURE_CLASSES
                and posture.label != "Unknown"
            )

            row = {
                "timestamp_seconds": timestamp,
                "elapsed_seconds": elapsed,
                "timestamp_source": timestamp_source,
                "frame_index": frame_index,
                "posture": posture.label,
                "posture_usable_estimate": posture_usable,
                "posture_status": (
                    "usable_estimate" if posture_usable else "Unknown"
                ),
                "people_detected": observation.people_detected,
                "usable_landmark_count": sum(
                    usable(point) for point in observation.landmarks
                ),
                "returned_landmark_count": len(observation.landmarks),
                "analysis_width": rgb.shape[1],
                "analysis_height": rgb.shape[0],
                "explanation": posture.explanation,
                "flow_interval_start_seconds": (
                    previous_row["timestamp_seconds"]
                    if previous_row is not None else None
                ),
                **posture.features,
                **motion,
                **respiratory_motion,
            }

            changed = posture_transition(previous_row, row)
            row["posture_transition"] = changed
            row["transition_from"] = (
                previous_row["posture"] if changed else None
            )
            row["transition_to"] = posture.label if changed else None

            sample_index = len(rows)
            rows.append(row)

            display = RepresentativeFrame(
                sample_index=sample_index,
                timestamp_seconds=timestamp,
                frame_index=frame_index,
                posture=posture.label,
                image_rgb=draw_skeleton(rgb, observation),
            )

            if sample_index % representative_stride == 0:
                representatives.append(display)
                if len(representatives) > cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES:
                    representatives = representatives[::2]
                    representative_stride *= 2

            if changed:
                highlight(previous_display, display, "posture transition")

            high = bool(
                motion["flow_valid"]
                and motion["mean_flow_magnitude"]
                >= cfg.MOVEMENT_BURST_THRESHOLD
            )

            if high:
                if high_duration == 0:
                    high_before = previous_display
                high_duration += motion["flow_interval_seconds"]

                if (
                    not high_highlighted
                    and high_duration >= cfg.MOVEMENT_BURST_MIN_DURATION_SECONDS
                ):
                    highlight(high_before, display, "movement burst onset")
                    high_highlighted = True
            else:
                high_duration = 0.0
                high_before = None
                high_highlighted = False

            previous_rgb = rgb
            previous_respiratory_roi_gray = current_respiratory_roi_gray
            previous_row = row
            previous_display = display


            interval = 1.0 / analysis_fps
            next_sample_time = first_timestamp + (
                math.floor(elapsed / interval) + 1
            ) * interval

            report(elapsed)

            if len(rows) >= cfg.VIDEO_MAX_PROCESSED_FRAMES:
                stop_reason = "Configured sampled-frame limit reached."
                break
        else:
            stop_reason = "Configured decoded-frame safety limit reached."

        if not rows:
            raise VideoAnalysisError("No video frames could be analyzed.")

        if (
            previous_display is not None
            and representatives[-1].sample_index != previous_display.sample_index
        ):
            if len(representatives) >= cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES:
                representatives.pop()
            representatives.append(previous_display)

        # Preserve bounded overview + recent significant moments.
        # Unique sample indices keep paired thermal matching compatible.
        selected = {
            item.sample_index: item
            for item in representatives
        }
        for item in highlights:
            selected[item.sample_index] = item
        representatives = [selected[index] for index in sorted(selected)]

        results, motion_summary = finalize_temporal_results(pd.DataFrame(rows))

        temporal_analysis = analyze_temporal_events(
            results,
            posture_window_seconds=cfg.TEMPORAL_POSTURE_WINDOW_SECONDS,
            posture_min_transitions=cfg.TEMPORAL_POSTURE_MIN_TRANSITIONS,
            respiratory_min_duration_seconds=(
                cfg.TEMPORAL_RESPIRATORY_MIN_DURATION_SECONDS
            ),
            respiratory_low_motion_factor=(
                cfg.TEMPORAL_RESPIRATORY_LOW_MOTION_FACTOR
            ),
        )

        motion_summary["temporal_analysis"] = temporal_analysis

        span = float(
            results["timestamp_seconds"].iloc[-1]
            - results["timestamp_seconds"].iloc[0]
        )

        if fallback_used:
            warnings.append(
                "Some timestamps use frame_index/source_fps. This assumes "
                "constant frame rate and may be inaccurate for variable-frame-rate "
                "video. Flow rates and paired timing inherit that limitation."
            )

        if motion_summary["valid_flow_intervals"] == 0:
            warnings.append(
                "No valid optical-flow intervals were available. Movement "
                "intensity is unavailable, not zero. Inspect flow_status."
            )

        if progress is not None:
            progress(1.0, f"Completed: {len(results):,} sampled frames.")

        return VideoAnalysis(
            metadata=metadata,
            frame_results=results,
            representative_frames=representatives,
            decoded_frames=decoded,
            analyzed_span_seconds=span,
            stop_reason=stop_reason,
            warnings=warnings,
            motion_summary=motion_summary,
        )
    finally:
        capture.release()
