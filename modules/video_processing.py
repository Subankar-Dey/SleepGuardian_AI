"""Bounded RGB video analysis with pose, movement and posture transitions."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Callable, Iterator
import math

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
