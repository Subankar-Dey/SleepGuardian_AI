from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Iterator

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


ProgressCallback = Callable[[float, str], None]


class VideoAnalysisError(ValueError):
    """An input or decoder problem that the caller can explain to the user."""


@dataclass(frozen=True)
class VideoMetadata:
    source_fps: float | None = None
    total_frames: int | None = None
    width: int | None = None
    height: int | None = None
    estimated_duration_seconds: float | None = None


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
    sample_index: int = 0

    @property
    def timestamp_seconds(self) -> float:
        return self.timestamp

    @property
    def image_rgb(self) -> np.ndarray:
        return self.annotated_rgb


@dataclass
class VideoAnalysis:
    frame_results: pd.DataFrame
    posture_periods: pd.DataFrame
    movement_events: pd.DataFrame
    respiratory_events: pd.DataFrame
    score: dict
    evidence_frames: list[VideoEvidenceFrame]
    confirmed_transitions: list[dict] | None = None
    metadata: VideoMetadata | None = None
    decoded_frames: int = 0
    warnings: list[str] = field(default_factory=list)
    stop_reason: str = ""

    @property
    def representative_frames(self) -> list[VideoEvidenceFrame]:
        return self.evidence_frames


def save_uploaded_video(uploaded_file, name: str | None = None) -> Path:
    """Copy a bounded upload; the caller owns cleanup of the returned path."""
    upload_name = name or getattr(uploaded_file, "name", "video.mp4")
    if not isinstance(upload_name, str):
        upload_name = "video.mp4"
    suffix = Path(upload_name).suffix.lower() or ".mp4"
    if suffix not in cfg.VIDEO_EXTENSIONS:
        raise VideoAnalysisError(
            "Unsupported video extension. Choose "
            + ", ".join(cfg.VIDEO_EXTENSIONS)
            + "."
        )

    try:
        max_mb = float(cfg.MAX_VIDEO_MB)
        max_bytes = int(max_mb * 1024 * 1024)
        chunk_bytes = int(cfg.VIDEO_COPY_CHUNK_BYTES)
    except (TypeError, ValueError, OverflowError) as error:
        raise VideoAnalysisError("Upload size/copy limits must be finite in config.") from error
    if not math.isfinite(max_mb) or max_bytes < 1 or chunk_bytes < 1:
        raise VideoAnalysisError("Upload size/copy limits must be positive in config.")
    reported_size = getattr(uploaded_file, "size", None)
    if reported_size is not None:
        try:
            reported_size = float(reported_size)
        except (TypeError, ValueError, OverflowError) as error:
            raise VideoAnalysisError("The upload reported an invalid file size.") from error
    if reported_size is not None and (
        not math.isfinite(reported_size) or reported_size < 0
    ):
        raise VideoAnalysisError("The upload reported an invalid file size.")
    if reported_size is not None and reported_size > max_bytes:
        raise VideoAnalysisError(
            f"Video exceeds the {max_mb:g} MB upload limit. Trim it first."
        )

    buffer = None
    position = None
    temporary_path = None
    try:
        if isinstance(uploaded_file, (bytes, bytearray, memoryview)):
            buffer = memoryview(uploaded_file).cast("B")
        elif not callable(getattr(uploaded_file, "read", None)):
            if not callable(getattr(uploaded_file, "getbuffer", None)):
                raise VideoAnalysisError("Upload must be a binary file or bytes.")
            buffer = memoryview(uploaded_file.getbuffer()).cast("B")
        else:
            try:
                position = uploaded_file.tell()
                uploaded_file.seek(0)
            except (AttributeError, OSError, ValueError):
                position = None

        with NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            copied = 0
            while True:
                # Read at most one byte beyond the budget to detect overflow.
                read_size = min(chunk_bytes, max_bytes - copied + 1)
                chunk = (
                    buffer[copied:copied + read_size]
                    if buffer is not None
                    else uploaded_file.read(read_size)
                )
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise VideoAnalysisError("Upload must provide binary video data.")
                if not len(chunk):
                    break
                copied += len(chunk)
                if copied > max_bytes:
                    raise VideoAnalysisError(
                        f"Video exceeds the {max_mb:g} MB upload limit. Trim it first."
                    )
                temporary.write(chunk)
            if not copied:
                raise VideoAnalysisError("The uploaded video is empty. Choose a readable video.")
    except Exception as error:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if isinstance(error, VideoAnalysisError):
            raise
        if isinstance(error, OSError):
            raise VideoAnalysisError(
                "Could not copy the video to temporary storage. Check available disk space and retry."
            ) from error
        raise VideoAnalysisError(
            "Could not read the uploaded video as binary data. Choose a valid video and retry."
        ) from error
    finally:
        if buffer is not None:
            buffer.release()
        if position is not None:
            try:
                uploaded_file.seek(position)
            except (AttributeError, OSError, ValueError):
                pass

    return temporary_path


@contextmanager
def temporary_video(uploaded, name: str | None = None) -> Iterator[Path]:
    """Keep an uploaded video only for the lifetime of the analysis context."""
    path = save_uploaded_video(uploaded, name=name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _read_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    """Read decoder metadata without inventing values for missing fields."""
    def capture_value(property_id: int) -> float | None:
        try:
            raw_value = float(capture.get(property_id))
        except (TypeError, ValueError, OverflowError):
            return None
        return raw_value if math.isfinite(raw_value) else None

    raw_fps = capture_value(cv2.CAP_PROP_FPS)
    source_fps = raw_fps if raw_fps is not None and raw_fps > 0 else None

    raw_frames = capture_value(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = (
        int(raw_frames)
        if raw_frames is not None and raw_frames >= 1
        else None
    )

    raw_width = capture_value(cv2.CAP_PROP_FRAME_WIDTH)
    raw_height = capture_value(cv2.CAP_PROP_FRAME_HEIGHT)
    width = int(raw_width) if raw_width is not None and raw_width >= 1 else None
    height = int(raw_height) if raw_height is not None and raw_height >= 1 else None

    estimated_duration = (
        total_frames / source_fps
        if total_frames is not None and source_fps is not None
        else None
    )
    if estimated_duration is not None and not math.isfinite(estimated_duration):
        estimated_duration = None
    return VideoMetadata(
        source_fps=source_fps,
        total_frames=total_frames,
        width=width,
        height=height,
        estimated_duration_seconds=estimated_duration,
    )


def _timestamp(
    capture: cv2.VideoCapture,
    frame_index: int,
    source_fps: float | None,
    previous_timestamp: float | None,
) -> tuple[float, str]:
    """Return a timestamp and document whether it is FPS-derived or decoder-derived.

    A valid source FPS intentionally preserves the historical ``frame_index / fps``
    behavior.  Decoder time is used only when FPS is unavailable and the decoder
    reports finite, strictly increasing timestamps.  Repeated/invalid decoder time is
    rejected instead of being replaced by a made-up frame rate.
    """
    if source_fps is not None and math.isfinite(source_fps) and source_fps > 0:
        try:
            timestamp = frame_index / source_fps
        except OverflowError as error:
            raise VideoAnalysisError(
                "Reported FPS cannot produce finite video timestamps. Re-encode the video."
            ) from error
        if not math.isfinite(timestamp):
            raise VideoAnalysisError(
                "Reported FPS cannot produce finite video timestamps. Re-encode the video."
            )
        return float(timestamp), "frame_index/source_fps"

    try:
        decoder_milliseconds = float(capture.get(cv2.CAP_PROP_POS_MSEC))
    except (TypeError, ValueError, OverflowError):
        decoder_milliseconds = math.nan
    timestamp = decoder_milliseconds / 1000.0
    if (
        not math.isfinite(timestamp)
        or timestamp < 0
        or (previous_timestamp is not None and timestamp <= previous_timestamp)
    ):
        raise VideoAnalysisError(
            "Video timing is unavailable: the decoder reported no reliable FPS "
            "or increasing timestamp. Re-encode the video with timing metadata."
        )
    return timestamp, "decoder_time"


def _prepare_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a thermal BGR frame for bounded display evidence only."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise VideoAnalysisError("Cannot prepare an invalid thermal video frame for display.")
    if image_bgr.shape[0] * image_bgr.shape[1] > cfg.VIDEO_MAX_FRAME_PIXELS:
        raise VideoAnalysisError("Thermal display frame exceeds the configured pixel limit.")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    max_side = int(getattr(cfg, "VIDEO_MAX_SIDE", 0))
    if max_side > 0 and max(image_rgb.shape[:2]) > max_side:
        scale = max_side / max(image_rgb.shape[:2])
        image_rgb = cv2.resize(
            image_rgb,
            (max(1, int(round(image_rgb.shape[1] * scale))),
             max(1, int(round(image_rgb.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return image_rgb


def _validate_video_limits(sample_seconds: float) -> float:
    if isinstance(sample_seconds, (bool, str, bytes)):
        raise VideoAnalysisError("sample_seconds must be a finite number greater than zero.")
    try:
        sample_seconds = float(sample_seconds)
    except (TypeError, ValueError, OverflowError) as error:
        raise VideoAnalysisError(
            "sample_seconds must be a finite number greater than zero."
        ) from error
    if not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise VideoAnalysisError("sample_seconds must be finite and greater than zero.")

    try:
        max_duration = float(cfg.VIDEO_MAX_DURATION_SECONDS)
        max_processed = int(cfg.VIDEO_MAX_PROCESSED_FRAMES)
        max_decoded = int(cfg.VIDEO_MAX_DECODED_FRAMES)
        max_representatives = int(cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES)
        min_fps = float(cfg.VIDEO_MIN_ANALYSIS_FPS)
        max_fps = float(cfg.VIDEO_MAX_ANALYSIS_FPS)
        max_pixels = int(cfg.VIDEO_MAX_FRAME_PIXELS)
        progress_every = int(cfg.VIDEO_PROGRESS_EVERY_DECODED_FRAMES)
        epsilon = float(cfg.VIDEO_TIMESTAMP_EPSILON)
    except (TypeError, ValueError, OverflowError) as error:
        raise VideoAnalysisError("Video safety limits must contain finite numbers in config.") from error
    if (
        not math.isfinite(max_duration)
        or max_duration <= 0
        or max_processed < 1
        or max_decoded < 1
        or max_representatives < 2
        or not math.isfinite(min_fps)
        or not math.isfinite(max_fps)
        or min_fps <= 0
        or max_fps < min_fps
        or progress_every < 1
        or max_pixels < 1
        or not math.isfinite(epsilon)
        or epsilon < 0
    ):
        raise VideoAnalysisError(
            "Video safety limits are invalid. Check the duration, frame, pixel and sampling limits in config."
        )
    return sample_seconds


def _retain_evidence(
    evidence_frames: list[VideoEvidenceFrame],
    frame: VideoEvidenceFrame,
    limit: int,
) -> None:
    """Keep bounded representative arrays while preserving the first and latest sample."""
    evidence_frames.append(frame)
    if len(evidence_frames) <= limit:
        return
    # Drop the most densely covered interior sample, never either endpoint.
    remove_index = min(
        range(1, len(evidence_frames) - 1),
        key=lambda index: (
            evidence_frames[index + 1].sample_index
            - evidence_frames[index - 1].sample_index
        ),
    )
    evidence_frames.pop(remove_index)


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

        if pd.isna(next_posture) or pd.isna(current_posture):
            same_posture = pd.isna(next_posture) and pd.isna(current_posture)
        else:
            same_posture = next_posture == current_posture
        if same_posture:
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
    progress: ProgressCallback | None = None,
) -> VideoAnalysis:
    sample_seconds = _validate_video_limits(sample_seconds)
    if progress is not None and not callable(progress):
        raise VideoAnalysisError("progress must be a callback accepting a fraction and message.")

    rows = []
    evidence_frames = []
    previous_gray = None
    previous_torso = None
    previous_skeleton = None
    previous_skeleton_time = None
    previous_timestamp = None
    first_timestamp = None
    next_sample_timestamp = 0.0
    warnings: list[str] = []
    stop_reason = "Video decoder reached EOF or stopped reading."

    posture_history: deque[tuple[str, float]] = deque(
        maxlen=int(getattr(cfg, "TEMPORAL_POSTURE_SMOOTHING_SAMPLES", 3))
    )
    confirmed_posture = None
    pending_posture = None
    pending_count = 0
    confirmed_transitions = []
    frame_index = 0
    decoded_frames = 0
    sample_index = 0
    max_evidence = int(cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES)

    reuse_seconds = float(
        getattr(
            cfg,
            "TEMPORAL_SKELETON_FALLBACK_SECONDS",
            3.0,
        )
    )

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise VideoAnalysisError(
                f"Cannot open video: {video_path}. Check the file path and supported codec."
            )

        metadata = _read_metadata(capture)
        if (
            metadata.width is not None
            and metadata.height is not None
            and metadata.width * metadata.height > cfg.VIDEO_MAX_FRAME_PIXELS
        ):
            raise VideoAnalysisError(
                "Video resolution exceeds the configured pixel limit. Resize it before analysis."
            )

        fps = metadata.source_fps
        if fps is not None and not math.isfinite(fps * sample_seconds):
            raise VideoAnalysisError("Reported video FPS is invalid. Re-encode the video.")
        frame_step = (
            max(1, int(round(fps * sample_seconds)))
            if fps is not None
            else None
        )

        while True:
            if decoded_frames >= int(cfg.VIDEO_MAX_DECODED_FRAMES):
                stop_reason = "Decoded-frame safety limit reached."
                warnings.append(
                    "Analysis stopped at the configured decoded-frame safety limit."
                )
                break

            readable, frame_bgr = capture.read()

            if not readable or frame_bgr is None:
                stop_reason = "Video decoder reached EOF or stopped reading."
                if (
                    metadata.total_frames is not None
                    and decoded_frames < metadata.total_frames
                ):
                    warnings.append(
                        "Video decoding stopped before the reported frame count. "
                        "The file may be truncated/corrupt, or its metadata may be inaccurate."
                    )
                break

            decoded_frames += 1
            if (
                not isinstance(frame_bgr, np.ndarray)
                or frame_bgr.ndim != 3
                or frame_bgr.shape[2] != 3
                or frame_bgr.size == 0
                or frame_bgr.dtype != np.uint8
            ):
                raise VideoAnalysisError(
                    "The decoder returned an invalid RGB video frame. Re-encode the video."
                )
            if frame_bgr.shape[0] * frame_bgr.shape[1] > cfg.VIDEO_MAX_FRAME_PIXELS:
                raise VideoAnalysisError(
                    "Decoded video frame exceeds the pixel limit. Resize the video first."
                )

            timestamp, timestamp_source = _timestamp(
                capture,
                frame_index,
                metadata.source_fps,
                previous_timestamp,
            )
            previous_timestamp = timestamp
            if first_timestamp is None:
                first_timestamp = timestamp
            elapsed_seconds = max(0.0, timestamp - first_timestamp)

            if elapsed_seconds >= float(cfg.VIDEO_MAX_DURATION_SECONDS):
                stop_reason = "Video duration limit reached."
                warnings.append(
                    "Analysis stopped at the configured video duration limit."
                )
                break

            if progress is not None and (
                decoded_frames % int(cfg.VIDEO_PROGRESS_EVERY_DECODED_FRAMES) == 0
            ):
                progress(
                    min(
                        max(
                            elapsed_seconds / float(cfg.VIDEO_MAX_DURATION_SECONDS),
                            decoded_frames / int(cfg.VIDEO_MAX_DECODED_FRAMES),
                            len(rows) / int(cfg.VIDEO_MAX_PROCESSED_FRAMES),
                        ),
                        0.99,
                    ),
                    f"Video: decoded {decoded_frames:,} frames; sampled {len(rows):,}",
                )

            if frame_step is not None and frame_index % frame_step != 0:
                frame_index += 1
                continue

            if frame_step is None:
                if (
                    elapsed_seconds + float(cfg.VIDEO_TIMESTAMP_EPSILON)
                    < next_sample_timestamp
                ):
                    frame_index += 1
                    continue
                next_sample_timestamp = (
                    math.floor(elapsed_seconds / sample_seconds) + 1
                ) * sample_seconds

            frame_rgb = cv2.cvtColor(
                frame_bgr,
                cv2.COLOR_BGR2RGB,
            )

            gray = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2GRAY,
            )

            if previous_gray is not None and previous_gray.shape != gray.shape:
                raise VideoAnalysisError(
                    "Video resolution changed between samples. Re-encode at a fixed resolution."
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
            if pose_estimator is not None:
                try:
                    inference_rgb = preprocess_pose_image(
                        frame_rgb,
                        enabled=night_pose_enhancement,
                    )

                    observation = pose_estimator.detect(
                        inference_rgb
                    )

                    valid_landmarks = sum(usable(point) for point in observation.landmarks)
                    fresh_pose_valid = bool(
                        observation.people_detected == 1
                        and valid_landmarks >= int(getattr(cfg, "POSTURE_MIN_REQUIRED_LANDMARKS", 8))
                    )

                    if fresh_pose_valid:
                        annotated = draw_skeleton(frame_rgb, observation)
                        previous_skeleton = observation
                        previous_skeleton_time = timestamp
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
                    "timestamp_seconds": timestamp,
                    "elapsed_seconds": elapsed_seconds,
                    "timestamp_source": timestamp_source,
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

            evidence_frame = VideoEvidenceFrame(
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
                sample_index=sample_index,
            )

            _retain_evidence(
                evidence_frames,
                evidence_frame,
                max_evidence,
            )
            sample_index += 1

            if progress is not None:
                progress(
                    min(
                        max(
                            elapsed_seconds / float(cfg.VIDEO_MAX_DURATION_SECONDS),
                            decoded_frames / int(cfg.VIDEO_MAX_DECODED_FRAMES),
                            len(rows) / int(cfg.VIDEO_MAX_PROCESSED_FRAMES),
                        ),
                        0.99,
                    ),
                    f"Video: decoded {decoded_frames:,} frames; sampled {len(rows):,}",
                )

            previous_gray = gray
            frame_index += 1

            if len(rows) >= int(cfg.VIDEO_MAX_PROCESSED_FRAMES):
                stop_reason = "Sampled-frame limit reached."
                warnings.append(
                    "Analysis stopped at the configured sampled-frame limit."
                )
                break

    except cv2.error as error:
        raise VideoAnalysisError(
            "OpenCV could not decode or process this video. Re-encode it with a supported "
            "codec and fixed resolution, then retry."
        ) from error
    finally:
        capture.release()

    frames = pd.DataFrame(rows)

    if frames.empty:
        raise VideoAnalysisError(
            "No sampled frames were extracted. The video may be empty, too short, "
            "or incompatible with the decoder."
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

    if any(source == "decoder_time" for source in frames["timestamp_source"]):
        warnings.append(
            "Source FPS was unavailable; timestamps use decoder-reported time. "
            "Timing is only as reliable as the video decoder metadata."
        )
    else:
        warnings.append(
            "Timestamps use frame_index/source_fps, preserving the RGB analysis timing. "
            "This assumes constant frame rate; variable-frame-rate timing may be inaccurate."
        )

    if progress is not None:
        progress(1.0, "Video analysis completed.")

    return VideoAnalysis(
        frame_results=frames,
        posture_periods=posture_periods,
        movement_events=movement_events,
        respiratory_events=respiratory_events,
        score=score,
        evidence_frames=evidence_frames,
        confirmed_transitions=confirmed_transitions,
        metadata=metadata,
        decoded_frames=decoded_frames,
        warnings=warnings,
        stop_reason=stop_reason,
    )
