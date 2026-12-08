"""Thermal-only sampling and timestamp matching to existing RGB results."""

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np
import pandas as pd

from modules.video_processing import (
    ProgressCallback,
    VideoAnalysis,
    VideoAnalysisError,
    VideoMetadata,
    _prepare_rgb,
    _read_metadata,
    _timestamp,
)
from utils import config as cfg
from utils import modality_config as mcfg


@dataclass
class ThermalFrame:
    frame_index: int
    timestamp_seconds: float
    elapsed_seconds: float
    timestamp_source: str
    image_bgr: np.ndarray


@dataclass
class ThermalDisplay:
    sample_index: int
    frame_index: int
    timestamp_seconds: float
    image_rgb: np.ndarray


@dataclass
class ThermalResult:
    metadata: VideoMetadata
    table: pd.DataFrame
    representatives: list[ThermalDisplay]
    decoded_frames: int
    stop_reason: str
    warnings: list[str]


class ThermalReader:
    """Sequential decoder with the existing project's safety limits."""

    def __init__(self, path: Path) -> None:
        self.capture = cv2.VideoCapture(str(path))

        if not self.capture.isOpened():
            self.capture.release()
            raise VideoAnalysisError(
                "Cannot open the thermal video. Check the file and codec."
            )

        try:
            self.metadata = _read_metadata(self.capture)

            if (
                self.metadata.width is not None
                and self.metadata.height is not None
                and self.metadata.width * self.metadata.height
                > cfg.VIDEO_MAX_FRAME_PIXELS
            ):
                raise VideoAnalysisError(
                    "Thermal video resolution exceeds the configured limit."
                )

            if (
                cfg.VIDEO_MAX_DURATION_SECONDS <= 0
                or cfg.VIDEO_MAX_DECODED_FRAMES < 1
            ):
                raise VideoAnalysisError("Invalid video limits in config.")

        except Exception:
            self.capture.release()
            raise

        self.decoded = 0
        self.first_timestamp: float | None = None
        self.previous_timestamp: float | None = None
        self.finished = False
        self.stop_reason = "Requested analysis completed."
        self.warnings: list[str] = []
        self.fallback_used = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.capture.release()

    def read(self) -> ThermalFrame | None:
        if self.finished:
            return None

        if self.decoded >= cfg.VIDEO_MAX_DECODED_FRAMES:
            self.finished = True
            self.stop_reason = "Thermal decoded-frame safety limit reached."
            return None

        readable, image = self.capture.read()

        if not readable or image is None:
            self.finished = True
            self.stop_reason = "Thermal decoder reached EOF or stopped reading."

            if self.decoded == 0:
                raise VideoAnalysisError(
                    "The thermal video contains zero readable frames."
                )

            count = self.metadata.total_frames
            if count is not None and self.decoded < count - 1:
                self.warnings.append(
                    "Thermal decoding stopped before the reported frame "
                    "count. The file may be truncated/corrupt, or its "
                    "metadata may be inaccurate."
                )
            return None

        frame_index = self.decoded
        self.decoded += 1

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise VideoAnalysisError(
                "The thermal decoder returned an invalid video frame."
            )

        if image.shape[0] * image.shape[1] > cfg.VIDEO_MAX_FRAME_PIXELS:
            raise VideoAnalysisError(
                "Decoded thermal frame exceeds the configured pixel limit."
            )

        timestamp, source = _timestamp(
            self.capture,
            frame_index,
            self.metadata.source_fps,
            self.previous_timestamp,
        )
        self.previous_timestamp = timestamp
        self.fallback_used |= source == "frame_index/source_fps"

        if self.first_timestamp is None:
            self.first_timestamp = timestamp

        elapsed = timestamp - self.first_timestamp

        if elapsed >= cfg.VIDEO_MAX_DURATION_SECONDS:
            self.finished = True
            self.stop_reason = "Thermal duration limit reached."
            return None

        return ThermalFrame(
            frame_index=frame_index,
            timestamp_seconds=timestamp,
            elapsed_seconds=elapsed,
            timestamp_source=source,
            image_bgr=image,
        )

    def result_warnings(self) -> list[str]:
        warnings = list(self.warnings)
        if self.fallback_used:
            warnings.append(
                "Thermal timing used frame_index/source_fps for at least "
                "one decoded frame. This assumes constant frame rate; "
                "variable-frame-rate timing may be inaccurate."
            )
        return warnings


def _display_frame(
    frame: ThermalFrame,
    sample_index: int,
) -> ThermalDisplay:
    # Conversion is for screen display only. It does not reinterpret the
    # input as an ordinary visible-light camera or recover temperatures.
    return ThermalDisplay(
        sample_index=sample_index,
        frame_index=frame.frame_index,
        timestamp_seconds=frame.timestamp_seconds,
        image_rgb=_prepare_rgb(frame.image_bgr),
    )


def _validate_sampling(analysis_fps: float) -> None:
    if not math.isfinite(analysis_fps) or not (
        cfg.VIDEO_MIN_ANALYSIS_FPS
        <= analysis_fps
        <= cfg.VIDEO_MAX_ANALYSIS_FPS
    ):
        raise VideoAnalysisError("Analysis FPS is outside the configured range.")

    if (
        cfg.VIDEO_MAX_PROCESSED_FRAMES < 1
        or cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES < 2
    ):
        raise VideoAnalysisError("Invalid sample/representative limits.")


def analyze_thermal_video(
    path: Path,
    analysis_fps: float,
    progress: ProgressCallback | None = None,
) -> ThermalResult:
    """Sample thermal video without pose inference or motion analysis."""
    _validate_sampling(analysis_fps)

    rows: list[dict] = []
    representatives: list[ThermalDisplay] = []
    representative_stride = 1
    last_display: ThermalDisplay | None = None
    next_sample_elapsed = 0.0

    with ThermalReader(path) as reader:
        while True:
            frame = reader.read()
            if frame is None:
                break

            if progress is not None and (
                reader.decoded % cfg.VIDEO_PROGRESS_EVERY_DECODED_FRAMES == 0
            ):
                progress(
                    min(
                        frame.elapsed_seconds / cfg.VIDEO_MAX_DURATION_SECONDS,
                        0.99,
                    ),
                    f"Thermal: decoded {reader.decoded:,} frames; "
                    f"sampled {len(rows):,}",
                )

            if (
                frame.elapsed_seconds + cfg.VIDEO_TIMESTAMP_EPSILON
                < next_sample_elapsed
            ):
                continue

            sample_index = len(rows)
            rows.append(
                {
                    "modality": "Thermal",
                    "timestamp_seconds": frame.timestamp_seconds,
                    "elapsed_seconds": frame.elapsed_seconds,
                    "timestamp_source": frame.timestamp_source,
                    "frame_index": frame.frame_index,
                    "pose_assessed": False,
                    "pose_status": mcfg.THERMAL_POSE_STATUS,
                    "posture": "Not assessed",
                    "people_detected": None,
                    "usable_landmark_count": None,
                }
            )

            interval = 1.0 / analysis_fps
            next_sample_elapsed = (
                math.floor(frame.elapsed_seconds / interval) + 1
            ) * interval

            last_display = _display_frame(frame, sample_index)

            if sample_index % representative_stride == 0:
                representatives.append(last_display)
                if len(representatives) > cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES:
                    representatives = representatives[::2]
                    representative_stride *= 2

            if progress is not None:
                progress(
                    min(
                        max(
                            frame.elapsed_seconds
                            / cfg.VIDEO_MAX_DURATION_SECONDS,
                            len(rows) / cfg.VIDEO_MAX_PROCESSED_FRAMES,
                        ),
                        0.99,
                    ),
                    f"Thermal: {len(rows):,} samples",
                )

            if len(rows) >= cfg.VIDEO_MAX_PROCESSED_FRAMES:
                reader.stop_reason = "Thermal sampled-frame limit reached."
                break

        if not rows:
            raise VideoAnalysisError("No thermal samples were available.")

        if (
            last_display is not None
            and representatives[-1].sample_index != last_display.sample_index
        ):
            if len(representatives) >= cfg.VIDEO_MAX_REPRESENTATIVE_FRAMES:
                representatives.pop()
            representatives.append(last_display)

        if progress is not None:
            progress(1.0, "Thermal frame sampling completed.")

        return ThermalResult(
            metadata=reader.metadata,
            table=pd.DataFrame(rows),
            representatives=representatives,
            decoded_frames=reader.decoded,
            stop_reason=reader.stop_reason,
            warnings=reader.result_warnings(),
        )


def match_thermal_to_rgb(
    path: Path,
    rgb_result: VideoAnalysis,
    offset_seconds: float,
    tolerance_seconds: float,
    progress: ProgressCallback | None = None,
) -> ThermalResult:
    """
    Match thermal frames to RGB samples using elapsed time.

    target_thermal_elapsed = rgb_elapsed + offset_seconds

    Nearest frames outside tolerance remain unmatched. No interpolation,
    synthetic frames, spatial registration, or skeleton transfer is used.
    """
    if not math.isfinite(offset_seconds):
        raise VideoAnalysisError("The pairing offset must be finite.")

    if not math.isfinite(tolerance_seconds) or not (
        mcfg.PAIR_MIN_TOLERANCE_SECONDS
        <= tolerance_seconds
        <= mcfg.PAIR_MAX_TOLERANCE_SECONDS
    ):
        raise VideoAnalysisError("The pairing tolerance is outside its limits.")

    rgb_rows = rgb_result.frame_results.reset_index(drop=True)
    if rgb_rows.empty:
        raise VideoAnalysisError("RGB analysis contains no samples.")

    elapsed = rgb_rows["elapsed_seconds"].to_numpy(dtype=float)
    if not np.isfinite(elapsed).all() or np.any(np.diff(elapsed) <= 0):
        raise VideoAnalysisError("RGB sample timestamps must increase.")

    display_indices = {
        frame.sample_index for frame in rgb_result.representative_frames
    }
    displays: list[ThermalDisplay] = []
    pairing_rows: list[dict] = []

    with ThermalReader(path) as reader:
        # Decode at least one frame to validate the thermal input.
        upper = reader.read()
        lower: ThermalFrame | None = None

        for sample_index, rgb_elapsed in enumerate(elapsed):
            target = float(rgb_elapsed + offset_seconds)
            selected: ThermalFrame | None = None

            if target < 0:
                status = "before_thermal_start"
            elif target >= cfg.VIDEO_MAX_DURATION_SECONDS:
                status = "beyond_thermal_processing_limit"
            else:
                # Keep only the two frames surrounding the target time.
                while upper is not None and upper.elapsed_seconds < target:
                    lower = upper
                    upper = reader.read()

                    if progress is not None and (
                        reader.decoded
                        % cfg.VIDEO_PROGRESS_EVERY_DECODED_FRAMES == 0
                    ):
                        progress(
                            sample_index / len(rgb_rows),
                            f"Matching thermal video: decoded "
                            f"{reader.decoded:,} frames",
                        )

                candidates = [
                    frame for frame in (lower, upper) if frame is not None
                ]

                if not candidates:
                    status = "no_readable_thermal_frame"
                else:
                    nearest = min(
                        candidates,
                        key=lambda frame: abs(frame.elapsed_seconds - target),
                    )
                    difference = abs(nearest.elapsed_seconds - target)

                    if difference <= tolerance_seconds:
                        selected = nearest
                        status = "matched"
                    else:
                        status = "no_frame_within_tolerance"

            row = {
                "target_thermal_elapsed_seconds": target,
                "pair_offset_seconds": offset_seconds,
                "pair_tolerance_seconds": tolerance_seconds,
                "pair_status": status,
                "thermal_timestamp_seconds": None,
                "thermal_elapsed_seconds": None,
                "thermal_timestamp_source": None,
                "thermal_frame_index": None,
                "pair_error_seconds": None,
                "thermal_pose_assessed": False,
                "thermal_pose_status": mcfg.THERMAL_POSE_STATUS,
            }

            if selected is not None:
                row.update(
                    {
                        "thermal_timestamp_seconds": selected.timestamp_seconds,
                        "thermal_elapsed_seconds": selected.elapsed_seconds,
                        "thermal_timestamp_source": selected.timestamp_source,
                        "thermal_frame_index": selected.frame_index,
                        # Signed residual after applying the configured offset.
                        "pair_error_seconds": selected.elapsed_seconds - target,
                    }
                )

                if sample_index in display_indices:
                    displays.append(_display_frame(selected, sample_index))

            pairing_rows.append(row)

            if progress is not None:
                progress(
                    (sample_index + 1) / len(rgb_rows),
                    f"Matched timing for {sample_index + 1:,} / "
                    f"{len(rgb_rows):,} RGB samples",
                )

        # RGB columns are explicitly named so their landmarks/postures
        # cannot be mistaken for thermal measurements.
        combined = pd.concat(
            [
                rgb_rows.add_prefix("rgb_"),
                pd.DataFrame(pairing_rows),
            ],
            axis=1,
        )

        # Nullable integers remain blank for unmatched thermal samples.
        combined["thermal_frame_index"] = pd.array(
            combined["thermal_frame_index"], dtype="Int64"
        )

        warnings = reader.result_warnings()
        matched = combined["pair_status"].eq("matched").sum()
        if matched == 0:
            warnings.append(
                "No thermal frames matched the RGB samples within the "
                "configured timing limits. Check the offset and recordings."
            )

        if not reader.finished:
            reader.stop_reason = "Requested RGB timestamp matching completed."

        return ThermalResult(
            metadata=reader.metadata,
            table=combined,
            representatives=displays,
            decoded_frames=reader.decoded,
            stop_reason=reader.stop_reason,
            warnings=warnings,
        )
