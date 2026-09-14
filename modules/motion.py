"""Whole-frame optical flow and transparent temporal summaries."""

import math

import cv2
import numpy as np
import pandas as pd

from utils import config as cfg


def _empty_measurement(reason: str, dt: float | None = None) -> dict:
    return {
        "flow_valid": False,
        "flow_status": reason,
        "flow_interval_seconds": dt,
        "mean_flow_magnitude": np.nan,
        "median_flow_magnitude": np.nan,
        "movement_variance": np.nan,
        "raw_mean_flow_pixels": np.nan,
        "flow_grid_width": None,
        "flow_grid_height": None,
    }


def _gray_for_flow(image_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(
        np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2GRAY
    )
    height, width = gray.shape

    if max(height, width) > cfg.FLOW_MAX_SIDE:
        scale = cfg.FLOW_MAX_SIDE / max(height, width)
        gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return gray


def calculate_flow(
    previous_rgb: np.ndarray | None,
    current_rgb: np.ndarray,
    previous_timestamp: float | None,
    current_timestamp: float,
) -> dict:
    """
    Calculate motion over a real timestamp interval.

    Horizontal displacement is divided by image width; vertical displacement
    by image height. Magnitude is then divided by elapsed seconds.
    """
    if previous_rgb is None or previous_timestamp is None:
        return _empty_measurement("no_previous_sample")

    dt = float(current_timestamp - previous_timestamp)

    if not math.isfinite(dt) or dt <= cfg.VIDEO_TIMESTAMP_EPSILON:
        return _empty_measurement("invalid_timestamp_interval")

    if dt > cfg.FLOW_MAX_INTERVAL_SECONDS:
        return _empty_measurement("sampling_gap_too_large", dt)

    if (
        previous_rgb.shape != current_rgb.shape
        or current_rgb.ndim != 3
        or current_rgb.shape[2] != 3
    ):
        return _empty_measurement("frame_geometry_changed_or_invalid", dt)

    try:
        previous_gray = _gray_for_flow(previous_rgb)
        current_gray = _gray_for_flow(current_rgb)

        if min(previous_gray.shape) < cfg.FLOW_POLY_N:
            return _empty_measurement("frame_too_small", dt)

        if min(
            float(previous_gray.std()),
            float(current_gray.std()),
        ) < cfg.FLOW_MIN_TEXTURE_STD:
            return _empty_measurement("insufficient_image_texture", dt)

        luminance_shift = abs(
            float(current_gray.mean()) - float(previous_gray.mean())
        )
        if luminance_shift > cfg.FLOW_MAX_MEAN_LUMINANCE_SHIFT:
            return _empty_measurement("large_luminance_shift", dt)

        flow = cv2.calcOpticalFlowFarneback(
            previous_gray,
            current_gray,
            None,
            cfg.FLOW_PYR_SCALE,
            cfg.FLOW_LEVELS,
            cfg.FLOW_WINDOW_SIZE,
            cfg.FLOW_ITERATIONS,
            cfg.FLOW_POLY_N,
            cfg.FLOW_POLY_SIGMA,
            0,
        )

        if flow is None or not np.isfinite(flow).all():
            return _empty_measurement("nonfinite_flow", dt)

        height, width = current_gray.shape

        normalized_speed = np.hypot(
            flow[..., 0] / width,
            flow[..., 1] / height,
        ) / dt

        raw_displacement = np.hypot(flow[..., 0], flow[..., 1])

        return {
            "flow_valid": True,
            "flow_status": "valid",
            "flow_interval_seconds": dt,
            "mean_flow_magnitude": float(normalized_speed.mean()),
            "median_flow_magnitude": float(np.median(normalized_speed)),
            "movement_variance": float(normalized_speed.var()),
            "raw_mean_flow_pixels": float(raw_displacement.mean()),
            "flow_grid_width": width,
            "flow_grid_height": height,
        }

    except cv2.error:
        return _empty_measurement("opencv_flow_failure", dt)


def posture_transition(previous: dict | None, current: dict) -> bool:
    """Only adjacent usable estimates can establish a label transition."""
    if previous is None:
        return False

    if not (
        previous["posture_usable_estimate"]
        and current["posture_usable_estimate"]
    ):
        return False

    dt = current["timestamp_seconds"] - previous["timestamp_seconds"]
    return bool(
        cfg.VIDEO_TIMESTAMP_EPSILON
        < dt
        <= cfg.POSTURE_MAX_TRANSITION_GAP_SECONDS
        and previous["posture"] != current["posture"]
    )


def finalize_temporal_results(
    frame_results: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Assign duration-qualified burst IDs and calculate measured summaries."""
    table = frame_results.copy()
    records = table.to_dict("records")
    count = len(records)

    burst_ids: list[int | None] = [None] * count
    above_threshold: list[bool | None] = [None] * count
    runs: list[tuple[list[int], float]] = []
    current_run: list[int] = []
    current_duration = 0.0

    def finish_run() -> None:
        nonlocal current_run, current_duration
        if (
            current_run
            and current_duration >= cfg.MOVEMENT_BURST_MIN_DURATION_SECONDS
        ):
            runs.append((current_run, current_duration))
        current_run = []
        current_duration = 0.0

    for index, row in enumerate(records):
        if not row["flow_valid"]:
            finish_run()
            continue

        high = row["mean_flow_magnitude"] >= cfg.MOVEMENT_BURST_THRESHOLD
        above_threshold[index] = bool(high)

        if high:
            current_run.append(index)
            current_duration += float(row["flow_interval_seconds"])
        else:
            finish_run()

    finish_run()

    for burst_id, (indices, _) in enumerate(runs, start=1):
        for index in indices:
            burst_ids[index] = burst_id

    table["movement_above_threshold"] = pd.array(
        above_threshold, dtype="boolean"
    )
    table["movement_burst_id"] = pd.array(burst_ids, dtype="Int64")

    table["movement_burst_threshold"] = cfg.MOVEMENT_BURST_THRESHOLD
    table["movement_burst_min_duration_seconds"] = (
        cfg.MOVEMENT_BURST_MIN_DURATION_SECONDS
    )

    valid = table.loc[table["flow_valid"]]
    valid_seconds = (
        float(valid["flow_interval_seconds"].sum()) if not valid.empty else 0.0
    )
    span = (
        float(
            table["timestamp_seconds"].iloc[-1]
            - table["timestamp_seconds"].iloc[0]
        )
        if count else 0.0
    )

    overall = None
    temporal_std = None
    mean_spatial_variance = None

    if valid_seconds > 0:
        weights = valid["flow_interval_seconds"].to_numpy(dtype=float)
        magnitudes = valid["mean_flow_magnitude"].to_numpy(dtype=float)

        overall = float(np.average(magnitudes, weights=weights))
        temporal_std = float(
            np.sqrt(np.average((magnitudes - overall) ** 2, weights=weights))
        )
        mean_spatial_variance = float(
            np.average(
                valid["movement_variance"].to_numpy(dtype=float),
                weights=weights,
            )
        )

    summary = {
        "valid_flow_intervals": len(valid),
        "valid_flow_duration_seconds": valid_seconds,
        "flow_time_coverage": valid_seconds / span if span > 0 else None,
        "overall_movement_intensity": overall,
        "temporal_intensity_std": temporal_std,
        "time_weighted_spatial_variance": mean_spatial_variance,
        "movement_burst_count": len(runs),
        "movement_burst_duration_seconds": float(
            sum(duration for _, duration in runs)
        ),
        "posture_transition_count": int(table["posture_transition"].sum()),
        "usable_posture_samples": int(table["posture_usable_estimate"].sum()),
    }
    return table, summary
