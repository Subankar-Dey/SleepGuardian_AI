# modules/temporal_analysis.py

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd


@dataclass
class TemporalEvent:
    event_type: str
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    severity: str
    reason: str
    supporting_metrics: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _empty_result(reason: str) -> dict:
    return {
        "events": [],
        "respiratory_summary": {
            "available": False,
            "reason": reason,
        },
        "sleep_quality": None,
    }


def _movement_events(
    frames: pd.DataFrame,
) -> list[TemporalEvent]:
    required = {
        "movement_burst_id",
        "mean_flow_magnitude",
        "flow_interval_start_seconds",
        "timestamp_seconds",
    }

    if not required.issubset(frames.columns):
        return []

    events = []

    qualified = frames.loc[
        frames["movement_burst_id"].notna()
    ]

    for burst_id, group in qualified.groupby(
        "movement_burst_id",
        sort=True,
    ):
        intensities = (
            group["mean_flow_magnitude"]
            .dropna()
            .to_numpy(dtype=float)
        )

        if intensities.size == 0:
            continue

        start = float(
            group["flow_interval_start_seconds"].iloc[0]
        )
        end = float(group["timestamp_seconds"].iloc[-1])
        duration = max(0.0, end - start)

        events.append(
            TemporalEvent(
                event_type=(
                    "Restlessness / Excessive Movement Candidate"
                ),
                start_seconds=start,
                end_seconds=end,
                duration_seconds=duration,
                severity="research",
                reason=(
                    "A sustained movement burst exceeded the configured "
                    "whole-frame optical-flow threshold. This may also "
                    "reflect camera motion, background motion, or lighting "
                    "changes and is not automatically pathological."
                ),
                supporting_metrics={
                    "burst_id": int(burst_id),
                    "mean_intensity": float(
                        np.mean(intensities)
                    ),
                    "peak_intensity": float(
                        np.max(intensities)
                    ),
                    "sample_count": int(len(intensities)),
                },
            )
        )

    return events


def _posture_instability_events(
    frames: pd.DataFrame,
    window_seconds: float,
    minimum_transitions: int,
) -> list[TemporalEvent]:
    required = {
        "timestamp_seconds",
        "posture_transition",
        "posture_usable_estimate",
        "transition_from",
        "transition_to",
    }

    if not required.issubset(frames.columns):
        return []

    usable = frames.loc[
        frames["posture_usable_estimate"].astype(bool)
    ].copy()

    transitions = usable.loc[
        usable["posture_transition"].astype(bool)
    ]

    if transitions.empty:
        return []

    timestamps = transitions["timestamp_seconds"].to_numpy(
        dtype=float
    )

    events = []

    for anchor_index, anchor_time in enumerate(timestamps):
        end_time = anchor_time + window_seconds

        in_window = transitions.loc[
            (transitions["timestamp_seconds"] >= anchor_time)
            & (transitions["timestamp_seconds"] <= end_time)
        ]

        if len(in_window) < minimum_transitions:
            continue

        last_time = float(
            in_window["timestamp_seconds"].iloc[-1]
        )

        already_reported = any(
            event.start_seconds <= anchor_time <= event.end_seconds
            for event in events
        )

        if already_reported:
            continue

        transition_details = in_window[
            [
                "timestamp_seconds",
                "transition_from",
                "transition_to",
            ]
        ].to_dict("records")

        events.append(
            TemporalEvent(
                event_type="Posture Instability Candidate",
                start_seconds=float(anchor_time),
                end_seconds=last_time,
                duration_seconds=max(
                    0.0,
                    last_time - float(anchor_time),
                ),
                severity="research",
                reason=(
                    "Multiple transitions between adjacent usable posture "
                    "estimates occurred within the configured time window. "
                    "Unknown frames were excluded and never bridged."
                ),
                supporting_metrics={
                    "transition_count": int(len(in_window)),
                    "window_seconds": float(window_seconds),
                    "transitions": transition_details,
                },
            )
        )

    return events


def _respiratory_events(
    frames: pd.DataFrame,
    minimum_duration_seconds: float,
    low_motion_factor: float,
) -> tuple[list[TemporalEvent], dict]:
    required = {
        "timestamp_seconds",
        "respiratory_motion_proxy",
        "respiratory_motion_valid",
    }

    if not required.issubset(frames.columns):
        return [], {
            "available": False,
            "reason": (
                "The frame results do not contain a valid "
                "MediaPipe-derived chest/upper-abdomen signal."
            ),
        }

    valid = frames.loc[
        frames["respiratory_motion_valid"].astype(bool)
    ].copy()

    valid = valid.loc[
        np.isfinite(
            valid["respiratory_motion_proxy"].to_numpy(
                dtype=float
            )
        )
    ]

    if len(valid) < 4:
        return [], {
            "available": False,
            "reason": (
                "Insufficient valid chest/upper-abdomen ROI samples."
            ),
            "valid_samples": int(len(valid)),
        }

    values = valid["respiratory_motion_proxy"].to_numpy(
        dtype=float
    )
    timestamps = valid["timestamp_seconds"].to_numpy(
        dtype=float
    )

    baseline = float(np.median(values))
    mad = float(np.median(np.abs(values - baseline)))
    spread = 1.4826 * mad

    if not _finite(spread) or spread <= 1e-8:
        spread = float(np.std(values))

    if not _finite(spread) or spread <= 1e-8:
        return [], {
            "available": True,
            "baseline_motion": baseline,
            "baseline_spread": spread,
            "valid_samples": int(len(valid)),
            "reason": (
                "The person's respiratory-motion baseline has "
                "insufficient variation for a relative low-motion rule."
            ),
        }

    low_threshold = baseline * low_motion_factor
    low_threshold = max(
        low_threshold,
        baseline - spread,
    )

    low_motion = values <= low_threshold

    events = []
    start_index = None

    for index in range(len(low_motion) + 1):
        is_low = (
            index < len(low_motion)
            and bool(low_motion[index])
        )

        if is_low and start_index is None:
            start_index = index
            continue

        if is_low:
            continue

        if start_index is None:
            continue

        end_index = index - 1
        duration = (
            float(timestamps[end_index])
            - float(timestamps[start_index])
        )

        if duration >= minimum_duration_seconds:
            segment = values[start_index:end_index + 1]

            events.append(
                TemporalEvent(
                    event_type="Respiratory-Pause Candidate",
                    start_seconds=float(
                        timestamps[start_index]
                    ),
                    end_seconds=float(
                        timestamps[end_index]
                    ),
                    duration_seconds=duration,
                    severity="research",
                    reason=(
                        "Chest/upper-abdomen ROI motion remained unusually "
                        "low relative to the person's available baseline. "
                        "This is a research candidate only and is not an "
                        "apnea or respiratory diagnosis."
                    ),
                    supporting_metrics={
                        "baseline_motion": baseline,
                        "baseline_spread": spread,
                        "low_motion_threshold": low_threshold,
                        "mean_low_motion": float(
                            np.mean(segment)
                        ),
                        "minimum_duration_seconds": (
                            minimum_duration_seconds
                        ),
                        "valid_samples": int(len(segment)),
                    },
                )
            )

        start_index = None

    span = (
        float(timestamps[-1] - timestamps[0])
        if len(timestamps) > 1
        else 0.0
    )

    return events, {
        "available": True,
        "baseline_motion": baseline,
        "baseline_spread": spread,
        "low_motion_threshold": low_threshold,
        "valid_samples": int(len(valid)),
        "coverage": float(
            len(valid) / max(len(frames), 1)
        ),
        "span_seconds": span,
    }


def _research_sleep_quality_score(
    frames: pd.DataFrame,
    events: list[TemporalEvent],
    respiratory_summary: dict,
) -> dict:
    if frames.empty:
        return {
            "name": "Research Sleep Quality Score",
            "score": None,
            "components": {},
            "disclaimer": (
                "Research heuristic only; not clinical sleep quality."
            ),
        }

    timestamps = frames["timestamp_seconds"].to_numpy(
        dtype=float
    )

    span = (
        float(timestamps[-1] - timestamps[0])
        if len(timestamps) > 1
        else 0.0
    )

    movement_events = [
        event
        for event in events
        if event.event_type.startswith("Restlessness")
    ]

    posture_events = [
        event
        for event in events
        if event.event_type.startswith("Posture")
    ]

    respiratory_events = [
        event
        for event in events
        if event.event_type.startswith("Respiratory")
    ]

    movement_duration = sum(
        event.duration_seconds
        for event in movement_events
    )

    movement_burden = min(
        1.0,
        movement_duration / max(span, 1.0),
    )

    posture_transition_count = sum(
        int(
            event.supporting_metrics.get(
                "transition_count",
                0,
            )
        )
        for event in posture_events
    )

    posture_burden = min(
        1.0,
        posture_transition_count / 10.0,
    )

    respiratory_burden = min(
        1.0,
        len(respiratory_events) / 5.0,
    )

    if "flow_valid" in frames:
        flow_coverage = float(
            frames["flow_valid"].astype(bool).mean()
        )
    else:
        flow_coverage = 0.0

    respiratory_coverage = float(
        respiratory_summary.get("coverage", 0.0)
    )

    quality_coverage = max(
        0.0,
        min(
            1.0,
            (flow_coverage + respiratory_coverage) / 2.0,
        ),
    )

    movement_penalty = 30.0 * movement_burden
    posture_penalty = 25.0 * posture_burden
    respiratory_penalty = 25.0 * respiratory_burden
    quality_contribution = 10.0 * quality_coverage

    score = 100.0
    score -= movement_penalty
    score -= posture_penalty
    score -= respiratory_penalty
    score += quality_contribution
    score = round(max(0.0, min(100.0, score)), 1)

    return {
        "name": "Research Sleep Quality Score",
        "score": score,
        "components": {
            "movement_burden_penalty": round(
                movement_penalty,
                2,
            ),
            "posture_instability_penalty": round(
                posture_penalty,
                2,
            ),
            "respiratory_candidate_penalty": round(
                respiratory_penalty,
                2,
            ),
            "data_quality_contribution": round(
                quality_contribution,
                2,
            ),
            "flow_coverage": flow_coverage,
            "respiratory_coverage": respiratory_coverage,
        },
        "disclaimer": (
            "Research heuristic only. This is not clinical sleep quality, "
            "does not diagnose apnea, does not calculate AHI, and is not "
            "a medical measurement."
        ),
    }


def analyze_temporal_events(
    frames: pd.DataFrame,
    posture_window_seconds: float = 300.0,
    posture_min_transitions: int = 3,
    respiratory_min_duration_seconds: float = 10.0,
    respiratory_low_motion_factor: float = 0.5,
) -> dict:
    """Analyze existing frame-level results without rereading video."""
    if frames is None or frames.empty:
        return _empty_result(
            "No frame-level results were provided."
        )

    movement_events = _movement_events(frames)

    posture_events = _posture_instability_events(
        frames,
        window_seconds=posture_window_seconds,
        minimum_transitions=posture_min_transitions,
    )

    respiratory_events, respiratory_summary = (
        _respiratory_events(
            frames,
            minimum_duration_seconds=(
                respiratory_min_duration_seconds
            ),
            low_motion_factor=respiratory_low_motion_factor,
        )
    )

    events = (
        movement_events
        + posture_events
        + respiratory_events
    )

    events.sort(
        key=lambda event: event.start_seconds
    )

    return {
        "events": [
            event.to_dict()
            for event in events
        ],
        "respiratory_summary": respiratory_summary,
        "sleep_quality": _research_sleep_quality_score(
            frames,
            events,
            respiratory_summary,
        ),
    }
