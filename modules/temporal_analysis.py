from __future__ import annotations

from dataclasses import asdict, dataclass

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
                "No valid torso respiratory-motion proxy "
                "was recorded."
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
                "Insufficient valid respiratory-motion samples."
            ),
            "valid_samples": int(len(valid)),
        }

    values = valid[
        "respiratory_motion_proxy"
    ].to_numpy(dtype=float)

    timestamps = valid[
        "timestamp_seconds"
    ].to_numpy(dtype=float)

    baseline = float(np.median(values))
    threshold = baseline * low_motion_factor
    low = values <= threshold

    events = []
    start = None

    for index in range(len(low) + 1):
        is_low = (
            index < len(low)
            and bool(low[index])
        )

        if is_low and start is None:
            start = index
            continue

        if is_low or start is None:
            continue

        end = index - 1
        duration = (
            timestamps[end]
            - timestamps[start]
        )

        if duration >= minimum_duration_seconds:
            segment = values[start:end + 1]

            events.append(
                TemporalEvent(
                    event_type=(
                        "Respiratory-Pause Candidate"
                    ),
                    start_seconds=float(
                        timestamps[start]
                    ),
                    end_seconds=float(
                        timestamps[end]
                    ),
                    duration_seconds=float(duration),
                    severity="research",
                    reason=(
                        "Torso/upper-abdomen motion remained "
                        "continuously below the observed baseline. "
                        "This is a research estimate and does not "
                        "constitute clinical apnea diagnosis."
                    ),
                    supporting_metrics={
                        "baseline": baseline,
                        "threshold": threshold,
                        "mean_respiratory_motion": float(
                            np.mean(segment)
                        ),
                        "minimum_respiratory_motion": float(
                            np.min(segment)
                        ),
                        "valid_samples": int(len(segment)),
                    },
                )
            )

        start = None

    return events, {
        "available": True,
        "baseline": baseline,
        "threshold": threshold,
        "valid_samples": int(len(valid)),
        "coverage": float(
            len(valid) / max(len(frames), 1)
        ),
    }


def _score(
    frames: pd.DataFrame,
    events: list[TemporalEvent],
    respiratory_summary: dict,
) -> dict:
    timestamps = frames[
        "timestamp_seconds"
    ].to_numpy(dtype=float)

    span = (
        float(timestamps[-1] - timestamps[0])
        if len(timestamps) > 1
        else 0.0
    )

    movement_count = sum(
        event.event_type.startswith(
            "Restlessness"
        )
        for event in events
    )

    posture_count = sum(
        event.event_type.startswith(
            "Posture"
        )
        for event in events
    )

    respiratory_count = sum(
        event.event_type.startswith(
            "Respiratory"
        )
        for event in events
    )

    movement_penalty = min(
        30,
        movement_count * 5,
    )

    posture_penalty = min(
        25,
        posture_count * 5,
    )

    respiratory_penalty = min(
        25,
        respiratory_count * 8,
    )

    return {
        "name": "Research Sleep Quality Score",
        "base_score": 100,
        "score": max(
            0,
            min(
                100,
                100
                - movement_penalty
                - posture_penalty
                - respiratory_penalty,
            ),
        ),
        "components": {
            "movement_penalty": movement_penalty,
            "posture_penalty": posture_penalty,
            "respiratory_penalty": respiratory_penalty,
            "video_span_seconds": span,
        },
        "explanations": [
            (
                f"{movement_count} movement candidate event(s) "
                f"× configured penalty"
            ),
            (
                f"{posture_count} posture instability event(s) "
                f"× configured penalty"
            ),
            (
                f"{respiratory_count} respiratory-pause "
                f"candidate event(s) × configured penalty"
            ),
        ],
        "disclaimer": (
            "Score calculation is a transparent research heuristic "
            "and is not a clinical sleep-quality measurement."
        ),
    }


def analyze_temporal_events(
    frames: pd.DataFrame,
    posture_window_seconds: float = 300.0,
    posture_min_transitions: int = 3,
    respiratory_min_duration_seconds: float = 10.0,
    respiratory_low_motion_factor: float = 0.5,
) -> dict:
    if frames is None or frames.empty:
        return {
            "events": [],
            "respiratory_summary": {
                "available": False,
                "reason": "No frame results.",
            },
            "sleep_quality": None,
        }

    events = []

    if {
        "movement_burst_id",
        "mean_flow_magnitude",
    }.issubset(frames.columns):
        bursts = frames.loc[
            frames["movement_burst_id"].notna()
        ]

        for burst_id, group in bursts.groupby(
            "movement_burst_id",
            sort=True,
        ):
            start = float(
                group["flow_interval_start_seconds"].iloc[0]
            )
            end = float(
                group["timestamp_seconds"].iloc[-1]
            )
            values = group[
                "mean_flow_magnitude"
            ].dropna().to_numpy(float)

            if len(values):
                events.append(
                    TemporalEvent(
                        event_type=(
                            "Restlessness / Excessive "
                            "Movement Candidate"
                        ),
                        start_seconds=start,
                        end_seconds=end,
                        duration_seconds=max(
                            0.0,
                            end - start,
                        ),
                        severity="research",
                        reason=(
                            "Sustained optical-flow movement "
                            "exceeded the configured threshold. "
                            "This is not automatically abnormal."
                        ),
                        supporting_metrics={
                            "burst_id": int(burst_id),
                            "peak_movement_score": float(
                                np.max(values)
                            ),
                            "mean_movement_score": float(
                                np.mean(values)
                            ),
                        },
                    )
                )

    respiratory_events, respiratory_summary = (
        _respiratory_events(
            frames,
            respiratory_min_duration_seconds,
            respiratory_low_motion_factor,
        )
    )

    events.extend(respiratory_events)

    events.sort(
        key=lambda event: event.start_seconds
    )

    return {
        "events": [
            event.to_dict()
            for event in events
        ],
        "respiratory_summary": respiratory_summary,
        "sleep_quality": _score(
            frames,
            events,
            respiratory_summary,
        ),
    }
