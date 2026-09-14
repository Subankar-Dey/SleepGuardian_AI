"""Streamlit RGB video analytics for posture and whole-frame movement."""

from collections.abc import Callable
import logging
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from modules.temporal_analysis import analyze_temporal_events
from modules.pose_estimation import PoseEstimator
from modules.video_processing import (
    VideoAnalysis,
    VideoAnalysisError,
    analyze_video,
    temporary_video,
)
from utils import config as cfg


logger = logging.getLogger(__name__)


def _number(value, decimals: int = 3) -> str:
    """Format a finite number without presenting missing data as zero."""
    if value is None:
        return "Unavailable"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    if not math.isfinite(numeric):
        return "Unavailable"
    return f"{numeric:,.{decimals}f}"


@st.fragment
def _download_rgb_csv(csv_data: bytes) -> None:
    """Keep download-triggered reruns inside this fragment."""
    st.download_button(
        "Download RGB posture and movement CSV",
        data=csv_data,
        file_name="sleepguardian_rgb_posture_movement.csv",
        mime="text/csv",
    )


def _show_posture_timeline(frames: pd.DataFrame) -> None:
    st.subheader("Posture timeline")

    positions = {
        label: index for index, label in enumerate(cfg.POSTURE_CLASSES)
    }
    timestamps = frames["timestamp_seconds"].to_numpy(dtype=float)
    labels = frames["posture"].map(positions).to_numpy(dtype=float)
    usable = frames["posture_usable_estimate"].to_numpy(dtype=bool)
    transitions = frames["posture_transition"].to_numpy(dtype=bool)

    figure, axis = plt.subplots(
        figsize=(10, cfg.VIDEO_TIMELINE_HEIGHT)
    )
    try:
        if usable.any():
            axis.scatter(
                timestamps[usable],
                labels[usable],
                s=25,
                color="#2489bd",
                label="Usable posture estimate",
            )

        if (~usable).any():
            axis.scatter(
                timestamps[~usable],
                labels[~usable],
                s=24,
                color="#888888",
                marker="x",
                label="Unknown / insufficient posture evidence",
            )

        if transitions.any():
            axis.scatter(
                timestamps[transitions],
                labels[transitions],
                s=85,
                facecolors="none",
                edgecolors="#d97706",
                linewidths=1.5,
                label="Transition between adjacent usable estimates",
            )

        axis.set_yticks(list(positions.values()))
        axis.set_yticklabels(list(positions.keys()))
        axis.set_ylim(-0.5, len(positions) - 0.5)
        axis.set_xlabel("Video timestamp (seconds)")
        axis.set_ylabel("Research posture estimate")
        axis.grid(alpha=0.25)
        axis.legend(loc="best", fontsize="small")
        figure.tight_layout()
        st.pyplot(figure)
    finally:
        plt.close(figure)

    st.caption(
        "Points represent sampled frames, not continuously observed posture. "
        "A usable estimate is not verified ground truth. Unknown → posture "
        "and posture → Unknown are not counted as genuine posture changes."
    )


def _show_movement_timeline(frames: pd.DataFrame) -> None:
    st.subheader("Movement intensity timeline")
    valid = frames.loc[frames["flow_valid"]].copy()

    if valid.empty:
        st.info(
            "No valid optical-flow intervals are available. "
            "Movement intensity is unavailable, not zero."
        )
        return

    figure, axis = plt.subplots(
        figsize=(10, cfg.VIDEO_TIMELINE_HEIGHT)
    )
    try:
        starts = valid["flow_interval_start_seconds"].to_numpy(dtype=float)
        ends = valid["timestamp_seconds"].to_numpy(dtype=float)
        means = valid["mean_flow_magnitude"].to_numpy(dtype=float)
        medians = valid["median_flow_magnitude"].to_numpy(dtype=float)

        axis.hlines(
            means,
            starts,
            ends,
            color="#2489bd",
            linewidth=2,
            label="Interval mean magnitude",
        )
        axis.scatter(
            ends,
            medians,
            s=12,
            color="#138a72",
            marker=".",
            label="Interval median magnitude",
        )
        axis.axhline(
            cfg.MOVEMENT_BURST_THRESHOLD,
            linestyle="--",
            color="#d97706",
            linewidth=1,
            label="Configured burst threshold",
        )

        bursts = frames.loc[frames["movement_burst_id"].notna()]
        for index, (_, group) in enumerate(
            bursts.groupby("movement_burst_id", sort=True)
        ):
            start = float(group["flow_interval_start_seconds"].iloc[0])
            end = float(group["timestamp_seconds"].iloc[-1])
            axis.axvspan(
                start,
                end,
                color="#f59e0b",
                alpha=0.15,
                label="Duration-qualified burst" if index == 0 else None,
            )

        axis.set_xlabel("Video timestamp (seconds)")
        axis.set_ylabel("Normalized image displacement / second")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
        axis.legend(loc="best", fontsize="small")
        figure.tight_layout()
        st.pyplot(figure)
    finally:
        plt.close(figure)

    st.caption(
        "Horizontal and vertical displacement are normalized by frame width "
        "and height, then divided by the actual timestamp interval. "
        "These are whole-frame image-motion measurements—not physical speed "
        "or person-specific movement. Missing intervals are not filled with zero."
    )


def _show_movement_statistics(
    frames: pd.DataFrame,
    summary: dict,
) -> None:
    st.subheader("Movement statistics")

    coverage = summary.get("flow_time_coverage")
    coverage_text = (
        f"{float(coverage):.1%}"
        if coverage is not None and math.isfinite(float(coverage))
        else "Unavailable"
    )

    statistics = [
        (
            "Valid optical-flow intervals",
            _number(summary.get("valid_flow_intervals"), 0),
        ),
        (
            "Valid flow interval duration (seconds)",
            _number(summary.get("valid_flow_duration_seconds")),
        ),
        ("Flow time coverage within sampled span", coverage_text),
        (
            "Overall movement intensity — time-weighted mean",
            _number(summary.get("overall_movement_intensity"), 6),
        ),
        (
            "Temporal standard deviation of interval mean intensity",
            _number(summary.get("temporal_intensity_std"), 6),
        ),
        (
            "Time-weighted spatial movement variance",
            _number(summary.get("time_weighted_spatial_variance"), 8),
        ),
        (
            "Duration-qualified movement bursts",
            _number(summary.get("movement_burst_count"), 0),
        ),
        (
            "Total qualified burst duration (seconds)",
            _number(summary.get("movement_burst_duration_seconds")),
        ),
        (
            "Configured burst threshold",
            _number(cfg.MOVEMENT_BURST_THRESHOLD, 6),
        ),
        (
            "Configured minimum burst duration (seconds)",
            _number(cfg.MOVEMENT_BURST_MIN_DURATION_SECONDS),
        ),
    ]

    st.dataframe(
        pd.DataFrame(statistics, columns=["Measurement", "Value"]),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Spatial variance describes differences in flow magnitude across "
        "pixels within an interval. Temporal standard deviation describes "
        "variation in interval mean intensity over time. Burst duration "
        "is the sum of qualifying sampled intervals, not an exact movement "
        "onset/offset measurement."
    )

    with st.expander("Optical-flow validity and missing measurements"):
        status_counts = (
            frames["flow_status"]
            .value_counts(dropna=False)
            .rename_axis("Flow status")
            .reset_index(name="Sample count")
        )
        st.dataframe(
            status_counts,
            hide_index=True,
            use_container_width=True,
        )
        st.write(
            "The first sample has no preceding frame. Other invalid intervals "
            "can result from excessive sampling gaps, insufficient texture, "
            "large luminance changes, changed frame geometry, or flow failures."
        )
        st.write(
            "Missing pose does not automatically invalidate whole-frame optical "
            "flow: an image can contain measurable scene motion even when "
            "MediaPipe cannot locate a person."
        )


def _show_burst_and_transition_tables(frames: pd.DataFrame) -> None:
    st.subheader("Movement bursts")

    burst_rows = []
    qualified = frames.loc[frames["movement_burst_id"].notna()]

    for burst_id, group in qualified.groupby(
        "movement_burst_id", sort=True
    ):
        durations = group["flow_interval_seconds"].to_numpy(dtype=float)
        intensities = group["mean_flow_magnitude"].to_numpy(dtype=float)
        burst_rows.append(
            {
                "burst_id": int(burst_id),
                "start_seconds": float(
                    group["flow_interval_start_seconds"].iloc[0]
                ),
                "end_seconds": float(group["timestamp_seconds"].iloc[-1]),
                "duration_seconds": float(durations.sum()),
                "mean_intensity_time_weighted": float(
                    np.average(intensities, weights=durations)
                ),
                "peak_interval_mean_intensity": float(intensities.max()),
            }
        )

    if burst_rows:
        st.dataframe(
            pd.DataFrame(burst_rows),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info(
            "No movement bursts meet the configured threshold and duration "
            "within valid measured intervals. This does not establish inactivity "
            "during missing intervals."
        )

    st.caption(
        "Movement bursts are threshold-based research measurements, "
        "not abnormal sleep events."
    )

    st.subheader("Posture transitions")
    transitions = frames.loc[
        frames["posture_transition"],
        [
            "timestamp_seconds",
            "frame_index",
            "transition_from",
            "transition_to",
        ],
    ]

    if transitions.empty:
        st.info(
            "No transitions between adjacent usable posture estimates "
            "were recorded."
        )
    else:
        st.dataframe(
            transitions,
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        "The timestamp marks the later sampled estimate, not the exact instant "
        "a person changed posture. Unknown intervals are not bridged. "
        "The current conservative baseline may yield no transitions because "
        "it primarily emits Supine/Back or Unknown."
    )


def _display_results(
    result: VideoAnalysis,
    input_type: str,
) -> None:
    """Shared result display used by RGB-only and paired-video modes."""
    metadata = result.metadata
    frames = result.frame_results
    summary = result.motion_summary

    if frames.empty:
        st.warning("No sampled frame results are available.")
        return

    resolution = (
        f"{metadata.width} × {metadata.height}"
        if metadata.width is not None and metadata.height is not None
        else "Unavailable"
    )

    st.subheader("Video metadata")
    st.dataframe(
        pd.DataFrame(
            [
                ("Input label", input_type),
                (
                    "Source FPS reported by decoder",
                    _number(metadata.source_fps),
                ),
                ("Source resolution", resolution),
                (
                    "Reported total frames",
                    _number(metadata.total_frames, 0),
                ),
                (
                    "Source duration estimate (seconds)",
                    _number(metadata.estimated_duration_seconds),
                ),
                (
                    "First analyzed timestamp (seconds)",
                    _number(frames["timestamp_seconds"].iloc[0]),
                ),
                (
                    "Last analyzed timestamp (seconds)",
                    _number(frames["timestamp_seconds"].iloc[-1]),
                ),
                ("Decoded frames", str(result.decoded_frames)),
                ("Stop reason", result.stop_reason),
            ],
            columns=["Property", "Value"],
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Source duration is frame_count / source_fps when available. "
        "Analyzed span is the difference between the first and last sampled "
        "timestamps—not sleep duration or uninterrupted observation."
    )

    usable_mask = frames["posture_usable_estimate"].astype(bool)
    known = frames.loc[usable_mask, "posture"]

    if known.empty:
        most_frequent = "Unknown"
    else:
        counts = known.value_counts()
        leaders = counts[counts == counts.max()].index.tolist()
        most_frequent = (
            leaders[0] if len(leaders) == 1 else "Tie between estimates"
        )

    unknown_fraction = float(frames["posture"].eq("Unknown").mean())

    first, second, third, fourth = st.columns(4)
    first.metric("Sampled frames", len(frames))
    second.metric("Analyzed span", f"{result.analyzed_span_seconds:.2f} s")
    third.metric("Most frequent usable estimate", most_frequent)
    fourth.metric("Unknown samples", f"{unknown_fraction:.0%}")

    first, second, third, fourth = st.columns(4)
    first.metric(
        "Posture transitions",
        _number(summary.get("posture_transition_count"), 0),
    )
    second.metric(
        "Movement bursts",
        _number(summary.get("movement_burst_count"), 0),
    )
    third.metric(
        "Qualified burst duration",
        (
            f"{_number(summary.get('movement_burst_duration_seconds'), 2)} s"
            if summary.get("movement_burst_duration_seconds") is not None
            else "Unavailable"
        ),
    )
    fourth.metric(
        "Overall movement intensity",
        _number(summary.get("overall_movement_intensity"), 6),
    )

    for warning in result.warnings:
        st.warning(warning)

    st.info(
        "Optical flow measures RGB scene motion, including camera movement, "
        "background activity and lighting artifacts. It is not automatically "
        "a measurement of the sleeping person's movement."
    )

    _show_posture_timeline(frames)
    _show_movement_timeline(frames)
    _show_movement_statistics(frames, summary)
    _show_burst_and_transition_tables(frames)

    st.subheader("Posture sample distribution")
    posture_counts = (
        frames["posture"]
        .value_counts()
        .reindex(cfg.POSTURE_CLASSES, fill_value=0)
        .rename("Sample count")
    )
    st.bar_chart(posture_counts)
    st.caption(
        "Counts describe analyzed samples, not measured duration in each posture."
    )

    st.subheader("Representative frames and temporal highlights")

    if not result.representative_frames:
        st.info("No representative frames were retained.")
    else:
        columns = st.columns(2)
        for index, sample in enumerate(result.representative_frames):
            reason = getattr(sample, "selection_reason", "overview")
            columns[index % 2].image(
                sample.image_rgb,
                caption=(
                    f"{sample.timestamp_seconds:.2f} s · "
                    f"Frame {sample.frame_index} · "
                    f"{sample.posture} · {reason}"
                ),
                use_container_width=True,
            )

    st.caption(
        "Memory-bounded representatives include an overview and selected "
        "before/after samples around qualified burst onsets or posture "
        "transitions. Not every significant moment is retained. Skeletons "
        "show usable MediaPipe landmarks only."
    )

    st.subheader("Frame-level results")
    st.dataframe(frames, hide_index=True, use_container_width=True)

    _download_rgb_csv(
        frames.to_csv(index=False, na_rep="").encode("utf-8")
    )

    st.caption(
        "CSV rows include timestamp provenance, posture quality, transition "
        "information, interval duration, flow validity, mean/median normalized "
        "flow, spatial variance and qualified burst IDs. Missing measurements "
        "are blank—not zero."
    )
    st.info(
        "Checkpoint 3 does not perform respiratory analysis, abnormal sleep-event "
        "detection, sleep-quality scoring, training, or clinical assessment."
    )


def render_video_analysis(
    estimator_factory: Callable[[str, int], PoseEstimator],
    input_type: str,
    enhance_contrast: bool,
    overhead_lying_confirmed: bool,
) -> None:
    """Render the existing standalone RGB video workflow."""
    st.subheader("RGB Video Analysis")
    st.caption(
        "Offline/batch processing · Sampled RGB pose/posture · "
        "Whole-frame optical-flow movement"
    )

    uploaded = st.file_uploader(
        "Upload an MP4, AVI, or MOV video",
        type=["mp4", "avi", "mov"],
        key="video_upload",
    )
    analysis_fps = st.number_input(
        "Analysis FPS",
        min_value=cfg.VIDEO_MIN_ANALYSIS_FPS,
        max_value=cfg.VIDEO_MAX_ANALYSIS_FPS,
        value=cfg.VIDEO_ANALYSIS_FPS,
        step=0.25,
        help=(
            "Target sampling frequency, not an inference-speed claim. "
            "Large gaps and large displacements reduce optical-flow reliability."
        ),
    )

    st.caption(
        f"Limits: {cfg.MAX_VIDEO_MB} MB upload · "
        f"first {cfg.VIDEO_MAX_DURATION_SECONDS:g} seconds · "
        f"{cfg.VIDEO_MAX_PROCESSED_FRAMES:,} analyzed samples · "
        f"{cfg.VIDEO_MAX_DECODED_FRAMES:,} decoded frames."
    )
    st.caption(
        f"Burst threshold: {cfg.MOVEMENT_BURST_THRESHOLD:g} normalized "
        f"image displacement/second for at least "
        f"{cfg.MOVEMENT_BURST_MIN_DURATION_SECONDS:g} seconds. "
        "These are adjustable research settings, not medical thresholds."
    )

    if uploaded is None:
        st.info("Upload an RGB video to begin.")
        return
    if uploaded.size == 0:
        st.error("The uploaded video is empty.")
        return
    if uploaded.size > cfg.MAX_VIDEO_MB * 1024 * 1024:
        st.error(f"Video exceeds the {cfg.MAX_VIDEO_MB} MB limit.")
        return

    if not st.button("Analyze video", type="primary", key="analyze_video"):
        return

    status = st.status("Processing video…", expanded=True)
    progress_bar = st.progress(0.0, text="Preparing video")

    def update_progress(fraction: float | None, message: str) -> None:
        value = 0.0 if fraction is None else float(fraction)
        progress_bar.progress(
            min(max(value, 0.0), 1.0),
            text=message,
        )

    try:
        model_path = cfg.POSE_MODEL_PATH
        if not model_path.is_file():
            raise FileNotFoundError(
                "MediaPipe model is missing. Download "
                "models/pose_landmarker_lite.task as described in the README."
            )

        status.write("Initializing the existing RGB pose estimator")
        estimator = estimator_factory(
            str(model_path),
            model_path.stat().st_mtime_ns,
        )
        status.write(
            "Decoding sampled frames, estimating posture, "
            "and measuring RGB optical flow"
        )

        with temporary_video(uploaded, uploaded.name) as video_path:
            result = analyze_video(
                path=video_path,
                estimator=estimator,
                analysis_fps=float(analysis_fps),
                enhance_contrast=enhance_contrast,
                overhead_lying_confirmed=overhead_lying_confirmed,
                progress=update_progress,
            )

        progress_bar.progress(1.0, text="Completed")
        status.update(label="Completed", state="complete", expanded=False)

    except Exception as exc:
        logger.exception("RGB video analysis failed")
        status.update(label="Error", state="error", expanded=False)
        progress_bar.empty()

        if isinstance(
            exc, (VideoAnalysisError, FileNotFoundError, ValueError)
        ):
            st.error(str(exc))
        elif isinstance(exc, OSError):
            st.error(
                "Cannot read or create the temporary video file. "
                "Check disk space and local folder permissions."
            )
        else:
            st.error(
                "Video analysis failed. Check the model, codec and Python "
                "environment. Technical details are available in the terminal."
            )
        return

    _display_results(result, input_type)
