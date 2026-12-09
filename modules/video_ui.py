from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from modules.pose_estimation import PoseEstimator
from modules.ai_summary import SUMMARY_NOTICE, generate_summary
from modules.video_processing import (
    VideoAnalysisError,
    analyze_video,
    temporary_video,
)
from utils import config as cfg
from ui.charts import duration_by_posture, posture_distribution, posture_timeline
from ui.icons import icon_svg


@st.cache_resource
def get_evidence_pose_estimator(
    model_path: str = str(cfg.POSE_MODEL_PATH),
    model_mtime_ns: int = 0,
) -> PoseEstimator:
    # Include mtime in the cache key so replacing the local task asset does
    # not leave a stale MediaPipe detector in a running Streamlit process.
    del model_mtime_ns
    return PoseEstimator(Path(model_path))


def _show_timeline(frames: pd.DataFrame) -> None:
    st.markdown(f"<div class='sg-panel-title'>{icon_svg('activity')} &nbsp;Posture timeline</div>", unsafe_allow_html=True)
    figure = posture_timeline(frames)
    if figure is None:
        st.info("No confirmed or classified posture samples are available for the timeline.")
        return
    st.caption("Each point is a sampled observation. Confirmed posture is used when available; this timeline covers sampled video, not continuous sleep duration.")
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False, "responsive": True})


def _show_evidence(evidence) -> None:
    st.subheader("Frame-by-Frame Evidence")

    st.caption(
        "Sampled video frames with pose landmarks for visual inspection. "
        "The skeleton is visual evidence only and is separate from the "
        "ResNet18 posture classification."
    )

    if not evidence:
        st.info("No evidence frames are available.")
        return

    for start in range(0, len(evidence), 3):
        columns = st.columns(3)

        for column, item in zip(
            columns,
            evidence[start:start + 3],
        ):
            column.image(
                item.annotated_rgb,
                caption=(
                    f"{item.timestamp:.1f} s · "
                    f"Raw: {item.posture} ({item.confidence * 100:.1f}%) · "
                    f"Confirmed: {item.confirmed_posture or 'pending'}\n"
                    f"{item.skeleton_status}"
                ),
                use_container_width=True,
            )

    options = [
        (
            f"Frame {index}: "
            f"{item.timestamp:.1f} s"
        )
        for index, item in enumerate(evidence)
    ]

    selected_label = st.selectbox(
        "Inspect frame",
        options,
    )

    selected = evidence[options.index(selected_label)]

    st.image(
        selected.annotated_rgb,
        caption=(
            f"{selected.timestamp:.1f} s · "
            f"Raw: {selected.posture} ({selected.confidence * 100:.1f}%) · "
            f"Confirmed: {selected.confirmed_posture or 'pending'} · "
            f"{selected.skeleton_status}"
        ),
        use_container_width=True,
    )

    frame_details = {
        "Timestamp": selected.timestamp,
        "Frame index": selected.frame_index,
        "Raw posture": selected.posture,
        "Raw confidence": f"{selected.confidence * 100:.1f}%",
        "Skeleton status": selected.skeleton_status,
        "Movement score": selected.movement_score,
        "Respiratory motion": selected.respiratory_motion,
        "Respiratory valid": selected.respiratory_valid,
    }
    
    if selected.confirmed_posture is not None:
        frame_details["Confirmed posture"] = selected.confirmed_posture
    
    st.dataframe(
        pd.DataFrame([frame_details]),
        hide_index=True,
        use_container_width=True,
    )


def _show_score(score: dict) -> None:
    st.subheader("Exploratory heuristic components")

    components = [
        {
            "Component": "Base score",
            "Value": score.get("base_score", 100),
        },
        {
            "Component": "Excessive movement penalty",
            "Value": -score.get("movement_penalty", 0),
        },
        {
            "Component": "Posture instability penalty",
            "Value": -score.get("posture_penalty", 0),
        },
        {
            "Component": "Respiratory candidate penalty",
            "Value": -score.get(
                "respiratory_penalty",
                0,
            ),
        },
        {
            "Component": "Final score",
            "Value": score.get("score", 0),
        },
    ]

    st.metric(
        "Unvalidated research heuristic",
        f"{score.get('score', 0)}/100",
    )

    st.dataframe(
        pd.DataFrame(components),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        score.get(
            "disclaimer",
            (
                "This exploratory heuristic is not a validated sleep-quality "
                "measurement and must not be used as a clinical score."
            ),
        )
    )

    st.subheader("Score explanation")

    for reason in score.get("reasons", []):
        st.write(f"- {reason}")


def _posture_table(frames: pd.DataFrame, posture_column: str) -> pd.DataFrame:
    counts = frames[posture_column].value_counts(dropna=False)
    rows = []
    for label in cfg.POSTURE_CLASSES:
        rows.append({"Posture": label, "Samples": int(counts.get(label, 0))})
    unconfirmed = int(frames[posture_column].isna().sum())
    if unconfirmed:
        rows.append({"Posture": "Unconfirmed", "Samples": unconfirmed})
    return pd.DataFrame(rows)


def _display_results(result, title: str = "Video results") -> None:
    """Render one analysis result; shared by RGB and paired modality views."""
    frames = result.frame_results
    posture_column = (
        "confirmed_posture"
        if "confirmed_posture" in frames.columns
        else "posture"
    )

    timestamp_span = float(frames["timestamp"].iloc[-1] - frames["timestamp"].iloc[0]) if len(frames) > 1 else 0.0
    posture_counts = frames[posture_column].fillna("Unclassified").value_counts().to_dict() if posture_column in frames else {}
    respiratory_valid_count = int(frames["respiratory_valid"].fillna(False).sum()) if "respiratory_valid" in frames else 0
    summary_facts = {
        "input_type": "sampled_video",
        "sampled_frame_count": int(len(frames)),
        "observed_sample_span_seconds": round(timestamp_span, 2),
        "posture_frame_counts": {str(k): int(v) for k, v in posture_counts.items()},
        "confirmed_posture_transition_count": int(len(result.confirmed_transitions or [])),
        "movement_candidate_count": int(len(result.movement_events)),
        "respiratory_motion_candidate_count": int(len(result.respiratory_events)),
        "valid_respiratory_motion_sample_count": respiratory_valid_count,
        "processing_stopped_early": bool(result.stop_reason),
    }

    st.subheader(title)
    if result.metadata is not None:
        metadata = result.metadata
        duration = metadata.estimated_duration_seconds
        duration_text = f"{duration:.2f} s estimated duration" if duration is not None else "duration unavailable"
        st.caption(
            "Video source metadata · "
            f"{metadata.width or 'Unknown'} × {metadata.height or 'Unknown'} px · "
            f"{metadata.source_fps or 'Unknown'} FPS · "
            f"{metadata.total_frames or 'Unknown'} reported frames · {duration_text}"
        )
    first, second, third, fourth = st.columns(4)
    first.metric("Sampled frames", f"{len(frames):,}")
    span = float(frames["timestamp"].iloc[-1] - frames["timestamp"].iloc[0])
    second.metric("Observed span", f"{span:.1f} s")
    third.metric(
        "Confirmed transitions",
        len(result.confirmed_transitions or []),
    )
    if "respiratory_valid" in frames:
        valid_count = int(frames["respiratory_valid"].fillna(False).sum())
        fourth.metric("Valid respiratory samples", f"{valid_count:,}")
    else:
        fourth.metric("Exploratory heuristic", f"{result.score.get('score', 0)}/100")

    if result.stop_reason:
        st.caption(f"Processing status: {result.stop_reason}")
    for warning in result.warnings:
        st.warning(warning)

    with st.expander("AI-generated research summary", expanded=False):
        st.caption(SUMMARY_NOTICE)
        summary_key = f"{title}_ai_summary"
        if st.button("Generate plain-language summary", key=f"{summary_key}_button"):
            try:
                st.session_state[f"{summary_key}_text"] = generate_summary(summary_facts)
                st.session_state.pop(f"{summary_key}_error", None)
            except Exception as error:
                st.session_state[f"{summary_key}_error"] = str(error)
        if st.session_state.get(f"{summary_key}_text"):
            st.write(st.session_state[f"{summary_key}_text"])
        elif st.session_state.get(f"{summary_key}_error"):
            st.info(st.session_state[f"{summary_key}_error"])
        else:
            st.caption("Optional. Only aggregate, non-identifying results are sent; video and frames are never uploaded to the AI service.")

    st.subheader("Sleep-pattern summary")
    st.caption("Descriptive observations from the sampled frames. This is not a sleep-quality rating.")
    _show_timeline(frames)

    left, right = st.columns(2)
    with left:
        st.markdown(f"<div class='sg-panel-title'>{icon_svg('chart')} &nbsp;Posture distribution</div>", unsafe_allow_html=True)
        distribution_figure, distribution = posture_distribution(frames)
        if distribution_figure is not None:
            st.plotly_chart(distribution_figure, use_container_width=True, config={"displayModeBar": False, "responsive": True})
            display = distribution.copy()
            display["Share"] = display["Share"].map(lambda value: f"{value:.1%}")
            st.dataframe(display, hide_index=True, use_container_width=True)
        else:
            st.info("No posture distribution is available from these frame records.")
    with right:
        st.markdown(f"<div class='sg-panel-title'>{icon_svg('clock')} &nbsp;Observed posture duration</div>", unsafe_allow_html=True)
        durations = duration_by_posture(result.posture_periods)
        if durations.empty:
            st.info("No posture-period duration records are available.")
        else:
            durations["Observed duration"] = durations["Observed duration (s)"].map(lambda value: f"{value:.1f} s")
            st.dataframe(durations[["Posture", "Observed duration"]], hide_index=True, use_container_width=True)
            st.caption("Duration sums the observed sample periods. Gaps between sampled frames are not extrapolated.")
        with st.expander("Posture periods", expanded=False):
            st.dataframe(result.posture_periods, hide_index=True, use_container_width=True)

    st.caption(
        "Raw confidence is a model score, not a calibrated probability. "
        "Low-confidence raw predictions remain visible but may be suppressed "
        "from confirmed posture. Confirmed transitions use the existing "
        "persistence rule and are not clinical events."
    )

    if result.confirmed_transitions:
        with st.expander("Confirmed posture transitions", expanded=False):
            st.dataframe(
                pd.DataFrame(result.confirmed_transitions),
                hide_index=True,
                use_container_width=True,
            )

    _show_evidence(result.evidence_frames)

    left, right = st.columns(2)
    with left:
        st.subheader("Movement candidates")
        if result.movement_events.empty:
            st.info("No excessive-movement candidates detected in the processed samples.")
        else:
            st.dataframe(
                result.movement_events,
                hide_index=True,
                use_container_width=True,
            )
    with right:
        st.subheader("Respiratory-motion candidates")
        st.caption(
            "These are video-derived torso-motion candidates only. They are "
            "not measured respiration, confirmed apnea events, or a diagnosis; "
            "AHI is not calculated."
        )
        respiratory_valid = (
            frames["respiratory_valid"].fillna(False).astype(bool)
            if "respiratory_valid" in frames
            else pd.Series(False, index=frames.index)
        )
        if "respiratory_motion" in frames and not respiratory_valid.any():
            st.info(
                "No valid respiratory-motion samples were available. Check the "
                "skeleton diagnostics before interpreting an empty event table."
            )
        elif result.respiratory_events.empty:
            st.info("No respiratory-motion candidates detected in the valid samples.")
        else:
            st.dataframe(
                result.respiratory_events,
                hide_index=True,
                use_container_width=True,
            )

    _show_score(result.score)

    with st.expander("All frame-level records", expanded=False):
        st.dataframe(
            frames,
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "Download frame-level CSV",
            data=frames.to_csv(index=False, na_rep="").encode("utf-8"),
            file_name="sleepguardian_frame_results.csv",
            mime="text/csv",
        )

    st.caption(
        "ResNet18 is the posture classifier. MediaPipe skeletons are visual "
        "evidence only. Respiratory motion is a video-derived proxy. Review "
        "the underlying frames and CSV rather than treating any score as a diagnosis."
    )


def render_video_analysis(
    model,
    estimator_factory=get_evidence_pose_estimator,
    input_type: str = "RGB",
    enhance_contrast: bool = True,
    overhead_lying_confirmed: bool = False,
) -> None:
    del overhead_lying_confirmed
    label = "IR / night-vision or night-time RGB" if input_type == "RGB" else input_type
    with st.container(border=True):
        st.markdown(
            f"<div class='sg-control-heading'>{icon_svg('upload')} &nbsp;Recording input</div>",
            unsafe_allow_html=True,
        )
        st.caption("Choose a night-vision recording, then set how often frames are sampled for review.")
        uploaded = st.file_uploader(
            f"Upload {label} video",
            type=[extension.lstrip(".") for extension in cfg.VIDEO_EXTENSIONS],
            key=f"{input_type.lower()}_video_upload",
            help=f"Maximum upload size: {cfg.MAX_VIDEO_MB} MB. Supported: MP4, AVI, MOV.",
        )
        if uploaded is not None:
            st.caption(f"Selected file · {uploaded.name} · {uploaded.size / (1024 * 1024):.1f} MB")
        sampling_col, enhancement_col = st.columns([1.15, 0.85], gap="large")
        with sampling_col:
            sample_seconds = st.slider(
                "Sampling interval",
                min_value=0.5,
                max_value=10.0,
                value=2.0,
                step=0.5,
                help="Only sampled frames are classified; timestamps refer to the source video.",
                key=f"{input_type.lower()}_sample_seconds",
            )
        with enhancement_col:
            night_enhancement = st.checkbox(
                "Enhance dark frames for skeleton evidence only",
                value=enhance_contrast,
                help="The posture classifier still receives the original RGB frame.",
                key=f"{input_type.lower()}_night_enhancement",
            )

    if uploaded is None:
        st.markdown(
            f"<div class='sg-note'>{icon_svg('info')}<span>Choose a video to enable posture and movement review.</span></div>",
            unsafe_allow_html=True,
        )
        return

    signature = (
        uploaded.name,
        uploaded.size,
        float(sample_seconds),
        bool(night_enhancement),
    )
    if st.session_state.get(f"{input_type}_video_signature") != signature:
        st.session_state[f"{input_type}_video_signature"] = signature
        st.session_state.pop(f"{input_type}_video_result", None)

    if st.button(
        "Analyze video",
        type="primary",
        key=f"{input_type.lower()}_analyze_video",
    ):
        progress_bar = None
        try:
            pose_estimator = None
            try:
                pose_path = cfg.POSE_MODEL_PATH
                pose_estimator = estimator_factory(
                    str(pose_path),
                    pose_path.stat().st_mtime_ns,
                )
            except Exception as error:
                st.warning(
                    "Skeleton visualization is unavailable; posture "
                    "classification will continue without pose evidence."
                )
                st.caption(str(error))

            progress_bar = st.progress(0.0, text="Preparing video…")

            def progress(fraction: float, message: str) -> None:
                progress_bar.progress(
                    min(max(float(fraction), 0.0), 1.0),
                    text=message,
                )

            with temporary_video(uploaded) as path:
                result = analyze_video(
                    video_path=path,
                    model=model,
                    sample_seconds=float(sample_seconds),
                    pose_estimator=pose_estimator,
                    night_pose_enhancement=night_enhancement,
                    progress=progress,
                )
            progress_bar.empty()
            progress_bar = None
            st.session_state[f"{input_type}_video_result"] = result
            st.success("Video analysis completed. Review the evidence and summary below.")
        except VideoAnalysisError as error:
            st.error(str(error))
            return
        except Exception as error:
            st.error(
                "Video analysis failed unexpectedly. Check the codec, model "
                "files, and environment before retrying."
            )
            st.caption(str(error))
            return
        finally:
            if progress_bar is not None:
                progress_bar.empty()

    result = st.session_state.get(f"{input_type}_video_result")
    if result is not None:
        _display_results(result)


def render_video(model) -> None:
    st.markdown(
        "<div class='sg-section-note'>Sample the recording, review confirmed posture states, and inspect evidence before interpreting research signals.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='sg-note'>{icon_svg('info')}<span>Start with RGB / infrared night-vision video for posture and movement. Use the modality-aware workflow when separate thermal footage is available.</span></div>",
        unsafe_allow_html=True,
    )
    render_video_analysis(model=model)
