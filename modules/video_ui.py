from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules.pose_estimation import PoseEstimator
from modules.video_processing import (
    analyze_video,
    save_uploaded_video,
)
from utils import config as cfg


@st.cache_resource
def get_evidence_pose_estimator() -> PoseEstimator:
    return PoseEstimator(cfg.POSE_MODEL_PATH)


def _show_timeline(frames: pd.DataFrame) -> None:
    st.subheader("Posture timeline")

    positions = {
        "Supine": 0,
        "Left Side": 1,
        "Right Side": 2,
    }

    # Use confirmed_posture if available, otherwise fall back to raw posture
    posture_column = (
        "confirmed_posture"
        if "confirmed_posture" in frames.columns
        else "posture"
    )

    usable = frames[
        frames[posture_column].isin(positions)
    ]

    figure, axis = plt.subplots(figsize=(11, 3))

    try:
        if not usable.empty:
            # Use confidence from raw predictions for color mapping
            confidence_column = (
                "confidence"
                if "confidence" in usable.columns
                else "posture_raw_confidence"
            )
            axis.scatter(
                usable["timestamp"],
                usable[posture_column].map(positions),
                c=usable.get(confidence_column, 0.5),
                cmap="viridis",
                vmin=0,
                vmax=1,
                s=40,
            )

        axis.set_yticks(list(positions.values()))
        axis.set_yticklabels(list(positions.keys()))
        axis.set_xlabel("Video time (seconds)")
        axis.set_ylabel("Confirmed posture")
            axis.grid(alpha=0.3)
        st.caption(
            "Timeline shows confirmed posture. Point color represents raw "
            "ResNet18 confidence; confidence is not calibrated probability."
        )
        st.pyplot(figure)
    finally:
        plt.close(figure)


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
    st.subheader("Research Sleep Quality Score")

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
        "Research Sleep Quality Score",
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
                "Score calculation is a transparent research heuristic "
                "and is not a clinical sleep-quality measurement."
            ),
        )
    )

    st.subheader("Score explanation")

    for reason in score.get("reasons", []):
        st.write(f"- {reason}")


def render_video(model) -> None:
    st.header("Video Analysis")

    st.warning(
        "This system is an assistive research prototype and is not "
        "a medical diagnostic device."
    )

    uploaded = st.file_uploader(
        "Upload IR / night-vision or night-time RGB video",
        type=["mp4", "avi", "mov"],
    )

    sample_seconds = st.slider(
        "Sample interval in seconds",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
    )

    night_enhancement = st.checkbox(
        "Night-time pose enhancement for skeleton evidence",
        value=True,
    )

    if uploaded is None:
        st.info("Upload a video to begin.")
        return

    if not st.button("Analyze video", type="primary"):
        return

    temporary_path = save_uploaded_video(uploaded)

    try:
        pose_estimator = get_evidence_pose_estimator()
    except Exception as error:
        pose_estimator = None
        st.warning(
            "Skeleton visualization is unavailable. "
            "ResNet18 posture classification will continue."
        )
        st.caption(str(error))

    with st.spinner("Analyzing sampled video frames..."):
        result = analyze_video(
            video_path=temporary_path,
            model=model,
            sample_seconds=sample_seconds,
            pose_estimator=pose_estimator,
            night_pose_enhancement=night_enhancement,
        )

    frames = result.frame_results

    st.success("Video analysis completed.")

    _show_timeline(frames)

    st.subheader("Posture distribution")

    # Use confirmed_posture if available
    posture_column = (
        "confirmed_posture"
        if "confirmed_posture" in frames.columns
        else "posture"
    )

    st.dataframe(
        frames[posture_column]
        .value_counts()
        .rename_axis("Posture")
        .reset_index(name="Samples"),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Posture durations")
    st.dataframe(
        result.posture_periods,
        hide_index=True,
        use_container_width=True,
    )

    # Use confirmed_posture for transition counting if available
    posture_column = (
        "confirmed_posture"
        if "confirmed_posture" in frames.columns
        else "posture"
    )

    transitions = max(
        0,
        int(
            frames[posture_column].ne(
                frames[posture_column].shift()
            ).sum()
            - 1
        ),
    )

    st.metric("Confirmed posture transitions", transitions)
    st.caption(
        "Raw confidence is a model score, not a calibrated probability. "
        "Low-confidence raw predictions remain visible but may be suppressed "
        "from confirmed posture."
    )

    if result.confirmed_transitions:
        st.dataframe(
            pd.DataFrame(result.confirmed_transitions),
            hide_index=True,
            use_container_width=True,
        )

    _show_evidence(result.evidence_frames)

    st.subheader("Excessive Movement Candidates")

    if result.movement_events.empty:
        st.info("No excessive-movement candidates detected.")
    else:
        st.dataframe(
            result.movement_events,
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Respiratory-Pause Candidates")

    st.caption(
        "Respiratory-pause candidates are research estimates from "
        "visible torso motion and do not constitute clinical apnea "
        "diagnosis. AHI is not calculated."
    )

    if result.respiratory_events.empty:
        st.info("No respiratory-pause candidates detected.")
    else:
        st.dataframe(
            result.respiratory_events,
            hide_index=True,
            use_container_width=True,
        )

    _show_score(result.score)

    st.subheader("Frame-level posture results")
    st.dataframe(
        frames,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "ResNet18 is the posture classifier. MediaPipe skeletons are "
        "visualization evidence only. Respiratory motion is a video-derived "
        "proxy; candidates are not medical diagnoses and AHI is not calculated."
    )
