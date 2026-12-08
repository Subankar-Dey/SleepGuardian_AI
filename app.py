from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules.pose_estimation import PoseEstimator, usable
from modules.preprocessing import (
    load_image,
    preprocess_pose_image,
)
from modules.trained_posture import TrainedPostureModel
from modules.modality_video_ui import render_modality_video
from modules.video_ui import get_evidence_pose_estimator, render_video
from modules.visualization import draw_skeleton
from utils import config as cfg
from utils.version import render_footer


DISCLAIMER = (
    "This system is an assistive research prototype and is not "
    "a medical diagnostic device."
)

MODEL_NOTICE = (
    "Active posture checkpoint: `models/posture_model.pth`. This file is the "
    "preserved manually fine-tuned candidate; its reported fit agreement was "
    "measured on frames used during training and is not a generalization claim."
)

PSEUDO_LABEL_NOTICE = (
    "Posture labels follow the current training discovery rule: each "
    "complete 45-image sequence is assigned in sorted order as 15 Supine, "
    "15 Left Side, and 15 Right Side. This is pseudo-label agreement, not "
    "independently verified ground truth; audit representative frames before "
    "drawing accuracy conclusions."
)


@st.cache_resource
def load_posture_model() -> TrainedPostureModel:
    return TrainedPostureModel(
        model_path=cfg.POSTURE_MODEL_PATH,
        classes_path=cfg.POSTURE_CLASSES_PATH,
        preprocessing_path=cfg.POSTURE_PREPROCESSING_PATH,
    )


@st.cache_resource
def load_pose_estimator() -> PoseEstimator:
    return PoseEstimator(cfg.POSE_MODEL_PATH)


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root { --sg-ink: #182230; --sg-muted: #667085; --sg-teal: #087f8c; }
        .block-container { padding-top: 2.2rem; padding-bottom: 2.5rem; max-width: 1450px; }
        [data-testid="stMetric"] { background: #f7fafb; border: 1px solid #dce7e9;
            border-radius: 0.8rem; padding: 0.85rem 1rem; }
        [data-testid="stMetricLabel"] { color: #667085; }
        [data-testid="stMetricValue"] { color: #182230; }
        .sg-hero { border: 1px solid #dce7e9; border-radius: 1rem; padding: 1.35rem 1.5rem;
            background: linear-gradient(135deg, #f3fbfb 0%, #ffffff 70%); margin-bottom: 1.3rem; }
        .sg-eyebrow { color: #087f8c; font-size: .74rem; font-weight: 700; letter-spacing: .12em;
            text-transform: uppercase; margin-bottom: .45rem; }
        .sg-hero h1 { color: #182230; font-size: clamp(2rem, 4vw, 3.25rem); line-height: 1.05;
            margin: 0 0 .55rem; }
        .sg-hero p { color: #667085; font-size: 1.02rem; margin: 0; max-width: 850px; }
        .sg-pill { display: inline-block; color: #087f8c; background: #e5f6f6; border-radius: 999px;
            font-size: .76rem; font-weight: 650; padding: .32rem .65rem; margin-top: .9rem; }
        .sg-section-note { color: #667085; font-size: .9rem; margin-top: -.4rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    st.markdown(
        """
        <div class="sg-hero">
          <div class="sg-eyebrow">Computer-vision research prototype</div>
          <h1>SleepGuardian-AI</h1>
          <p>Explore posture, movement, and video-derived respiratory-motion signals
          from infrared night-vision or night-time RGB recordings.</p>
          <span class="sg-pill">Research use · not a medical diagnostic device</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown("### Analysis workspace")
        st.caption("Choose one input workflow. Results are calculated from the uploaded media.")
        mode = st.radio(
            "Analysis mode",
            ["Image", "Video", "RGB + thermal"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Posture classes**")
        st.caption("Supine · Left Side · Right Side")
        st.info(
            "Model confidence is a relative model score, not a calibrated "
            "probability or real-world accuracy estimate."
        )
        st.caption("Tip: use the video timeline and representative frames to review predictions.")
    return mode


def render_image(model: TrainedPostureModel) -> None:
    st.header("Image analysis")
    st.markdown(
        "<div class='sg-section-note'>Classify one frame, then compare the model output with the optional pose overlay.</div>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload IR / night-vision or night-time RGB image",
        type=["jpg", "jpeg", "png"],
    )

    night_enhancement = st.checkbox(
        "Night-time pose enhancement",
        value=True,
        help=(
            "Used only for MediaPipe skeleton visualization. "
            "ResNet18 remains the posture classifier."
        ),
    )

    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    try:
        original = load_image(uploaded.getvalue())
        prediction = model.predict(original)
    except Exception as error:
        st.error(f"Image analysis failed: {error}")
        return

    annotated = original.copy()
    skeleton_status = "Skeleton unavailable"
    people_detected = 0
    usable_landmarks = 0
    returned_landmarks = 0
    visibilities = []

    try:
        estimator = load_pose_estimator()

        inference_frame = preprocess_pose_image(
            original,
            enabled=night_enhancement,
        )

        observation = estimator.detect(inference_frame)
        people_detected = observation.people_detected
        returned_landmarks = len(observation.landmarks)
        usable_landmarks = sum(
            usable(point)
            for point in observation.landmarks
        )

        visibilities = [
            point.visibility
            for point in observation.landmarks
            if point.visibility is not None
            and np.isfinite(point.visibility)
        ]

        if observation.people_detected == 1:
            annotated = draw_skeleton(
                original,
                observation,
            )
            skeleton_status = "Skeleton detected"

    except Exception:
        skeleton_status = "Skeleton unavailable"

    st.subheader("Posture Classification")

    left, right = st.columns(2)

    left.metric(
        "Predicted Posture",
        prediction.posture,
    )

    right.metric(
        "Confidence",
        f"{prediction.confidence * 100:.1f}%",
    )

    st.subheader("Prediction confidence")

    st.progress(
        min(max(prediction.confidence, 0.0), 1.0),
        text=f"{prediction.confidence * 100:.1f}%",
    )

    st.caption(
        "This score reflects the classifier's relative preference among the "
        "three posture classes; it is not a probability of correctness."
    )

    if prediction.confidence < 0.60:
        st.warning(
            "Low-confidence posture estimate — visual inspection recommended."
        )

    st.subheader("Class probabilities")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Posture": name,
                    "Probability": f"{value * 100:.1f}%",
                }
                for name, value
                in prediction.probabilities.items()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    first, second = st.columns(2)

    first.image(
        original,
        caption="Original uploaded image",
        use_container_width=True,
    )

    second.image(
        annotated,
        caption=f"Pose Visualization — {skeleton_status}",
        use_container_width=True,
    )

    st.caption(
        "The skeleton is a visual pose estimate and is separate "
        "from the ResNet18 posture classification."
    )

    mean_visibility = (
        f"{np.mean(visibilities):.3f}"
        if visibilities
        else "Unavailable"
    )

    st.subheader("Pose diagnostics")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Diagnostic": "People detected",
                    "Value": people_detected,
                },
                {
                    "Diagnostic": "Usable landmarks",
                    "Value": (
                        f"{usable_landmarks}/"
                        f"{returned_landmarks}"
                    ),
                },
                {
                    "Diagnostic": "Mean visibility",
                    "Value": mean_visibility,
                },
                {
                    "Diagnostic": "Skeleton status",
                    "Value": skeleton_status,
                },
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.info(PSEUDO_LABEL_NOTICE)
    st.warning(DISCLAIMER)


def main() -> None:
    st.set_page_config(
        page_title="SleepGuardian-AI",
        page_icon="🌙",
        layout="wide",
    )

    _apply_theme()
    _render_header()
    st.warning(DISCLAIMER)

    if not cfg.POSTURE_MODEL_PATH.is_file():
        st.error(
            "Trained posture model not found. "
            f"Expected: {cfg.POSTURE_MODEL_PATH}"
        )
        return

    try:
        model = load_posture_model()
    except Exception as error:
        st.error(f"Could not load posture model: {error}")
        return

    st.caption(MODEL_NOTICE)
    mode = _render_sidebar()

    if mode == "Image":
        render_image(model)
    elif mode == "Video":
        render_video(model)
    else:
        st.header("Modality-aware video")
        st.markdown(
            "<div class='sg-section-note'>Keep RGB posture evidence separate from thermal frame sampling, or pair the streams by an explicit elapsed-time offset.</div>",
            unsafe_allow_html=True,
        )
        render_modality_video(
            model=model,
            estimator_factory=get_evidence_pose_estimator,
            enhance_contrast=True,
            overhead_lying_confirmed=False,
        )

    st.markdown(
        f"<div style='margin-top:2rem;color:#8993a4;font-size:0.78rem;"
        f"text-align:center'>{render_footer()}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
