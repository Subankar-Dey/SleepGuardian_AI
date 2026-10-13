from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from modules.pose_estimation import PoseEstimator, usable
from modules.preprocessing import (
    load_image,
    preprocess_pose_image,
)
from modules.trained_posture import TrainedPostureModel
from modules.video_ui import render_video
from modules.visualization import draw_skeleton
from utils import config as cfg
from utils.version import render_footer


DISCLAIMER = (
    "This system is an assistive research prototype and is not "
    "a medical diagnostic device."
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
        model_path="models/posture_model.pth",
        classes_path="models/posture_classes.json",
        preprocessing_path=(
            "models/posture_preprocessing.json"
        ),
    )


@st.cache_resource
def load_pose_estimator() -> PoseEstimator:
    return PoseEstimator(cfg.POSE_MODEL_PATH)


def render_image(model: TrainedPostureModel) -> None:
    st.header("Image Analysis")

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

    st.title("SleepGuardian-AI")
    st.warning(DISCLAIMER)

    if not Path("models/posture_model.pth").is_file():
        st.error(
            "Trained posture model not found. "
            "Run the training script first."
        )
        return

    try:
        model = load_posture_model()
    except Exception as error:
        st.error(f"Could not load posture model: {error}")
        return

    mode = st.sidebar.radio(
        "Analysis mode",
        ["Image", "Video"],
    )

    if mode == "Image":
        render_image(model)
    else:
        render_video(model)

    st.markdown(
        f"<div style='margin-top:2rem;color:#8993a4;font-size:0.78rem;"
        f"text-align:center'>{render_footer()}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
