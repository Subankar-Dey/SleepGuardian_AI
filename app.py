"""SleepGuardian-AI — image and modality-aware offline video analysis."""

from dataclasses import asdict
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from modules.pose_estimation import PoseEstimator, usable
from modules.posture import estimate_posture
from modules.preprocessing import load_image, preprocess_image
from modules.visualization import draw_skeleton, encode_png
from modules.modality_video_ui import render_modality_video
from utils import config as cfg


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="SleepGuardian-AI",
    page_icon="🌙",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_pose_estimator(
    model_path: str,
    model_modified_ns: int,
) -> PoseEstimator:
    """Cache the estimator; invalidate when the model asset changes."""
    return PoseEstimator(Path(model_path))


@st.fragment
def _download_annotated_png(png_data: bytes) -> None:
    """Keep download-triggered reruns inside this fragment."""
    st.download_button(
        "Download annotated PNG",
        data=png_data,
        file_name="sleepguardian_annotated.png",
        mime="image/png",
    )


def main() -> None:
    st.title("SleepGuardian-AI")
    st.caption("Contactless Sleep Monitoring")
    st.warning(cfg.DISCLAIMER)
    st.caption(
        "Image and offline video analysis · Separate RGB/thermal modalities · "
        "Research estimates only"
    )

    try:
        cfg.ensure_directories()
    except OSError:
        st.error(
            "Cannot create application folders. Check folder permissions "
            "and the configured output/model paths."
        )
        return

    with st.sidebar:
        st.header("Analysis settings")
        mode = st.radio("Input mode", ["Image", "Video"])

        input_type = "Night-time RGB"

        if mode == "Image":
            input_type = st.selectbox(
                "Input Type",
                ["IR / Night Vision", "Night-time RGB"],
                help=(
                    "User-supplied label; the application does not verify "
                    "the sensor."
                ),
            )

        enhance = st.checkbox(
            "Enhance low-light contrast",
            value=False,
            help=(
                "Optional CLAHE enhancement. In video analysis, this "
                "applies to RGB only."
            ),
        )

        overhead_confirmed = st.checkbox(
            "Camera is overhead and the person is lying down",
            value=False,
            help=(
                "Only confirm this when true. This assumption applies "
                "to the image or RGB video used for posture estimation."
            ),
        )

        st.caption(
            f"Image limit: {cfg.MAX_IMAGE_MB} MB; "
            f"{cfg.MAX_IMAGE_PIXELS:,} pixels."
        )

    if mode == "Video":
        render_modality_video(
            estimator_factory=get_pose_estimator,
            enhance_contrast=enhance,
            overhead_lying_confirmed=overhead_confirmed,
        )
        return

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Use a clear, single-person image with visible torso landmarks.",
    )

    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    if uploaded.size > cfg.MAX_IMAGE_MB * 1024 * 1024:
        st.error(f"Upload an image smaller than {cfg.MAX_IMAGE_MB} MB.")
        return

    if not st.button("Analyze image", type="primary"):
        return

    status = st.status("Processing image…", expanded=True)

    try:
        status.write("Decoding and preprocessing")
        original = load_image(uploaded.getvalue())
        processed = preprocess_image(original, enhance)

        model_path = cfg.POSE_MODEL_PATH
        if not model_path.is_file():
            raise FileNotFoundError(
                "MediaPipe model is missing. Download "
                "models/pose_landmarker_lite.task using the README."
            )

        status.write("Estimating pose")
        estimator = get_pose_estimator(
            str(model_path),
            model_path.stat().st_mtime_ns,
        )
        observation = estimator.detect(processed)

        status.write("Calculating geometric features")
        posture = estimate_posture(
            observation,
            original.shape,
            overhead_confirmed,
        )
        annotated = draw_skeleton(original, observation)

        status.update(
            label="Completed",
            state="complete",
            expanded=False,
        )

    except Exception as exc:
        logger.exception("Image analysis failed")
        status.update(label="Error", state="error", expanded=False)

        if isinstance(exc, (ValueError, FileNotFoundError)):
            st.error(str(exc))
        else:
            st.error(
                "Analysis failed. Check the model asset, Python environment "
                "and image format. Technical details are in the terminal."
            )
        return

    st.caption(
        f"Input label: {input_type} · "
        f"Analysis resolution: {original.shape[1]} × {original.shape[0]} · "
        "Displayed original is orientation-corrected and size-limited."
    )

    first, second, third = st.columns(3)
    first.image(original, caption="Original", use_container_width=True)
    second.image(
        processed,
        caption="Preprocessing result",
        use_container_width=True,
    )
    third.image(
        annotated,
        caption="Skeleton on original — usable landmarks only",
        use_container_width=True,
    )

    landmarks = observation.landmarks
    usable_count = sum(usable(point) for point in landmarks)
    visibility_values = [
        point.visibility
        for point in landmarks
        if point.visibility is not None
        and np.isfinite(point.visibility)
    ]

    a, b, c, d = st.columns(4)
    a.metric("Research Estimate", posture.label)
    b.metric("People detected", observation.people_detected)
    c.metric(
        "Usable / returned landmarks",
        f"{usable_count} / {len(landmarks)}",
    )
    d.metric(
        "Mean landmark visibility",
        f"{np.mean(visibility_values):.2f}" if visibility_values else "N/A",
    )

    st.caption(
        "MediaPipe returns per-landmark visibility/presence values. "
        "Their mean is not a calibrated whole-pose or posture confidence."
    )

    st.subheader("Why this posture estimate?")
    st.write(posture.explanation)

    if posture.features:
        st.dataframe(
            pd.DataFrame(
                posture.features.items(),
                columns=["Feature", "Value"],
            ),
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("Runtime landmark details"):
        if landmarks:
            st.dataframe(
                pd.DataFrame(asdict(point) for point in landmarks),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No unambiguous single-person landmarks are available.")

        st.caption(
            "Coordinates are MediaPipe runtime predictions, not SLP "
            "ground-truth annotations. z is model-relative depth, "
            "not a measured distance in meters."
        )

    _download_annotated_png(encode_png(annotated))

    st.info(
        "A single image cannot establish sleep duration, movement, respiratory "
        "pauses, or sleep quality. No session score is generated in Image mode."
    )


if __name__ == "__main__":
    main()
