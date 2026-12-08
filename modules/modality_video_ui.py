"""Modality-aware video UI preserving the existing RGB pipeline."""

from collections.abc import Callable
import logging

import pandas as pd
import streamlit as st

from modules.pose_estimation import PoseEstimator
from modules.thermal_video import (
    ThermalResult,
    analyze_thermal_video,
    match_thermal_to_rgb,
)
from modules.video_processing import (
    VideoAnalysisError,
    VideoMetadata,
    analyze_video,
    temporary_video,
)
from modules.video_ui import _display_results, render_video_analysis
from utils import config as cfg
from utils import modality_config as mcfg


logger = logging.getLogger(__name__)


@st.fragment
def _download_modality_csv(csv_data: bytes, filename: str) -> None:
    """Keep download-triggered reruns inside this fragment."""
    st.download_button(
        "Download modality-aware CSV",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
    )


def _show_metadata(title: str, metadata: VideoMetadata) -> None:
    resolution = (
        f"{metadata.width} × {metadata.height}"
        if metadata.width is not None and metadata.height is not None
        else "Unavailable"
    )

    def show(value) -> str:
        return "Unavailable" if value is None else str(value)

    st.subheader(title)
    st.dataframe(
        pd.DataFrame(
            [
                ("Source FPS", show(metadata.source_fps)),
                ("Reported total frames", show(metadata.total_frames)),
                ("Resolution", resolution),
                (
                    "Duration estimate: frame count / FPS (seconds)",
                    show(metadata.estimated_duration_seconds),
                ),
            ],
            columns=["Property", "Value"],
        ),
        hide_index=True,
        use_container_width=True,
    )


def _validate_upload(upload, label: str) -> None:
    if upload.size == 0:
        raise VideoAnalysisError(f"The {label} upload is empty.")

    if upload.size > cfg.MAX_VIDEO_MB * 1024 * 1024:
        raise VideoAnalysisError(
            f"The {label} upload exceeds {cfg.MAX_VIDEO_MB} MB."
        )


def _download_table(table: pd.DataFrame, filename: str) -> None:
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
    )
    _download_modality_csv(
        table.to_csv(index=False, na_rep="").encode("utf-8"),
        filename,
    )


def _show_thermal_result(result: ThermalResult) -> None:
    _show_metadata("Thermal metadata", result.metadata)

    timestamps = result.table["timestamp_seconds"]
    span = float(timestamps.iloc[-1] - timestamps.iloc[0])

    first, second, third = st.columns(3)
    first.metric("Thermal samples", len(result.table))
    second.metric("Sampled timestamp span", f"{span:.2f} s")
    third.metric("Pose assessment", "Not performed")

    st.caption(
        f"Decoded frames: {result.decoded_frames:,}. "
        f"{result.stop_reason} This span is not sleep duration."
    )

    for warning in result.warnings:
        st.warning(warning)

    st.subheader("Representative thermal frames")
    columns = st.columns(2)

    for index, frame in enumerate(result.representatives):
        columns[index % 2].image(
            frame.image_rgb,
            caption=(
                f"Thermal · {frame.timestamp_seconds:.2f} s · "
                f"Frame {frame.frame_index} · No pose inference"
            ),
            use_container_width=True,
        )

    st.subheader("Thermal sample records")
    _download_table(
        result.table,
        "sleepguardian_thermal_samples.csv",
    )


def render_modality_video(
    model,
    estimator_factory: Callable[[str, int], PoseEstimator],
    enhance_contrast: bool,
    overhead_lying_confirmed: bool,
) -> None:
    modality = st.selectbox(
        "Video modality",
        ["RGB", "Thermal", "Paired RGB + Thermal"],
        help="Select according to the actual source recordings.",
    )

    if modality == "RGB":
        st.caption(
            "MediaPipe pose/posture is assessed on the RGB recording."
        )
        render_video_analysis(
            model=model,
            estimator_factory=estimator_factory,
            input_type="RGB",
            enhance_contrast=enhance_contrast,
            overhead_lying_confirmed=overhead_lying_confirmed,
        )
        return

    paired = modality == "Paired RGB + Thermal"

    st.info(
        "Thermal frames are decoded for visualization and timestamped "
        "sampling only. MediaPipe is not run on them. No thermal pose, "
        "motion, respiratory, or temperature measurements are produced."
    )

    analysis_fps = st.number_input(
        "Analysis FPS",
        min_value=cfg.VIDEO_MIN_ANALYSIS_FPS,
        max_value=cfg.VIDEO_MAX_ANALYSIS_FPS,
        value=cfg.VIDEO_ANALYSIS_FPS,
        step=0.25,
        key="modality_analysis_fps",
    )

    rgb_upload = None

    if paired:
        rgb_upload = st.file_uploader(
            "RGB video",
            type=["mp4", "avi", "mov"],
            key="paired_rgb_upload",
        )

    thermal_upload = st.file_uploader(
        "Thermal video",
        type=["mp4", "avi", "mov"],
        key="thermal_modality_upload",
    )

    offset = mcfg.PAIR_DEFAULT_OFFSET_SECONDS
    tolerance = mcfg.PAIR_DEFAULT_TOLERANCE_SECONDS
    timing_confirmed = not paired

    if paired:
        st.markdown(
            "**Timing convention:** "
            "`thermal elapsed = RGB elapsed + offset`."
        )
        st.caption(
            "Elapsed time is measured from each stream's first decoded "
            "timestamp. Example: if thermal recording starts 2 seconds "
            "before RGB, enter +2. Zero is appropriate only when their "
            "starts are aligned."
        )

        offset = st.number_input(
            "Thermal offset relative to RGB (seconds)",
            value=mcfg.PAIR_DEFAULT_OFFSET_SECONDS,
            step=mcfg.PAIR_OFFSET_STEP_SECONDS,
            format="%.3f",
        )

        tolerance = st.number_input(
            "Maximum nearest-frame timing error (seconds)",
            min_value=mcfg.PAIR_MIN_TOLERANCE_SECONDS,
            max_value=mcfg.PAIR_MAX_TOLERANCE_SECONDS,
            value=mcfg.PAIR_DEFAULT_TOLERANCE_SECONDS,
            step=mcfg.PAIR_TOLERANCE_STEP_SECONDS,
            format="%.3f",
        )

        timing_confirmed = st.checkbox(
            "I verified the recordings' timing relationship and entered "
            "the appropriate offset."
        )

        st.caption(
            "Verification can use dataset synchronization metadata or a "
            "shared visible event. The software does not establish a "
            "shared hardware clock or correct clock drift."
        )

    st.caption(
        f"Existing limits apply separately to each stream: "
        f"{cfg.MAX_VIDEO_MB} MB upload; "
        f"{cfg.VIDEO_MAX_DURATION_SECONDS:g} seconds; "
        f"{cfg.VIDEO_MAX_DECODED_FRAMES:,} decoded frames. "
        "Contrast enhancement and the overhead assumption apply to RGB only."
    )

    ready = (
        thermal_upload is not None
        and (not paired or rgb_upload is not None)
        and timing_confirmed
    )

    def upload_signature(upload):
        if upload is None:
            return None
        return (upload.name, upload.size)

    analysis_signature = (
        modality,
        upload_signature(rgb_upload),
        upload_signature(thermal_upload),
        float(analysis_fps),
        float(offset),
        float(tolerance),
        bool(timing_confirmed),
    )
    if st.session_state.get("modality_analysis_signature") != analysis_signature:
        st.session_state["modality_analysis_signature"] = analysis_signature
        st.session_state.pop("modality_analysis_result", None)

    if st.button(
        "Analyze selected modalities",
        type="primary",
        disabled=not ready,
    ):
        status = st.status("Processing…", expanded=True)
        bar = st.progress(0.0, text="Preparing input")

        def thermal_progress(fraction, message):
            value = 0.0 if fraction is None else float(fraction)

            if paired:
                value = 0.6 + 0.4 * value

            bar.progress(
                min(max(value, 0.0), 1.0),
                text=message,
            )

        def rgb_progress(fraction, message):
            value = 0.0 if fraction is None else float(fraction)
            bar.progress(
                min(max(0.6 * value, 0.0), 0.6),
                text=f"RGB: {message}",
            )

        try:
            _validate_upload(thermal_upload, "thermal")

            if paired:
                _validate_upload(rgb_upload, "RGB")

                model_path = cfg.POSE_MODEL_PATH

                if not model_path.is_file():
                    raise FileNotFoundError(
                        "RGB analysis requires "
                        "models/pose_landmarker_lite.task."
                    )

                estimator = estimator_factory(
                    str(model_path),
                    model_path.stat().st_mtime_ns,
                )

                # Both temporary files are cleaned up when processing finishes
                # or an exception occurs.
                with temporary_video(
                    rgb_upload,
                    rgb_upload.name,
                ) as rgb_path, temporary_video(
                    thermal_upload,
                    thermal_upload.name,
                ) as thermal_path:
                    status.write("Analyzing RGB pose/posture")

                    rgb_result = analyze_video(
                        video_path=rgb_path,
                        model=model,
                        sample_seconds=1.0 / float(analysis_fps),
                        pose_estimator=estimator,
                        night_pose_enhancement=enhance_contrast,
                        progress=rgb_progress,
                    )

                    status.write(
                        "Matching thermal frames by elapsed timestamps"
                    )

                    thermal_result = match_thermal_to_rgb(
                        path=thermal_path,
                        rgb_result=rgb_result,
                        offset_seconds=float(offset),
                        tolerance_seconds=float(tolerance),
                        progress=thermal_progress,
                    )

            else:
                # Thermal-only mode does not initialize MediaPipe or
                # require a pose-model asset.
                status.write(
                    "Sampling thermal frames without pose inference"
                )

                with temporary_video(
                    thermal_upload,
                    thermal_upload.name,
                ) as thermal_path:
                    thermal_result = analyze_thermal_video(
                        path=thermal_path,
                        analysis_fps=float(analysis_fps),
                        progress=thermal_progress,
                    )

            bar.progress(1.0, text="Completed")
            status.update(
                label="Completed",
                state="complete",
                expanded=False,
            )

        except Exception as exc:
            logger.exception("Modality-aware video analysis failed")

            status.update(
                label="Error",
                state="error",
                expanded=False,
            )
            bar.empty()

            if isinstance(exc, (ValueError, FileNotFoundError)):
                st.error(str(exc))
            elif isinstance(exc, OSError):
                st.error(
                    "Cannot access the video or temporary files. Check disk "
                    "space and local folder permissions."
                )
            else:
                st.error(
                    "Analysis failed. Check the codec, model and environment. "
                    "Technical details are available in the terminal."
                )
            return

        st.session_state["modality_analysis_result"] = {
            "paired": paired,
            "rgb_result": rgb_result if paired else None,
            "thermal_result": thermal_result,
        }

    stored = st.session_state.get("modality_analysis_result")
    if not stored:
        return

    paired = bool(stored["paired"])
    rgb_result = stored.get("rgb_result")
    thermal_result = stored["thermal_result"]

    st.caption(
        "Thermal frames are displayed as decoded video pixels, not calibrated "
        "temperature measurements. The streams retain separate modality labels."
    )

    if not paired:
        _show_thermal_result(thermal_result)
        return

    _show_metadata("RGB metadata", rgb_result.metadata)
    _show_metadata("Thermal metadata", thermal_result.metadata)

    table = thermal_result.table
    matched = table["pair_status"].eq("matched")
    errors = table.loc[matched, "pair_error_seconds"].abs()

    first, second, third = st.columns(3)
    first.metric("RGB samples", len(table))
    second.metric("Thermal matches", int(matched.sum()))
    third.metric(
        "Maximum matched timing residual",
        f"{errors.max():.3f} s" if not errors.empty else "N/A",
    )

    st.caption(
        "A small residual means nearby timestamps under the entered offset; "
        "it does not independently prove physical synchronization."
    )

    for warning in rgb_result.warnings + thermal_result.warnings:
        st.warning(warning)

    st.caption(
        f"RGB: {rgb_result.stop_reason} "
        f"Thermal: {thermal_result.stop_reason}"
    )

    st.subheader("Paired representative frames")

    thermal_by_sample = {
        frame.sample_index: frame
        for frame in thermal_result.representatives
    }

    for rgb_frame in rgb_result.representative_frames:
        sample_index = rgb_frame.sample_index
        thermal_frame = thermal_by_sample.get(sample_index)
        row = table.iloc[sample_index]

        left, right = st.columns(2)

        left.image(
            rgb_frame.image_rgb,
            caption=(
                f"RGB skeleton · {rgb_frame.timestamp_seconds:.3f} s · "
                f"{rgb_frame.posture}"
            ),
            use_container_width=True,
        )

        if thermal_frame is None:
            right.warning(
                f"No thermal match: {row['pair_status']}. "
                f"Requested thermal elapsed time: "
                f"{row['target_thermal_elapsed_seconds']:.3f} s."
            )
        else:
            right.image(
                thermal_frame.image_rgb,
                caption=(
                    f"Thermal — no pose inference · "
                    f"{thermal_frame.timestamp_seconds:.3f} s · "
                    f"Timing residual {row['pair_error_seconds']:+.3f} s"
                ),
                use_container_width=True,
            )

    st.caption(
        "Frames are temporally paired only. Camera viewpoints may differ; "
        "no spatial registration or RGB-to-thermal skeleton transfer is applied."
    )

    # Reuse existing RGB charts, movement statistics, posture details,
    # representative frames, and the separately isolated RGB CSV download.
    with st.expander(
        "RGB posture timeline and analysis",
        expanded=True,
    ):
        _display_results(
            rgb_result,
            "RGB — pose source",
        )

    st.subheader("Paired frame records")
    st.caption(
        "rgb_* columns describe RGB measurements only. Unmatched thermal "
        "indices/timestamps are blank. A thermal frame can match more than "
        "one RGB sample when thermal frame rate is lower."
    )

    _download_table(
        table,
        "sleepguardian_paired_frames.csv",
    )
