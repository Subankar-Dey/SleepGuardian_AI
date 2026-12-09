"""Modality-aware video UI preserving the existing RGB pipeline."""

from collections.abc import Callable
import logging

import pandas as pd
import streamlit as st

from modules.ai_summary import SUMMARY_NOTICE, generate_summary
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
    span = float(timestamps.iloc[-1] - timestamps.iloc[0]) if len(timestamps) > 1 else 0.0

    first, second, third = st.columns(3)
    first.metric("Thermal samples", len(result.table))
    second.metric("Sampled timestamp span", f"{span:.2f} s")
    third.metric("Pose assessment", "Not performed")

    st.caption(
        f"Decoded frames: {result.decoded_frames:,}. "
        f"{result.stop_reason} This span is not sleep duration."
    )

    st.info("Thermal-only videos are sampled and displayed. No posture, movement, breathing, or temperature inference is performed.")
    with st.expander("AI-generated research summary", expanded=False):
        st.caption(SUMMARY_NOTICE)
        facts = {
            "input_type": "thermal_only_video_display",
            "sampled_frame_count": int(len(result.table)),
            "sampled_timestamp_span_seconds": round(span, 2),
            "decoded_frame_count": int(result.decoded_frames),
            "physiology_inference": "not performed",
        }
        if st.button("Generate plain-language summary", key="thermal_summary_button"):
            try:
                st.session_state["thermal_summary_text"] = generate_summary(facts)
                st.session_state.pop("thermal_summary_error", None)
            except Exception as error:
                st.session_state["thermal_summary_error"] = str(error)
        if st.session_state.get("thermal_summary_text"):
            st.write(st.session_state["thermal_summary_text"])
        elif st.session_state.get("thermal_summary_error"):
            st.info(st.session_state["thermal_summary_error"])
        else:
            st.caption("Only sampling metadata is sent; thermal frames and source video are never uploaded to the AI service.")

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
    with st.container(border=True):
        st.markdown(
            "<div class='sg-control-heading'>"
            "<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><path d='m12 3 9 5-9 5-9-5 9-5Z'/><path d='m3 12 9 5 9-5M3 16l9 5 9-5'/></svg>"
            "&nbsp;Choose a recording workflow</div>",
            unsafe_allow_html=True,
        )
        modality = st.selectbox(
            "Video modality",
            ["RGB", "Thermal", "Paired RGB + Thermal"],
            help="Select according to the actual source recordings.",
        )

    if modality == "RGB":
        st.markdown(
            "<div class='sg-note'>"
            "<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><circle cx='12' cy='12' r='10'/><path d='M12 16v-4M12 8h.01'/></svg>"
            "<span>Posture estimates and pose evidence come from the RGB recording. This workflow does not infer physiology from thermal pixels.</span></div>",
            unsafe_allow_html=True,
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

    st.markdown(
        "<div class='sg-note'>"
        "<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><circle cx='12' cy='12' r='10'/><path d='M12 16v-4M12 8h.01'/></svg>"
        "<span>Thermal frames are decoded for display and timestamp matching only. The app does not infer posture, movement, breathing, or temperature from thermal pixels.</span></div>",
        unsafe_allow_html=True,
    )

    analysis_fps = cfg.VIDEO_ANALYSIS_FPS
    rgb_upload = None
    offset = mcfg.PAIR_DEFAULT_OFFSET_SECONDS
    tolerance = mcfg.PAIR_DEFAULT_TOLERANCE_SECONDS
    timing_confirmed = not paired
    thermal_upload = None
    with st.container(border=True):
        st.markdown(
            "<div class='sg-control-heading'>"
            "<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><path d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/><path d='m17 8-5-5-5 5M12 3v12'/></svg>"
            "&nbsp;Video inputs and sampling</div>",
            unsafe_allow_html=True,
        )
        analysis_fps = st.number_input(
            "Analysis FPS",
            min_value=cfg.VIDEO_MIN_ANALYSIS_FPS,
            max_value=cfg.VIDEO_MAX_ANALYSIS_FPS,
            value=cfg.VIDEO_ANALYSIS_FPS,
            step=0.25,
            key="modality_analysis_fps",
        )

        if paired:
            rgb_col, thermal_col = st.columns(2, gap="large")
            with rgb_col:
                rgb_upload = st.file_uploader(
                    "RGB video",
                    type=["mp4", "avi", "mov"],
                    key="paired_rgb_upload",
                )
            with thermal_col:
                thermal_upload = st.file_uploader(
                    "Thermal video",
                    type=["mp4", "avi", "mov"],
                    key="thermal_modality_upload",
                )
        else:
            thermal_upload = st.file_uploader(
                "Thermal video",
                type=["mp4", "avi", "mov"],
                key="thermal_modality_upload",
            )

        if paired:
            st.markdown("**Timing convention** · thermal elapsed = RGB elapsed + offset")
            st.caption(
                "Elapsed time starts at each stream's first decoded frame. "
                "If thermal starts 2 seconds before RGB, enter +2."
            )
            offset_col, tolerance_col = st.columns(2, gap="large")
            with offset_col:
                offset = st.number_input(
                    "Thermal offset relative to RGB (seconds)",
                    value=mcfg.PAIR_DEFAULT_OFFSET_SECONDS,
                    step=mcfg.PAIR_OFFSET_STEP_SECONDS,
                    format="%.3f",
                )
            with tolerance_col:
                tolerance = st.number_input(
                    "Maximum frame timing error (seconds)",
                    min_value=mcfg.PAIR_MIN_TOLERANCE_SECONDS,
                    max_value=mcfg.PAIR_MAX_TOLERANCE_SECONDS,
                    value=mcfg.PAIR_DEFAULT_TOLERANCE_SECONDS,
                    step=mcfg.PAIR_TOLERANCE_STEP_SECONDS,
                    format="%.3f",
                )
            timing_confirmed = st.checkbox(
                "I verified the recordings' timing relationship and entered the offset."
            )
            st.caption(
                "The software does not establish a shared hardware clock or correct clock drift."
            )
        st.caption(
            f"Limits per stream · {cfg.MAX_VIDEO_MB} MB · "
            f"{cfg.VIDEO_MAX_DURATION_SECONDS:g} seconds · "
            f"{cfg.VIDEO_MAX_DECODED_FRAMES:,} decoded frames. "
            "Enhancement applies to RGB only."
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
            "analysis_fps": float(analysis_fps),
            "offset_seconds": float(offset) if paired else None,
            "tolerance_seconds": float(tolerance) if paired else None,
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
        f"Entered thermal offset: {float(stored.get('offset_seconds', 0.0)):+.3f} s · "
        f"Maximum match tolerance: {float(stored.get('tolerance_seconds', 0.0)):.3f} s · "
        f"Matched: {int(matched.sum())} · Unmatched: {int((~matched).sum())}."
    )
    with st.expander("AI-generated paired-workflow summary", expanded=False):
        st.caption(SUMMARY_NOTICE)
        facts = {
            "input_type": "paired_rgb_thermal_video",
            "entered_thermal_offset_seconds": float(stored.get("offset_seconds", 0.0)),
            "maximum_match_tolerance_seconds": float(stored.get("tolerance_seconds", 0.0)),
            "matched_frame_count": int(matched.sum()),
            "unmatched_frame_count": int((~matched).sum()),
            "maximum_matched_timing_residual_seconds": round(float(errors.max()), 4) if not errors.empty else None,
            "rgb_posture_analysis": "separate from thermal display and matching",
            "thermal_physiology_inference": "not performed",
        }
        if st.button("Generate plain-language summary", key="paired_summary_button"):
            try:
                st.session_state["paired_summary_text"] = generate_summary(facts)
                st.session_state.pop("paired_summary_error", None)
            except Exception as error:
                st.session_state["paired_summary_error"] = str(error)
        if st.session_state.get("paired_summary_text"):
            st.write(st.session_state["paired_summary_text"])
        elif st.session_state.get("paired_summary_error"):
            st.info(st.session_state["paired_summary_error"])
        else:
            st.caption("Only timing and count metrics are sent; source videos and frames are never uploaded to the AI service.")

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
