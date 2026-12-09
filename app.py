from __future__ import annotations

import json
import hashlib

import pandas as pd
import numpy as np
import streamlit as st

from modules.pose_estimation import PoseEstimator, usable
from modules.preprocessing import (
    load_image,
    preprocess_pose_image,
)
from modules.trained_posture import TrainedPostureModel
from modules.modality_video_ui import render_modality_video
from modules.video_ui import _display_results, get_evidence_pose_estimator, render_video
from modules.visualization import draw_skeleton
from modules.ai_summary import SUMMARY_NOTICE, generate_summary
from utils import config as cfg
from utils.version import render_footer
from ui.icons import icon_svg, render_page_header
from ui.charts import posture_timeline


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
    theme = st.session_state.get("sg_theme", "Dark")
    dark = theme == "Dark"
    bg, side, surface, raised = (
        ("#0B1120", "#101827", "#151F32", "#1B2940")
        if dark
        else ("#F4F7FB", "#FFFFFF", "#FFFFFF", "#EEF4FA")
    )
    ink, muted, border, accent, secondary = (
        ("#F8FAFC", "#94A3B8", "#2B3B53", "#38BDF8", "#8B5CF6")
        if dark
        else ("#101828", "#64748B", "#D9E2EC", "#0284C7", "#7C3AED")
    )
    accent_soft = "rgba(56,189,248,.14)" if dark else "rgba(2,132,199,.10)"
    slider_value = float(st.session_state.get("rgb_sample_seconds", 2.0))
    slider_progress = min(max((slider_value - 0.5) / 9.5, 0.0), 1.0) * 100
    st.markdown(
        f"""
        <style>
        :root {{ color-scheme:{'dark' if dark else 'light'}; --sg-bg:{bg}; --sg-side:{side}; --sg-surface:{surface}; --sg-raised:{raised}; --sg-ink:{ink}; --sg-muted:{muted}; --sg-border:{border}; --sg-accent:{accent}; --sg-accent-soft:{accent_soft}; --sg-secondary:{secondary}; --sg-slider-progress:{slider_progress:.2f}%; }}
        html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"] {{ background:var(--sg-bg); color:var(--sg-ink); }}
        html,body,[data-testid="stApp"] {{ font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }}
        p,li,label,h1,h2,h3,h4,h5,h6,[data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"] {{ color:var(--sg-ink); }}
        header[data-testid="stHeader"] {{ background:var(--sg-bg)!important; }}
        [data-testid="stDecoration"] {{ display:none!important; }}
        [data-testid="stSidebar"] {{ background:var(--sg-side); border-right:1px solid var(--sg-border); }}
        [data-testid="stSidebarContent"] {{ padding:1.15rem .8rem 1.4rem; }}
        [data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color:var(--sg-ink)!important; }}
        .block-container {{ padding:3.2rem clamp(1.25rem,3vw,2.7rem) 3rem; max-width:1480px; }}
        [data-testid="stMetric"] {{ background:var(--sg-surface); border:1px solid var(--sg-border); border-radius:1rem; padding:1rem 1.05rem; box-shadow:0 12px 28px rgba(2,12,27,.12); }}
        [data-testid="stMetricLabel"],.sg-muted,.sg-section-note {{ color:var(--sg-muted)!important; }}
        [data-testid="stMetricValue"] {{ color:var(--sg-ink); font-variant-numeric:tabular-nums; letter-spacing:-.03em; }}
        [data-testid="stAlert"] {{ background:var(--sg-surface); border:1px solid var(--sg-border); border-radius:.85rem; }}
        [data-testid="stAlert"] p {{ color:var(--sg-ink)!important; }}
        [data-testid="stVerticalBlockBorderWrapper"] > div {{ border-color:var(--sg-border)!important; background:var(--sg-surface); border-radius:1rem; }}
        [data-testid="stDataFrame"],[data-testid="stTable"] {{ border:1px solid var(--sg-border); border-radius:.8rem; overflow:hidden; }}
        [data-testid="stExpander"] {{ border-color:var(--sg-border); border-radius:.8rem; background:var(--sg-surface); }}
        [data-testid="stWidgetLabel"] p {{ color:var(--sg-muted)!important;font-weight:600;font-size:.84rem; }}
        [data-baseweb="select"] > div {{ background:var(--sg-raised)!important;border:1px solid var(--sg-border)!important;border-radius:.78rem!important;color:var(--sg-ink)!important;min-height:2.8rem; }}
        [data-baseweb="select"] input,[data-baseweb="select"] span {{ color:var(--sg-ink)!important; }}
        [data-testid="stNumberInput"] input,[data-testid="stTextInput"] input {{ background:var(--sg-raised)!important;border:1px solid var(--sg-border)!important;border-radius:.7rem!important;color:var(--sg-ink)!important; }}
        [data-testid="stNumberInput"] button {{ background:var(--sg-raised)!important;color:var(--sg-muted)!important;border-color:var(--sg-border)!important; }}
        [data-testid="stFileUploaderDropzone"] {{ background:linear-gradient(145deg,var(--sg-raised),var(--sg-surface))!important;border:1px dashed color-mix(in srgb,var(--sg-accent) 42%,var(--sg-border))!important;border-radius:1rem!important;min-height:112px; }}
        [data-testid="stFileUploaderDropzone"] button {{ background:var(--sg-raised)!important;color:var(--sg-ink)!important;border:1px solid var(--sg-border)!important;border-radius:.7rem!important; }}
        [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] p {{ color:var(--sg-muted)!important; }}
        [data-testid="stRadio"] label[data-baseweb="radio"] {{ border-radius:.7rem;padding:.38rem .5rem;transition:background .16s ease,border-color .16s ease; }}
        [data-testid="stRadio"] label[data-baseweb="radio"]:hover {{ background:var(--sg-accent-soft)!important; }}
        [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{ background:var(--sg-accent-soft)!important;box-shadow:inset 2px 0 0 var(--sg-accent); }}
        [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{ background:transparent!important;border:1.5px solid var(--sg-muted)!important; }}
        [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {{ border-color:var(--sg-accent)!important; }}
        [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div:first-child {{ background:var(--sg-accent)!important; }}
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"] > span:first-child {{ background:var(--sg-raised)!important;border:1.5px solid var(--sg-muted)!important;border-radius:.28rem; }}
        [data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked) > span:first-child {{ background:var(--sg-accent)!important;border-color:var(--sg-accent)!important; }}
        [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{ background-image:linear-gradient(to right,var(--sg-accent) 0%,var(--sg-accent) var(--sg-slider-progress),rgba(148,163,184,.28) var(--sg-slider-progress),rgba(148,163,184,.28) 100%)!important; }}
        [data-testid="stSlider"] [role="slider"] {{ background:var(--sg-accent)!important;border:3px solid var(--sg-surface)!important;box-shadow:0 0 0 2px color-mix(in srgb,var(--sg-accent) 30%,transparent)!important; }}
        [data-testid="stSliderThumbValue"] {{ color:var(--sg-accent)!important;font-weight:700; }}
        [data-testid="stSliderTickBar"] {{ color:var(--sg-muted)!important; }}
        .sg-topline {{ display:flex;align-items:center;justify-content:space-between;gap:1rem;border-bottom:1px solid var(--sg-border);padding:.2rem 0 .8rem;margin-bottom:1.15rem; }}
        .sg-brand {{ display:flex;align-items:center;gap:.72rem;font-weight:700;letter-spacing:-.02em; }}
        .sg-brand-mark {{ width:2.45rem;height:2.45rem;display:grid;place-items:center;background:linear-gradient(145deg,#147bd1,#0951a8);border-radius:50%;color:white;box-shadow:0 0 28px rgba(56,189,248,.23); }}
        .sg-brand-mark svg {{ width:1.55rem;height:1.55rem; }}
        .sg-brand small {{ display:block;color:var(--sg-muted);font-weight:450;letter-spacing:0;font-size:.76rem;margin-top:.08rem; }}
        .sg-title-row {{ display:flex;align-items:center;gap:.85rem;margin:.2rem 0 .25rem; }}
        .sg-title-icon {{ display:grid;place-items:center;width:2.7rem;height:2.7rem;border-radius:.9rem;background:var(--sg-raised);color:var(--sg-accent);border:1px solid var(--sg-border);flex:none; }}
        .sg-title-icon svg {{ width:1.35rem;height:1.35rem; }}
        .sg-page-title {{ font-size:clamp(1.45rem,3vw,2rem);font-weight:750;letter-spacing:-.04em;line-height:1.1;margin:0;color:var(--sg-ink); }}
        .sg-page-desc {{ color:var(--sg-muted);font-size:.94rem;line-height:1.55;max-width:68ch;margin:.25rem 0 1.1rem; }}
        .sg-eyebrow {{ color:var(--sg-accent);text-transform:uppercase;font-size:.68rem;font-weight:700;letter-spacing:.13em;margin-bottom:.4rem; }}
        .sg-hero {{ position:relative;overflow:hidden;border:1px solid var(--sg-border);border-radius:1.25rem;padding:clamp(1.5rem,4vw,3.2rem);margin:.3rem 0 1.2rem;background:radial-gradient(ellipse at 82% 45%,rgba(25,101,196,.32),transparent 38%),radial-gradient(ellipse at 96% 12%,rgba(139,92,246,.14),transparent 31%),linear-gradient(105deg,#08111d 0%,#0d1a2c 58%,#10213a 100%);min-height:210px;display:flex;align-items:center; }}
        .sg-hero::after {{ content:"";position:absolute;width:15rem;height:15rem;border:1px solid rgba(125,189,255,.18);border-radius:50%;right:6%;top:-17%;box-shadow:0 0 0 1.8rem rgba(125,189,255,.035),0 0 0 3.6rem rgba(125,189,255,.025);pointer-events:none; }}
        .sg-hero-content {{ position:relative;z-index:1;max-width:52rem; }}
        .sg-hero h1 {{ color:#f5f8fc;font-size:clamp(2rem,4vw,3.3rem);line-height:1.02;margin:0 0 .7rem;letter-spacing:-.055em;text-wrap:balance; }}
        .sg-hero h1 span {{ color:#47b7f5; }}
        .sg-hero p {{ color:#c2cede;font-size:clamp(.95rem,1.35vw,1.12rem);line-height:1.55;margin:0;max-width:62ch; }}
        .sg-pill {{ display:inline-flex;align-items:center;gap:.5rem;color:#a8ddff;border:1px solid rgba(112,192,255,.25);background:rgba(16,51,84,.38);border-radius:999px;font-size:.75rem;font-weight:650;padding:.4rem .72rem;margin-top:1rem; }}
        .sg-section-note {{ font-size:.9rem;margin:.25rem 0 .8rem;max-width:70ch; }}
        .sg-note {{ display:flex;gap:.7rem;align-items:flex-start;padding:.8rem .95rem;margin:.45rem 0 1rem;border:1px solid color-mix(in srgb,var(--sg-accent) 24%,var(--sg-border));border-left:3px solid var(--sg-accent);border-radius:.8rem;background:var(--sg-accent-soft);color:var(--sg-ink);font-size:.86rem;line-height:1.5; }}
        .sg-note svg {{ color:var(--sg-accent);flex:none;width:1.15rem;height:1.15rem;margin-top:.08rem; }}
        .sg-control-heading {{ display:flex;align-items:center;gap:.55rem;font-weight:700;font-size:1rem;margin:0 0 .45rem;color:var(--sg-ink); }}
        .sg-control-heading svg {{ color:var(--sg-accent);width:1.15rem;height:1.15rem; }}
        .sg-panel-title {{ font-size:1.05rem;font-weight:700;letter-spacing:-.025em;margin:0 0 .15rem; }}
        .sg-panel-caption {{ color:var(--sg-muted);font-size:.82rem;margin:0 0 .8rem; }}
        .sg-sidebar-notice {{ padding:.9rem;border:1px solid var(--sg-border);border-radius:1rem;background:linear-gradient(140deg,var(--sg-raised),var(--sg-surface));margin-top:1rem; }}
        .sg-status-dot {{ display:inline-block;width:.5rem;height:.5rem;border-radius:50%;background:#22C55E;margin-right:.45rem;box-shadow:0 0 12px rgba(34,197,94,.5); }}
        .stButton>button,.stDownloadButton>button {{ border-radius:.72rem;border:1px solid var(--sg-border);font-weight:650;transition:transform .16s ease,border-color .16s ease,box-shadow .16s ease;min-height:2.55rem; }}
        [data-testid="stBaseButton-primary"] {{ background:var(--sg-accent)!important;color:#061321!important;border-color:var(--sg-accent)!important; }}
        [data-testid="stBaseButton-primary"]:hover {{ background:color-mix(in srgb,var(--sg-accent) 86%,white)!important;color:#061321!important; }}
        .stButton>button:hover,.stDownloadButton>button:hover {{ border-color:var(--sg-accent);box-shadow:0 8px 24px rgba(56,189,248,.12);transform:translateY(-1px); }}
        [data-testid="stRadio"] label {{ color:var(--sg-ink)!important; }}
        :focus-visible {{ outline:2px solid var(--sg-accent)!important;outline-offset:2px; }}
        ::selection {{ background:var(--sg-accent);color:#071321; }}
        @media(max-width:900px) {{ [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap!important;gap:.72rem; }}[data-testid="stHorizontalBlock"]>[data-testid="stColumn"] {{ flex:1 1 calc(50% - .5rem)!important;min-width:min(100%,220px)!important; }} }}
        @media(max-width:520px) {{ [data-testid="stHorizontalBlock"]>[data-testid="stColumn"] {{ flex:1 1 100%!important;min-width:100%!important; }} }}
        @media(max-width:700px) {{ .block-container {{ padding:3.2rem .8rem 2rem; }}.sg-hero {{ padding:1.4rem;min-height:190px; }}.sg-hero::after {{ right:-25%;opacity:.55; }}.sg-topline {{ align-items:flex-start; }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )
def _render_header() -> None:
    brand, toggle, notice = st.columns([5, 1.25, 2.4], vertical_alignment="center")
    with brand:
        st.markdown(
            f"<div class='sg-brand'><span class='sg-brand-mark'>{icon_svg('moon-stars')}</span><span>SleepGuardian-AI<small>Contactless sleep posture research</small></span></div>",
            unsafe_allow_html=True,
        )
    with toggle:
        target = "Light" if st.session_state.get("sg_theme", "Dark") == "Dark" else "Dark"
        theme_icon = "☼" if target == "Light" else "☾"
        if st.button(f"{theme_icon}  {target}", key="sg_theme_header_toggle", use_container_width=True):
            st.session_state.sg_theme = target
            st.rerun()
    with notice:
        st.markdown("<div style='text-align:right;color:var(--sg-muted);font-size:.77rem'>Research use only · no medical assessment</div>", unsafe_allow_html=True)


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            f"<div class='sg-brand' style='margin:.2rem .35rem 1.1rem'><span class='sg-brand-mark'>{icon_svg('moon-stars')}</span><span>SleepGuardian<small>Research workspace</small></span></div>",
            unsafe_allow_html=True,
        )
        if "sg_theme" not in st.session_state:
            st.session_state.sg_theme = "Dark"
        st.markdown("<div class='sg-eyebrow'>Main menu</div>", unsafe_allow_html=True)
        pages = ["Overview", "Image Analysis", "Video Analysis", "RGB + Thermal", "Results", "Models & Data", "About & Limitations"]
        nav_icons = {
            "Overview": "⌂",
            "Image Analysis": "▧",
            "Video Analysis": "▷",
            "RGB + Thermal": "◈",
            "Results": "▥",
            "Models & Data": "▤",
            "About & Limitations": "ⓘ",
        }
        page = st.radio(
            "Workspace",
            pages,
            format_func=lambda value: f"{nav_icons.get(value, '•')}   {value}",
            key="sg_page",
            label_visibility="collapsed",
        )
        st.divider()
        model_exists = cfg.POSTURE_MODEL_PATH.is_file()
        st.markdown(
            f"<div class='sg-sidebar-notice'><div class='sg-panel-title'><span class='sg-status-dot'></span>Research prototype</div><p class='sg-panel-caption' style='margin:.45rem 0 0'>Posture estimates and movement candidates are for human review. This app does not diagnose apnea or grade sleep quality.</p></div><p class='sg-panel-caption' style='margin:.9rem .25rem 0'>Model file: <b>{'available' if model_exists else 'missing'}</b></p>",
            unsafe_allow_html=True,
        )
    return page


def _ai_summary(key: str, facts: dict) -> None:
    st.markdown("**AI-generated research summary**")
    st.caption(SUMMARY_NOTICE)
    if st.button("Generate plain-language summary", key=f"{key}_summary_button"):
        try:
            st.session_state[f"{key}_summary"] = generate_summary(facts)
            st.session_state.pop(f"{key}_summary_error", None)
        except Exception as error:
            st.session_state[f"{key}_summary_error"] = str(error)
    if st.session_state.get(f"{key}_summary"):
        st.write(st.session_state[f"{key}_summary"])
    elif st.session_state.get(f"{key}_summary_error"):
        st.info(st.session_state[f"{key}_summary_error"])
    else:
        st.caption("No summary requested yet. Analysis works without an AI API key.")


def _get_model_or_report():
    if not cfg.POSTURE_MODEL_PATH.is_file():
        st.error(f"Trained posture model not found: {cfg.POSTURE_MODEL_PATH}")
        return None
    try:
        return load_posture_model()
    except Exception as error:
        st.error(f"Could not load posture model: {error}")
        return None


def _render_recent_analyses() -> None:
    st.subheader("Available in this session")
    entries = []
    if st.session_state.get("sg_image_facts"):
        facts = st.session_state["sg_image_facts"]
        entries.append(("Image", f"Posture estimate: {facts.get('posture_estimate', 'Unavailable')}"))
    if st.session_state.get("RGB_video_result") is not None:
        entries.append(("RGB video", "Posture and movement analysis available"))
    modality = st.session_state.get("modality_analysis_result")
    if modality:
        entries.append(("RGB + thermal" if modality.get("paired") else "Thermal-only", "Pairing/results available" if modality.get("paired") else "Decoded thermal frame review available"))
    if entries:
        st.dataframe(pd.DataFrame(entries, columns=["Workflow", "Available result"]), hide_index=True, use_container_width=True)
    else:
        st.info("No analyses have been run in this browser session yet. Results are kept in session memory, not saved as a study archive.")


def _render_overview() -> None:
    """Show real session status and guide users to an analysis workflow."""
    st.markdown(
        "<section class='sg-hero'><div class='sg-hero-content'>"
        "<div class='sg-eyebrow'>Research workspace · posture and movement</div>"
        "<h1>Review the night, <span>with less searching.</span></h1>"
        "<p>Analyze sampled nighttime footage to review posture estimates, posture changes, "
        "and movement periods that may deserve a closer look.</p>"
        "<span class='sg-pill'>Research prototype · human review required</span>"
        "</div></section>",
        unsafe_allow_html=True,
    )
    rgb_result = st.session_state.get("RGB_video_result")
    modality = st.session_state.get("modality_analysis_result") or {}
    image = st.session_state.get("sg_image_facts")
    available = sum((image is not None, rgb_result is not None, bool(modality)))
    posture = "—"
    movement = "—"
    if rgb_result is not None:
        frame_data = rgb_result.frame_results
        column = "confirmed_posture" if "confirmed_posture" in frame_data else "posture"
        if column in frame_data and not frame_data[column].dropna().empty:
            posture = str(frame_data[column].dropna().mode().iloc[0])
        movement = str(len(rgb_result.movement_events))
    elif modality.get("paired") and modality.get("rgb_result") is not None:
        paired_rgb = modality["rgb_result"]
        frame_data = paired_rgb.frame_results
        column = "confirmed_posture" if "confirmed_posture" in frame_data else "posture"
        if column in frame_data and not frame_data[column].dropna().empty:
            posture = str(frame_data[column].dropna().mode().iloc[0])
        movement = str(len(paired_rgb.movement_events))
    elif image:
        posture = str(image.get("posture_estimate", "—"))

    a, b, c, d = st.columns(4)
    a.metric("Results available this session", available)
    b.metric("Most sampled posture", posture)
    c.metric("Movement candidates", movement)
    d.metric("Posture model file", "Available" if cfg.POSTURE_MODEL_PATH.is_file() else "Missing")

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("<div class='sg-panel-title'>Choose a workflow</div>", unsafe_allow_html=True)
        st.caption("Start with a still frame, a video, or a paired RGB and thermal recording.")
        buttons = st.columns(3)
        for col, label, page in zip(buttons, ("Image", "Video", "RGB + Thermal"), ("Image Analysis", "Video Analysis", "RGB + Thermal")):
            with col:
                st.button(
                    label,
                    key=f"overview_{page}",
                    use_container_width=True,
                    type="primary" if label == "Video" else "secondary",
                    on_click=lambda destination=page: st.session_state.update(sg_page=destination),
                )
        with st.container(border=True):
            st.markdown("**Image** · JPEG / PNG")
            st.caption("Estimate one of three supported postures and inspect pose evidence. A still image has no time-based measurements.")
            st.markdown("**Video** · MP4 / AVI / MOV")
            st.caption("Review sampled posture, periods, transitions, and video-derived movement candidates.")
            st.markdown("**RGB + thermal** · paired review")
            st.caption("Keep RGB posture results separate from thermal frame display and timestamp matching.")
    with right:
        st.markdown("<div class='sg-panel-title'>Research use only</div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("This prototype helps locate footage for human review. It does not diagnose sleep disorders, confirm apnea, or rate sleep quality.")
            st.caption("SLP and IEEE VIP support in-bed pose and posture research. They do not validate apnea or clinical sleep-quality claims.")
            if rgb_result is None and not (modality.get("paired") and modality.get("rgb_result") is not None):
                st.info("A sampled posture timeline appears here after video analysis. No timeline is created until a real recording is analyzed.")
            else:
                active_rgb = rgb_result if rgb_result is not None else modality["rgb_result"]
                figure = posture_timeline(active_rgb.frame_results)
                if figure is not None:
                    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False, "responsive": True})
                else:
                    st.info("No classified samples are available for a timeline.")
    _render_recent_analyses()


def render_image(model: TrainedPostureModel) -> None:
    st.markdown(
        "<div class='sg-section-note'>Classify one frame, then compare the model output with the optional pose overlay.</div>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload IR / night-vision or night-time RGB image",
        type=["jpg", "jpeg", "png"],
        key="sg_image_upload",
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
    except Exception as error:
        st.error(f"Image could not be opened: {error}")
        return

    st.caption(f"Image size: {original.shape[1]} × {original.shape[0]} pixels")
    st.image(original, caption="Uploaded image preview", use_container_width=True)
    upload_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
    previous_image = st.session_state.get("sg_image_result")
    if previous_image and previous_image.get("source_digest") != upload_digest:
        for stale_key in ("sg_image_result", "sg_image_facts", "image_summary", "image_summary_error"):
            st.session_state.pop(stale_key, None)
    if st.button("Analyze image", type="primary", key="sg_image_analyze"):
        try:
            prediction = model.predict(original)
        except Exception as error:
            st.error(f"Image analysis failed: {error}")
            return
        st.session_state["sg_image_result"] = {
            "posture": prediction.posture,
            "confidence": float(prediction.confidence),
            "probabilities": {str(k): float(v) for k, v in prediction.probabilities.items()},
            "original": original,
            "night_enhancement": bool(night_enhancement),
            "source_digest": upload_digest,
        }

    image_result = st.session_state.get("sg_image_result")
    if not image_result or image_result.get("source_digest") != upload_digest:
        st.info("Select Analyze image to run the existing posture model.")
        return
    prediction_posture = image_result["posture"]
    prediction_confidence = image_result["confidence"]
    probabilities = image_result["probabilities"]
    original = image_result["original"]

    st.session_state["sg_image_facts"] = {
        "input_type": "single_still_image",
        "posture_estimate": prediction_posture,
        "relative_uncalibrated_model_score": round(prediction_confidence, 4),
        "class_scores": {str(k): round(float(v), 4) for k, v in probabilities.items()},
        "pose_skeleton_status": "pending",
    }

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
            enabled=image_result["night_enhancement"],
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

    st.subheader("Posture estimate")

    left, right = st.columns(2)

    left.metric(
        "Estimated position",
        prediction_posture,
    )

    right.metric(
        "Relative model score",
        f"{prediction_confidence * 100:.1f}%",
    )

    st.subheader("Model score")

    st.progress(
        min(max(prediction_confidence, 0.0), 1.0),
        text=f"{prediction_confidence * 100:.1f}%",
    )

    st.caption(
        "This score reflects the classifier's relative preference among the "
        "three posture classes; it is not a probability of correctness."
    )

    if prediction_confidence < 0.60:
        st.warning(
            "Low-confidence posture estimate — visual inspection recommended."
        )

    st.subheader("Class probabilities")
    st.caption("Relative model scores across the three supported posture classes; these are not calibrated probabilities of correctness.")
    if probabilities:
        for class_name, class_score in probabilities.items():
            safe_score = min(max(float(class_score), 0.0), 1.0)
            st.progress(safe_score, text=f"{class_name} · {safe_score * 100:.1f}%")
    else:
        st.info("Class probability scores were not returned by the model for this image.")

    first, second = st.columns(2)

    first.image(original, caption="Original uploaded image", use_container_width=True)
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
    st.subheader("Movement candidates")
    st.info("Not available from a single image. Movement requires observations across video frames.")
    st.subheader("Respiratory-motion candidates")
    st.info("Not available from a single image. Video torso-motion proxies are also not measured respiration or apnea confirmation.")
    st.subheader("Sleep-pattern summary")
    st.info("Time-based observations, posture duration, and transitions are not available from a single image.")
    st.session_state["sg_image_facts"]["pose_skeleton_status"] = skeleton_status
    _ai_summary("image", st.session_state["sg_image_facts"])
    export_facts = dict(st.session_state["sg_image_facts"])
    export_facts["class_scores"] = json.dumps(export_facts.get("class_scores", {}), sort_keys=True)
    st.download_button(
        "Download image result CSV",
        data=pd.DataFrame([export_facts]).to_csv(index=False).encode("utf-8"),
        file_name="sleepguardian_image_result.csv",
        mime="text/csv",
        key="sg_image_result_csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="SleepGuardian-AI",
        page_icon="🌙",
        layout="wide",
    )

    page = _render_sidebar()
    _apply_theme()
    _render_header()

    if page == "Overview":
        _render_overview()

    elif page == "Image Analysis":
        if not cfg.POSTURE_MODEL_PATH.is_file():
            st.error(f"Trained posture model not found: {cfg.POSTURE_MODEL_PATH}")
            return
        try:
            model = load_posture_model()
        except Exception as error:
            st.error(f"Could not load posture model: {error}")
            return
        render_page_header(st, "Analyze · still frame", "Image analysis", "Estimate posture from one JPEG or PNG and inspect the corresponding pose visualization.", "image")
        st.caption(MODEL_NOTICE)
        render_image(model)

    elif page == "Video Analysis":
        model = _get_model_or_report()
        if model is not None:
            render_page_header(st, "Analyze · sampled recording", "Video analysis", "Review posture estimates and movement candidates from sampled nighttime video frames.", "video")
            st.caption("Only sampled frames are analyzed. Use posture timelines, periods, transitions, movement candidates, and evidence frames to focus human review.")
            render_video(model)

    elif page == "RGB + Thermal":
        model = _get_model_or_report()
        if model is not None:
            render_page_header(st, "Analyze · modality aware", "RGB + thermal", "Review RGB-derived posture alongside thermal frames and timestamp matching.", "layers")
            render_modality_video(model=model, estimator_factory=get_evidence_pose_estimator, enhance_contrast=True, overhead_lying_confirmed=False)

    elif page == "Results":
        render_page_header(st, "Session workspace", "Results", "Inspect results produced during this browser session. Exports contain the real analysis records.", "chart")
        rgb_result = st.session_state.get("RGB_video_result")
        modality_result = st.session_state.get("modality_analysis_result")
        image_facts = st.session_state.get("sg_image_facts")
        results = {}
        if rgb_result is not None:
            results["RGB video"] = ("rgb", rgb_result)
        if modality_result:
            if modality_result.get("paired") and modality_result.get("rgb_result") is not None:
                results["Paired RGB + thermal"] = ("paired", modality_result)
            elif modality_result.get("thermal_result") is not None:
                results["Thermal-only display"] = ("thermal", modality_result)
        if image_facts:
            results["Still image"] = ("image", image_facts)
        if not results:
            st.info("No analysis results are available yet. Choose Image Analysis or Video Analysis to upload a file.")
        else:
            selection = st.selectbox("Choose an available result", list(results), key="sg_results_select")
            kind, result = results[selection]
            if kind == "rgb":
                _display_results(result, "RGB video results")
            elif kind == "paired":
                _display_results(result["rgb_result"], "Paired workflow — RGB posture results")
                thermal = result["thermal_result"]
                pairing = thermal.table
                if "pair_status" in pairing:
                    matched_count = int(pairing["pair_status"].eq("matched").sum())
                    residuals = pairing.loc[pairing["pair_status"].eq("matched"), "pair_error_seconds"].abs() if "pair_error_seconds" in pairing else pd.Series(dtype=float)
                    unmatched_count = int(len(pairing) - matched_count)
                    a, b, c = st.columns(3)
                    a.metric("Matched thermal frames", matched_count)
                    b.metric("Unmatched thermal frames", unmatched_count)
                    c.metric("Max timing residual", f"{residuals.max():.3f} s" if not residuals.empty else "Unavailable")
                    st.caption(f"Entered thermal offset: {result.get('offset_seconds', 'Unavailable')} s · Match tolerance: {result.get('tolerance_seconds', 'Unavailable')} s")
                    st.dataframe(pairing, hide_index=True, use_container_width=True)
                    st.download_button("Download pairing records CSV", pairing.to_csv(index=False, na_rep="").encode("utf-8"), "sleepguardian_rgb_thermal_pairs.csv", "text/csv")
                else:
                    st.info("Pairing details are not available in this result object.")
            elif kind == "thermal":
                thermal = result["thermal_result"]
                st.info(f"Thermal-only workflow: {len(thermal.table)} decoded frames sampled. Thermal pixels are not used for posture, movement, breathing, or temperature inference.")
                if not thermal.table.empty:
                    st.dataframe(thermal.table, hide_index=True, use_container_width=True)
                    st.download_button("Download thermal sample CSV", thermal.table.to_csv(index=False).encode("utf-8"), "sleepguardian_thermal_samples.csv", "text/csv")
            else:
                st.write(f"Latest image posture estimate: **{result['posture_estimate']}**. Relative score: {result.get('relative_uncalibrated_model_score', 'Unavailable')}. A still image has no time-based results.")
                _ai_summary("image", result)

    elif page == "Models & Data":
        render_page_header(st, "Transparency", "Models & data", "See the active model assets, preprocessing, available evaluations, and dataset boundaries.", "database")
        st.write("The existing ResNet18 classifier estimates Supine, Left Side, or Right Side from RGB or infrared-style images.")
        with st.container(border=True):
            st.markdown("**Supported posture classes**")
            st.write("Supine · Left Side · Right Side")
            st.caption("The model score is a relative, uncalibrated class score. It is not a probability of correctness.")
        st.caption(f"Checkpoint: `{cfg.POSTURE_MODEL_PATH.name}` · present: {'yes' if cfg.POSTURE_MODEL_PATH.is_file() else 'no'}")
        st.write("MediaPipe pose landmarks are used as visual evidence and for video-derived motion analysis. Dark-frame enhancement applies to skeleton evidence only; posture classification uses the original frame.")
        st.subheader("Research datasets")
        st.write("SLP and IEEE VIP provide in-bed posture/pose research data. They do not provide labels to validate apnea diagnosis or sleep-quality scoring.")
        st.warning("Check participant overlap and split provenance before treating evaluation results as independent. Training and held-out performance can be inflated by subject or sequence leakage.")
        st.caption(MODEL_NOTICE)
        st.subheader("Preprocessing")
        try:
            preprocessing = json.loads(cfg.POSTURE_PREPROCESSING_PATH.read_text(encoding="utf-8"))
            st.json(preprocessing)
        except (OSError, json.JSONDecodeError):
            st.info("Preprocessing configuration is unavailable.")
        st.subheader("Available evaluation records")
        st.caption("Only metrics stored in local evaluation records are shown below. Check each split's provenance and participant independence before comparing results.")
        eval_dir = cfg.POSTURE_MODEL_PATH.parent / "evaluation"
        metric_files = sorted(eval_dir.glob("*_metrics.json")) if eval_dir.is_dir() else []
        if metric_files:
            for metric_file in metric_files:
                try:
                    metrics = json.loads(metric_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    st.warning(f"Could not read {metric_file.name}.")
                    continue
                st.markdown(f"**{metrics.get('split', metric_file.stem)}** · {metrics.get('samples', 'Unknown')} samples")
                st.dataframe(pd.DataFrame([
                    {"Metric": name.replace("_", " ").title(), "Value": f"{metrics[name]:.3f}"}
                    for name in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro")
                    if isinstance(metrics.get(name), (int, float))
                ]), hide_index=True, use_container_width=True)
                if metrics.get("warning"):
                    st.warning(metrics["warning"])
                cm_path = eval_dir / f"{metrics.get('split', metric_file.stem.removesuffix('_metrics'))}_confusion_matrix.png"
                if cm_path.is_file():
                    st.image(str(cm_path), caption=f"{metrics.get('split', 'Evaluation')} confusion matrix", use_container_width=True)
        else:
            st.info("No evaluation metrics were found. No performance values are being displayed.")

    else:
        render_page_header(st, "Project information", "About & limitations", "How SleepGuardian-AI processes recordings and where its research results must not be over-interpreted.", "info")
        st.write("SleepGuardian-AI is a Python and Streamlit research prototype for reviewing in-bed posture and movement in recorded nighttime video.")
        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                st.markdown("**Processing workflow**")
                st.markdown("Upload → sample or decode frames → estimate posture and pose evidence → review summaries and export frame records.")
                st.markdown("**Technology**")
                st.caption("Streamlit · Python · OpenCV · MediaPipe · PyTorch · scikit-learn · NumPy · pandas · Plotly")
        with right:
            with st.container(border=True):
                st.markdown("**Research boundaries**")
                st.markdown("- Posture scores are relative and uncalibrated.\n- Movement and torso-motion outputs are candidates for human review.\n- Thermal input is displayed and matched by timestamp; thermal inference is not implemented.\n- No apnea index, sleep-quality score, disorder risk, diagnosis, or treatment advice is produced.")
        st.info(DISCLAIMER)
        st.caption("Uploaded media is analyzed locally by the existing pipeline. Optional AI summaries use structured, non-identifying result data; source media and file paths are not sent.")

    st.markdown(
        f"<div style='margin-top:2rem;color:var(--sg-muted);font-size:0.78rem;"
        f"text-align:center'>{render_footer()}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
