from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import streamlit as st

from modules.pose_estimation import PoseEstimator, usable
from modules.preprocessing import preprocess_pose_image
from modules.trained_posture import extract_posture_features
from modules.visualization import draw_skeleton
from utils import config as cfg


LABELS = (
    "Supine/Back",
    "Left Side",
    "Right Side",
    "Prone/Stomach",
    "Unknown",
)

OUTPUT_PATH = Path("training/manual_posture_labels.jsonl")


def video_id(path: Path) -> str:
    digest = hashlib.sha256(
        str(path.resolve()).encode("utf-8")
    ).hexdigest()[:12]
    return f"{path.stem}-{digest}"


@st.cache_resource
def get_estimator(model_path: str, modified_ns: int) -> PoseEstimator:
    return PoseEstimator(Path(model_path))


@st.cache_data
def read_sampled_frames(
    path_text: str,
    sample_every_seconds: float,
    max_frames: int,
) -> list[dict]:
    path = Path(path_text).expanduser().resolve()
    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not fps or fps <= 0:
        fps = 30.0

    frame_step = max(1, int(round(fps * sample_every_seconds)))
    frames = []
    frame_index = 0

    try:
        while len(frames) < max_frames:
            readable, frame_bgr = capture.read()

            if not readable or frame_bgr is None:
                break

            if frame_index % frame_step == 0:
                frame_rgb = cv2.cvtColor(
                    frame_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                frames.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / fps,
                        "image_rgb": frame_rgb,
                    }
                )

            frame_index += 1
    finally:
        capture.release()

    if not frames:
        raise ValueError("No readable frames were found.")

    return frames


def load_existing_labels(path: Path) -> dict[str, dict]:
    labels = {}

    if not path.is_file():
        return labels

    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()

            if not line:
                continue

            record = json.loads(line)
            key = (
                f"{record['source_group']}::"
                f"{record['frame_index']}"
            )
            labels[key] = record

    return labels


def append_label(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def main() -> None:
    st.set_page_config(
        page_title="SleepGuardian-AI Posture Labeling",
        layout="wide",
    )

    st.title("SleepGuardian-AI Manual Posture Labeling")

    st.warning(
        "Manual research labeling only. Labels are not medical annotations "
        "and do not establish clinical posture accuracy."
    )

    st.sidebar.header("Labeling settings")

    video_path_text = st.sidebar.text_input(
        "Local video path",
        placeholder=r"C:\SleepGuardian\data\sample_videos\rgb.avi",
    )

    subject_id = st.sidebar.text_input(
        "Subject / recording identifier",
        placeholder="subject_001_night_01",
        help=(
            "Use a stable identifier. Frames with the same identifier "
            "remain in the same train/validation/test group."
        ),
    )

    source_group = st.sidebar.text_input(
        "Source video group",
        placeholder="subject_001_night_01",
        help=(
            "All frames from one source video must use one group value. "
            "Never use a different group for adjacent frames."
        ),
    )

    sample_every = st.sidebar.number_input(
        "Sample every N seconds",
        min_value=0.25,
        max_value=60.0,
        value=5.0,
        step=0.25,
    )

    max_frames = st.sidebar.number_input(
        "Maximum sampled frames",
        min_value=1,
        max_value=5000,
        value=200,
        step=10,
    )

    enhance = st.sidebar.checkbox(
        "Night-time pose enhancement",
        value=True,
        help=(
            "Enhancement affects MediaPipe inference only. "
            "The displayed frame remains the original RGB frame."
        ),
    )

    model_path = cfg.POSE_MODEL_PATH

    if not model_path.is_file():
        st.error(f"MediaPipe model not found: {model_path}")
        return

    if not video_path_text:
        st.info("Enter a local video path to begin.")
        return

    video_path = Path(video_path_text).expanduser().resolve()

    if not video_path.is_file():
        st.error(f"Video does not exist: {video_path}")
        return

    if not subject_id.strip():
        st.error("Enter a subject or recording identifier.")
        return

    if not source_group.strip():
        st.error("Enter a source video group.")
        return

    try:
        frames = read_sampled_frames(
            str(video_path),
            float(sample_every),
            int(max_frames),
        )
    except Exception as error:
        st.error(str(error))
        return

    estimator = get_estimator(
        str(model_path),
        model_path.stat().st_mtime_ns,
    )

    if "label_index" not in st.session_state:
        st.session_state.label_index = 0

    if "saved_keys" not in st.session_state:
        st.session_state.saved_keys = set(
            load_existing_labels(OUTPUT_PATH).keys()
        )

    label_index = min(
        int(st.session_state.label_index),
        len(frames) - 1,
    )

    frame_record = frames[label_index]
    frame_index = frame_record["frame_index"]
    timestamp = frame_record["timestamp_seconds"]
    original_rgb = frame_record["image_rgb"]

    inference_rgb = preprocess_pose_image(
        original_rgb,
        enabled=enhance,
    )

    observation = estimator.detect(inference_rgb)
    features, feature_failure = extract_posture_features(observation)
    annotated = draw_skeleton(original_rgb, observation)

    st.subheader(
        f"Frame {label_index + 1} / {len(frames)}"
    )

    st.caption(
        f"Source: {video_path.name} · "
        f"Timestamp: {timestamp:.2f} seconds · "
        f"Frame index: {frame_index}"
    )

    first, second = st.columns(2)

    first.image(
        original_rgb,
        caption="Original RGB frame",
        use_container_width=True,
    )

    second.image(
        annotated,
        caption="Original frame with MediaPipe landmarks",
        use_container_width=True,
    )

    usable_count = sum(
        usable(point)
        for point in observation.landmarks
    )

    visibility_values = [
        point.visibility
        for point in observation.landmarks
        if point.visibility is not None
    ]

    st.write(
        f"People detected: **{observation.people_detected}** · "
        f"Usable landmarks: **{usable_count}/"
        f"{len(observation.landmarks)}** · "
        f"Mean visibility: **"
        f"{sum(visibility_values) / len(visibility_values):.3f}**"
        if visibility_values
        else (
            f"People detected: **{observation.people_detected}** · "
            f"Usable landmarks: **{usable_count}/"
            f"{len(observation.landmarks)}** · "
            "Mean visibility: **Unavailable**"
        )
    )

    if features is None:
        st.warning(
            f"Feature extraction unavailable: {feature_failure}. "
            "Save this frame as Unknown if appropriate."
        )

    selected_label = st.selectbox(
        "Verified posture label",
        LABELS,
        key=f"label_{label_index}_{video_path}",
    )

    key = f"{source_group.strip()}::{frame_index}"

    if key in st.session_state.saved_keys:
        st.info(
            "This source-group/frame combination has already been saved."
        )

    first, second, third = st.columns(3)

    if first.button(
        "Save label",
        type="primary",
        disabled=key in st.session_state.saved_keys,
    ):
        record = {
            "source_video": str(video_path),
            "source_video_name": video_path.name,
            "source_group": source_group.strip(),
            "subject_id": subject_id.strip(),
            "frame_index": int(frame_index),
            "timestamp_seconds": float(timestamp),
            "label": selected_label,
            "feature_version": 1,
            "features": (
                features.tolist()
                if features is not None
                else None
            ),
            "feature_failure": feature_failure,
            "people_detected": int(
                observation.people_detected
            ),
            "usable_landmark_count": int(usable_count),
            "returned_landmark_count": int(
                len(observation.landmarks)
            ),
            "mean_landmark_visibility": (
                float(
                    sum(visibility_values)
                    / len(visibility_values)
                )
                if visibility_values
                else None
            ),
        }

        append_label(OUTPUT_PATH, record)
        st.session_state.saved_keys.add(key)
        st.success(f"Saved {selected_label} for frame {frame_index}.")

    if second.button(
        "Previous frame",
        disabled=label_index <= 0,
    ):
        st.session_state.label_index = label_index - 1
        st.rerun()

    if third.button(
        "Next frame",
        disabled=label_index >= len(frames) - 1,
    ):
        st.session_state.label_index = label_index + 1
        st.rerun()

    st.caption(
        f"Labels are appended to: {OUTPUT_PATH}. "
        "Unknown/unusable frames remain in the file for auditability "
        "but are excluded from positive-class model training."
    )


if __name__ == "__main__":
    main()
