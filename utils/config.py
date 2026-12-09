"""Central configuration for SleepGuardian-AI."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]


def configured_path(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return (
        Path(value).expanduser().resolve()
        if value
        else default
    )


DATASET_DIR = configured_path(
    "DATASET_DIR",
    PROJECT_DIR / "data" / "dataset",
)

MODEL_DIR = configured_path(
    "MODEL_DIR",
    PROJECT_DIR / "models",
)

OUTPUT_DIR = configured_path(
    "OUTPUT_DIR",
    PROJECT_DIR / "outputs",
)

POSE_MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"

# The active checkpoint is deliberately separate from the preserved manual
# candidate and original backup directories.  Keeping these paths in config
# makes the application portable when MODEL_DIR is supplied through the
# environment, without changing which checkpoint is loaded by default.
POSTURE_MODEL_PATH = MODEL_DIR / "posture_model.pth"
POSTURE_CLASSES_PATH = MODEL_DIR / "posture_classes.json"
POSTURE_PREPROCESSING_PATH = MODEL_DIR / "posture_preprocessing.json"


DISCLAIMER = (
    "This system is an assistive research prototype "
    "and is not a medical diagnostic device."
)


POSTURE_CLASSES = (
    "Supine",
    "Left Side",
    "Right Side",
)


MAX_IMAGE_MB = 15
MAX_IMAGE_PIXELS = 20_000_000
MAX_IMAGE_SIDE = 1280


CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)


POSE_DETECTION_THRESHOLD = 0.25
POSE_PRESENCE_THRESHOLD = 0.25

LANDMARK_VISIBILITY_THRESHOLD = 0.65
LANDMARK_PRESENCE_THRESHOLD = 0.65


MIN_TORSO_LENGTH = 0.08
MIN_SHOULDER_TORSO_RATIO = 0.65
MIN_HIP_TORSO_RATIO = 0.35
MIN_BILATERAL_SYMMETRY = 0.70
MAX_SHOULDER_HIP_AXIS_DIFFERENCE_DEG = 25.0


SKELETON_COLOR = (40, 220, 140)
LANDMARK_COLOR = (255, 190, 60)
SKELETON_THICKNESS = 2
LANDMARK_RADIUS = 4


VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mov",
)

MAX_VIDEO_MB = 200
VIDEO_COPY_CHUNK_BYTES = 1024 * 1024

VIDEO_ANALYSIS_FPS = 2.0
VIDEO_MIN_ANALYSIS_FPS = 0.25
VIDEO_MAX_ANALYSIS_FPS = 10.0

VIDEO_MAX_DURATION_SECONDS = 300.0
VIDEO_MAX_PROCESSED_FRAMES = 600
VIDEO_MAX_DECODED_FRAMES = 100_000
VIDEO_MAX_SIDE = 960
VIDEO_MAX_FRAME_PIXELS = 20_000_000
VIDEO_MAX_REPRESENTATIVE_FRAMES = 8
VIDEO_PROGRESS_EVERY_DECODED_FRAMES = 30
VIDEO_TIMESTAMP_EPSILON = 1e-6
VIDEO_TIMELINE_HEIGHT = 3.5
VIDEO_MAX_HIGHLIGHT_FRAMES = 8


FLOW_MAX_SIDE = 320
FLOW_MAX_INTERVAL_SECONDS = 5.0

FLOW_MIN_TEXTURE_STD = 2.0
FLOW_MAX_MEAN_LUMINANCE_SHIFT = 40.0

FLOW_PYR_SCALE = 0.5
FLOW_LEVELS = 3
FLOW_WINDOW_SIZE = 21
FLOW_ITERATIONS = 3
FLOW_POLY_N = 7
FLOW_POLY_SIGMA = 1.5


MOVEMENT_BURST_THRESHOLD = 0.01
MOVEMENT_BURST_MIN_DURATION_SECONDS = 1.0


POSTURE_MAX_TRANSITION_GAP_SECONDS = 5.0


POSTURE_MIN_CLASSIFICATION_EVIDENCE = 0.62
POSTURE_MIN_LEFT_RIGHT_MARGIN = 0.10
POSTURE_MIN_SIDE_ASYMMETRY = 0.12
POSTURE_MAX_SUPINE_ASYMMETRY = 0.16
POSTURE_MIN_SIDE_VISIBILITY = 0.45
POSTURE_MIN_REQUIRED_LANDMARKS = 8


TEMPORAL_POSTURE_WINDOW_SECONDS = 300.0
TEMPORAL_POSTURE_MIN_TRANSITIONS = 3

# Temporal posture smoothing configuration
TEMPORAL_POSTURE_SMOOTHING_SAMPLES = 3
TEMPORAL_POSTURE_CONFIRMATION_SAMPLES = 2
TEMPORAL_POSTURE_MIN_CONFIDENCE = 0.45

# Skeleton fallback configuration
TEMPORAL_SKELETON_FALLBACK_SECONDS = 3.0

TEMPORAL_RESPIRATORY_MIN_DURATION_SECONDS = 10.0
TEMPORAL_RESPIRATORY_LOW_MOTION_FACTOR = 0.5

TEMPORAL_ROI_SIZE = 64


# Night-time pose-inference enhancement.
# These are bounded research preprocessing settings, not medical thresholds.

NIGHT_POSE_DARK_MEAN_THRESHOLD = 85.0

# gamma < 1 brightens dark luminance values.
NIGHT_POSE_GAMMA = 0.72
NIGHT_POSE_MIN_GAMMA = 0.55
NIGHT_POSE_MAX_GAMMA = 1.0

NIGHT_POSE_CLAHE_CLIP_LIMIT = 1.8
NIGHT_POSE_CLAHE_TILE_SIZE = (8, 8)

# A small odd kernel limits isolated sensor noise without creating
# strong artificial body edges.
NIGHT_POSE_DENOISE_KERNEL = 3


def ensure_directories() -> None:
    for path in (
        DATASET_DIR,
        MODEL_DIR,
        OUTPUT_DIR / "processed",
        OUTPUT_DIR / "reports",
        PROJECT_DIR / "data" / "sample_images",
        PROJECT_DIR / "data" / "sample_videos",
    ):
        path.mkdir(parents=True, exist_ok=True)
