"""Settings specific to separate RGB/thermal video modalities."""

# Matching uses:
# thermal_elapsed_seconds = rgb_elapsed_seconds + offset_seconds
PAIR_DEFAULT_OFFSET_SECONDS = 0.0

PAIR_DEFAULT_TOLERANCE_SECONDS = 0.10
PAIR_MIN_TOLERANCE_SECONDS = 0.001
PAIR_MAX_TOLERANCE_SECONDS = 5.0

PAIR_OFFSET_STEP_SECONDS = 0.05
PAIR_TOLERANCE_STEP_SECONDS = 0.01

THERMAL_POSE_STATUS = "Not assessed: thermal pose model not configured"