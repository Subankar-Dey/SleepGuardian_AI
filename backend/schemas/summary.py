from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SummaryRequest(BaseModel):
    """Allow only aggregate, non-identifying facts into the summary service."""

    model_config = ConfigDict(extra="forbid")
    input_type: Literal["single_still_image", "sampled_video", "paired_rgb_thermal_video"]
    posture_estimate: str | None = None
    relative_uncalibrated_model_score: float | None = Field(default=None, ge=0, le=1)
    class_scores: dict[str, float] | None = None
    pose_skeleton_status: str | None = None
    pose_people_detected: int | None = Field(default=None, ge=0)
    pose_selected_candidate: int | None = Field(default=None, ge=0)
    pose_landmark_count: int | None = Field(default=None, ge=0)
    pose_usable_landmark_count: int | None = Field(default=None, ge=0)
    pose_rendered_connection_count: int | None = Field(default=None, ge=0)
    pose_mean_visibility: float | None = Field(default=None, ge=0, le=1)
    usable_landmark_names: list[str] | None = None
    sampled_frame_count: int | None = Field(default=None, ge=0)
    observed_sample_span_seconds: float | None = Field(default=None, ge=0)
    posture_frame_counts: dict[str, int] | None = None
    confirmed_posture_transition_count: int | None = Field(default=None, ge=0)
    movement_candidate_count: int | None = Field(default=None, ge=0)
    respiratory_motion_candidate_count: int | None = Field(default=None, ge=0)
    valid_respiratory_motion_sample_count: int | None = Field(default=None, ge=0)
    processing_stopped_early: bool | None = None
    entered_thermal_offset_seconds: float | None = None
    maximum_match_tolerance_seconds: float | None = Field(default=None, ge=0)
    matched_frame_count: int | None = Field(default=None, ge=0)
    unmatched_frame_count: int | None = Field(default=None, ge=0)
    maximum_matched_timing_residual_seconds: float | None = Field(default=None, ge=0)
    thermal_physiology_inference: Literal["not performed"] | None = None
