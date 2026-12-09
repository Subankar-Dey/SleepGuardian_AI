from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from modules.pose_estimation import PoseEstimator, usable
from modules.preprocessing import load_image, preprocess_pose_image
from modules.thermal_video import analyze_thermal_video, match_thermal_to_rgb
from modules.trained_posture import TrainedPostureModel
from modules.video_processing import VideoAnalysis, analyze_video
from modules.visualization import POSE_CONNECTIONS, draw_skeleton
from utils import config as cfg


_model: TrainedPostureModel | None = None
_model_lock = threading.RLock()
_pose: PoseEstimator | None = None
_pose_lock = threading.RLock()
_inference_lock = threading.RLock()


def get_model() -> TrainedPostureModel:
    global _model
    with _model_lock:
        if _model is None:
            _model = TrainedPostureModel(
                cfg.POSTURE_MODEL_PATH,
                cfg.POSTURE_CLASSES_PATH,
                cfg.POSTURE_PREPROCESSING_PATH,
            )
        return _model


def get_pose_estimator() -> PoseEstimator | None:
    global _pose
    with _pose_lock:
        if _pose is not None:
            return _pose
        try:
            _pose = PoseEstimator(cfg.POSE_MODEL_PATH)
        except (FileNotFoundError, RuntimeError, ValueError):
            return None
        return _pose


def _image_data_url(rgb: np.ndarray) -> str:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), "RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def analyze_image(contents: bytes, night_enhancement: bool = True) -> dict[str, Any]:
    original = load_image(contents)
    with _inference_lock:
        prediction = get_model().predict(original)
    annotated = original.copy()
    diagnostics: dict[str, Any] = {
        "people_detected": 0,
        "selected_pose_index": None,
        "usable_landmarks": 0,
        "returned_landmarks": 0,
        "rendered_connections": 0,
        "mean_visibility": None,
        "skeleton_status": "Skeleton unavailable",
        "pose_error": None,
    }
    pose_landmarks: list[dict[str, Any]] = []
    estimator = get_pose_estimator()
    if estimator is not None:
        try:
            prepared = preprocess_pose_image(original, enabled=night_enhancement)
            observation = estimator.detect(prepared)
            visible = [
                point.visibility for point in observation.landmarks
                if point.visibility is not None and np.isfinite(point.visibility)
            ]
            usable_points = {point.index for point in observation.landmarks if usable(point)}
            rendered_connections = sum(
                start in usable_points and end in usable_points
                for start, end in POSE_CONNECTIONS
            )
            usable_count = len(usable_points)
            if rendered_connections:
                status = (
                    f"Partial skeleton · {usable_count} landmarks"
                    if usable_count < 12 else "Skeleton detected"
                )
            elif usable_count:
                status = f"Keypoints detected · {usable_count}; no connected skeleton could be drawn"
            elif observation.people_detected == 0:
                status = "No pose was detected in this image"
            else:
                status = "Pose candidate detected, but no landmarks met the visibility threshold"
            if observation.people_detected > 1:
                status += f" · selected candidate {int(observation.selected_pose_index or 0) + 1} of {observation.people_detected}; review manually"
            diagnostics.update({
                "people_detected": observation.people_detected,
                "selected_pose_index": observation.selected_pose_index + 1 if observation.selected_pose_index is not None else None,
                "usable_landmarks": usable_count,
                "returned_landmarks": len(observation.landmarks),
                "rendered_connections": int(rendered_connections),
                "mean_visibility": float(np.mean(visible)) if visible else None,
                "skeleton_status": status,
            })
            pose_landmarks = [{
                "index": point.index,
                "name": point.name,
                "x": point.x,
                "y": point.y,
                "z": point.z,
                "visibility": point.visibility,
                "presence": point.presence,
                "usable_for_drawing": usable(point),
            } for point in observation.landmarks]
            if usable_count:
                annotated = draw_skeleton(original, observation)
        except Exception as exc:
            diagnostics["skeleton_status"] = "Pose analysis failed"
            diagnostics["pose_error"] = f"Pose inference failed ({type(exc).__name__})."
    else:
        diagnostics["pose_error"] = "Pose model is unavailable; posture classification still completed."

    facts = {
        "input_type": "single_still_image",
        "posture_estimate": prediction.posture,
        "relative_uncalibrated_model_score": round(float(prediction.confidence), 4),
        "class_scores": {str(k): round(float(v), 4) for k, v in prediction.probabilities.items()},
        "pose_skeleton_status": diagnostics["skeleton_status"],
        "pose_people_detected": diagnostics["people_detected"],
        "pose_selected_candidate": diagnostics["selected_pose_index"],
        "pose_landmark_count": diagnostics["returned_landmarks"],
        "pose_usable_landmark_count": diagnostics["usable_landmarks"],
        "pose_rendered_connection_count": diagnostics["rendered_connections"],
        "pose_mean_visibility": round(diagnostics["mean_visibility"], 4) if diagnostics["mean_visibility"] is not None else None,
        "usable_landmark_names": [point["name"] for point in pose_landmarks if point["usable_for_drawing"]],
    }
    return {
        "facts": facts,
        "posture": prediction.posture,
        "confidence": float(prediction.confidence),
        "probabilities": facts["class_scores"],
        "score_is_calibrated": False,
        "image": {"width": int(original.shape[1]), "height": int(original.shape[0])},
        "original_image": _image_data_url(original),
        "pose_image": _image_data_url(annotated),
        "pose_landmarks": pose_landmarks,
        "night_enhancement_enabled_for_pose_only": bool(night_enhancement),
        "diagnostics": diagnostics,
        "movement_candidates": None,
        "respiratory_motion_candidates": None,
        "time_based_results_available": False,
    }


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _encode_rgb_jpeg(rgb: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def serialize_video(result: VideoAnalysis) -> dict[str, Any]:
    frames = result.frame_results
    posture_column = "confirmed_posture" if "confirmed_posture" in frames else "posture"
    counts = frames[posture_column].fillna("Unclassified").value_counts().to_dict() if posture_column in frames else {}
    evidence = [{
        "timestamp": float(item.timestamp),
        "frame_index": int(item.frame_index),
        "posture": item.posture,
        "confidence": float(item.confidence),
        "movement_score": item.movement_score,
        "respiratory_motion": item.respiratory_motion,
        "skeleton_status": item.skeleton_status,
        "original_image": _encode_rgb_jpeg(item.original_rgb),
        "annotated_image": _encode_rgb_jpeg(item.annotated_rgb),
    } for item in result.representative_frames]
    meta = result.metadata
    summary_facts = {
        "input_type": "sampled_video",
        "sampled_frame_count": int(len(frames)),
        "observed_sample_span_seconds": round(float(frames.elapsed_seconds.iloc[-1] - frames.elapsed_seconds.iloc[0]), 2) if len(frames) > 1 else 0,
        "posture_frame_counts": {str(k): int(v) for k, v in counts.items()},
        "confirmed_posture_transition_count": len(result.confirmed_transitions or []),
        "movement_candidate_count": len(result.movement_events),
        "respiratory_motion_candidate_count": len(result.respiratory_events),
        "valid_respiratory_motion_sample_count": int(frames.respiratory_valid.fillna(False).sum()) if "respiratory_valid" in frames else 0,
        "processing_stopped_early": any(
            "limit" in warning.lower() or "stopped before" in warning.lower()
            for warning in result.warnings
        ),
    }
    return {
        "metadata": {
            "width": meta.width if meta else None,
            "height": meta.height if meta else None,
            "fps": meta.source_fps if meta else None,
            "total_frames": meta.total_frames if meta else None,
            "estimated_duration_seconds": meta.estimated_duration_seconds if meta else None,
            "decoded_frames": int(result.decoded_frames),
            "sampled_frames": int(len(frames)),
            "stop_reason": result.stop_reason,
            "warnings": result.warnings,
        },
        "frame_results": _json_records(frames),
        "posture_periods": _json_records(result.posture_periods),
        "movement_events": _json_records(result.movement_events),
        "respiratory_events": _json_records(result.respiratory_events),
        "confirmed_transitions": result.confirmed_transitions or [],
        "score": result.score,
        "representative_frames": evidence,
        "summary_facts": summary_facts,
        "posture_distribution": {str(k): int(v) for k, v in counts.items()},
    }


def run_video(path: Path, sample_seconds: float, progress) -> dict[str, Any]:
    with _inference_lock:
        model = get_model()
        return serialize_video(analyze_video(
            video_path=path,
            model=model,
            sample_seconds=sample_seconds,
            pose_estimator=get_pose_estimator(),
            night_pose_enhancement=True,
            progress=progress,
        ))


def run_thermal(path: Path, analysis_fps: float, progress) -> dict[str, Any]:
    result = analyze_thermal_video(path, analysis_fps, progress)
    return serialize_thermal(result)


def serialize_thermal(result) -> dict[str, Any]:
    return {
        "metadata": {
            "width": result.metadata.width,
            "height": result.metadata.height,
            "fps": result.metadata.source_fps,
            "total_frames": result.metadata.total_frames,
            "estimated_duration_seconds": result.metadata.estimated_duration_seconds,
            "decoded_frames": result.decoded_frames,
            "stop_reason": result.stop_reason,
            "warnings": result.warnings,
        },
        "records": _json_records(result.table),
        "representative_frames": [{
            "timestamp": float(frame.timestamp_seconds),
            "frame_index": int(frame.frame_index),
            "image": _encode_rgb_jpeg(frame.image_rgb),
        } for frame in result.representatives],
        "inference": "Thermal pixels are used only for decoded-frame display and timestamp matching.",
    }


def run_pair(rgb_path: Path, thermal_path: Path, sample_seconds: float,
             offset_seconds: float, tolerance_seconds: float, progress) -> dict[str, Any]:
    with _inference_lock:
        rgb = analyze_video(
            video_path=rgb_path,
            model=get_model(),
            sample_seconds=sample_seconds,
            pose_estimator=get_pose_estimator(),
            night_pose_enhancement=True,
            progress=lambda fraction, message: progress(fraction * 0.6, f"RGB: {message}"),
        )
    paired = match_thermal_to_rgb(
        thermal_path, rgb, offset_seconds, tolerance_seconds,
        progress=lambda fraction, message: progress(0.6 + fraction * 0.4, message),
    )
    table = paired.table
    matched_mask = table.pair_status.eq("matched") if "pair_status" in table else pd.Series(False, index=table.index)
    residual = table.loc[matched_mask, "pair_error_seconds"].abs().dropna() if "pair_error_seconds" in table else pd.Series(dtype=float)
    return {
        "paired": True,
        "rgb": serialize_video(rgb),
        "thermal": serialize_thermal(paired),
        "pairing": _json_records(table),
        "offset_seconds": float(offset_seconds),
        "tolerance_seconds": float(tolerance_seconds),
        "matched_count": int(matched_mask.sum()),
        "unmatched_count": int((~matched_mask).sum()),
        "max_abs_residual_seconds": float(residual.max()) if not residual.empty else None,
    }

