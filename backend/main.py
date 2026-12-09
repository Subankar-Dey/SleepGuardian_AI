from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend.schemas.summary import SummaryRequest
from backend.services import analysis, jobs
from modules.ai_summary import SUMMARY_NOTICE, generate_summary
from modules.video_processing import VideoAnalysisError
from utils import config as cfg, modality_config as mcfg


app = FastAPI(title="SleepGuardian-AI API", version="1.0.0",
              description="Local research workflow API. Not for diagnosis or clinical decisions.")
origins = [item.strip() for item in os.getenv("SLEEPGUARDIAN_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


def _validate_video_upload(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in cfg.VIDEO_EXTENSIONS:
        raise HTTPException(415, "Upload an MP4, AVI, or MOV video.")
    return suffix


async def _read_bounded(upload: UploadFile, limit: int) -> bytes:
    chunks = []
    size = 0
    while chunk := await upload.read(min(cfg.VIDEO_COPY_CHUNK_BYTES, limit + 1 - size)):
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"Upload exceeds the configured {limit // (1024 * 1024)} MB limit.")
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(400, "The uploaded file is empty.")
    return b"".join(chunks)


def _temporary_upload(contents: bytes, suffix: str, prefix: str) -> Path:
    handle = tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False)
    try:
        handle.write(contents)
        return Path(handle.name)
    finally:
        handle.close()


def _submit_temp(contents: bytes, suffix: str, operation):
    def work(progress):
        path = _temporary_upload(contents, suffix, "sleepguardian-")
        try:
            return operation(path, progress)
        finally:
            path.unlink(missing_ok=True)
    return jobs.submit(work)


@app.get("/api/health")
def health():
    return {"status": "ok", "application": "SleepGuardian-AI", "research_only": True}


@app.get("/api/models")
def model_information():
    def file_status(path: Path):
        return {"available": path.is_file(), "filename": path.name if path.is_file() else None,
                "size_bytes": path.stat().st_size if path.is_file() else None}
    preprocessing = None
    try:
        preprocessing = json.loads(cfg.POSTURE_PREPROCESSING_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    evaluation = []
    evaluation_dir = cfg.MODEL_DIR / "evaluation"
    if evaluation_dir.is_dir():
        for metrics_path in sorted(evaluation_dir.glob("*_metrics.json")):
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                metrics.pop("path", None)
                evaluation.append(metrics)
            except (OSError, json.JSONDecodeError):
                continue
    return {
        "model": {"architecture": "ResNet18", "checkpoint": file_status(cfg.POSTURE_MODEL_PATH),
                  "classes": list(cfg.POSTURE_CLASSES), "preprocessing": preprocessing,
                  "score_description": "Relative, uncalibrated class score; not probability of correctness."},
        "pose_asset": file_status(cfg.POSE_MODEL_PATH),
        "datasets": [{"name": "SLP", "purpose": "In-bed pose and posture research", "configured": cfg.DATASET_DIR.is_dir()},
                     {"name": "IEEE VIP", "purpose": "In-bed pose estimation research", "configured": False}],
        "evaluation_records": evaluation,
        "limitations": ["No clinical apnea validation", "No validated sleep-quality score",
                        "Confirm participant overlap and split provenance before claiming independent evaluation."],
        "configuration": {"image_limit_mb": cfg.MAX_IMAGE_MB, "video_limit_mb": cfg.MAX_VIDEO_MB,
                          "video_max_duration_seconds": cfg.VIDEO_MAX_DURATION_SECONDS,
                          "video_max_processed_frames": cfg.VIDEO_MAX_PROCESSED_FRAMES,
                          "video_max_decoded_frames": cfg.VIDEO_MAX_DECODED_FRAMES,
                          "dataset_configured": cfg.DATASET_DIR.is_dir()},
    }


@app.post("/api/analyses/image")
async def image_analysis(image: UploadFile = File(...), night_enhancement: bool = Form(True)):
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(415, "Upload a JPEG or PNG image.")
    contents = await _read_bounded(image, int(cfg.MAX_IMAGE_MB * 1024 * 1024))
    try:
        return await asyncio.to_thread(analysis.analyze_image, contents, night_enhancement)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Required posture model assets are unavailable.") from exc
    except Exception as exc:
        raise HTTPException(500, "Image analysis failed. Check model assets and server logs.") from exc


@app.post("/api/analyses/video", status_code=202)
async def video_analysis(video: UploadFile = File(...), sample_seconds: float = Form(2.0)):
    suffix = _validate_video_upload(video)
    if not math.isfinite(sample_seconds) or sample_seconds <= 0 or not cfg.VIDEO_MIN_ANALYSIS_FPS <= 1.0 / sample_seconds <= cfg.VIDEO_MAX_ANALYSIS_FPS:
        raise HTTPException(422, f"Sampling interval must be {1/cfg.VIDEO_MAX_ANALYSIS_FPS:.2f} to {1/cfg.VIDEO_MIN_ANALYSIS_FPS:.2f} seconds.")
    contents = await _read_bounded(video, int(cfg.MAX_VIDEO_MB * 1024 * 1024))
    job = _submit_temp(contents, suffix, lambda path, progress: analysis.run_video(path, sample_seconds, progress))
    return {"job_id": job.id, "status_url": f"/api/jobs/{job.id}"}


@app.post("/api/analyses/thermal", status_code=202)
async def thermal_analysis(video: UploadFile = File(...), analysis_fps: float = Form(2.0)):
    suffix = _validate_video_upload(video)
    if not cfg.VIDEO_MIN_ANALYSIS_FPS <= analysis_fps <= cfg.VIDEO_MAX_ANALYSIS_FPS:
        raise HTTPException(422, "Thermal sample rate is outside configured limits.")
    contents = await _read_bounded(video, int(cfg.MAX_VIDEO_MB * 1024 * 1024))
    job = _submit_temp(contents, suffix, lambda path, progress: analysis.run_thermal(path, analysis_fps, progress))
    return {"job_id": job.id, "status_url": f"/api/jobs/{job.id}"}


@app.post("/api/analyses/paired", status_code=202)
async def paired_analysis(rgb_video: UploadFile = File(...), thermal_video: UploadFile = File(...),
                          sample_seconds: float = Form(2.0), offset_seconds: float = Form(0.0),
                          tolerance_seconds: float = Form(mcfg.PAIR_DEFAULT_TOLERANCE_SECONDS)):
    rgb_suffix = _validate_video_upload(rgb_video)
    thermal_suffix = _validate_video_upload(thermal_video)
    if not math.isfinite(sample_seconds) or sample_seconds <= 0 or not cfg.VIDEO_MIN_ANALYSIS_FPS <= 1.0 / sample_seconds <= cfg.VIDEO_MAX_ANALYSIS_FPS:
        raise HTTPException(422, "RGB sampling interval is outside configured limits.")
    if not math.isfinite(offset_seconds):
        raise HTTPException(422, "Pairing offset must be a finite number.")
    if not math.isfinite(tolerance_seconds) or not mcfg.PAIR_MIN_TOLERANCE_SECONDS <= tolerance_seconds <= mcfg.PAIR_MAX_TOLERANCE_SECONDS:
        raise HTTPException(422, "Pairing tolerance is outside configured limits.")
    rgb_contents = await _read_bounded(rgb_video, int(cfg.MAX_VIDEO_MB * 1024 * 1024))
    thermal_contents = await _read_bounded(thermal_video, int(cfg.MAX_VIDEO_MB * 1024 * 1024))
    def work(progress):
        rgb_path = _temporary_upload(rgb_contents, rgb_suffix, "sleepguardian-rgb-")
        thermal_path = _temporary_upload(thermal_contents, thermal_suffix, "sleepguardian-thermal-")
        try:
            return analysis.run_pair(rgb_path, thermal_path, sample_seconds, offset_seconds, tolerance_seconds, progress)
        finally:
            rgb_path.unlink(missing_ok=True)
            thermal_path.unlink(missing_ok=True)
    job = jobs.submit(work)
    return {"job_id": job.id, "status_url": f"/api/jobs/{job.id}"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found or server restarted.")
    return jobs.status(job)


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found or server restarted.")
    with job.lock:
        if job.status == "failed":
            raise HTTPException(422, job.error or "Analysis failed.")
        if job.result is None:
            raise HTTPException(409, "Analysis is still running.")
        return JSONResponse(job.result)


@app.get("/api/jobs/{job_id}/export.csv")
def job_csv(job_id: str, table: Literal["frames", "movements", "respiratory", "periods", "pairing", "thermal"] = "frames"):
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found or server restarted.")
    with job.lock:
        result = job.result
        if result is None:
            raise HTTPException(409, "Analysis results are not ready.")
        if "paired" in result:
            mapping = {"pairing": result.get("pairing", []), "frames": result["rgb"]["frame_results"],
                       "movements": result["rgb"]["movement_events"], "respiratory": result["rgb"]["respiratory_events"],
                       "periods": result["rgb"]["posture_periods"]}
        elif "frame_results" in result:
            mapping = {"frames": result["frame_results"], "movements": result["movement_events"],
                       "respiratory": result["respiratory_events"], "periods": result["posture_periods"]}
        else:
            mapping = {"thermal": result["records"]}
        records = mapping.get(table)
        if records is None:
            raise HTTPException(404, "That record type is not available for this analysis.")
    output = io.StringIO()
    if records:
        writer = csv.DictWriter(output, fieldnames=list(records[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    else:
        output.write("\n")
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv",
                              headers={"Content-Disposition": f'attachment; filename="sleepguardian_{table}.csv"'})


@app.post("/api/summaries")
def summary(request: SummaryRequest):
    try:
        return {"summary": generate_summary(request.model_dump(exclude_none=True)), "notice": SUMMARY_NOTICE}
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

