from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    BackgroundTasks,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

UPLOAD_ROOT = ROOT / "data" / "uploads"
OUTPUT_ROOT = ROOT / "outputs" / "jobs"

TRACKING_SCRIPT = ROOT / "scripts" / "run_video_tracking.py"

MODEL_PATH = Path.home() / ".roboflow" / "models" / "rf-detr-small.pth"

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm"
}

UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="VehicleVision API",
    description="Local AI vehicle detection and tracking backend",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# JOB STORAGE
# --------------------------------------------------

jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


def public_job(job: dict) -> dict:
    """Return job information without exposing filesystem paths."""

    job_id = job["id"]

    return {
        "id": job_id,
        "filename": job["filename"],
        "status": job["status"],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "progress_percent": job.get("progress_percent", 0),
        "processed_frames": job.get("processed_frames", 0),
        "total_frames": job.get("total_frames", 0),
        "parameters": job.get("parameters"),
        "error": job.get("error"),
        "logs": list(job.get("logs", [])),
        "summary": job.get("summary"),
        "artifacts": {
            "video": f"/api/jobs/{job_id}/artifacts/video",
            "csv": f"/api/jobs/{job_id}/artifacts/csv",
            "summary": f"/api/jobs/{job_id}/artifacts/summary",
        },
    }


def get_job(job_id: str) -> dict:
    with jobs_lock:
        job = jobs.get(job_id)

        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Processing job not found",
            )

        return public_job(job)


# --------------------------------------------------
# PROCESSING OPTIONS
# --------------------------------------------------

class ProcessingOptions(BaseModel):
    seconds: float = Field(
        default=0,
        ge=0,
        le=86400,
        description="0 processes the complete video",
    )

    threshold: float = Field(
        default=0.25,
        ge=0,
        le=1,
    )


# --------------------------------------------------
# BACKGROUND TRACKING WORKER
# --------------------------------------------------

def run_tracking_job(
    job_id: str,
    seconds: float,
    threshold: float,
):
    with jobs_lock:
        job = jobs.get(job_id)

        if job is None:
            return

        job["status"] = "processing"
        job["started_at"] = now()
        job["logs"] = []

        source = Path(job["source_path"])
        output_dir = OUTPUT_ROOT / job_id

    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "process.log"

    command = [
        sys.executable,
        "-u",
        str(TRACKING_SCRIPT),
        "--source",
        str(source),
        "--seconds",
        str(seconds),
        "--threshold",
        str(threshold),
        "--output-dir",
        str(output_dir),
    ]

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"

    progress_pattern = re.compile(
        r"Progress:\s*(\d+)/(\d+)"
    )

    try:
        with log_path.open("w", encoding="utf-8") as log_file:

            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            if process.stdout is None:
                raise RuntimeError("Unable to read tracking output")

            for raw_line in process.stdout:
                log_file.write(raw_line)
                log_file.flush()

                line = raw_line.rstrip()

                with jobs_lock:
                    job = jobs.get(job_id)

                    if job is None:
                        continue

                    job["logs"].append(line)
                    job["logs"] = job["logs"][-80:]

                    match = progress_pattern.search(line)

                    if match:
                        processed = int(match.group(1))
                        total = int(match.group(2))

                        job["processed_frames"] = processed
                        job["total_frames"] = total

                        job["progress_percent"] = round(
                            processed / total * 100, 1
                        ) if total else 0

            return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(
                f"Tracking process exited with code {return_code}"
            )

        summary_path = output_dir / "tracking_summary.json"
        video_path = output_dir / "tracked_video.mp4"
        csv_path = output_dir / "tracking_results.csv"

        missing = [
            path.name
            for path in (summary_path, video_path, csv_path)
            if not path.is_file()
        ]

        if missing:
            raise RuntimeError(
                "Tracking finished but output files are missing: "
                + ", ".join(missing)
            )

        summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        with jobs_lock:
            job = jobs[job_id]

            job["status"] = "completed"
            job["progress_percent"] = 100
            job["processed_frames"] = summary.get(
                "frames_processed", 0
            )
            job["total_frames"] = summary.get(
                "frames_processed", 0
            )
            job["summary"] = summary
            job["finished_at"] = now()

            job["logs"].append(
                "VehicleVision processing completed successfully."
            )

    except Exception as exc:
        with jobs_lock:
            job = jobs.get(job_id)

            if job is not None:
                job["status"] = "failed"
                job["error"] = str(exc)
                job["finished_at"] = now()
                job["logs"].append(f"ERROR: {exc}")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "application": "VehicleVision",
        "version": "0.1.0",
        "documentation": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "application": "VehicleVision",
        "tracking_script_exists": TRACKING_SCRIPT.is_file(),
        "model_checkpoint_exists": MODEL_PATH.is_file(),
        "upload_directory_exists": UPLOAD_ROOT.is_dir(),
        "output_directory_exists": OUTPUT_ROOT.is_dir(),
    }


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

@app.post("/api/jobs", status_code=201)
async def upload_video(file: UploadFile = File(...)):

    original_name = Path(
        file.filename or "uploaded_video.mp4"
    ).name

    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported video extension",
        )

    job_id = uuid.uuid4().hex[:12]

    job_dir = UPLOAD_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    destination = job_dir / f"input{extension}"

    total_bytes = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 2 GB upload limit",
                    )

                output.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty",
            )

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    finally:
        await file.close()

    job = {
        "id": job_id,
        "filename": original_name,
        "source_path": str(destination),
        "status": "uploaded",
        "created_at": now(),
        "progress_percent": 0,
        "processed_frames": 0,
        "total_frames": 0,
        "logs": [],
        "parameters": None,
        "summary": None,
        "error": None,
    }

    with jobs_lock:
        jobs[job_id] = job

    return public_job(job)


# --------------------------------------------------
# START PROCESSING
# --------------------------------------------------

@app.post("/api/jobs/{job_id}/process", status_code=202)
def process_video(
    job_id: str,
    options: ProcessingOptions,
    background_tasks: BackgroundTasks,
):

    with jobs_lock:
        job = jobs.get(job_id)

        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Processing job not found",
            )

        if job["status"] not in ("uploaded", "failed"):
            raise HTTPException(
                status_code=409,
                detail=f"Cannot process job in status: {job['status']}",
            )

        if not TRACKING_SCRIPT.is_file():
            raise HTTPException(
                status_code=500,
                detail="Tracking engine script is missing",
            )

        job["status"] = "queued"
        job["parameters"] = options.model_dump()
        job["progress_percent"] = 0
        job["processed_frames"] = 0
        job["total_frames"] = 0
        job["error"] = None
        job["summary"] = None

    background_tasks.add_task(
        run_tracking_job,
        job_id,
        options.seconds,
        options.threshold,
    )

    return {
        "message": "Vehicle processing job queued",
        "job": get_job(job_id),
    }


# --------------------------------------------------
# JOB STATUS
# --------------------------------------------------

@app.get("/api/jobs")
def list_jobs():
    with jobs_lock:
        ordered = sorted(
            jobs.values(),
            key=lambda item: item["created_at"],
            reverse=True,
        )

        return {
            "jobs": [public_job(job) for job in ordered]
        }


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return get_job(job_id)


# --------------------------------------------------
# DOWNLOAD RESULTS
# --------------------------------------------------

ARTIFACTS = {
    "video": ("tracked_video.mp4", "video/mp4"),
    "csv": ("tracking_results.csv", "text/csv"),
    "summary": ("tracking_summary.json", "application/json"),
    "log": ("process.log", "text/plain"),
}


@app.get("/api/jobs/{job_id}/artifacts/{artifact}")
def download_artifact(job_id: str, artifact: str):

    if artifact not in ARTIFACTS:
        raise HTTPException(
            status_code=404,
            detail="Unknown artifact",
        )

    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(
                status_code=404,
                detail="Processing job not found",
            )

    filename, media_type = ARTIFACTS[artifact]

    path = OUTPUT_ROOT / job_id / filename

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Output is not available yet",
        )

    return FileResponse(
        path=path,
        filename=filename,
        media_type=media_type,
    )
