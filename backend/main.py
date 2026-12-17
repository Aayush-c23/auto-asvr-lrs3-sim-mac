"""FastAPI server: job queue, polling telemetry, static SPA, media serving."""
from __future__ import annotations

import copy
import os
import platform
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import config, media_utils, pipeline

config.ensure_dirs()

app = FastAPI(
    title="Auto-AVSR Visual Speech Studio (macOS)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# One worker at a time keeps peak memory predictable.
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autoavsr-pipeline")

_OLLAMA_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def _cached_ollama_probe() -> Dict[str, Any]:
    now = time.time()
    if _OLLAMA_CACHE["data"] is not None and now - _OLLAMA_CACHE["ts"] < 15.0:
        return _OLLAMA_CACHE["data"]
    data = config._ollama_probe()
    _OLLAMA_CACHE.update({"ts": now, "data": data})
    return data


def _rel_display(val: Any) -> Any:
    if not val:
        return val
    try:
        p = Path(str(val))
        if p.is_absolute():
            try:
                return str(p.relative_to(config.ROOT)).replace("\\", "/")
            except Exception:
                return p.name
        return str(val).replace("\\", "/")
    except Exception:
        return val


def _public_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Return a UI-safe copy: relative display paths + /media URLs (no machine paths)."""
    pub = copy.deepcopy(job)
    jid = pub.get("id")
    files = pub.get("files", {}) or {}
    urls: Dict[str, str] = {}
    for key, val in files.items():
        if not val:
            continue
        name = Path(str(val)).name
        if (config.TEMP_DIR / jid / name).is_file():
            urls[key] = f"/media/{quote(jid)}/{quote(name)}"
        files[key] = _rel_display(val)
    pub["media_urls"] = urls
    pub.setdefault("source", {})
    if pub["source"].get("input_path"):
        pub["source"]["input_path"] = _rel_display(pub["source"]["input_path"])
    if pub.get("ref_upload_path"):
        pub["ref_upload_path"] = _rel_display(pub["ref_upload_path"])
    if pub.get("audio_strip", {}).get("silent_path"):
        pub["audio_strip"]["silent_path"] = _rel_display(pub["audio_strip"]["silent_path"])
    b1 = pub.get("blocks", {}).get("block1", {})
    if b1.get("weights_path"):
        b1["weights_path"] = _rel_display(b1["weights_path"])
    if pub.get("visual_detail", {}).get("weights_path"):
        pub["visual_detail"]["weights_path"] = _rel_display(pub["visual_detail"]["weights_path"])
    if pub.get("tts", {}).get("output_path"):
        pub["tts"]["output_path"] = _rel_display(pub["tts"]["output_path"])
    for st in (pub.get("stages") or {}).values():
        if isinstance(st, dict) and st.get("expected_path"):
            st["expected_path"] = _rel_display(st["expected_path"])
    if pub.get("tts") and isinstance(pub["tts"], dict) and pub["tts"].get("expected_venv"):
        pub["tts"]["expected_venv"] = _rel_display(pub["tts"]["expected_venv"])
    # Never expose internal absolute staging paths
    if pub.get("source", {}).get("input_path") is not None:
        pub["source"]["input_path"] = _rel_display(pub["source"]["input_path"])
    return pub


# ---------------------------------------------------------------------------
# Health / metadata
# ---------------------------------------------------------------------------


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    assets = config.asset_status()
    ollama = _cached_ollama_probe()
    llm_cfg = assets["llm"]
    return {
        "status": "ok",
        "server_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": {
            "profile": config.DEVICE_MODE,
            "default_mode": config.DEVICE_MODE,
            "platform": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "cpu_threads": config.cpu_threads(),
            "ffmpeg_threads": config.ffmpeg_threads(),
            "isolated_worker_subprocesses": True,
            "max_concurrent_jobs": 1,
        },
        "assets": assets,
        "llm_backends": {
            "openai_compatible_api": llm_cfg["api_configured"],
            "ollama_reachable": ollama.get("reachable", False),
            "ollama_models": ollama.get("models", []),
            "ollama_model": llm_cfg["ollama_model"],
            "fallback_rule_cleaner": True,
        },
    }


@app.get("/api/samples")
def api_samples() -> Dict[str, Any]:
    config.ensure_dirs()
    items: List[Dict[str, Any]] = []
    exts = (".mp4", ".mov", ".webm", ".mkv")
    for p in sorted(config.SAMPLES_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        meta = media_utils.probe(p)
        items.append(
            {
                "id": p.stem,
                "name": p.stem.replace("_", " ").replace("-", " ").title(),
                "filename": p.name,
                "url": f"/samples-media/{quote(p.name)}",
                "size_bytes": p.stat().st_size,
                "duration": meta.get("duration"),
                "width": meta.get("width"),
                "height": meta.get("height"),
                "audio_streams": meta.get("audio_streams"),
            }
        )
    return {
        "samples": items,
        "note": "Drop real speaker clips (mp4/mov/webm) into ./samples/ to have them appear here automatically.",
    }


# ---------------------------------------------------------------------------
# Job submission / polling
# ---------------------------------------------------------------------------


def _validate_voice_source(v: Optional[str]) -> str:
    v = (v or "clone_input").strip()
    return v if v in ("clone_input", "upload_ref", "default") else "clone_input"


@app.post("/api/process")
async def api_process(
    video: Optional[UploadFile] = File(None),
    ref_voice: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    voice_source: str = Form("clone_input"),
) -> Dict[str, Any]:
    voice_source = _validate_voice_source(voice_source)
    staging = config.TEMP_DIR / "_staging"
    staging.mkdir(parents=True, exist_ok=True)

    input_path: Optional[Path] = None
    source_name = ""
    source_kind = "upload"

    if video is not None and video.filename:
        ext = pipeline._safe_ext(video.filename, ".mp4")
        if ext not in (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"):
            raise HTTPException(status_code=400, detail="Unsupported video format. Use MP4/MOV/WEBM.")
        staged = staging / f"{uuid.uuid4().hex}{ext}"
        with staged.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        size = staged.stat().st_size
        if size == 0:
            staged.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")
        if size > 400 * 1024 * 1024:
            staged.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail="Video exceeds 400 MB limit.")
        input_path = staged
        source_name = Path(video.filename).name
        source_kind = "upload"
    elif sample_id:
        match = None
        for p in config.SAMPLES_DIR.glob("*"):
            if p.is_file() and p.stem == sample_id:
                match = p
                break
        if match is None:
            raise HTTPException(status_code=404, detail=f"Sample clip '{sample_id}' not found.")
        input_path = match
        source_name = match.name
        source_kind = "sample"
    else:
        raise HTTPException(status_code=400, detail="Provide a video upload or a sample_id.")

    ref_path: Optional[Path] = None
    ref_name: Optional[str] = None
    if ref_voice is not None and ref_voice.filename:
        rext = pipeline._safe_ext(ref_voice.filename, ".wav")
        if rext not in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"):
            raise HTTPException(status_code=400, detail="Unsupported reference audio format.")
        ref_path = staging / f"ref_{uuid.uuid4().hex}{rext}"
        with ref_path.open("wb") as f:
            shutil.copyfileobj(ref_voice.file, f)
        if ref_path.stat().st_size == 0:
            ref_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded reference audio is empty.")
        ref_name = Path(ref_voice.filename).name

    job = pipeline.create_job(
        input_path=input_path,
        source_name=source_name,
        source_kind=source_kind,
        voice_source=voice_source,
        ref_audio_path=ref_path,
        ref_audio_name=ref_name,
    )
    # clean staging copies after create_job has copied them into the job folder
    if input_path is not None and source_kind == "upload":
        try:
            input_path.unlink(missing_ok=True)
        except Exception:
            pass
    if ref_path is not None:
        try:
            ref_path.unlink(missing_ok=True)
        except Exception:
            pass

    executor.submit(pipeline.run_job, job["id"])
    return {"job_id": job["id"], "status": "queued"}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> Dict[str, Any]:
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _public_job(job)


@app.get("/api/jobs/{job_id}/raw-status")
def api_job_raw_status(job_id: str) -> Dict[str, Any]:
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "id": job["id"],
        "status": job.get("status"),
        "stages": {k: {"status": v.get("status"), "latency_ms": v.get("latency_ms")} for k, v in job.get("stages", {}).items()},
        "timings": job.get("timings", {}),
    }


@app.get("/api/history")
def api_history() -> Dict[str, Any]:
    return {"history": pipeline.load_history()}


# ---------------------------------------------------------------------------
# Isolated fixture route for automated UI layout tests (NEVER used by /api/process)
# ---------------------------------------------------------------------------


@app.post("/api/test/fixture-job")
def api_fixture_job(voice_source: str = "clone_input") -> Dict[str, Any]:
    if os.getenv("ENABLE_FIXTURE", "true").lower() == "false":
        raise HTTPException(status_code=404, detail="Fixture route disabled")
    job = pipeline.create_fixture_job(
        voice_source=_validate_voice_source(voice_source),
    )
    return {"job_id": job["id"], "fixture": True, "warning": job.get("fixture_label")}


# ---------------------------------------------------------------------------
# Static media + SPA
# ---------------------------------------------------------------------------

_MEDIA_EXTS = {
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v",
    ".wav", ".mp3", ".m4a", ".ogg", ".flac",
    ".jpg", ".jpeg", ".png",
}


@app.get("/media/{job_id}/{filename}")
def api_media(job_id: str, filename: str) -> FileResponse:
    """Whitelisted job artifact serving (never exposes job.json/history)."""
    if not pipeline._JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="Not found")
    if "/" in filename or "\\" in filename or filename.startswith("."):
        raise HTTPException(status_code=404, detail="Not found")
    suffix = Path(filename).suffix.lower()
    if suffix not in _MEDIA_EXTS:
        raise HTTPException(status_code=404, detail="Not found")
    path = (config.TEMP_DIR / job_id / filename).resolve()
    try:
        path.relative_to(config.TEMP_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)


app.mount("/samples-media", StaticFiles(directory=str(config.SAMPLES_DIR)), name="samples-media")
app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")


@app.exception_handler(404)
async def _not_found(_request, exc):
    return JSONResponse(status_code=404, content={"detail": getattr(exc, "detail", "Not found")})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("AUTOAVSR_PORT", "8000"))
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port)
