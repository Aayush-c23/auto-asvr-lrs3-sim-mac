"""Sequential job pipeline + telemetry + history.

Every heavy ML stage runs in its own short-lived worker subprocess so the OS
reclaims 100% of RAM/VRAM when the stage finishes.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend import config, media_utils, metrics

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.RLock()
_HISTORY_LOCK = threading.RLock()

STAGE_ORDER = ["crop", "asr", "visual_stage1", "visual_stage2", "llm", "tts"]
STEP_DEFS = [
    {"id": "crop", "label": "Face Crop & Normalization"},
    {"id": "visual_stage1", "label": "Visual Speech CTC (Auto-AVSR)"},
    {"id": "visual_stage2", "label": "Sentence Decoding"},
    {"id": "llm", "label": "LLM Homophone Correction"},
    {"id": "tts", "label": "Chatterbox Voice Synthesis"},
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_job_id() -> str:
    return f"job_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def _stage(status: str = "pending", **extra: Any) -> Dict[str, Any]:
    d = {"status": status, "latency_ms": None, "detail": ""}
    d.update(extra)
    return d


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _job_dir(job_id: str) -> Path:
    return config.TEMP_DIR / job_id


def save_job(job: Dict[str, Any]) -> None:
    job["updated_at"] = _now_iso()
    with _JOBS_LOCK:
        _JOBS[job["id"]] = job
        try:
            _atomic_write_json(_job_dir(job["id"]) / "job.json", job)
        except Exception:
            pass


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    if not job_id or not _JOB_ID_RE.match(job_id):
        return None
    with _JOBS_LOCK:
        if job_id in _JOBS:
            return _JOBS[job_id]
    p = _job_dir(job_id) / "job.json"
    if p.is_file():
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
            with _JOBS_LOCK:
                _JOBS[job_id] = job
            return job
        except Exception:
            return None
    return None


def _set_stage(job: Dict[str, Any], name: str, status: Optional[str] = None, **fields: Any) -> None:
    st = job["stages"].setdefault(name, _stage())
    if status is not None:
        st["status"] = status
    for k, v in fields.items():
        st[k] = v
    save_job(job)


def _append_note(job: Dict[str, Any], note: str) -> None:
    if note and note not in job.setdefault("notes", []):
        job["notes"].append(note)


def _run_worker_streaming(
    cmd: List[str],
    env: Dict[str, str],
    job: Dict[str, Any],
    timeout: float,
    cwd: Optional[Path] = None,
) -> Tuple[int, List[str]]:
    """Run a worker subprocess, streaming EVENT lines to job telemetry."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd or config.ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=_NO_WINDOW,
    )
    q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    lines: List[str] = []
    deadline = time.time() + timeout
    timed_out = False
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            timed_out = True
            try:
                proc.kill()
            except Exception:
                pass
            break
        try:
            line = q.get(timeout=min(1.0, remaining))
        except queue.Empty:
            if proc.poll() is not None:
                # Drain whatever is left
                try:
                    while True:
                        line = q.get_nowait()
                        if line is None:
                            break
                        lines.append(line)
                except queue.Empty:
                    pass
                break
            continue
        if line is None:
            break
        lines.append(line)
        if line.startswith("EVENT "):
            try:
                ev = json.loads(line[6:])
                stage = ev.get("stage")
                if stage in job["stages"]:
                    status = ev.get("status")
                    extra = {k: v for k, v in ev.items() if k not in ("stage", "status")}
                    _set_stage(job, stage, status, **extra)
            except Exception:
                pass
    try:
        rc = proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        rc = -1
    if timed_out:
        lines.append(f"TIMEOUT after {timeout:.0f}s")
        return -9, lines
    return rc, lines


def _read_result(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _memory_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"cache_cleared": True}
    try:
        import psutil

        vm = psutil.virtual_memory()
        info.update(
            {
                "ram_used_gb": round(vm.used / (1024 ** 3), 2),
                "ram_total_gb": round(vm.total / (1024 ** 3), 2),
                "ram_percent": vm.percent,
            }
        )
    except Exception:
        pass
    return info


def _safe_ext(filename: str, fallback: str = ".mp4") -> str:
    ext = Path(filename or "").suffix.lower()
    if not re.match(r"^\.[a-z0-9]{1,5}$", ext):
        return fallback
    return ext


def create_job(
    input_path: Path,
    source_name: str,
    source_kind: str,
    voice_source: str = "clone_input",
    ref_audio_path: Optional[Path] = None,
    ref_audio_name: Optional[str] = None,
) -> Dict[str, Any]:
    config.ensure_dirs()
    job_id = _new_job_id()
    jdir = _job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)

    ext = _safe_ext(input_path.name if input_path.name else "input.mp4")
    dest_input = jdir / f"input{ext}"
    if input_path.resolve() != dest_input.resolve():
        shutil.copy2(input_path, dest_input)

    ref_dest = None
    if ref_audio_path is not None and ref_audio_path.is_file():
        ref_ext = _safe_ext(ref_audio_path.name, ".wav")
        ref_dest = jdir / f"ref_upload{ref_ext}"
        if ref_audio_path.resolve() != ref_dest.resolve():
            shutil.copy2(ref_audio_path, ref_dest)

    job: Dict[str, Any] = {
        "id": job_id,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "started_at": None,
        "finished_at": None,
        "status": "queued",
        "fixture": False,
        "hw_mode": config.DEVICE_MODE,
        "source": {
            "kind": source_kind,
            "name": source_name,
            "input_path": str(dest_input),
            "ref_audio_name": ref_audio_name,
        },
        "voice_source": voice_source if voice_source in ("clone_input", "upload_ref", "default") else "clone_input",
        "ref_upload_path": str(ref_dest) if ref_dest else None,
        "stages": {name: _stage("pending") for name in STAGE_ORDER},
        "files": {
            "input": str(dest_input),
            "normalized": None,
            "silent": None,
            "audio": None,
            "mouth_roi": None,
            "face_crop": None,
            "thumbnail": None,
            "input_thumbnail": None,
            "recreated": None,
            "ref_audio": str(ref_dest) if ref_dest else None,
        },
        "audio_strip": {"enforced": False, "audio_streams": None, "probe_stdout": ""},
        "asr": {"has_audio": None, "text": "", "note": "", "status": "pending"},
        "blocks": {
            "block1": {"status": "pending", "phonemes": [], "phoneme_string": "", "frame_count": 0,
                       "processed_frames": 0, "confidence": None},
            "block2": {"status": "pending", "sentence": "", "mode": "", "note": ""},
            "block3": {"status": "pending", "sentence": "", "changes": [], "backend": "", "note": ""},
        },
        "llm_detail": {},
        "tts": {"status": "pending"},
        "evaluation": {},
        "timings": {"total_ms": None, "stages_ms": {}, "started_epoch": None},
        "memory": {},
        "notes": [],
        "error": None,
        "media_info": {},
    }
    save_job(job)
    return job


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------


def run_job(job_id: str) -> None:
    job = get_job(job_id)
    if job is None:
        return
    if job.get("fixture"):
        return
    env = config.worker_env()
    jdir = _job_dir(job_id)
    started_epoch = time.time()
    job_started = time.perf_counter()
    job["status"] = "running"
    job["started_at"] = _now_iso()
    job["timings"]["started_epoch"] = started_epoch
    save_job(job)

    input_path = Path(job["source"]["input_path"])
    timings: Dict[str, float] = {}

    try:
        # ---------------- STEP 1: normalize + strip + crop ----------------
        _set_stage(job, "crop", "running")
        t0 = time.perf_counter()
        try:
            norm = media_utils.normalize_and_strip(input_path, jdir)
            job["files"]["normalized"] = norm["normalized_path"]
            job["files"]["silent"] = norm["silent_path"]
            job["audio_strip"] = norm["audio_strip"]
            job["media_info"] = {
                "duration": norm.get("duration"),
                "fps": norm.get("fps"),
                "width": norm.get("width"),
                "height": norm.get("height"),
                "input_has_audio": bool(norm.get("input_meta", {}).get("audio_streams", 0)),
            }
            job["files"]["input_thumbnail"] = media_utils.make_thumbnail(
                norm["normalized_path"], jdir / "input_thumb.jpg", 0.0
            )

            audio_info = media_utils.extract_audio(input_path, jdir / "audio.wav")
            if audio_info.get("has_audio") and audio_info.get("wav_path"):
                job["files"]["audio"] = audio_info["wav_path"]
            else:
                job["asr"] = {
                    "has_audio": False,
                    "text": "",
                    "note": audio_info.get("note") or "Silent video — no audio track to compare",
                    "status": "done",
                }

            crop_result_path = jdir / "crop_result.json"
            rc, lines = _run_worker_streaming(
                [
                    str(config.MAIN_PYTHON),
                    str(config.WORKERS_DIR / "crop_worker.py"),
                    "--input",
                    norm["silent_path"],
                    "--out-dir",
                    str(jdir),
                    "--output",
                    str(crop_result_path),
                ],
                env,
                job,
                timeout=600,
            )
            crop_res = _read_result(crop_result_path) or {}
            if crop_res.get("status") == "ok":
                job["files"]["mouth_roi"] = crop_res.get("mouth_roi_path")
                job["files"]["face_crop"] = crop_res.get("face_crop_path")
                job["files"]["thumbnail"] = crop_res.get("thumbnail_path")
                latency = round((time.perf_counter() - t0) * 1000, 1)
                timings["crop_ms"] = latency
                _set_stage(
                    job,
                    "crop",
                    "done",
                    latency_ms=latency,
                    detail=(
                        f"{crop_res.get('frames', 0)} frames · face detected in "
                        f"{crop_res.get('face_detected_frames', 0)} · {crop_res.get('face_detector', '')}"
                    ),
                    face_detector=crop_res.get("face_detector"),
                    frames=crop_res.get("frames"),
                    face_detected_frames=crop_res.get("face_detected_frames"),
                )
            else:
                latency = round((time.perf_counter() - t0) * 1000, 1)
                timings["crop_ms"] = latency
                _set_stage(
                    job,
                    "crop",
                    "error",
                    latency_ms=latency,
                    detail=crop_res.get("error") or "; ".join(lines[-3:]),
                )
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 1)
            timings["crop_ms"] = latency
            _set_stage(job, "crop", "error", latency_ms=latency, detail=f"{type(exc).__name__}: {exc}")
            _append_note(job, f"Normalization/crop failed: {exc}")

        # ---------------- Ground-truth ASR (auxiliary stage, audio.wav only) ----------------
        if job.get("files", {}).get("audio"):
            _set_stage(job, "asr", "running")
            asr_out = jdir / "asr_result.json"
            t_asr = time.perf_counter()
            asr_rc, _ = _run_worker_streaming(
                [
                    str(config.MAIN_PYTHON),
                    str(config.WORKERS_DIR / "asr_worker.py"),
                    "--audio",
                    job["files"]["audio"],
                    "--output",
                    str(asr_out),
                ],
                env,
                job,
                timeout=600,
            )
            asr_res = _read_result(asr_out) or {}
            asr_latency = round((time.perf_counter() - t_asr) * 1000, 1)
            timings["asr_ms"] = asr_latency
            if asr_res:
                job["asr"] = {
                    "has_audio": bool(asr_res.get("has_audio", True)),
                    "text": asr_res.get("text", ""),
                    "model": asr_res.get("model"),
                    "device": asr_res.get("device"),
                    "compute_type": asr_res.get("compute_type"),
                    "note": asr_res.get("note", ""),
                    "status": asr_res.get("status", "ok"),
                }
                if asr_res.get("status") not in ("ok",):
                    job["asr"]["error"] = asr_res.get("error")
                    _set_stage(job, "asr", asr_res.get("status", "error"), latency_ms=asr_latency,
                               detail=asr_res.get("error") or asr_res.get("manual_hint", ""))
                    _append_note(job, f"ASR stage: {asr_res.get('status')} — {asr_res.get('manual_hint', '')}".strip())
                elif not asr_res.get("has_audio"):
                    _set_stage(job, "asr", "done", latency_ms=asr_latency, detail=asr_res.get("note", "silent"))
                else:
                    _set_stage(
                        job,
                        "asr",
                        "done",
                        latency_ms=asr_latency,
                        detail=f"faster-whisper {asr_res.get('model')} · {asr_latency} ms",
                    )
            else:
                _set_stage(job, "asr", "error", latency_ms=asr_latency,
                           detail=f"asr_worker produced no result (rc={asr_rc})")
        else:
            _set_stage(job, "asr", "done", latency_ms=0, detail="No audio track — comparison skipped")

        # ---------------- STEP 2 & 3: Auto-AVSR visual CTC + sentence decoding ----------------
        silent_path = job.get("files", {}).get("silent")
        llm_context_path = None

        if not silent_path or not Path(silent_path).is_file():
            _set_stage(job, "visual_stage1", "skipped", detail="Silent video unavailable")
            _set_stage(job, "visual_stage2", "skipped", detail="Silent video unavailable")
            job["blocks"]["block1"]["status"] = "skipped"
            job["blocks"]["block2"]["status"] = "skipped"
        else:
            lip_out = jdir / "lipread_result.json"
            _set_stage(job, "visual_stage1", "running")
            t_lip = time.perf_counter()
            rc, lines = _run_worker_streaming(
                [
                    str(config.MAIN_PYTHON),
                    str(config.WORKERS_DIR / "lipread_worker.py"),
                    "--input",
                    silent_path,
                    "--output",
                    str(lip_out),
                ],
                env,
                job,
                timeout=600,
            )
            lip_res = _read_result(lip_out) or {}
            lip_latency = round((time.perf_counter() - t_lip) * 1000, 1)
            timings["visual_total_ms"] = lip_latency
            status = lip_res.get("status")

            if status == "ok":
                text = lip_res.get("text", "")
                phonemes = lip_res.get("phonemes", [])
                confidence = lip_res.get("confidence") or 0.0
                l1 = lip_res.get("stage1_latency_ms") or lip_latency
                l2 = lip_res.get("stage2_latency_ms") or 0
                timings["visual_stage1_ms"] = l1
                timings["visual_stage2_ms"] = l2
                job["blocks"]["block1"] = {
                    "status": "done",
                    "phonemes": phonemes,
                    "phoneme_string": lip_res.get("phoneme_string", ""),
                    "frame_count": lip_res.get("frames", 0),
                    "processed_frames": lip_res.get("processed_frames", 0),
                    "ctc_steps": lip_res.get("ctc_steps", 0),
                    "confidence": confidence,
                    "model_version": "AUTO-AVSR",
                    "engine_label": lip_res.get("engine_label", "AUTO-AVSR INT8"),
                    "weights_path": lip_res.get("model_path"),
                }
                b2_note = lip_res.get("note") or "Auto-AVSR LRS3 visual-only CTC (int8 ONNX, greedy decode)."
                nbest = lip_res.get("nbest", []) or []
                low_conf = lip_res.get("low_confidence_words", []) or []
                job["blocks"]["block2"] = {
                    "status": "done",
                    "sentence": text,
                    "mode": "auto_avsr_visual_ctc" if text else "none",
                    "note": b2_note,
                    "alternatives": nbest,
                    "low_confidence_words": low_conf,
                }
                try:
                    ctx_payload = {
                        "raw_tokens": lip_res.get("raw_tokens", []) or [],
                        "nbest": nbest,
                        "low_confidence_words": low_conf,
                    }
                    if ctx_payload["raw_tokens"] or ctx_payload["nbest"] or ctx_payload["low_confidence_words"]:
                        ctx_path = jdir / "llm_context.json"
                        ctx_path.write_text(json.dumps(ctx_payload, ensure_ascii=False), encoding="utf-8")
                        llm_context_path = str(ctx_path)
                except Exception:
                    llm_context_path = None
                job["visual_detail"] = {
                    "version": "auto_avsr",
                    "engine": lip_res.get("engine", "auto_avsr_lrs3_visual_int8_onnx"),
                    "engine_label": lip_res.get("engine_label", "AUTO-AVSR INT8"),
                    "device": lip_res.get("device", "cpu"),
                    "device_type": lip_res.get("device", "cpu"),
                    "weights_path": lip_res.get("model_path"),
                    "stage2_mode": "auto_avsr_visual_ctc",
                }
                _set_stage(
                    job,
                    "visual_stage1",
                    "done",
                    latency_ms=l1,
                    detail=(
                        f"Auto-AVSR visual CTC · {lip_res.get('processed_frames', 0)} frames "
                        f"({lip_res.get('face_detected_frames', 0)} face-detected) · "
                        f"conf {confidence * 100:.1f}%"
                    ),
                )
                _set_stage(
                    job,
                    "visual_stage2",
                    "done",
                    latency_ms=l2,
                    mode="auto_avsr_visual_ctc" if text else "none",
                    detail=(
                        f"Greedy CTC decode · {len(text.split())} words · {l2} ms"
                        if text
                        else b2_note
                    ),
                )
                if lip_res.get("note"):
                    _append_note(job, lip_res.get("note"))
            elif status == "weights_missing":
                expected_path = lip_res.get("expected_path", config.AUTOAVSR_MODEL_REL)
                manual_hint = lip_res.get("manual_hint", "")
                for st in ("visual_stage1", "visual_stage2"):
                    _set_stage(
                        job,
                        st,
                        "weights_missing",
                        latency_ms=0,
                        expected_path=expected_path,
                        manual_hint=manual_hint,
                        detail="Auto-AVSR ONNX assets missing on disk",
                    )
                job["blocks"]["block1"].update({"status": "weights_missing"})
                job["blocks"]["block2"].update({"status": "weights_missing"})
                _append_note(
                    job,
                    f"Auto-AVSR assets missing at {expected_path}. "
                    "Run scripts/download_weights.py or see MANUAL_NEXT_STEPS.md.",
                )
            else:
                err = lip_res.get("error") or "; ".join(lines[-4:]) or f"worker rc={rc}"
                _set_stage(job, "visual_stage1", "error", latency_ms=lip_latency, detail=err)
                _set_stage(job, "visual_stage2", "error", latency_ms=0, detail="Visual CTC did not complete")
                job["blocks"]["block1"]["status"] = "error"
                job["blocks"]["block2"]["status"] = "error"
                _append_note(job, f"Auto-AVSR worker error: {err}")
            del lip_res

        # ---------------- STEP 4: LLM post-processor ----------------
        block2_sentence = (job["blocks"]["block2"].get("sentence") or "").strip()
        phoneme_string = job["blocks"]["block1"].get("phoneme_string", "")
        if not block2_sentence:
            _set_stage(job, "llm", "skipped", latency_ms=0, detail="No visual sentence available")
            job["blocks"]["block3"] = {
                "status": "skipped",
                "sentence": "",
                "changes": [],
                "backend": "none",
                "note": "Block 2 is empty — nothing to refine.",
            }
        else:
            _set_stage(job, "llm", "running")
            llm_out = jdir / "llm_result.json"
            t_llm = time.perf_counter()
            llm_cmd = [
                str(config.MAIN_PYTHON),
                str(config.WORKERS_DIR / "llm_worker.py"),
                "--phonemes",
                phoneme_string,
                "--sentence",
                block2_sentence,
                "--output",
                str(llm_out),
            ]
            if llm_context_path:
                llm_cmd += ["--context", llm_context_path]
            llm_rc, _ = _run_worker_streaming(llm_cmd, env, job, timeout=180)
            llm_res = _read_result(llm_out) or {}
            llm_latency = round((time.perf_counter() - t_llm) * 1000, 1)
            timings["llm_ms"] = llm_latency
            if llm_res:
                refined = llm_res.get("refined") or ""
                job["blocks"]["block3"] = {
                    "status": "done" if refined else "error",
                    "sentence": refined,
                    "changes": llm_res.get("changes", []),
                    "backend": llm_res.get("backend", ""),
                    "note": llm_res.get("note", ""),
                }
                job["llm_detail"] = {
                    "backend": llm_res.get("backend"),
                    "backends_tried": llm_res.get("backends_tried", []),
                    "attempt_notes": llm_res.get("attempt_notes", []),
                    "is_fallback": llm_res.get("is_fallback", False),
                    "manual_hint": llm_res.get("manual_hint", ""),
                }
                detail = llm_res.get("backend", "")
                if llm_res.get("is_fallback"):
                    detail += " · " + (llm_res.get("note") or "")
                    if llm_res.get("manual_hint"):
                        _append_note(job, f"LLM: {llm_res.get('note')} {llm_res.get('manual_hint')}")
                _set_stage(job, "llm", "done" if refined else "error",
                           latency_ms=llm_latency, backend=llm_res.get("backend"), detail=detail)
            else:
                _set_stage(job, "llm", "error", latency_ms=llm_latency,
                           detail=f"llm_worker produced no result (rc={llm_rc})")
                job["blocks"]["block3"] = {
                    "status": "error", "sentence": "", "changes": [], "backend": "none",
                    "note": "LLM worker failed.",
                }

        # ---------------- STEP 5: Chatterbox TTS ----------------
        tts_text = (job["blocks"]["block3"].get("sentence") or block2_sentence or "").strip()
        if os.getenv("SKIP_TTS", "").lower() in ("1", "true", "yes"):
            _set_stage(job, "tts", "skipped", latency_ms=0, detail="Skipped in automated test mode (SKIP_TTS)")
            job["tts"] = {"status": "skipped", "note": "Skipped in automated test mode."}
        elif not tts_text:
            _set_stage(job, "tts", "skipped", latency_ms=0, detail="No sentence to synthesize")
            job["tts"] = {"status": "skipped", "note": "No sentence to synthesize."}
        else:
            tts_res_path = jdir / "tts_result.json"
            recreated = jdir / "recreated.wav"
            voice_source = job.get("voice_source", "clone_input")

            ref_for_tts = None
            ref_note = ""
            if voice_source == "clone_input":
                audio_wav = job.get("files", {}).get("audio")
                if audio_wav and Path(audio_wav).is_file():
                    ref_for_tts = audio_wav
                else:
                    ref_note = "Input video has no audio — falling back to default Chatterbox voice."
            elif voice_source == "upload_ref":
                ref_up = job.get("ref_upload_path")
                if ref_up and Path(ref_up).is_file():
                    ref_for_tts = ref_up
                else:
                    ref_note = "No reference voice uploaded — falling back to default Chatterbox voice."

            tts_status = config.tts_venv_status()
            if not tts_status.get("venv_present"):
                _set_stage(job, "tts", "tts_unavailable", latency_ms=0,
                           expected_package="chatterbox-tts",
                           manual_hint="Run bash scripts/bootstrap_mac.sh (installs Chatterbox in .venv_tts)")
                job["tts"] = {
                    "status": "tts_unavailable",
                    "expected_venv": ".venv_tts",
                    "manual_hint": f"Install chatterbox: {config.TTS_PYTHON_REL} -m pip install -r requirements-tts.txt",
                    "note": ref_note,
                }
                _append_note(job, "TTS unavailable: .venv_tts is missing.")
            else:
                _set_stage(job, "tts", "running")
                t_tts = time.perf_counter()
                tts_env = config.worker_env()
                tts_cmd = [
                    str(config.TTS_PYTHON),
                    str(config.WORKERS_DIR / "tts_worker.py"),
                    "--text",
                    tts_text,
                    "--output",
                    str(recreated),
                    "--result",
                    str(tts_res_path),
                    "--voice-source",
                    voice_source,
                ]
                if ref_for_tts:
                    tts_cmd += ["--ref-audio", str(ref_for_tts)]
                rc, lines = _run_worker_streaming(
                    tts_cmd, tts_env, job, timeout=int(os.getenv("TTS_TIMEOUT", "1800"))
                )
                tts_res = _read_result(tts_res_path) or {}
                tts_latency = round((time.perf_counter() - t_tts) * 1000, 1)
                timings["tts_ms"] = tts_latency
                if tts_res:
                    tts_res["status"] = tts_res.get("status", "ok")
                    job["tts"] = tts_res
                    if tts_res.get("status") == "ok" and recreated.is_file():
                        job["files"]["recreated"] = str(recreated)
                        _set_stage(
                            job,
                            "tts",
                            "done",
                            latency_ms=tts_latency,
                            detail=(
                                f"{tts_res.get('model', 'chatterbox')} · {tts_res.get('sample_rate', 24000)} Hz · "
                                f"{tts_res.get('voice_source_used', 'default_voice')}"
                                + (f" · {tts_res.get('note')}" if tts_res.get("note") else "")
                            ),
                        )
                    else:
                        detail = tts_res.get("error") or tts_res.get("manual_hint") or tts_res.get("note") or "TTS failed"
                        _set_stage(job, "tts", tts_res.get("status", "tts_error"), latency_ms=tts_latency,
                                   detail=detail)
                        if tts_res.get("manual_hint"):
                            _append_note(job, f"TTS: {tts_res.get('manual_hint')}")
                else:
                    _set_stage(job, "tts", "tts_error", latency_ms=tts_latency,
                               detail=f"tts_worker produced no result (rc={rc}): {' '.join(lines[-3:])[:300]}")
                    job["tts"] = {"status": "tts_error", "note": ref_note}
                if ref_note:
                    _append_note(job, ref_note)

        # ---------------- Evaluation + finalize ----------------
        asr = job.get("asr", {})
        has_audio = bool(asr.get("has_audio"))
        hyp_text = job["blocks"]["block3"].get("sentence") or ""
        job["evaluation"] = metrics.evaluate(
            asr.get("text", "") if has_audio else "",
            hyp_text,
            has_audio=has_audio,
        )

        stage_statuses = [st.get("status") for st in job["stages"].values()]
        degraded = any(
            s in ("error", "weights_missing", "tts_unavailable", "tts_error", "asr_unavailable", "asr_error", "skipped")
            for s in stage_statuses
        )
        crop_failed = job["stages"].get("crop", {}).get("status") == "error"
        job["status"] = "error" if crop_failed else ("partial" if degraded else "completed")

        job["timings"]["stages_ms"] = timings
        total_ms = round((time.perf_counter() - job_started) * 1000, 1)
        job["timings"]["total_ms"] = total_ms
        job["memory"] = _memory_info()
        job["finished_at"] = _now_iso()
        save_job(job)
        append_history(job)

    except Exception as exc:  # pragma: no cover - defensive
        job["status"] = "error"
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["traceback"] = traceback.format_exc()[-2000:]
        job["timings"]["stages_ms"] = timings
        job["timings"]["total_ms"] = round((time.perf_counter() - job_started) * 1000, 1)
        job["finished_at"] = _now_iso()
        save_job(job)
        try:
            append_history(job)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def _history_summary(job: Dict[str, Any]) -> Dict[str, Any]:
    b3 = job.get("blocks", {}).get("block3", {})
    b2 = job.get("blocks", {}).get("block2", {})
    ev = job.get("evaluation", {})
    return {
        "id": job["id"],
        "created_at": job.get("created_at"),
        "finished_at": job.get("finished_at"),
        "source_name": job.get("source", {}).get("name"),
        "source_kind": job.get("source", {}).get("kind"),
        "status": job.get("status"),
        "fixture": bool(job.get("fixture")),
        "hw_mode": job.get("hw_mode"),
        "sentence": b3.get("sentence") or b2.get("sentence") or "",
        "wer_pct": ev.get("wer_pct"),
        "match_status": ev.get("match_status"),
        "has_thumbnail": bool(job.get("files", {}).get("thumbnail") or job.get("files", {}).get("input_thumbnail")),
    }


def load_history() -> List[Dict[str, Any]]:
    config.ensure_dirs()
    with _HISTORY_LOCK:
        if not config.HISTORY_FILE.is_file():
            return []
        try:
            data = json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def append_history(job: Dict[str, Any]) -> None:
    config.ensure_dirs()
    summary = _history_summary(job)
    with _HISTORY_LOCK:
        items = load_history()
        items = [it for it in items if it.get("id") != summary["id"]]
        items.insert(0, summary)
        items = items[:40]
        _atomic_write_json(config.HISTORY_FILE, items)


# ---------------------------------------------------------------------------
# Strictly isolated UI test fixture (never used by /api/process)
# ---------------------------------------------------------------------------


def create_fixture_job(voice_source: str = "clone_input") -> Dict[str, Any]:
    """Create a clearly-labelled synthetic job for frontend layout tests only."""
    config.ensure_dirs()
    job_id = "fixture_" + uuid.uuid4().hex[:10]
    jdir = _job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)

    samples = sorted(p for p in config.SAMPLES_DIR.glob("*") if p.suffix.lower() in (".mp4", ".mov", ".webm"))
    sample = samples[0] if samples else None

    silent = jdir / "silent.mp4"
    mouth = jdir / "mouth_roi.mp4"
    face = jdir / "face_crop.mp4"
    thumb = jdir / "mouth_thumb.jpg"
    audio = jdir / "audio.wav"
    recreated = jdir / "recreated.wav"

    if sample is not None:
        for dest in (silent, mouth, face):
            shutil.copy2(sample, dest)
        media_utils.make_thumbnail(silent, thumb, 0.0)
        info = media_utils.probe(silent)
    else:
        info = {}

    media_utils.generate_tone_wav(audio, duration=1.4, freq=330.0)
    media_utils.generate_tone_wav(recreated, duration=1.6, freq=440.0)

    block2_sentence = "HELLO WORLD THIS IS A LIVE LIP REEDING DEMO"
    block3_sentence = "Hello world, this is a live lip-reading demo."
    ref_text = "hello world this is a live lip reading demo"

    evaluation = metrics.evaluate(ref_text, block3_sentence, has_audio=True)
    now = _now_iso()

    job: Dict[str, Any] = {
        "id": job_id,
        "created_at": now,
        "updated_at": now,
        "started_at": now,
        "finished_at": now,
        "status": "completed",
        "fixture": True,
        "fixture_label": "TEST FIXTURE — synthetic layout preview only, not model inference",
        "hw_mode": config.DEVICE_MODE,
        "source": {
            "kind": "fixture",
            "name": sample.name if sample else "fixture_preview",
            "input_path": str(silent),
            "ref_audio_name": None,
        },
        "voice_source": voice_source if voice_source in ("clone_input", "upload_ref", "default") else "clone_input",
        "ref_upload_path": None,
        "stages": {
            "crop": _stage("done", latency_ms=412.0, detail="Fixture preview · 224x224 face + mouth ROI"),
            "asr": _stage("done", latency_ms=120.0, detail="Fixture preview · faster-whisper tiny.en"),
            "visual_stage1": _stage("done", latency_ms=2380.0,
                                   detail="Fixture preview · Auto-AVSR visual CTC · conf 91.4%"),
            "visual_stage2": _stage("done", latency_ms=48.0, detail="Fixture preview · greedy CTC decode"),
            "llm": _stage("done", latency_ms=64.0, backend="fixture_preview",
                          detail="fixture_preview · rule cleaner"),
            "tts": _stage("done", latency_ms=1830.0, detail="fixture preview · Chatterbox sample"),
        },
        "files": {
            "input": str(silent),
            "normalized": str(silent),
            "silent": str(silent) if sample else None,
            "audio": str(audio),
            "mouth_roi": str(mouth) if sample else None,
            "face_crop": str(face) if sample else None,
            "thumbnail": str(thumb) if thumb.is_file() else None,
            "input_thumbnail": str(thumb) if thumb.is_file() else None,
            "recreated": str(recreated),
            "ref_audio": str(audio),
        },
        "audio_strip": {
            "enforced": True,
            "audio_streams": 0,
            "probe_stdout": "",
            "probe_command": "ffprobe -v error -select_streams a -show_entries stream=codec_type -of csv=p=0 silent.mp4",
            "silent_path": str(silent) if sample else None,
        },
        "asr": {
            "has_audio": True,
            "text": ref_text,
            "model": "fixture_preview",
            "device": "cpu",
            "compute_type": "int8",
            "note": "",
            "status": "done",
        },
        "blocks": {
            "block1": {
                "status": "done",
                "phonemes": [
                    "HH", "EH", "L", "OW", "W", "ER", "L", "D", "DH", "IH", "S",
                    "IH", "Z", "AH", "L", "AY", "V", "L", "IH", "P", "R", "IY",
                    "D", "IH", "NG", "D", "EH", "M", "OW",
                ],
                "phoneme_string": (
                    "HH EH L OW W ER L D DH IH S IH Z AH L AY V L IH P R IY D IH NG D EH M OW"
                ),
                "frame_count": 42,
                "processed_frames": 42,
                "ctc_steps": 42,
                "confidence": 0.914,
                "model_version": "AUTO-AVSR",
                "engine_label": "AUTO-AVSR INT8",
                "weights_path": config.AUTOAVSR_MODEL_REL,
            },
            "block2": {
                "status": "done",
                "sentence": block2_sentence,
                "mode": "auto_avsr_visual_ctc",
                "note": "Fixture preview.",
            },
            "block3": {
                "status": "done",
                "sentence": block3_sentence,
                "changes": [
                    {"op": "replace", "from": "REEDING", "to": "reading", "reason": "Viseme/phoneme match"},
                    {"op": "replace", "from": "HELLO", "to": "Hello", "reason": "Sentence casing"},
                    {"op": "insert", "from": None, "to": "lip-reading", "reason": "Hyphenation"},
                ],
                "backend": "fixture_preview",
                "note": "Fixture preview data.",
            },
        },
        "llm_detail": {"backend": "fixture_preview", "backends_tried": [], "is_fallback": True},
        "visual_detail": {
            "version": "auto_avsr",
            "engine": "auto_avsr_lrs3_visual_int8_onnx",
            "engine_label": "AUTO-AVSR INT8",
            "device": "cpu",
            "device_type": "cpu",
            "weights_path": config.AUTOAVSR_MODEL_REL,
            "stage2_mode": "auto_avsr_visual_ctc",
        },
        "tts": {
            "status": "ok",
            "output_path": str(recreated),
            "model": "fixture_preview",
            "sample_rate": 16000,
            "duration": 1.6,
            "voice_source_used": "fixture_sample",
            "ref_used": False,
            "ref_padded": False,
            "fallback_default_voice": False,
            "note": "Fixture preview tone.",
        },
        "evaluation": evaluation,
        "timings": {
            "total_ms": 4854.0,
            "stages_ms": {"crop_ms": 412.0, "asr_ms": 120.0, "visual_stage1_ms": 2380.0,
                          "visual_stage2_ms": 48.0, "llm_ms": 64.0, "tts_ms": 1830.0},
        },
        "memory": _memory_info(),
        "media_info": {
            "duration": info.get("duration"),
            "fps": info.get("fps", 25),
            "width": info.get("width"),
            "height": info.get("height"),
        },
        "notes": ["TEST FIXTURE — synthetic preview data for UI layout checks only."],
        "error": None,
    }
    job["memory"]["cache_cleared"] = True
    save_job(job)
    append_history(job)
    return job
