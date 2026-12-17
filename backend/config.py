"""Central configuration for the macOS Auto-AVSR visual speech studio.

Single device mode: there is no CPU/GPU profile switch and no laptop-only guardrail.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
WORKERS_DIR = BACKEND_DIR / "workers"
FRONTEND_DIR = ROOT / "frontend"
WEIGHTS_DIR = ROOT / "weights"
SAMPLES_DIR = ROOT / "samples"
TEMP_DIR = ROOT / "temp"
HISTORY_FILE = TEMP_DIR / "history.json"

# Single app mode (shown in the UI and stored on jobs).
DEVICE_MODE = "MAC"

# Working sentence-level visual-only engine (Auto-AVSR LRS3 visual, int8 ONNX).
AUTOAVSR_DIR = WEIGHTS_DIR / "autoavsr"
AUTOAVSR_DIR_REL = "weights/autoavsr"
AUTOAVSR_MODEL_FILENAME = "lipread_ctc.int8.onnx"
AUTOAVSR_TOKENS_FILENAME = "tokens.json"
AUTOAVSR_MEANFACE_FILENAME = "20words_mean_face.npy"
AUTOAVSR_MODEL_REL = f"{AUTOAVSR_DIR_REL}/{AUTOAVSR_MODEL_FILENAME}"
AUTOAVSR_REPO_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx"
AUTOAVSR_MEANFACE_URL = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/main/"
    "preparation/detectors/mediapipe/20words_mean_face.npy"
)


def display_path(p: Any) -> str:
    """Portable display path: project-relative POSIX when inside the repo."""
    if p is None:
        return ""
    try:
        path = Path(str(p))
        if path.is_absolute():
            try:
                return path.relative_to(ROOT).as_posix()
            except Exception:
                return path.name
        return str(p).replace("\\", "/")
    except Exception:
        return str(p)


FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
MAIN_PYTHON = Path(sys.executable)


def _tts_python() -> Path:
    if os.name == "nt":
        return ROOT / ".venv_tts" / "Scripts" / "python.exe"
    return ROOT / ".venv_tts" / "bin" / "python"


TTS_PYTHON = _tts_python()
TTS_VENV_DIR = ROOT / ".venv_tts"
TTS_PYTHON_REL = ".venv_tts/Scripts/python.exe" if os.name == "nt" else ".venv_tts/bin/python"
MAIN_VENV_DIR = ROOT / ".venv"


def cpu_threads() -> int:
    try:
        return max(1, int(os.getenv("CPU_THREADS", "4")))
    except ValueError:
        return 4


def ffmpeg_threads() -> int:
    try:
        return max(1, int(os.getenv("FFMPEG_THREADS", "2")))
    except ValueError:
        return 2


def worker_env() -> Dict[str, str]:
    """Environment for short-lived worker subprocesses."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


# ---------------------------------------------------------------------------
# Asset discovery
# ---------------------------------------------------------------------------


def find_autoavsr_assets() -> Dict[str, Any]:
    """Locate the Auto-AVSR LRS3 visual ONNX model + tokens + mean-face reference."""
    explicit = os.getenv("AUTOAVSR_ASSETS_DIR")
    if explicit:
        base = Path(explicit)
        if not base.is_absolute():
            base = ROOT / base
    else:
        base = AUTOAVSR_DIR
    model = base / AUTOAVSR_MODEL_FILENAME
    tokens = base / AUTOAVSR_TOKENS_FILENAME
    meanface = base / AUTOAVSR_MEANFACE_FILENAME
    present = model.is_file() and tokens.is_file() and meanface.is_file()
    return {
        "present": present,
        "dir": base,
        "model": model,
        "tokens": tokens,
        "meanface": meanface,
        "missing": [
            name
            for name, p in (
                (AUTOAVSR_MODEL_FILENAME, model),
                (AUTOAVSR_TOKENS_FILENAME, tokens),
                (AUTOAVSR_MEANFACE_FILENAME, meanface),
            )
            if not p.is_file()
        ],
    }


def tts_venv_status() -> Dict[str, Any]:
    python_exists = TTS_PYTHON.is_file()
    chatterbox_dir = None
    if python_exists:
        if os.name == "nt":
            site = TTS_VENV_DIR / "Lib" / "site-packages"
        else:
            site = TTS_VENV_DIR / "lib"
        if site.is_dir():
            for p in site.glob("**/chatterbox"):
                if p.is_dir():
                    chatterbox_dir = p
                    break
    tts_rel = ".venv_tts/Scripts/python.exe" if os.name == "nt" else ".venv_tts/bin/python"
    return {
        "python_path": tts_rel,
        "venv_present": python_exists,
        "chatterbox_installed": chatterbox_dir is not None,
    }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _ffmpeg_version() -> Optional[str]:
    try:
        proc = subprocess.run(
            [FFMPEG, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        first = proc.stdout.splitlines()[0] if proc.stdout else ""
        return first.strip() or None
    except Exception:
        return None


def _ollama_probe() -> Dict[str, Any]:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        import urllib.request

        with urllib.request.urlopen(f"{host}/api/tags", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            models = [m.get("name") for m in data.get("models", []) if isinstance(m, dict)]
            return {"reachable": True, "host": host, "models": models}
    except Exception:
        return {"reachable": False, "host": host, "models": []}


def llm_config_info() -> Dict[str, Any]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    api_base = os.getenv("LLM_API_BASE", "").strip()
    return {
        "api_configured": bool(api_key and api_base),
        "api_base": api_base or None,
        "api_model": os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
        "ollama_host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
    }


def asset_status() -> Dict[str, Any]:
    tts = tts_venv_status()
    autoavsr = find_autoavsr_assets()
    return {
        "visual_engine": "auto_avsr",
        "auto_avsr": {
            "present": autoavsr["present"],
            "path": display_path(autoavsr["model"]) if autoavsr["present"] else None,
            "expected_path": AUTOAVSR_MODEL_REL,
            "expected_paths": [
                AUTOAVSR_MODEL_REL,
                f"{AUTOAVSR_DIR_REL}/{AUTOAVSR_TOKENS_FILENAME}",
                f"{AUTOAVSR_DIR_REL}/{AUTOAVSR_MEANFACE_FILENAME}",
            ],
            "missing": autoavsr["missing"],
            "download_url": AUTOAVSR_REPO_URL,
            "license": "LRS3 / TED research-only, non-commercial (Auto-AVSR LRS3_V_WER19.1 derivative)",
            "manual_hint": (
                "Download lipread_ctc.int8.onnx + tokens.json from "
                f"{AUTOAVSR_REPO_URL} and 20words_mean_face.npy from the auto_avsr "
                f"repository into {AUTOAVSR_DIR_REL}/, or run scripts/download_weights.py"
            ),
        },
        "tts": {
            **tts,
            "expected_package": "chatterbox-tts",
            "manual_hint": (
                f"Run: {tts['python_path']} -m pip install -r requirements-tts.txt"
            ),
        },
        "ffmpeg": {"path": "ffmpeg (PATH)", "ffprobe": "ffprobe (PATH)", "version": _ffmpeg_version()},
        "faster_whisper": {
            "installed": _module_available("faster_whisper"),
            "model": os.getenv("WHISPER_MODEL", "tiny.en"),
        },
        "mediapipe": {"installed": _module_available("mediapipe")},
        "llm": llm_config_info(),
    }


def ensure_dirs() -> None:
    for p in (WEIGHTS_DIR, AUTOAVSR_DIR, SAMPLES_DIR, TEMP_DIR):
        p.mkdir(parents=True, exist_ok=True)
