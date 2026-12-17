"""Ground-truth ASR worker (faster-whisper) on the extracted audio.wav only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402


def _write(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def _audio_stats(wav_path: Path):
    """Return (duration_sec, rms) using soundfile if present, else wave."""
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            return 0.0, 0.0
        mono = data.mean(axis=1)
        duration = len(mono) / float(sr)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        return duration, rms
    except Exception:
        import wave

        try:
            with wave.open(str(wav_path), "rb") as w:
                sr = w.getframerate()
                n = w.getnframes()
                duration = n / float(sr) if sr else 0.0
                raw = w.readframes(n)
            if not raw:
                return duration, 0.0
            import array

            arr = array.array("h")
            arr.frombytes(raw)
            if not len(arr):
                return duration, 0.0
            rms = (sum((x / 32768.0) ** 2 for x in arr[:: max(1, len(arr) // 16000)]) / max(1, len(arr[:: max(1, len(arr) // 16000)]))) ** 0.5
            return duration, rms
        except Exception:
            return 0.0, 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="extracted audio.wav")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    started = time.perf_counter()
    out_path = Path(args.output)
    audio_path = Path(args.audio)
    if not audio_path.is_file():
        _write(
            out_path,
            {
                "status": "ok",
                "has_audio": False,
                "text": "",
                "note": "Silent video — no audio track to compare",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return 0

    duration, rms = _audio_stats(audio_path)
    if duration < 0.25 or rms < 0.003:
        _write(
            out_path,
            {
                "status": "ok",
                "has_audio": False,
                "text": "",
                "duration": round(duration, 3),
                "rms": round(rms, 5),
                "note": "Silent video — no audio track to compare",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return 0

    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        _write(
            out_path,
            {
                "status": "asr_unavailable",
                "has_audio": True,
                "text": "",
                "error": str(exc),
                "manual_hint": "Install faster-whisper in .venv: .venv/bin/python -m pip install -r requirements-main.txt",
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return 0

    model_name = os.getenv("WHISPER_MODEL", "tiny.en")
    device = "cpu"
    compute_type = "int8"

    def _run(model_nm: str, dev: str, ctype: str):
        model = WhisperModel(
            model_nm,
            device=dev,
            compute_type=ctype,
            cpu_threads=config.cpu_threads(),
        )
        segments, info = model.transcribe(
            str(audio_path),
            language="en",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        return text, info

    try:
        try:
            text, info = _run(model_name, device, compute_type)
        except Exception:
            compute_type = "float32"
            text, info = _run(model_name, device, compute_type)
        result = {
            "status": "ok",
            "has_audio": True,
            "text": text,
            "duration": round(duration, 3),
            "rms": round(rms, 5),
            "model": model_name,
            "device": device,
            "compute_type": compute_type,
            "language": getattr(info, "language", "en"),
            "note": "",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    except Exception as exc:
        result = {
            "status": "asr_error",
            "has_audio": True,
            "text": "",
            "error": f"{type(exc).__name__}: {exc}",
            "model": model_name,
            "device": device,
            "manual_hint": (
                "faster-whisper downloads model weights from Hugging Face on first use. "
                "Pre-download with: .venv/bin/python scripts/download_weights.py --prefetch-whisper"
            ),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    _write(out_path, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
