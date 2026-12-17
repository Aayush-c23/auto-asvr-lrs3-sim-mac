"""Chatterbox zero-shot voice-cloning worker.

Runs inside the isolated `.venv_tts` environment (Python 3.11) so its
numpy/torch/torchaudio pins never conflict with the main `.venv`.

Single mode: Chatterbox-Turbo on CPU (default on macOS) or MPS when
CHATTERBOX_DEVICE=mps. No laptop-style guardrails: the first run downloads the
Chatterbox-Turbo weights from Hugging Face (~3.9 GB).

Writes WAV output with soundfile.write() (avoids torchcodec/FFmpeg backend errors).
"""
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

TARGET_REF_SECONDS = 6.5
MIN_REF_SECONDS = 1.0
PAD_BELOW_SECONDS = 5.5
MAX_REF_SECONDS = 15.0


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def _prepare_reference(ref_path: Path, out_dir: Path):
    """Validate, trim, or pad the reference clip. Returns (path_or_None, info dict)."""
    info = {"input": str(ref_path), "used": False, "padded": False, "trimmed": False, "note": ""}
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(ref_path), dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            info["note"] = "reference clip is empty"
            return None, info
        mono = data.mean(axis=1)
        dur = len(mono) / float(sr)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        info["duration_in"] = round(dur, 3)
        info["rms"] = round(rms, 5)
        if dur < MIN_REF_SECONDS or rms < 0.002:
            info["note"] = "reference clip too short or silent; falling back to default voice"
            return None, info

        if dur > MAX_REF_SECONDS:
            target = min(10.0, MAX_REF_SECONDS - 5.0)
            mono = mono[: int(target * sr)].copy()
            fade = min(len(mono), int(0.05 * sr))
            if fade > 0:
                mono[:fade] *= np.linspace(0.0, 1.0, fade, dtype="float32")
                mono[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")
            info["trimmed"] = True
            info["duration_out"] = round(len(mono) / float(sr), 3)
            out = out_dir / "ref_prepared.wav"
            sf.write(str(out), mono, sr, subtype="PCM_16")
            info["used"] = True
            return out, info

        if dur < PAD_BELOW_SECONDS:
            target_len = int(TARGET_REF_SECONDS * sr)
            gap_len = int(0.08 * sr)
            gap = np.zeros(gap_len, dtype="float32")
            pieces = []
            total = 0
            while total < target_len:
                pieces.append(mono)
                total += len(mono)
                if total < target_len:
                    pieces.append(gap)
                    total += gap_len
            joined = np.concatenate(pieces)[:target_len].copy()
            fade = min(len(joined), int(0.04 * sr))
            if fade > 0:
                joined[:fade] *= np.linspace(0.0, 1.0, fade, dtype="float32")
                joined[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")
            info["padded"] = True
            info["duration_out"] = round(len(joined) / float(sr), 3)
            info["note"] = f"reference clip padded from {dur:.2f}s to {len(joined) / sr:.2f}s"
            out = out_dir / "ref_padded.wav"
            sf.write(str(out), joined, sr, subtype="PCM_16")
            info["used"] = True
            return out, info

        info["used"] = True
        info["duration_out"] = round(dur, 3)
        return ref_path, info
    except Exception as exc:
        info["note"] = f"reference inspection failed: {exc}"
        return None, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--output", required=True, help="recreated.wav path")
    ap.add_argument("--result", default=None, help="result JSON path")
    ap.add_argument("--voice-source", default="clone_input", choices=["clone_input", "upload_ref", "default"])
    ap.add_argument("--ref-audio", default=None)
    args = ap.parse_args()

    started = time.perf_counter()
    output_path = Path(args.output)
    result_path = Path(args.result) if args.result else output_path.with_suffix(".json")
    text = (args.text or "").strip()
    device = (os.getenv("CHATTERBOX_DEVICE", "cpu") or "cpu").strip()

    base_result = {
        "status": "ok",
        "output_path": str(output_path),
        "voice_source_requested": args.voice_source,
        "device": device,
    }

    if not text:
        base_result.update({"status": "skipped", "note": "No text to synthesize."})
        base_result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        _write_result(result_path, base_result)
        return 0

    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore
    except Exception as exc:
        base_result.update(
            {
                "status": "tts_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "expected_package": "chatterbox-tts",
                "expected_venv": ".venv_tts",
                "manual_hint": (
                    f"Install chatterbox in the isolated TTS venv: {config.TTS_PYTHON_REL} -m pip install -r requirements-tts.txt"
                ),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
        _write_result(result_path, base_result)
        return 0

    # Reference selection + short-clip guardrail
    ref_used = None
    ref_info: dict = {"used": False, "note": ""}
    if args.voice_source in ("clone_input", "upload_ref") and args.ref_audio:
        ref_path = Path(args.ref_audio)
        if ref_path.is_file():
            ref_used, ref_info = _prepare_reference(ref_path, output_path.parent)
        else:
            ref_info["note"] = "reference audio path not found; using default voice"

    model_label = "chatterbox-turbo"
    try:
        import soundfile as sf

        model = ChatterboxTurboTTS.from_pretrained(device=device)

        gen_kwargs = {}
        if ref_used is not None:
            gen_kwargs["audio_prompt_path"] = str(ref_used)
        try:
            wav = model.generate(text, **gen_kwargs)
        except TypeError:
            if gen_kwargs:
                wav = model.generate(text)
                ref_info["note"] = (ref_info.get("note") or "") + " audio_prompt_path unsupported; default voice used"
            else:
                raise

        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().float().numpy()
        try:
            import numpy as np

            arr = np.asarray(wav, dtype="float32").squeeze()
        except Exception:
            arr = wav
        sr = int(getattr(model, "sr", 24000) or 24000)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), arr, sr, subtype="PCM_16")

        duration = float(len(arr)) / float(sr) if hasattr(arr, "__len__") else 0.0
        base_result.update(
            {
                "status": "ok",
                "output_path": str(output_path),
                "model": model_label,
                "sample_rate": sr,
                "duration": round(duration, 3),
                "voice_source_used": "cloned_reference" if ref_used is not None else "default_voice",
                "ref_used": bool(ref_used is not None),
                "ref_padded": bool(ref_info.get("padded")),
                "fallback_default_voice": bool(args.voice_source != "default" and ref_used is None),
                "ref_info": ref_info,
                "note": ref_info.get("note", ""),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
    except Exception as exc:
        base_result.update(
            {
                "status": "tts_error",
                "error": f"{type(exc).__name__}: {exc}",
                "model": model_label,
                "expected_package": "chatterbox-tts",
                "manual_hint": (
                    "Chatterbox downloads weights from Hugging Face on first run (~3.9 GB). Ensure this Mac "
                    "has internet access and that chatterbox-tts is installed in .venv_tts."
                ),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
    _write_result(result_path, base_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
