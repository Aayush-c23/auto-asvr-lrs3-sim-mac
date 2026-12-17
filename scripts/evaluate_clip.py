"""Measure one clip through the real workers (no TTS) and print a compact report.

Usage:
  .venv/bin/python scripts/evaluate_clip.py --video path/to/clip.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, media_utils, metrics  # noqa: E402


def _run(cmd, env=None, timeout=900):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        print(proc.stdout[-1200:])
        print(proc.stderr[-1200:])
        raise RuntimeError(f"worker failed: {cmd[1]} rc={proc.returncode}")
    return proc


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--start", type=float, default=None, help="optional trim start seconds")
    ap.add_argument("--duration", type=float, default=None, help="optional trim duration seconds")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    stem = video.stem if args.start is None else f"{video.stem}_{int(args.start)}"
    work = Path(args.work_dir) if args.work_dir else config.TEMP_DIR / "eval" / stem
    work.mkdir(parents=True, exist_ok=True)

    source = video
    if args.start is not None or args.duration is not None:
        trimmed = work / "trimmed.mp4"
        cmd = [config.FFMPEG, "-y", "-loglevel", "error"]
        if args.start is not None:
            cmd += ["-ss", str(args.start)]
        cmd += ["-i", str(video)]
        if args.duration is not None:
            cmd += ["-t", str(args.duration)]
        cmd += [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(trimmed),
        ]
        _run(cmd)
        source = trimmed

    t0 = time.perf_counter()
    norm = media_utils.normalize_and_strip(source, work, fps=25)
    audio = media_utils.extract_audio(source, work / "audio.wav")

    env = config.worker_env()
    _run(
        [
            str(config.MAIN_PYTHON),
            str(config.WORKERS_DIR / "crop_worker.py"),
            "--input", norm["silent_path"],
            "--out-dir", str(work),
            "--output", str(work / "crop.json"),
        ],
        env=env,
    )
    crop = _read(work / "crop.json") or {}

    _run(
        [
            str(config.MAIN_PYTHON),
            str(config.WORKERS_DIR / "lipread_worker.py"),
            "--input", norm["silent_path"],
            "--output", str(work / "lipread.json"),
        ],
        env=env,
        timeout=600,
    )
    lip = _read(work / "lipread.json") or {}

    if audio.get("has_audio"):
        _run(
            [
                str(config.MAIN_PYTHON),
                str(config.WORKERS_DIR / "asr_worker.py"),
                "--audio", audio["wav_path"],
                "--output", str(work / "asr.json"),
            ],
            env=env,
        )
    asr = _read(work / "asr.json") or {"has_audio": False, "text": ""}

    phonemes = lip.get("phoneme_string", "")
    sentence2 = lip.get("text", "")
    context_path = None
    ctx_payload = {
        "raw_tokens": lip.get("raw_tokens", []),
        "nbest": lip.get("nbest", []),
        "low_confidence_words": lip.get("low_confidence_words", []),
    }
    if any(ctx_payload.values()):
        ctx_file = work / "llm_context.json"
        ctx_file.write_text(json.dumps(ctx_payload, ensure_ascii=False), encoding="utf-8")
        context_path = ctx_file

    llm = None
    if sentence2:
        llm_cmd = [
            str(config.MAIN_PYTHON),
            str(config.WORKERS_DIR / "llm_worker.py"),
            "--phonemes", phonemes,
            "--sentence", sentence2,
            "--output", str(work / "llm.json"),
        ]
        if context_path is not None:
            llm_cmd += ["--context", str(context_path)]
        _run(llm_cmd, env=env)
        llm = _read(work / "llm.json") or {}
    refined = (llm or {}).get("refined") or sentence2
    ev = metrics.evaluate(asr.get("text", ""), refined, has_audio=bool(asr.get("has_audio")))

    report = {
        "video": str(video),
        "seconds": round(time.perf_counter() - t0, 1),
        "clip_duration": norm.get("duration"),
        "face_detected": f"{lip.get('face_detected_frames', 0)}/{lip.get('frames', crop.get('frames', 0))}",
        "lipread_status": lip.get("status"),
        "phonemes": phonemes,
        "confidence": lip.get("confidence"),
        "low_confidence_words": lip.get("low_confidence_words", []),
        "block2": sentence2,
        "alternatives": lip.get("nbest", []),
        "block3": refined,
        "llm_backend": (llm or {}).get("backend"),
        "whisper": asr.get("text", ""),
        "has_audio": asr.get("has_audio"),
        "wer_pct": ev.get("wer_pct"),
        "cer_pct": ev.get("cer_pct"),
        "match_status": ev.get("match_status"),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
