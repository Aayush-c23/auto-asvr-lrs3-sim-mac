"""FFmpeg / ffprobe helpers: normalization, audio extraction, strict audio stripping."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from backend import config

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=_NO_WINDOW,
    )


def probe(path: str | Path) -> Dict[str, Any]:
    """Return ffprobe metadata: duration, fps, size, stream counts."""
    p = Path(path)
    if not p.is_file():
        return {"exists": False, "error": "file not found", "audio_streams": 0}
    proc = _run(
        [
            config.FFPROBE,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(p),
        ],
        timeout=60,
    )
    if proc.returncode != 0:
        return {"exists": True, "error": proc.stderr.strip(), "audio_streams": 0}
    try:
        data = json.loads(proc.stdout)
    except Exception as exc:
        return {"exists": True, "error": f"bad ffprobe json: {exc}", "audio_streams": 0}

    streams = data.get("streams", [])
    fmt = data.get("format", {})
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    fps = None
    width = height = None
    if video_streams:
        vs = video_streams[0]
        width = vs.get("width")
        height = vs.get("height")
        rate = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "0/1"
        try:
            num, den = rate.split("/")
            fps = round(float(num) / float(den), 3) if float(den) else None
        except Exception:
            fps = None
    duration = None
    for cand in (fmt.get("duration"), video_streams[0].get("duration") if video_streams else None):
        if cand is not None:
            try:
                duration = round(float(cand), 3)
                break
            except Exception:
                pass
    return {
        "exists": True,
        "duration": duration,
        "fps": fps,
        "width": width,
        "height": height,
        "audio_streams": len(audio_streams),
        "video_streams": len(video_streams),
        "format": fmt.get("format_name"),
        "size_bytes": int(fmt.get("size", 0) or 0),
        "error": None,
    }


def count_audio_streams_strict(path: str | Path) -> Dict[str, Any]:
    """Run the exact ffprobe proof command from the spec on a media file."""
    proc = _run(
        [
            config.FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(path),
        ],
        timeout=60,
    )
    stdout = (proc.stdout or "").strip()
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    return {
        "probe_stdout": stdout,
        "probe_stderr": (proc.stderr or "").strip(),
        "returncode": proc.returncode,
        "audio_streams": len(lines),
    }


def extract_audio(input_path: str | Path, wav_path: str | Path) -> Dict[str, Any]:
    """Extract 16 kHz mono PCM WAV if the input has any audio stream."""
    meta = probe(input_path)
    if not meta.get("exists"):
        return {"has_audio": False, "wav_path": None, "note": "input file missing"}
    if meta.get("audio_streams", 0) == 0:
        return {"has_audio": False, "wav_path": None, "note": "input has no audio stream"}

    wav = Path(wav_path)
    proc = _run(
        [
            config.FFMPEG,
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-threads",
            str(config.ffmpeg_threads()),
            str(wav),
        ],
        timeout=180,
    )
    if proc.returncode != 0 or not wav.is_file():
        return {
            "has_audio": False,
            "wav_path": None,
            "note": f"audio extraction failed: {proc.stderr.strip()[-400:]}",
        }
    return {"has_audio": True, "wav_path": str(wav), "note": ""}


def normalize_and_strip(input_path: str | Path, out_dir: str | Path, fps: int = 25) -> Dict[str, Any]:
    """Phase 1 of the pipeline: normalize to H.264 25fps and create the silent proof file."""
    in_path = Path(input_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta_in = probe(in_path)
    if not meta_in.get("exists"):
        raise RuntimeError(f"Input video not found: {in_path}")
    if meta_in.get("video_streams", 0) == 0:
        raise RuntimeError("Input file has no video stream")

    normalized = out / "normalized.mp4"
    silent = out / "silent.mp4"

    # Normalize: scale to even dimensions, 25 fps, yuv420p H.264, no audio.
    vf = f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"
    proc = _run(
        [
            config.FFMPEG,
            "-y",
            "-i",
            str(in_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            "-an",
            "-threads",
            str(config.ffmpeg_threads()),
            str(normalized),
        ],
        timeout=600,
    )
    if proc.returncode != 0 or not normalized.is_file():
        raise RuntimeError(f"ffmpeg normalization failed: {proc.stderr.strip()[-600:]}")

    # Silent copy with strict -an audio strip.
    proc2 = _run(
        [
            config.FFMPEG,
            "-y",
            "-i",
            str(normalized),
            "-c:v",
            "copy",
            "-an",
            "-threads",
            str(config.ffmpeg_threads()),
            str(silent),
        ],
        timeout=120,
    )
    if proc2.returncode != 0 or not silent.is_file():
        raise RuntimeError(f"ffmpeg silent strip failed: {proc2.stderr.strip()[-600:]}")

    proof = count_audio_streams_strict(silent)
    if proof["audio_streams"] != 0 or proof["probe_stdout"] != "":
        raise RuntimeError(
            f"Audio-strip verification failed: ffprobe reported {proof['audio_streams']} audio streams"
        )

    meta_out = probe(silent)
    return {
        "input_path": str(in_path),
        "normalized_path": str(normalized),
        "silent_path": str(silent),
        "audio_strip": {
            "enforced": True,
            "audio_streams": proof["audio_streams"],
            "probe_stdout": proof["probe_stdout"],
            "probe_stderr": proof["probe_stderr"],
            "probe_command": (
                f'ffprobe -v error -select_streams a -show_entries stream=codec_type '
                f'-of csv=p=0 silent.mp4'
            ),
            "silent_path": str(silent),
        },
        "duration": meta_out.get("duration"),
        "fps": meta_out.get("fps"),
        "width": meta_out.get("width"),
        "height": meta_out.get("height"),
        "input_meta": meta_in,
    }


def make_thumbnail(video_path: str | Path, out_path: str | Path, timestamp: float = 0.0) -> str | None:
    out = Path(out_path)
    proc = _run(
        [
            config.FFMPEG,
            "-y",
            "-ss",
            f"{max(0.0, timestamp):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            "-threads",
            str(config.ffmpeg_threads()),
            str(out),
        ],
        timeout=60,
    )
    if proc.returncode == 0 and out.is_file():
        return str(out)
    return None


def generate_tone_wav(out_path: str | Path, duration: float = 1.2, freq: float = 330.0, sr: int = 16000) -> str:
    """Create a small mono test WAV without extra dependencies (used by fixture/tests)."""
    import math
    import struct
    import wave

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = int(duration * sr)
    frames = bytearray()
    for i in range(n):
        env = min(1.0, i / 800.0, (n - i) / 800.0) if n > 0 else 0
        s = int(0.22 * 32767 * env * math.sin(2 * math.pi * freq * i / sr))
        frames += struct.pack("<h", s)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))
    return str(out)
