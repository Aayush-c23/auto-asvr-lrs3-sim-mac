"""Download the Auto-AVSR LRS3 visual ONNX engine (~194 MB) + tokens + mean face.

Usage (macOS):
  .venv/bin/python scripts/download_weights.py --timeout 600
  .venv/bin/python scripts/download_weights.py --prefetch-whisper

Downloads are bounded by a hard timeout. Any failure is recorded in
MANUAL_NEXT_STEPS.md with the exact manual URLs.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTOAVSR_DIR = ROOT / "weights" / "autoavsr"
AUTOAVSR_REPO = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx"
AUTOAVSR_FILES = [
    {
        "name": "lipread_ctc.int8.onnx",
        "url": f"{AUTOAVSR_REPO}/resolve/main/lipread_ctc.int8.onnx",
        "sha256": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
        "min_size": 100_000_000,
    },
    {
        "name": "tokens.json",
        "url": f"{AUTOAVSR_REPO}/resolve/main/tokens.json",
        "sha256": "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
        "min_size": 10_000,
    },
    {
        "name": "20words_mean_face.npy",
        "url": (
            "https://raw.githubusercontent.com/mpc001/auto_avsr/main/"
            "preparation/detectors/mediapipe/20words_mean_face.npy"
        ),
        "sha256": None,
        "min_size": 500,
    },
]

MANUAL_FILE = ROOT / "MANUAL_NEXT_STEPS.md"
START_MARK = "<!-- AUTO_WEIGHTS_STATUS_START -->"
END_MARK = "<!-- AUTO_WEIGHTS_STATUS_END -->"


def _write_status(success: bool, detail: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if success:
        block = (
            f"{START_MARK}\n"
            f"### Auto-AVSR assets download status — {stamp}\n\n"
            f"- Status: **installed** in `weights/autoavsr/` (lipread_ctc.int8.onnx, tokens.json, "
            f"20words_mean_face.npy).\n"
            f"- License: LRS3 / TED research-only, non-commercial (Auto-AVSR LRS3_V_WER19.1 derivative).\n\n"
            f"{END_MARK}"
        )
    else:
        block = (
            f"{START_MARK}\n"
            f"### Auto-AVSR assets download status — {stamp}\n\n"
            f"- Status: **automatic download did not complete** ({detail}).\n"
            f"- Expected folder: `weights/autoavsr/`\n"
            f"- Required files: `lipread_ctc.int8.onnx`, `tokens.json`, `20words_mean_face.npy`.\n"
            f"- Manual downloads:\n"
            f"  1. {AUTOAVSR_REPO}/resolve/main/lipread_ctc.int8.onnx → `weights/autoavsr/lipread_ctc.int8.onnx`\n"
            f"  2. {AUTOAVSR_REPO}/resolve/main/tokens.json → `weights/autoavsr/tokens.json`\n"
            f"  3. https://raw.githubusercontent.com/mpc001/auto_avsr/main/preparation/detectors/mediapipe/20words_mean_face.npy → `weights/autoavsr/20words_mean_face.npy`\n"
            f"- Or re-run: `.venv/bin/python scripts/download_weights.py --timeout 600`\n"
            f"- Until the files are in place the pipeline reports `weights_missing` (no fake outputs).\n"
            f"- License: LRS3 / TED research-only, non-commercial.\n\n"
            f"{END_MARK}"
        )
    existing = MANUAL_FILE.read_text(encoding="utf-8") if MANUAL_FILE.is_file() else ""
    if START_MARK in existing and END_MARK in existing:
        pre = existing.split(START_MARK)[0]
        post = existing.split(END_MARK, 1)[1]
        MANUAL_FILE.write_text(pre + block + post, encoding="utf-8")
    else:
        MANUAL_FILE.write_text(existing.rstrip() + "\n\n" + block + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_bounded(url: str, dest: Path, timeout: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    started = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "auto-avsr-mac/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp, part.open("wb") as out:
        while True:
            if time.time() - started > timeout:
                raise TimeoutError(f"download exceeded {timeout}s")
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    part.replace(dest)


def download_autoavsr(timeout: int) -> bool:
    """Download the Auto-AVSR visual ONNX assets into weights/autoavsr/."""
    AUTOAVSR_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for spec in AUTOAVSR_FILES:
        dest = AUTOAVSR_DIR / spec["name"]
        ok = False
        if dest.is_file() and dest.stat().st_size >= spec["min_size"]:
            if not spec["sha256"] or _sha256(dest) == spec["sha256"]:
                ok = True
        if not ok:
            print(f"[info] downloading {spec['name']} (timeout {timeout}s) -> {dest}")
            try:
                _download_bounded(spec["url"], dest, timeout)
                if dest.stat().st_size < spec["min_size"]:
                    raise RuntimeError(f"file too small ({dest.stat().st_size} bytes)")
                if spec["sha256"] and _sha256(dest) != spec["sha256"]:
                    dest.unlink(missing_ok=True)
                    raise RuntimeError("sha256 mismatch")
                ok = True
            except Exception as exc:
                dest.unlink(missing_ok=True)
                print(f"[warn] {spec['name']} download failed: {exc}")
                ok = False
        if ok:
            print(f"[ok] {spec['name']}")
        else:
            all_ok = False
    _write_status(all_ok, "see details above" if not all_ok else "")
    return all_ok


def prefetch_whisper(timeout: int = 180) -> bool:
    """Pre-download the faster-whisper model into the Hugging Face cache."""
    model = os.getenv("WHISPER_MODEL", "tiny.en")
    code = (
        "import os; "
        "from faster_whisper import WhisperModel; "
        "WhisperModel(os.getenv('WHISPER_MODEL', 'tiny.en'), device='cpu', compute_type='int8'); "
        "print('WHISPER_OK')"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        ok = proc.returncode == 0 and "WHISPER_OK" in proc.stdout
        print(f"[ok] faster-whisper {model} cached" if ok else f"[warn] whisper prefetch failed: {proc.stderr[-200:]}")
        return ok
    except Exception as exc:
        print(f"[warn] whisper prefetch failed: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=300, help="hard timeout per download attempt (seconds)")
    ap.add_argument("--prefetch-whisper", action="store_true", help="also pre-download the faster-whisper model")
    args = ap.parse_args()

    ok = download_autoavsr(args.timeout)
    print(
        "[info] Chatterbox-Turbo weights (~3.9 GB) download from Hugging Face on the first TTS run."
    )
    print("[info] faster-whisper models download from Hugging Face on first use.")
    if args.prefetch_whisper:
        prefetch_whisper(min(args.timeout, 240))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
