"""End-to-end smoke test on macOS.

Runs one built-in sample clip through the real pipeline in-process and prints
the full 3-block decode, WER evaluation and TTS status.

Usage:
  .venv/bin/python scripts/smoke_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, pipeline  # noqa: E402


def main() -> int:
    samples = sorted(p for p in config.SAMPLES_DIR.glob("*.mp4") if "silent" not in p.stem)
    if not samples:
        samples = sorted(config.SAMPLES_DIR.glob("*.mp4"))
    if not samples:
        print("No sample clips in ./samples — add one first.")
        return 2
    sample = samples[0]
    print(f"[smoke] sample={sample.name}")
    job = pipeline.create_job(
        input_path=sample,
        source_name=sample.name,
        source_kind="sample",
        voice_source="default",
    )
    print(f"[smoke] job_id={job['id']} — running full pipeline (first TTS run downloads Chatterbox weights)…")
    pipeline.run_job(job["id"])
    final = pipeline.get_job(job["id"])
    summary = {
        "status": final.get("status"),
        "stages": {k: v.get("status") for k, v in final.get("stages", {}).items()},
        "block1_phonemes": final.get("blocks", {}).get("block1", {}).get("phoneme_string"),
        "block2_sentence": final.get("blocks", {}).get("block2", {}).get("sentence"),
        "block3_sentence": final.get("blocks", {}).get("block3", {}).get("sentence"),
        "wer_pct": final.get("evaluation", {}).get("wer_pct"),
        "match_status": final.get("evaluation", {}).get("match_status"),
        "tts_status": final.get("tts", {}).get("status"),
        "notes": final.get("notes", []),
        "total_ms": final.get("timings", {}).get("total_ms"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if final.get("status") in ("completed", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
