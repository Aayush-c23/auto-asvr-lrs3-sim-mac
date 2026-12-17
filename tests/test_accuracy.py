"""Accuracy regression test on the bundled real speech clips.

Runs the full pipeline (normalize -> strip -> crop -> Auto-AVSR ONNX -> Whisper ASR -> LLM)
with TTS skipped, and asserts the WER stays low on clear frontal speech.

Run:
  .venv/bin/python -m pytest tests/test_accuracy.py -v
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, pipeline  # noqa: E402

CLIPS = [
    ("sample_families_challenges.mp4", 15.0),
    ("sample_good_news.mp4", 15.0),
    ("sample_thanksgiving.mp4", 15.0),
]


@pytest.fixture(scope="module", autouse=True)
def _env():
    prev = {k: os.environ.get(k) for k in ("SKIP_TTS",)}
    os.environ["SKIP_TTS"] = "1"
    yield
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.mark.parametrize("filename,max_wer", CLIPS)
def test_pipeline_accuracy_on_real_speech(filename, max_wer):
    if not config.find_autoavsr_assets()["present"]:
        pytest.skip("Auto-AVSR ONNX assets not installed")
    sample = ROOT / "samples" / filename
    assert sample.is_file(), f"missing sample {filename}"
    job = pipeline.create_job(
        input_path=sample,
        source_name=filename,
        source_kind="sample",
        voice_source="default",
    )
    pipeline.run_job(job["id"])
    result = pipeline.get_job(job["id"])
    assert result["status"] in ("completed", "partial"), result.get("notes")
    assert result["stages"]["visual_stage1"]["status"] == "done"
    assert result["stages"]["visual_stage2"]["status"] == "done"

    b1 = result["blocks"]["block1"]
    b2 = result["blocks"]["block2"]
    b3 = result["blocks"]["block3"]
    ev = result["evaluation"]

    assert b1["engine_label"] == "AUTO-AVSR INT8"
    assert len(b1["phonemes"]) >= 15
    assert b1["confidence"] and b1["confidence"] > 0.5
    assert b2["mode"] == "auto_avsr_visual_ctc"
    assert b2["sentence"]
    assert b3["sentence"]
    assert ev["wer_pct"] is not None, "no evaluation produced"
    assert ev["wer_pct"] <= max_wer, f"{filename}: WER {ev['wer_pct']}% above {max_wer}% ({b2['sentence']!r})"
    assert ev["match_status"] in ("PERFECT MATCH", "HIGH ACCURACY")
    assert result["audio_strip"]["enforced"] is True
    assert result["audio_strip"]["audio_streams"] == 0
