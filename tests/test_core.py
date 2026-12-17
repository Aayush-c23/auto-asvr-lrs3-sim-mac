"""Core automated tests: FFmpeg strip proof, metrics, crop worker, API, UI.

Run:
  .venv/bin/python -m pytest tests/test_core.py -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, media_utils, metrics, pipeline  # noqa: E402

SAMPLE_WITH_AUDIO = ROOT / "samples" / "sample_good_news.mp4"
SAMPLE_SILENT = ROOT / "samples" / "sample_silent.mp4"
SAMPLE_SHORT_SPEECH = ROOT / "samples" / "sample_families_challenges.mp4"


@pytest.fixture(scope="module")
def tmp_video_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("autoavsr_tests")


def test_samples_exist():
    assert SAMPLE_WITH_AUDIO.is_file(), "sample clip missing"
    assert SAMPLE_SILENT.is_file(), "silent sample clip missing"
    assert SAMPLE_SHORT_SPEECH.is_file(), "short speech sample clip missing"


def test_ffmpeg_normalize_and_strict_audio_strip(tmp_video_dir):
    out_dir = tmp_video_dir / "strip"
    result = media_utils.normalize_and_strip(SAMPLE_WITH_AUDIO, out_dir, fps=25)
    silent = Path(result["silent_path"])
    assert silent.is_file()
    assert result["audio_strip"]["enforced"] is True
    assert result["audio_strip"]["audio_streams"] == 0
    assert result["audio_strip"]["probe_stdout"] == ""

    proof = media_utils.count_audio_streams_strict(silent)
    assert proof["audio_streams"] == 0

    meta = media_utils.probe(silent)
    assert meta["audio_streams"] == 0
    assert meta["fps"] == 25.0
    assert meta["width"] % 2 == 0 and meta["height"] % 2 == 0

    # audio extracted separately to 16k mono wav
    audio = media_utils.extract_audio(SAMPLE_WITH_AUDIO, out_dir / "audio.wav")
    assert audio["has_audio"] is True
    with wave.open(audio["wav_path"], "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1


def test_silent_input_has_no_audio(tmp_video_dir):
    out_dir = tmp_video_dir / "silent"
    result = media_utils.normalize_and_strip(SAMPLE_SILENT, out_dir, fps=25)
    assert result["audio_strip"]["audio_streams"] == 0
    assert result["input_meta"]["audio_streams"] == 0
    audio = media_utils.extract_audio(SAMPLE_SILENT, out_dir / "audio.wav")
    assert audio["has_audio"] is False


def test_metrics_wer_cer_and_diffs():
    assert metrics.word_error_rate("hello world", "hello world") == 0.0
    assert metrics.word_error_rate("hello world", "hello word") == pytest.approx(0.5)
    assert metrics.char_error_rate("abc", "abc") == 0.0
    assert metrics.char_error_rate("abcd", "abce") == pytest.approx(0.25)

    diff = metrics.word_diff("please open the door", "please open a door")
    ops = [d["op"] for d in diff]
    assert "replace" in ops
    replaced = [d for d in diff if d["op"] == "replace"][0]
    assert replaced["ref"] == "the" and replaced["hyp"] == "a"

    ev = metrics.evaluate("hello world", "hello world", has_audio=True)
    assert ev["match_status"] == "PERFECT MATCH"
    assert ev["wer_pct"] == 0.0

    ev2 = metrics.evaluate("hello world this is a test", "hello world this is test", has_audio=True)
    assert ev2["match_status"] in ("HIGH ACCURACY", "PARTIAL MATCH")
    assert ev2["wer_pct"] > 0

    silent = metrics.evaluate("", "", has_audio=False)
    assert silent["match_status"] == "SILENT INPUT"

    changes = metrics.diff_changes("HELLO WORLD", "Hello world.")
    assert isinstance(changes, list)


def test_crop_worker_on_short_clip(tmp_video_dir):
    out_dir = tmp_video_dir / "crop"
    norm = media_utils.normalize_and_strip(SAMPLE_WITH_AUDIO, out_dir, fps=25)
    crop_json = out_dir / "crop_result.json"
    proc = subprocess.run(
        [
            str(config.MAIN_PYTHON),
            str(config.WORKERS_DIR / "crop_worker.py"),
            "--input",
            norm["silent_path"],
            "--out-dir",
            str(out_dir),
            "--output",
            str(crop_json),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=config.worker_env(),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert crop_json.is_file()
    res = json.loads(crop_json.read_text(encoding="utf-8"))
    assert res["status"] == "ok"
    assert res["frames"] > 0
    assert Path(res["mouth_roi_path"]).is_file()
    assert Path(res["face_crop_path"]).is_file()
    # MediaPipe should be used; fallback is allowed only if the library is missing
    assert res["face_detector"] in ("mediapipe.face_mesh", "center_crop_fallback")
    assert res["face_detected_frames"] > 0, "expected a detectable face in the real talking-head sample"
    meta_mouth = media_utils.probe(res["mouth_roi_path"])
    assert meta_mouth["fps"] == 25.0
    assert meta_mouth["audio_streams"] == 0


def test_llm_fallback_worker(tmp_video_dir):
    out = tmp_video_dir / "llm_result.json"
    # Hermetic: force every remote/local LLM backend off so this exercises the rule cleaner.
    env = config.worker_env()
    env["LLM_API_KEY"] = ""
    env["LLM_API_BASE"] = ""
    env["OLLAMA_HOST"] = "http://127.0.0.1:9"
    proc = subprocess.run(
        [
            str(config.MAIN_PYTHON),
            str(config.WORKERS_DIR / "llm_worker.py"),
            "--phonemes",
            "HH EH L OW",
            "--sentence",
            "hello i dont know a apple",
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["status"] == "ok"
    assert res["refined"]
    assert res["backend"] == "fallback_rule_cleaner"
    assert "attempt_notes" in res


def test_llm_prompt_evidence_and_minimal_edit_guard():
    if str(config.WORKERS_DIR) not in sys.path:
        sys.path.insert(0, str(config.WORKERS_DIR))
    import llm_worker

    prompt = llm_worker._build_user_prompt(
        "HH OW S T",
        "I AM EATING HOST",
        {
            "nbest": ["I AM EATING OATS", "I AM EATING MOST"],
            "low_confidence_words": [{"word": "HOST", "confidence": 0.55}],
            "raw_tokens": ["▁I", "▁AM", "▁EATING", "▁HOST"],
        },
    )
    assert "DRAFT SENTENCE" in prompt
    assert "I AM EATING OATS" in prompt
    assert "HOST (0.55)" in prompt
    assert "RAW CTC TOKEN STREAM" in prompt

    ok, _ = llm_worker._guard_minimal_edits("I am eating host", "I am eating oats.")
    assert ok
    parsed = llm_worker._normalize_llm_result({"refined": "I am eating oats."}, "I AM EATING HOST")
    assert parsed is not None and parsed[0] == "I am eating oats."

    bad, _reason = llm_worker._guard_minimal_edits(
        "I am eating host",
        "The weather is nice today and we should go outside for a long walk in the park.",
    )
    assert not bad
    assert llm_worker._normalize_llm_result(
        {"refined": "The weather is nice today and we should go outside for a long walk in the park."},
        "I AM EATING HOST",
    ) is None


def test_tts_worker_graceful_short_reference(tmp_video_dir):
    """Runs in .venv_tts. With a sub-1s reference the worker must fall back or
    return a structured status without crashing."""
    if not config.TTS_PYTHON.is_file():
        pytest.skip("TTS venv not present")
    ref = tmp_video_dir / "short_ref.wav"
    media_utils.generate_tone_wav(ref, duration=0.4, freq=300.0)
    out_wav = tmp_video_dir / "recreated.wav"
    res_json = tmp_video_dir / "tts_result.json"
    # Use empty text so this stays fast and never loads model weights
    proc = subprocess.run(
        [
            str(config.TTS_PYTHON),
            str(config.WORKERS_DIR / "tts_worker.py"),
            "--text",
            "",
            "--output",
            str(out_wav),
            "--result",
            str(res_json),
            "--voice-source",
            "clone_input",
            "--ref-audio",
            str(ref),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=config.worker_env(),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads(res_json.read_text(encoding="utf-8"))
    assert res["status"] in ("skipped", "ok", "tts_unavailable", "tts_error")


def test_fastapi_health_frontend_and_fixture():
    os.environ["ENABLE_FIXTURE"] = "true"
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    health = r.json()
    assert health["status"] == "ok"
    assert "hardware" in health and "assets" in health
    assert health["assets"]["ffmpeg"]["version"]
    assert "llm_backends" in health
    assert "auto_avsr" in health["assets"]
    assert health["assets"]["visual_engine"] == "auto_avsr"
    assert health["hardware"]["profile"] == "MAC"

    r = client.get("/")
    assert r.status_code == 200
    assert "Auto-AVSR" in r.text
    assert "Mouth ROI" in r.text
    assert "Audio-Strip" in r.text

    r = client.get("/app.js")
    assert r.status_code == 200
    r = client.get("/styles.css")
    assert r.status_code == 200

    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.json()["samples"]
    assert len(samples) >= 2

    # Isolated fixture route for UI layout tests
    r = client.post("/api/test/fixture-job?voice_source=clone_input")
    assert r.status_code == 200
    body = r.json()
    assert body.get("fixture") is True
    job_id = body["job_id"]
    r = client.get(f"/api/jobs/{job_id}")
    assert r.status_code == 200
    job = r.json()
    assert job["fixture"] is True
    assert job["blocks"]["block3"]["sentence"]
    assert job["audio_strip"]["enforced"] is True
    assert job["fixture_label"].startswith("TEST FIXTURE")
    # public job must not leak absolute local machine paths
    blob = json.dumps(job)
    assert "/Users/" not in blob and "C:\\\\Users" not in blob and "C:/Users" not in blob

    # media route serves whitelisted artifacts only (never job.json/history)
    urls = job.get("media_urls", {})
    assert urls.get("audio", "").startswith(f"/media/{job_id}/")
    assert client.get(urls["audio"]).status_code == 200
    assert client.get(f"/media/{job_id}/job.json").status_code == 404
    assert client.get(f"/media/{job_id}/../history.json").status_code == 404

    # history contains the fixture job
    r = client.get("/api/history")
    assert r.status_code == 200
    assert any(item["id"] == job_id for item in r.json()["history"])

    # missing job returns 404 (not 500)
    r = client.get("/api/jobs/does_not_exist")
    assert r.status_code == 404


def test_api_process_missing_weights_structured():
    """Submit a real job on the silent sample clip and verify structured
    missing-asset responses without crashing. TTS is skipped when the test env
    sets SKIP_TTS=1."""
    from fastapi.testclient import TestClient
    from backend.main import app

    prev_skip = os.environ.get("SKIP_TTS")
    prev_autoavsr = os.environ.get("AUTOAVSR_ASSETS_DIR")
    os.environ["SKIP_TTS"] = "1"
    # Force the missing-assets path so this test never runs heavy inference
    os.environ["AUTOAVSR_ASSETS_DIR"] = str(ROOT / "weights" / "autoavsr" / "__missing_for_test__")
    try:
        client = TestClient(app)
        r = client.post(
            "/api/process",
            data={"sample_id": "sample_silent", "voice_source": "default"},
        )
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        deadline = time.time() + 180
        job = None
        while time.time() < deadline:
            jr = client.get(f"/api/jobs/{job_id}")
            assert jr.status_code == 200
            job = jr.json()
            if job["status"] in ("completed", "partial", "error"):
                break
            time.sleep(0.5)
        assert job is not None
        assert job["status"] in ("completed", "partial"), f"unexpected status: {job.get('status')} {job.get('notes')}"
        # audio-strip proof always enforced on real jobs
        assert job["audio_strip"]["enforced"] is True
        assert job["audio_strip"]["audio_streams"] == 0
        # silent clip -> silent evaluation
        assert job["evaluation"]["match_status"] == "SILENT INPUT"
        # crop stage should succeed even on synthetic clip
        assert job["stages"]["crop"]["status"] == "done"
        # Auto-AVSR without weights must report structured weights_missing
        assert job["stages"]["visual_stage1"]["status"] == "weights_missing"
        assert job["stages"]["visual_stage1"]["expected_path"] == "weights/autoavsr/lipread_ctc.int8.onnx"
        assert "manual_hint" in job["stages"]["visual_stage1"]
        assert job["stages"]["visual_stage2"]["status"] == "weights_missing"
        # public job does not leak machine-specific absolute paths
        blob = json.dumps(job)
        assert "/Users/" not in blob and "C:\\\\Users" not in blob and "C:/Users" not in blob
    finally:
        if prev_skip is None:
            os.environ.pop("SKIP_TTS", None)
        else:
            os.environ["SKIP_TTS"] = prev_skip
        if prev_autoavsr is None:
            os.environ.pop("AUTOAVSR_ASSETS_DIR", None)
        else:
            os.environ["AUTOAVSR_ASSETS_DIR"] = prev_autoavsr


def test_autoavsr_worker_real_clip(tmp_path):
    """The working Auto-AVSR ONNX worker should lip-read a frontal speech sample."""
    if not config.find_autoavsr_assets()["present"]:
        pytest.skip("Auto-AVSR ONNX assets not installed")
    out = tmp_path / "lipread.json"
    proc = subprocess.run(
        [
            str(config.MAIN_PYTHON),
            str(config.WORKERS_DIR / "lipread_worker.py"),
            "--input",
            str(SAMPLE_SHORT_SPEECH),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        env=config.worker_env(),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["status"] == "ok", res
    assert res["face_detected_frames"] > 0
    assert res["text"]
    assert "FAMILIES" in res["text"] or "CHALLENGES" in res["text"]
    assert len(res["phonemes"]) > 10
    assert res["confidence"] > 0.3
    assert isinstance(res.get("nbest"), list)
    assert isinstance(res.get("raw_tokens"), list) and res["raw_tokens"]
    assert isinstance(res.get("word_confidences"), list) and res["word_confidences"]
    assert isinstance(res.get("low_confidence_words"), list)
