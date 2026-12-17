# Auto-AVSR Visual Speech Studio (macOS)

A local web app for English **visual speech recognition (lip-reading)** built on the **Auto-AVSR LRS3 visual-only model** (int8 ONNX), with **Whisper** ground-truth evaluation and **Chatterbox** zero-shot voice cloning.

This is the **single-mode macOS edition**: one device profile, no CPU/GPU switch, no laptop-style guardrails, and no VALLR checkpoint fallback. Model weights download automatically; the frontend is a static no-build SPA served by FastAPI.

## How it works

```
video ──► normalize (25 fps H.264) ──► audio.wav (16 kHz mono, kept for ASR + voice clone)
                                     └► silent.mp4 (ffmpeg -an, ffprobe-verified 0 audio streams)
silent.mp4 ──► crop_worker.py (MediaPipe FaceMesh: mouth_roi.mp4 preview + face_crop.mp4)
silent.mp4 ──► lipread_worker.py (Auto-AVSR LRS3 int8 ONNX, CPU)
                 ├─ Block 1: phoneme stream (CMUdict) + confidence + raw tokens + CTC n-best
                 └─ Block 2: raw visual-CTC sentence
Block 1 + 2 ──► llm_worker.py (Groq / OpenAI-compatible API → Ollama → rule cleaner) ──► Block 3
audio.wav  ──► asr_worker.py (faster-whisper, beam 5) ──► ground-truth WER / CER
Block 3 ──► tts_worker.py (.venv_tts, Chatterbox-Turbo) ──► recreated.wav
```

Every ML stage runs in its own short-lived subprocess; only one job runs at a time.

**Strict visual-only guarantee:** every clip is normalized (`fps=25`, `yuv420p`, H.264, `-an`) and
re-muxed with `-c:v copy -an`; `ffprobe -v error -select_streams a -show_entries
stream=codec_type -of csv=p=0 silent.mp4` must print an empty string (0 audio streams). Only
`silent.mp4` is passed to the face-crop and lip-reading workers. The proof is returned in the API
and shown as the live `AUDIO STRIPPED FOR AUTO-AVSR INFERENCE (0 Audio Streams)` badge.

## Requirements

- macOS 12+ (Apple Silicon recommended; Intel works)
- [Homebrew](https://brew.sh)
- Python 3.11 and FFmpeg (`brew install python@3.11 ffmpeg`)
- Internet for first-time model downloads:
  - Auto-AVSR ONNX assets — ~194 MB
  - faster-whisper `tiny.en` — ~75 MB
  - Chatterbox-Turbo weights — ~3.9 GB (downloaded on the first TTS run)
- Optional: Groq API key for Block 3 LLM correction (works without it using the rule-based cleaner)

All Python pins in `requirements-main.txt` have macOS arm64 wheels (onnxruntime, mediapipe,
numpy, opencv-python, faster-whisper/ctranslate2, rapidfuzz, soundfile, psutil). Chatterbox pins
`torch==2.6.0` / `torchaudio==2.6.0`, which also ship macOS arm64 wheels.

## Quick start (recommended)

```bash
git clone https://github.com/Aayush-c23/auto-asvr-lrs3-sim-mac.git
cd auto-asvr-lrs3-sim-mac
bash scripts/bootstrap_mac.sh
# paste your Groq API key into .env:  LLM_API_KEY=...
./run.sh            # or double-click run.command
```

Open <http://127.0.0.1:8000>.

`scripts/bootstrap_mac.sh` performs:

1. Ensures Homebrew is on PATH, installs FFmpeg and Python 3.11 if missing.
2. Creates `.venv` and installs `requirements-main.txt` (Auto-AVSR ONNX, MediaPipe, faster-whisper, FastAPI).
3. Creates `.venv_tts` and installs `requirements-tts.txt` (Chatterbox `0.1.7` + torch/torchaudio for macOS).
4. Creates `.env` from `.env.example` (if missing).
5. Downloads the Auto-AVSR ONNX assets into `weights/autoavsr/` and caches Whisper `tiny.en`.
6. Runs the test suite (`tests/test_core.py` + `tests/test_accuracy.py`).

## Manual setup (step by step)

```bash
brew install ffmpeg python@3.11

python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-main.txt

python3.11 -m venv .venv_tts
.venv_tts/bin/python -m pip install --upgrade pip
.venv_tts/bin/python -m pip install -r requirements-tts.txt

cp .env.example .env         # then edit .env and paste LLM_API_KEY
.venv/bin/python scripts/download_weights.py --timeout 600 --prefetch-whisper
.venv/bin/python -m pytest tests/test_core.py tests/test_accuracy.py -q
./run.sh
```

If a pip build fails while installing Chatterbox (e.g. `spacy-pkuseg`), install Apple's command
line tools once and retry: `xcode-select --install`.

## `.env` configuration

| Variable | Default | Purpose |
|---|---|---|
| `CPU_THREADS` | `4` | ONNX Runtime / faster-whisper thread count |
| `FFMPEG_THREADS` | `2` | FFmpeg encoder threads |
| `WHISPER_MODEL` | `tiny.en` | faster-whisper ground-truth model |
| `LLM_API_KEY` | *(blank)* | API key for Block 3 (e.g. Groq) |
| `LLM_API_BASE` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Chat model name |
| `OLLAMA_HOST` / `OLLAMA_MODEL` | `http://localhost:11434` / `qwen2.5:3b` | Optional local Ollama fallback |
| `CHATTERBOX_DEVICE` | `cpu` | Chatterbox device; set `mps` to try Apple GPU |
| `AUTOAVSR_ASSETS_DIR` | `weights/autoavsr` | Override Auto-AVSR assets folder |
| `ENABLE_FIXTURE` | `true` | Test-only fixture route guard |
| `AUTOAVSR_PORT` | `8000` | Server port used by `run.sh` |

### Groq / OpenAI-compatible LLM

`.env.example` is preconfigured for Groq. Paste your key after `LLM_API_KEY=` and restart.
To see which models your key can use:

```bash
curl -s -H "Authorization: Bearer $LLM_API_KEY" https://api.groq.com/openai/v1/models | python3 -m json.tool | grep '"id"'
```

Use a model from that list (for example `openai/gpt-oss-120b` or `openai/gpt-oss-20b`).
The worker sends a browser-like `User-Agent` because Groq's edge rejects Python's default UA.
If an LLM call fails, the reason is recorded in `llm_detail.attempt_notes` and the Block 3 note;
the deterministic rule cleaner takes over so a job never fails because of the LLM.

Block 3 is evidence-aware: the visual worker sends CTC beam-search `nbest` alternatives, raw CTC
tokens, and low-confidence words along with the draft sentence. The prompt targets
context-based viseme/homophone fixes (e.g. `I AM EATING HOST` → `I am eating oats.`) with a
minimal-edit guard that rejects rewrites that drift too far from the draft.

## Visual engine: Auto-AVSR LRS3 (int8 ONNX)

- **Model:** Auto-AVSR `LRS3_V_WER19.1` visual-only encoder + CTC head, int8 ONNX export
  (`eschmechel/auto-avsr-lrs3-vsr-int8-onnx`, 194 MB). CPU inference is a few seconds per clip.
- **Preprocessing** (matches `mpc001/auto_avsr preparation/detectors/mediapipe`): 25 fps frames →
  MediaPipe BlazeFace 4 keypoints (right eye, left eye, nose tip, mouth centre) → linear
  interpolation for missed frames → ±6-frame smoothing → `cv2.estimateAffinePartial2D` similarity
  transform onto `20words_mean_face.npy` (256×256) → 96×96 mouth patch centred on the mouth →
  grayscale → centre-crop 88×88 → normalize `(x/255 − 0.421)/0.165`.
- **Input tensor:** float32 `[1, 1, T, 88, 88]`, T ≤ 500 frames (longer clips are chunked with overlap).
- **Output:** `log_probs [T, 5049]` → greedy CTC sentence; CTC prefix-beam search produces the
  `nbest` hypotheses for Block 3; phonemes are derived from recognised words via CMUdict.
- **Missing assets:** the pipeline reports structured `weights_missing` status (no fake output).
  Download with `scripts/download_weights.py` or place the files in `weights/autoavsr/`.

### Accuracy on the bundled clips

| Sample | With Groq LLM | Without LLM key (rule cleaner only) |
|---|---|---|
| `sample_families_challenges.mp4` | 0.0% WER · PERFECT MATCH | 0.0% WER · PERFECT MATCH |
| `sample_good_news.mp4` | 0.0% WER · PERFECT MATCH | 3.7% WER · HIGH ACCURACY |
| `sample_thanksgiving.mp4` | 0.0% WER · PERFECT MATCH | 0.0% WER · PERFECT MATCH |

Accuracy depends heavily on frontal framing, steady ≥25 fps, and minimal head motion.

## Voice cloning with Chatterbox (no guardrails)

- Runs in the isolated `.venv_tts` environment (Python 3.11) so its torch/numpy pins never touch
  the main `.venv`. `chatterbox-tts==0.1.7` pins `torch==2.6.0` / `torchaudio==2.6.0` (macOS arm64 wheels exist).
- There is **no laptop-style guard or Nano fallback**: the worker loads Chatterbox-Turbo directly
  with `ChatterboxTurboTTS.from_pretrained(device=device)`. The first TTS run downloads
  `ResembleAI/chatterbox-turbo` (~3.9 GB) into the Hugging Face cache and can take a while.
- Default device is `cpu`. Try Apple GPU acceleration with `CHATTERBOX_DEVICE=mps` in `.env`
  (if a model op is unsupported on MPS, switch back to `cpu`).
- Reference-clip preparation is still applied for quality: 1.0–5.5 s references are padded/looped
  with short fades to ~6.5 s (Chatterbox expects >5 s refs), >15 s references are trimmed, and
  <1 s / silent references fall back to the default voice. WAV is written with `soundfile.write()`.
- Voice sources: **Clone Clip Speaker** (uses the uploaded clip's audio), **Upload Ref** (separate
  reference clip), or **Default Voice**.
- TTS timeout defaults to 1800 s (`TTS_TIMEOUT` in `.env`).

## Features

- **Strict audio-strip proof** (ffmpeg `-an` + ffprobe 0 streams) shown live in the UI and footer.
- **Mouth ROI preview** via MediaPipe FaceMesh, plus face-crop frames.
- **3-stage decode cards:** phoneme chips + confidence + frame stats, raw visual-CTC sentence,
  LLM-refined sentence with word-level change chips.
- **Ground-truth evaluation:** Whisper transcript vs Block 3 with word diff highlighting, WER/CER,
  match badge; silent inputs report `SILENT INPUT`.
- **Voice recreation A/B panel:** custom Canvas/Web Audio waveform players, voice-source selector,
  WAV download.
- **5-stage telemetry stepper** with per-stage latency, total latency, memory readout.
- **Sample clips + history drawer** (persisted to `temp/history.json`): 3 real speech clips +
  1 silent clip included in `samples/` (see `samples/README.md`). Drop more `.mp4/.mov/.webm`
  clips into `samples/` and they appear automatically.
- **Warm neo-brutalist editorial UI**, static SPA with no build step and no external CDNs.
- **Single mode:** one `MAC` profile; no hardware toggle, no CUDA probe, no thread-cap guardrails.

## Project layout

```
backend/
  config.py           paths, Auto-AVSR asset discovery, single MAC mode
  media_utils.py      FFmpeg normalization / audio extraction / strict audio-strip proof
  metrics.py          WER, CER, word-level diff, Block2→Block3 change list
  pipeline.py         stage orchestrator, worker subprocesses, telemetry, history, fixture
  main.py             FastAPI server, job queue, polling endpoints, static + media serving
  workers/
    crop_worker.py    MediaPipe FaceMesh mouth ROI preview + face crop
    lipread_worker.py Auto-AVSR LRS3 visual CTC (int8 ONNX) + n-best/confidence evidence
    llm_worker.py     Block 3 LLM post-processor (Groq/OpenAI-compatible → Ollama → rule cleaner)
    asr_worker.py     faster-whisper transcription (audio.wav only)
    tts_worker.py     Chatterbox voice cloning (runs in .venv_tts)
frontend/             static warm neo-brutalist SPA (index.html, styles.css, app.js, api.js, waveform.js)
weights/autoavsr/     Auto-AVSR ONNX model + tokens + mean face (gitignored; auto-downloaded)
samples/              bundled Obama speech clips + samples/README.md
scripts/
  bootstrap_mac.sh          one-command macOS setup
  download_weights.py       Auto-AVSR asset downloader + Whisper prefetch (bounded timeouts)
  evaluate_clip.py          single-clip accuracy report through the real workers
  smoke_test.py             end-to-end pipeline smoke test
tests/
  test_core.py              core tests (FFmpeg strip, metrics, workers, API, fixture)
  test_accuracy.py          WER regression tests on the bundled speech clips
  ui_check.py               optional Playwright headless UI check
run.sh / run.command  launchers (http://127.0.0.1:8000)
```

## API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | hardware profile (`MAC`), platform/arch, assets (`auto_avsr`, TTS, FFmpeg, Whisper, LLM) |
| GET | `/api/samples` | list sample clips in `./samples` |
| POST | `/api/process` | multipart (`video` or `sample_id`, optional `ref_voice`, `voice_source`) → `job_id` |
| GET | `/api/jobs/{job_id}` | job state, stages (`crop`, `asr`, `visual_stage1`, `visual_stage2`, `llm`, `tts`), blocks, evaluation |
| GET | `/api/history` | lightweight session history |
| POST | `/api/test/fixture-job` | **isolated test fixture** for UI checks only |

The frontend uses `/?fixture=1` (or `POST /api/test/fixture-job`) for layout tests; the real
`/api/process` pipeline never uses fixture data.

## Tests

```bash
.venv/bin/python -m pytest tests/test_core.py tests/test_accuracy.py -v
```

- `test_core.py` — FFmpeg normalization + strict `-an` proof, silent input, WER/CER/diff metrics,
  MediaPipe crop worker, Auto-AVSR worker on a real clip, LLM prompt/guard + fallback worker,
  TTS worker safety, FastAPI health/frontend/fixture, structured `weights_missing` response.
- `test_accuracy.py` — runs the full pipeline on the 3 real speech clips and asserts WER ≤ 15%
  and `HIGH ACCURACY` / `PERFECT MATCH` (0.0% / 3.7% / 0.0% without an LLM key; 0.0% / 0.0% / 0.0% with Groq).

### Optional headless UI check (Playwright)

```bash
# terminal 1: fast server (voice cloning skipped)
SKIP_TTS=1 .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# terminal 2 (uses any Python with playwright installed)
python3 -m pip install playwright && python3 -m playwright install chromium
AUTOAVSR_UI_BASE=http://127.0.0.1:8000 python3 tests/ui_check.py
```

The check verifies the empty state, fixture layout, 5/5 stepper, mobile 390 px overflow = 0,
zero console/page errors, and a live speech sample job (WER badge ≤ 15%). Screenshots are written
to `temp/`.

## Sample clips & license

The bundled clips in `samples/` are public-domain White House Weekly Address segments from
Wikimedia Commons — see `samples/README.md` for sources, segments, and attribution. Drop your own
frontal clips into `samples/` to add one-click demo buttons.

The Auto-AVSR model is derived from `LRS3_V_WER19.1` (Ma et al., Auto-AVSR, ICASSP 2023) and
inherits the LRS3/TED dataset terms: **research and non-commercial use only**.

## Troubleshooting

- **`weights_missing` in Block 1/2:** run `.venv/bin/python scripts/download_weights.py --timeout 600`.
  If Hugging Face is blocked, download the three files manually (see `MANUAL_NEXT_STEPS.md`).
- **Groq errors / Block 3 says "LLM failed":** check `llm_detail.attempt_notes` in the job JSON.
  Common causes: wrong key (HTTP 401), unknown model (HTTP 404 — run the `/models` curl above),
  or rate limit (HTTP 429). The rule cleaner still produces a sentence.
- **First voice-cloning run is slow or uses lots of memory:** Chatterbox downloads ~3.9 GB the
  first time. Watch the TTS stage in the UI; subsequent runs use the HF cache. Try
  `CHATTERBOX_DEVICE=mps`; if synthesis errors on MPS, revert to `cpu`.
- **Whisper download slow/offline:** run
  `.venv/bin/python scripts/download_weights.py --prefetch-whisper` while online, or set
  `WHISPER_MODEL=tiny.en`.
- **`ffmpeg` not found:** `brew install ffmpeg` and reopen the terminal.
- **Voice cloning says `tts_unavailable`:** `.venv_tts` is missing or broken — re-run
  `bash scripts/bootstrap_mac.sh` or `.venv_tts/bin/python -m pip install -r requirements-tts.txt`.

## Handoff checklist for the Mac

- [ ] `bash scripts/bootstrap_mac.sh` completes and tests pass.
- [ ] `.env` exists with your `LLM_API_KEY` (never commit `.env`).
- [ ] `./run.sh` opens the studio at <http://127.0.0.1:8000>.
- [ ] Run `sample_good_news.mp4` and confirm Block 1/2/3 + WER badge.
- [ ] Run once with voice cloning to download Chatterbox-Turbo weights and confirm `recreated.wav`.
- [ ] (Optional) `SKIP_TTS=1 ...` + `tests/ui_check.py` passes.
