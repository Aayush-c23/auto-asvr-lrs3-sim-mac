# Handoff Report — macOS edition

## Summary

This repository is a clean, self-contained **macOS handover copy** of the Auto-AVSR lip-reading +
Chatterbox voice-cloning studio. It was rebuilt from the working project into a fresh repository
(`auto-asvr-lrs3-sim-mac`) with a single device mode, no laptop guardrails, no VALLR fallback, and
Mac-native setup scripts. No `.env`, API keys, virtualenvs, weights, or machine-specific paths are
included in the repository.

## What is in the box

- **Visual engine:** Auto-AVSR LRS3 visual-only model (`LRS3_V_WER19.1`, int8 ONNX, 194 MB) with
  auto_avsr's exact preprocessing (MediaPipe BlazeFace 4 keypoints → interpolation → ±6-frame
  smoothing → similarity transform to mean face → 96→88 mouth crop → grayscale). Runs on CPU via
  `onnxruntime`.
- **Pipeline:** normalize/strip (25 fps H.264 + ffprobe 0-audio-stream proof) → MediaPipe mouth ROI
  preview/face crop → Auto-AVSR visual CTC (greedy sentence + beam n-best + raw tokens + word
  confidences) → Block 3 LLM correction (Groq/OpenAI-compatible API → Ollama → rule cleaner) →
  Chatterbox voice cloning. Whisper (`faster-whisper`, beam 5) provides ground-truth WER/CER.
- **Single mode:** `MAC` profile everywhere. The CPU/GPU hardware toggle, CUDA probing, thread-cap
  guardrails, TTS Nano guard, and VALLR fallback were removed. `hw_mode` is simply `MAC`.
- **Voice cloning without guardrails:** `tts_worker.py` loads Chatterbox-Turbo directly
  (`ChatterboxTurboTTS.from_pretrained(device=device)`), device `cpu` by default or `mps` via
  `CHATTERBOX_DEVICE`. Reference padding/trim logic stays (it makes Chatterbox accept short refs).
- **UI:** rebuilt copy of the warm neo-brutalist editorial SPA with Auto-AVSR branding, a static
  macOS platform tag instead of the hardware switch, and renamed stages (`visual_stage1`,
  `visual_stage2`, `visual_detail`). All 11 interactive features preserved (record/upload, ref
  voice, sample clips, mouth ROI, telemetry stepper, 3 decode cards, evaluation, A/B waveform
  players, voice-source selector, history drawer, fixture route).
- **Samples:** the 4 Obama clips are included in `samples/` (`sample_families_challenges.mp4`,
  `sample_good_news.mp4`, `sample_thanksgiving.mp4`, `sample_silent.mp4`) with source/attribution
  in `samples/README.md`.
- **Mac scripts:** `scripts/bootstrap_mac.sh` (Homebrew ffmpeg + python@3.11 checks, creates
  `.venv` and `.venv_tts`, installs pinned requirements, creates `.env`, downloads Auto-AVSR
  assets, caches Whisper, runs tests), `run.sh` (Mac launcher, opens the browser), `run.command`
  (double-click), `scripts/download_weights.py` (bounded Auto-AVSR downloader + checksums + manual
  status block), `scripts/evaluate_clip.py`, `scripts/smoke_test.py`.

## macOS dependency notes

- `requirements-main.txt` drops torch/transformers/gdown (no VALLR fallback) and pins packages
  verified to have macOS arm64 wheels on PyPI: `onnxruntime==1.32.0`, `mediapipe==0.10.21`,
  `numpy==1.26.4`, `opencv-python==4.10.0.84`, `faster-whisper==1.1.1`, `rapidfuzz==3.10.0`,
  `soundfile==0.12.1`, `psutil==6.0.0`, FastAPI/uvicorn stack, pytest/httpx.
- `requirements-tts.txt` pins `chatterbox-tts==0.1.7` (requires torch 2.6.0 / torchaudio 2.6.0,
  both with macOS arm64 wheels), `soundfile`, `numpy<2`.
- `.gitattributes` forces LF for shell scripts; shell scripts will be committed with the
  executable bit set.
- `.env` and `.env.local` are gitignored; `.env.example` contains blank `LLM_API_KEY` plus Groq
  defaults (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b`).

## Verification performed before handover

| Check | Result |
|---|---|
| Python compile of all backend/worker/script files | OK |
| Shell syntax check (`bash -n`) on `run.sh`, `run.command`, `scripts/bootstrap_mac.sh` | OK |
| `pytest tests/test_core.py tests/test_accuracy.py` | **13 passed, 1 skipped** (TTS test skips without `.venv_tts` on the verification host; bootstrap creates it on Mac) |
| Accuracy on bundled clips (no LLM key, rule cleaner) | `sample_families_challenges` 0.0% PERFECT, `sample_good_news` 3.7% HIGH ACCURACY, `sample_thanksgiving` 0.0% PERFECT |
| Accuracy on `sample_good_news.mp4` with live Groq `openai/gpt-oss-120b` via `scripts/evaluate_clip.py` | **0.0% WER · PERFECT MATCH**, `llm_backend: openai_compatible_api`, n-best included the missing "AND I HAVE", low-confidence words flagged |
| Playwright UI check (`tests/ui_check.py` against a fresh server, `SKIP_TTS=1`) | **UI_CHECK_PASSED** — empty + fixture states, 5/5 stepper, 3 decode cards, history drawer, live silent job, live speech job 3.7% WER / HIGH ACCURACY, 0 console/page errors, **0 px mobile overflow at 390 px** |
| API health (`/api/health`) | `profile: MAC`, `visual_engine: auto_avsr`, `auto_avsr.present: true`, LLM backend info, platform/arch fields |
| Auto-AVSR downloader (`scripts/download_weights.py`) | Verified existing assets + checksums; manual status block updated in `MANUAL_NEXT_STEPS.md` |
| Secret scan | No API keys / `.env` / `gsk_` patterns in tracked files |

Note: verification ran on the Windows build machine using the existing Python environment; the
code itself is platform-neutral Python/FastAPI/ONNX plus POSIX shell scripts targeted at macOS.
The bootstrap script could not be executed end-to-end on macOS from here — it is written carefully
for bash 3.2 + Homebrew (`/opt/homebrew` shellenv support) and should be run once on the Mac.

## What the Mac owner still needs to do

1. Clone the repo and run `bash scripts/bootstrap_mac.sh`.
2. Paste a Groq (or any OpenAI-compatible) key into `.env` — see `MANUAL_NEXT_STEPS.md` §2.
3. First voice-cloning run downloads Chatterbox-Turbo (~3.9 GB) from Hugging Face; see
   `MANUAL_NEXT_STEPS.md` §3.
4. Optionally try `CHATTERBOX_DEVICE=mps`; revert to `cpu` if any op fails.
5. Keep `.env` local — never commit it.

## Known limits

- Auto-AVSR accuracy drops on side-facing speakers, extreme head motion, and <25 fps recordings.
- The LLM only fixes contextually implausible words (`I AM EATING HOST` → `I am eating oats.`);
  a wrong word that still reads naturally can slip through.
- Auto-AVSR `LRS3_V_WER19.1` is research/non-commercial only (LRS3/TED terms).
- Chatterbox-Turbo on CPU is slower than on a GPU; MPS support depends on the installed torch ops.
