# Manual next steps (macOS)

Everything the bootstrap script can automate is automated. This checklist covers the items that
need a human (or optional tuning).

<!-- AUTO_WEIGHTS_STATUS_START -->
### Auto-AVSR assets download status — 2026-12-17 13:18 UTC

- Status: **installed** in `weights/autoavsr/` (lipread_ctc.int8.onnx, tokens.json, 20words_mean_face.npy).
- License: LRS3 / TED research-only, non-commercial (Auto-AVSR LRS3_V_WER19.1 derivative).

<!-- AUTO_WEIGHTS_STATUS_END -->

## 1. Auto-AVSR visual assets — automatic

`scripts/bootstrap_mac.sh` (or `.venv/bin/python scripts/download_weights.py --timeout 600`)
downloads the three required files into `weights/autoavsr/`:

| File | Size | SHA-256 |
|---|---|---|
| `lipread_ctc.int8.onnx` | ~194 MB | `da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b` |
| `tokens.json` | 78 KB | `97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c` |
| `20words_mean_face.npy` | 1 KB | *(from `mpc001/auto_avsr`)* |

Manual URLs if the automatic download is blocked:

- https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/lipread_ctc.int8.onnx
- https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json
- https://raw.githubusercontent.com/mpc001/auto_avsr/main/preparation/detectors/mediapipe/20words_mean_face.npy

Save them into `weights/autoavsr/` with the exact filenames — no code changes needed. To use a
different folder, set `AUTOAVSR_ASSETS_DIR=/path/to/folder` in `.env`.
Until the files exist, the pipeline reports a structured `weights_missing` status (never fake output).

License: the Auto-AVSR model inherits LRS3/TED terms — research and non-commercial use only.

## 2. LLM API key (Groq or any OpenAI-compatible endpoint) — manual paste

Block 3 works without a key (deterministic rule cleaner), but semantic homophone/viseme fixes
(e.g. `I AM EATING HOST` → `I am eating oats.`) need a real LLM.

1. Get a key at <https://console.groq.com/keys>.
2. Edit `.env` (created from `.env.example` by the bootstrap / `run.sh`):

   ```
   LLM_API_KEY=gsk_...
   LLM_API_BASE=https://api.groq.com/openai/v1
   LLM_MODEL=openai/gpt-oss-120b
   ```

3. Check which models your key can access:

   ```bash
   curl -s -H "Authorization: Bearer $LLM_API_KEY" https://api.groq.com/openai/v1/models \
     | python3 -m json.tool | grep '"id"'
   ```

   Set `LLM_MODEL` to one from the list (`openai/gpt-oss-20b` is faster; `qwen/qwen3.8-27b` is
   another option).
4. Restart the app. `/api/health` should report `assets.llm.api_configured: true`, and a job's
   Block 3 badge/backend should show `openai_compatible_api`.
5. If a request fails, the reason is stored in `llm_detail.attempt_notes` and shown in the Block 3
   note (e.g. HTTP 401 bad key, HTTP 404 unknown model). The rule cleaner takes over automatically.

Notes:
- The worker sends a browser-style `User-Agent`; Groq/Cloudflare rejects Python's default UA.
- The LLM prompt receives the draft sentence, phoneme stream, CTC beam n-best alternatives, raw
  CTC tokens, and low-confidence words. A minimal-edit guard rejects outputs that change too many
  words relative to the draft.
- `.env` is gitignored — never commit it or paste keys into tracked files.

## 3. Chatterbox voice cloning — runs on macOS, no guardrails

- `.venv_tts` is created by the bootstrap and installs `chatterbox-tts==0.1.7` (which pins
  `torch==2.6.0`, `torchaudio==2.6.0`, `transformers==5.2.0`, `numpy<2`).
- There is no laptop-style guard: the TTS worker calls
  `ChatterboxTurboTTS.from_pretrained(device=device)` directly.
- **First TTS run** downloads `ResembleAI/chatterbox-turbo` (~3.9 GB) from Hugging Face into the
  Hugging Face cache; this can take a while and needs internet. Later runs are offline from cache.
- Device defaults to `cpu`. To try Apple GPU: add `CHATTERBOX_DEVICE=mps` to `.env`. If any op is
  unsupported on MPS and synthesis fails, remove the line to return to `cpu`.
- Synthesis timeout defaults to 1800 s (`TTS_TIMEOUT` in `.env`).
- Optional quick check without loading the model (empty text):
  ```bash
  .venv_tts/bin/python backend/workers/tts_worker.py --text "" --output temp/probe.wav
  ```
  It should return `status: skipped`.
- If the TTS panel says `tts_unavailable`, `.venv_tts` is missing/broken; re-run
  `bash scripts/bootstrap_mac.sh`.

## 4. faster-whisper ground-truth ASR — cached by bootstrap

- The bootstrap runs `scripts/download_weights.py --prefetch-whisper`, caching
  `tiny.en` (`WHISPER_MODEL` in `.env`).
- To prefetch again on another machine:
  ```bash
  .venv/bin/python scripts/download_weights.py --prefetch-whisper
  ```

## 5. Optional: local Ollama fallback

If you run Ollama locally (`ollama pull qwen2.5:3b`), the LLM worker auto-probes
`http://localhost:11434/api/tags` (2 s timeout) when the API backend is not configured or fails.
Override with `OLLAMA_HOST` / `OLLAMA_MODEL` in `.env`.

## 6. Pre-demo checklist on the Mac

- [ ] `bash scripts/bootstrap_mac.sh` completed; tests passed.
- [ ] `.env` has your LLM key (optional, recommended).
- [ ] `./run.sh` (or double-click `run.command`) opens <http://127.0.0.1:8000>.
- [ ] Run `sample_good_news.mp4` — confirm phonemes, sentence, WER, and Block 3 backend.
- [ ] Run one clip with voice cloning — first run downloads Chatterbox-Turbo; confirm `recreated.wav`
      plays in the Voice Recreation panel and Download WAV works.
- [ ] Optional: `SKIP_TTS=1 .venv/bin/python -m uvicorn backend.main:app --port 8000` plus
      `AUTOAVSR_UI_BASE=http://127.0.0.1:8000 python3 tests/ui_check.py` → `UI_CHECK_PASSED`.
