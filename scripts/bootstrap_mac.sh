#!/usr/bin/env bash
# One-command macOS setup for Auto-AVSR Visual Speech Studio.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Auto-AVSR Visual Speech Studio — macOS bootstrap =="

if [ "$(uname -s)" != "Darwin" ]; then
  echo "Warning: this script targets macOS (detected $(uname -s)). Continuing anyway."
fi

# Homebrew on Apple Silicon lives in /opt/homebrew; make sure it is on PATH.
if ! command -v brew >/dev/null 2>&1 && [ -x /opt/homebrew/bin/brew ]; then
  eval "$(/opt/homebrew/bin/brew shellenv)"
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it from https://brew.sh and re-run this script." >&2
  exit 1
fi

# 1) ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "[1/6] Installing ffmpeg via Homebrew…"
  brew install ffmpeg
else
  echo "[1/6] ffmpeg found: $(ffmpeg -version | head -n 1)"
fi

# 2) Python 3.11
PYTHON_BIN=""
for candidate in python3.11 /opt/homebrew/bin/python3.11 /usr/local/bin/python3.11; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  echo "[2/6] Installing python@3.11 via Homebrew…"
  brew install python@3.11
  PYTHON_BIN="$(brew --prefix python@3.11)/bin/python3.11"
fi
echo "[2/6] Python: $("$PYTHON_BIN" --version)"
if ! xcode-select -p >/dev/null 2>&1; then
  echo "Note: Xcode Command Line Tools not detected. If a pip build fails, run: xcode-select --install"
fi

# 3) Main venv
echo "[3/6] Creating .venv and installing main dependencies…"
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-main.txt

# 4) TTS venv
echo "[4/6] Creating .venv_tts and installing Chatterbox (torch/torchaudio are large — this can take a while)…"
"$PYTHON_BIN" -m venv .venv_tts
.venv_tts/bin/python -m pip install --upgrade pip
.venv_tts/bin/python -m pip install -r requirements-tts.txt

# 5) .env + model assets
if [ ! -f .env ]; then
  cp .env.example .env
  echo "[5/6] Created .env — paste your Groq/OpenAI key after LLM_API_KEY= to enable LLM correction."
else
  echo "[5/6] Keeping existing .env"
fi

echo "[5/6] Downloading Auto-AVSR assets (~194 MB) and caching the Whisper model…"
.venv/bin/python scripts/download_weights.py --timeout 600 --prefetch-whisper || {
  echo "Auto-AVSR download did not complete automatically — see MANUAL_NEXT_STEPS.md."
  echo "The app reports weights_missing until the files are in weights/autoavsr/."
}

# 6) Tests
echo "[6/6] Running tests…"
.venv/bin/python -m pytest tests/test_core.py tests/test_accuracy.py -q

echo ""
echo "Setup complete."
echo "  1) Add your LLM key to .env (LLM_API_KEY=...) — Groq is preconfigured."
echo "  2) Launch the app: ./run.sh   (or double-click run.command)"
echo "  Note: the first voice-cloning run downloads Chatterbox-Turbo weights (~3.9 GB)."
echo "        Set CHATTERBOX_DEVICE=mps in .env to try Apple GPU acceleration (default: cpu)."
