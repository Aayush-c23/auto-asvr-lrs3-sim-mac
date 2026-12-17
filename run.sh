#!/usr/bin/env bash
# Launch the Auto-AVSR Visual Speech Studio (macOS).
set -euo pipefail
cd "$(dirname "$0")"

PORT="${AUTOAVSR_PORT:-8000}"

if [ ! -x ".venv/bin/python" ]; then
  echo "[Auto-AVSR] .venv not found. Run: bash scripts/bootstrap_mac.sh" >&2
  exit 1
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[Auto-AVSR] Created .env from .env.example — add your LLM API key to enable LLM correction."
fi

echo "Starting Auto-AVSR Visual Speech Studio on http://127.0.0.1:${PORT}"
if command -v open >/dev/null 2>&1; then
  ( sleep 1.2; open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true ) &
fi

exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "$PORT"
