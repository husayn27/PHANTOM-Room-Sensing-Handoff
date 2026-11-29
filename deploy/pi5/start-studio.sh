#!/bin/sh
# Starts the PHANTOM Unified Studio on Raspberry Pi 5.
# Runs 100% torch-free; serves on port 8776.
set -eu

APP_DIR="${PHANTOM_APP_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
DATA_DIR="${PHANTOM_DATA_DIR:-/var/lib/phantom}"
STUDIO_DIR="$DATA_DIR/studio"
mkdir -p "$STUDIO_DIR"

PYTHON="${APP_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3)"
fi

DEPLOYMENT="${PHANTOM_MODEL:-$APP_DIR/experiments/phase8-adaptive-20261128/run-01}"
RECORDINGS="${PHANTOM_RECORDINGS:-$APP_DIR/recordings/phase7/P7-S01}"
RUN9="${PHANTOM_PHASE9_RUN:-$APP_DIR/experiments/phase9-intelligence-20261129/run-01}"
HISTORY="${PHANTOM_HISTORY:-$RUN9/history/acquisition-01-history.json}"
ROOM="${PHANTOM_ROOM:-$STUDIO_DIR/room.json}"
PORT="${PHANTOM_STUDIO_PORT:-8776}"

echo "Starting PHANTOM Unified Studio on port ${PORT}..."
exec "$PYTHON" "$APP_DIR/phantom_app.py" \
  --deployment "$DEPLOYMENT" \
  --recordings "$RECORDINGS" \
  --run "$RUN9" \
  --history "$HISTORY" \
  --http-port "$PORT"
