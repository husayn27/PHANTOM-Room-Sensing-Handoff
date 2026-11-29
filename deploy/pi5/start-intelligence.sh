#!/bin/sh
# Started by phantom-intelligence.service. Phase 9 dashboard: read-only tail of "$PHANTOM_DATA_DIR/current",
# writes only its own event log, calibration baselines and room layout under $PHANTOM_DATA_DIR/intelligence.
# Like the phase 8 dashboard it exits when the collector switches `current`, and systemd starts it again.
set -eu
: "${PHANTOM_APP_DIR:?}" "${PHANTOM_DATA_DIR:?}"
own="$PHANTOM_DATA_DIR/intelligence"
set -- "${PHANTOM_MODEL:-$PHANTOM_APP_DIR/experiments/phase8-adaptive-20261128/run-01}" \
  --source "$PHANTOM_DATA_DIR/current" --mode LIVE \
  --run "${PHANTOM_PHASE9_RUN:-$PHANTOM_APP_DIR/experiments/phase9-intelligence-20261129/run-01}" \
  --data "$own" --room "$own/room.json" --http-port "${PHANTOM_INTELLIGENCE_PORT:-8775}"
rec=${PHANTOM_RECORDINGS:-$PHANTOM_APP_DIR/recordings/phase7/P7-S01}
if [ -d "$rec" ]; then
  set -- "$@" --recordings "$rec"
fi
if [ -n "${PHANTOM_HISTORY:-}" ]; then
  set -- "$@" --history "$PHANTOM_HISTORY"
fi
exec "$PHANTOM_APP_DIR/.venv/bin/python" "$PHANTOM_APP_DIR/phantom_live9.py" "$@"
