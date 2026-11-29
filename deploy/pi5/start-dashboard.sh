#!/bin/sh
# Started by phantom-dashboard.service. Read-only tail of "$PHANTOM_DATA_DIR/current"; the dashboard
# exits by itself when the collector switches `current`, and systemd starts it again on the new folder.
set -eu
: "${PHANTOM_APP_DIR:?}" "${PHANTOM_DATA_DIR:?}"
set -- "${PHANTOM_MODEL:-$PHANTOM_APP_DIR/experiments/phase8-adaptive-20261128/run-01}" \
  --source "$PHANTOM_DATA_DIR/current" --http-port "${PHANTOM_DASHBOARD_PORT:-8774}"
rec=${PHANTOM_RECORDINGS:-$PHANTOM_APP_DIR/recordings/phase7/P7-S01}
if [ -d "$rec" ]; then
  set -- "$@" --recordings "$rec"
fi
if [ -n "${PHANTOM_BASELINE:-}" ]; then
  set -- "$@" --baseline "$PHANTOM_BASELINE"
fi
exec "$PHANTOM_APP_DIR/.venv/bin/python" "$PHANTOM_APP_DIR/phantom_live8.py" "$@"
