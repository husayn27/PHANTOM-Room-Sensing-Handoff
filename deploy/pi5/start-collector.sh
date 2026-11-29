#!/bin/sh
# Started by phantom-collector.service. The collector refuses to reuse a folder, so every start
# gets a new acquisition folder and `current` is switched to it atomically for the dashboard.
set -eu
: "${PHANTOM_APP_DIR:?}" "${PHANTOM_DATA_DIR:?}"
here="$PHANTOM_APP_DIR/deploy/pi5"
"$here/diskguard.sh" check || exit 75
mkdir -p "$PHANTOM_DATA_DIR/acquisitions"
run="$PHANTOM_DATA_DIR/acquisitions/$(date -u +%Y%m%dT%H%M%SZ)"
ln -sfn "$run" "$PHANTOM_DATA_DIR/.current.new"
mv -Tf "$PHANTOM_DATA_DIR/.current.new" "$PHANTOM_DATA_DIR/current"
set -- serve "$run" --tx-port "${PHANTOM_TX_PORT:-/dev/phantom-tx}" --rx-port "${PHANTOM_RX_PORT:-/dev/phantom-rx}" \
  --http-port "${PHANTOM_COLLECTOR_PORT:-8772}" --allow-hardware-open
if [ "${PHANTOM_PERIPHERALS_WIRED:-1}" = 1 ]; then
  set -- "$@" --peripherals-wired
fi
exec "$PHANTOM_APP_DIR/.venv/bin/python" "$PHANTOM_APP_DIR/phantom_pair.py" "$@"
