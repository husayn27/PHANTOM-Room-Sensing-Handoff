#!/bin/sh
# Bedroom live stack: five-stream collector (8772) + Studio (8777).
# Ports are assigned by MAC; phantom_pair refuses a board whose bridge MAC does not match.
#   TX 30:76:f5:94:40:f8 (radar1, CSI transmitter)
#   RX e0:8c:fe:e6:79:d0 (radar2, CSI receiver, ADXL345, TEMT6000)
# Usage: ./run_bedroom_live.sh collector [tag] | studio <acquisition-dir>
set -eu
cd "$(dirname "$0")"
TX_PORT="${PHANTOM_TX_PORT:-/dev/cu.usbserial-4}"
RX_PORT="${PHANTOM_RX_PORT:-/dev/cu.usbserial-0001}"
RX_BAUD="${PHANTOM_RX_BAUD:-115200}"
case "${1:-}" in
  collector)
    ROOT="recordings/bedroom/acquisition-$(date -u +%Y%m%dT%H%M%SZ)-${2:-live}"
    echo "acquisition: $ROOT"
    set --
    if [ -n "${PHANTOM_RX_COHORT:-}" ]; then set -- "$@" --rx-cohort "$PHANTOM_RX_COHORT"; fi
    if [ -n "${PHANTOM_TX_COHORT:-}" ]; then set -- "$@" --tx-cohort "$PHANTOM_TX_COHORT"; fi
    exec python3 -u phantom_pair.py serve "$ROOT" --tx-port "$TX_PORT" --rx-port "$RX_PORT" \
      --rx-baud "$RX_BAUD" --http-port 8772 --allow-hardware-open --peripherals-wired "$@"
    ;;
  studio)
    exec python3 -u phantom_app.py --http-port 8777 --source "$2" --mode LIVE \
      --environment-profile environments/bedroom/profile.json \
      --data experiments/bedroom/studio --sessions experiments/bedroom/live-sessions
    ;;
  *) echo "usage: $0 collector [tag] | studio <acquisition-dir>" >&2; exit 2 ;;
esac
