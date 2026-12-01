#!/bin/sh
# Classroom live stack (wireless Path B): UDP collector (8772) + Studio (8777)
# with the guided trial conductor at /trials.
#
# Boards are headless on PHANTOM-LOCAL (TX SoftAP 192.168.4.1 ch11, RX STA 192.168.4.2).
# This Mac must be joined to PHANTOM-LOCAL with manual address 192.168.4.10 before
# starting (internet rides the iPhone USB tether, first in service order).
#
# Usage:
#   ./run_classroom_live.sh collector [tag]                 # fresh acquisition, UDP 8790/8791
#   ./run_classroom_live.sh studio <acq-dir> [trials-dir]   # studio + trial conductor
#   ./run_classroom_live.sh all [tag]                       # both; trials dir auto-stamped
set -eu
cd "$(dirname "$0")"

ENV_FILE="backups/wireless-deploy-20261130/psk.env"
if [ -f "$ENV_FILE" ]; then . "$ENV_FILE"; fi

mkdir -p experiments/classroom/studio experiments/classroom/live-sessions \
         experiments/classroom/trials recordings/classroom logs

start_collector() {
  ROOT="recordings/classroom/acquisition-$(date -u +%Y%m%dT%H%M%SZ)-${1:-live}"
  echo "acquisition: $ROOT"
  python3 - "$ROOT" <<'PYEOF'
import json, sys
p = "environments/classroom/profile.json"
d = json.load(open(p))
d["active_acquisition"] = sys.argv[1]
json.dump(d, open(p, "w"), indent=2)
PYEOF
  exec python3 -u phantom_pair.py serve "$ROOT" \
    --tx-source udp:0.0.0.0:8790 --rx-source udp:0.0.0.0:8791 \
    --http-port 8772 --allow-hardware-open --peripherals-wired \
    --rx-cohort "${PHANTOM_RX_COHORT:-rx-wireless-telemetry-v1}" \
    --tx-cohort "${PHANTOM_TX_COHORT:-tx-wireless-telemetry-v1}"
}

start_studio() {
  ACQ="$1"
  TRIALS="${2:-experiments/classroom/trials/session-$(date -u +%Y%m%dT%H%M%SZ)}"
  echo "studio: source=$ACQ trials=$TRIALS"
  echo "trial conductor: http://127.0.0.1:8777/trials"
  exec python3 -u phantom_app.py --http-port 8777 --source "$ACQ" --mode LIVE \
    --environment-profile environments/classroom/profile.json \
    --data experiments/classroom/studio \
    --sessions experiments/classroom/live-sessions \
    --trials-dir "$TRIALS" \
    --collector-url http://localhost:8772
}

case "${1:-}" in
  collector) start_collector "${2:-live}" ;;
  studio)
    [ $# -ge 2 ] || { echo "usage: $0 studio <acquisition-dir> [trials-dir]" >&2; exit 2; }
    start_studio "$2" "${3:-}" ;;
  all)
    TAG="${2:-live}"
    ACQ="recordings/classroom/acquisition-$(date -u +%Y%m%dT%H%M%SZ)-$TAG"
    # Reuse the collector branch with the SAME folder: pre-stamp the tag by passing it,
    # but the collector stamps its own timestamp; so launch collector detached with the
    # tag, wait for it to create the folder, then start the studio on that folder.
    LOG="logs/classroom-collector-$(date -u +%Y%m%dT%H%M%SZ).log"
    "$0" collector "$TAG" > "$LOG" 2>&1 &
    COLLECTOR_PID=$!
    echo "collector pid $COLLECTOR_PID, log $LOG"
    trap 'kill "$COLLECTOR_PID" 2>/dev/null || true' EXIT INT TERM
    # The collector branch recomputes the timestamp; discover the folder it chose.
    sleep 3
    ACQ="$(ls -dt recordings/classroom/acquisition-*-"$TAG" 2>/dev/null | head -1)"
    [ -n "$ACQ" ] || { echo "collector did not create an acquisition folder" >&2; exit 1; }
    echo "collector acquisition: $ACQ"
    start_studio "$ACQ" "" ;;
  *) echo "usage: $0 collector [tag] | studio <acquisition-dir> [trials-dir] | all [tag]" >&2; exit 2 ;;
esac
