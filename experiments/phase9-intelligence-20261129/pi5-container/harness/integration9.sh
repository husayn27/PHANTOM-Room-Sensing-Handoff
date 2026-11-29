#!/bin/sh
# Test harness only. Runs as the unprivileged user inside the arm64 container. Real collector and both
# dashboards from the bundle; the boards are pseudo-terminals replaying recorded serial bytes (emulate.py
# from the phase 8 harness, unchanged).
set -eu
cd "$HOME/phantom"
export PHANTOM_APP_DIR="$HOME/phantom" PHANTOM_DATA_DIR="$HOME/phantom-data" PHANTOM_MIN_FREE_GB=5
export PHANTOM_TX_PORT=/tmp/dev/phantom-tx PHANTOM_RX_PORT=/tmp/dev/phantom-rx
export PHANTOM_HISTORY="$HOME/phantom/experiments/phase9-intelligence-20261129/run-01/history/acquisition-01-history.json"
out=${OUT:?}
mkdir -p /tmp/dev "$PHANTOM_DATA_DIR/intelligence"
rm -f /tmp/emul-start.json
ready() { for i in $(seq 1 240); do curl -sf -o /dev/null "http://127.0.0.1:$1/api/state" && break; sleep .5; done; echo "port $1 ready after $i polls"; }
./deploy/pi5/start-collector.sh > "$out/collector-1.log" 2>&1 &
col=$!
sleep 2
./deploy/pi5/start-dashboard.sh > "$out/dashboard8-1.log" 2>&1 &
dash8=$!
./deploy/pi5/start-intelligence.sh > "$out/intelligence-1.log" 2>&1 &
dash9=$!
ready 8774
ready 8775
.venv/bin/python /bundle/emulate.py /bundle/emul/chunks.jsonl /tmp/dev "$out/emulator.jsonl" /tmp/emul-start.json &
emu=$!
.venv/bin/python /bundle/monitor9.py 140 /tmp/emul-start.json "$out/final-state.json" > "$out/monitor.jsonl"
wait $emu
cp /tmp/emul-start.json "$out/schedule.json"
first=$(readlink -f "$PHANTOM_DATA_DIR/current")
kill -TERM $col
wait $col || true
.venv/bin/python phantom_pair.py inspect "$first" > "$out/inspect-1.json"
echo "first acquisition sealed and verified: $first"
sleep 1
./deploy/pi5/start-collector.sh > "$out/collector-2.log" 2>&1 &
col2=$!
gone=no
for i in $(seq 1 30); do
  if ! kill -0 $dash9 2>/dev/null; then gone=yes; break; fi
  sleep 1
done
echo "phase 9 dashboard exited on its own after current moved: $gone (${i}s)"
kill -0 $dash8 2>/dev/null && echo "phase 8 dashboard still running" || echo "phase 8 dashboard exited on its own too"
./deploy/pi5/start-intelligence.sh > "$out/intelligence-2.log" 2>&1 &
dash9b=$!
ready 8775
curl -s http://127.0.0.1:8775/api/state | .venv/bin/python -c '
import json, sys
s = json.load(sys.stdin)
print("restarted phase 9 dashboard:", s["mode"], s["source"]["path"], {b: v["state"] for b, v in s["source"]["links"].items()},
      "| events persisted so far:", s["event_log"]["persisted_entries"], "| history loaded:", bool(s["acquisition_history"]))'
echo "second acquisition: $(readlink -f "$PHANTOM_DATA_DIR/current")"
kill -TERM $dash9b $col2 $dash8 2>/dev/null || true
wait $dash9b $col2 || true
.venv/bin/python -c '
import collections, sys, phantom_temporal as T
log = T.EventLog(sys.argv[1])
kinds = collections.Counter(e["source"] + ":" + e["kind"] for e in log.recent)
print("event log chain verified on reload:", log.index, "entries", dict(sorted(kinds.items())))' \
  "$PHANTOM_DATA_DIR/intelligence/events.jsonl" | tee "$out/event-log-check.txt"
cp "$PHANTOM_DATA_DIR/intelligence/events.jsonl" "$out/intelligence-events.jsonl"
ls -la "$PHANTOM_DATA_DIR" "$PHANTOM_DATA_DIR/acquisitions" "$PHANTOM_DATA_DIR/intelligence"
du -sh "$first"
