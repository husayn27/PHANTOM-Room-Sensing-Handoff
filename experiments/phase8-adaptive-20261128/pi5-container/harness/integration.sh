#!/bin/sh
# Test harness only. Runs as the unprivileged user inside the arm64 container.
set -eu
cd "$HOME/phantom"
export PHANTOM_APP_DIR="$HOME/phantom" PHANTOM_DATA_DIR="$HOME/phantom-data" PHANTOM_MIN_FREE_GB=5
export PHANTOM_TX_PORT=/tmp/dev/phantom-tx PHANTOM_RX_PORT=/tmp/dev/phantom-rx
out=/out/integration
mkdir -p /tmp/dev "$PHANTOM_DATA_DIR" "$out"
rm -f /tmp/emul-start.json
./deploy/pi5/start-collector.sh > "$out/collector-1.log" 2>&1 &
col=$!
sleep 2
./deploy/pi5/start-dashboard.sh > "$out/dashboard-1.log" 2>&1 &
dash=$!
for i in $(seq 1 60); do curl -sf -o /dev/null http://127.0.0.1:8774/api/state && break; sleep .5; done
echo "dashboard ready after $i polls"
.venv/bin/python /bundle/emulate.py /bundle/emul/chunks.jsonl /tmp/dev "$out/emulator.jsonl" /tmp/emul-start.json &
emu=$!
.venv/bin/python /bundle/monitor.py 140 /tmp/emul-start.json > "$out/monitor.jsonl"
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
for i in $(seq 1 20); do
  if ! kill -0 $dash 2>/dev/null; then gone=yes; break; fi
  sleep 1
done
echo "dashboard exited on its own after current moved: $gone (${i}s)"
./deploy/pi5/start-dashboard.sh > "$out/dashboard-2.log" 2>&1 &
dash2=$!
for i in $(seq 1 60); do curl -sf -o /dev/null http://127.0.0.1:8774/api/state && break; sleep .5; done
curl -s http://127.0.0.1:8774/api/state | .venv/bin/python -c '
import json, sys
s = json.load(sys.stdin)
print("restarted dashboard:", s["mode"], s["source"]["path"], {b: v["state"] for b, v in s["source"]["links"].items()})'
echo "second acquisition: $(readlink -f "$PHANTOM_DATA_DIR/current")"
kill -TERM $dash2 $col2
wait $dash2 $col2 || true
ls -la "$PHANTOM_DATA_DIR" "$PHANTOM_DATA_DIR/acquisitions"
du -sh "$first"
