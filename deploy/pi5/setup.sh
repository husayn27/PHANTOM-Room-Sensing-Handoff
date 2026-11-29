#!/bin/sh
# One-time setup on the Pi as the normal user (no sudo): venv, pinned packages, self-test, benchmark, check.
set -eu
cd "$(dirname "$0")/../.."
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11 or newer is required")'
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv || { echo "Install venv support first: sudo apt install python3-venv" >&2; exit 1; }
fi
.venv/bin/python -m pip install --disable-pip-version-check -r deploy/pi5/requirements-pi5.txt
.venv/bin/python -m unittest test_phantom_adaptive test_phantom_live8 test_phantom_live9 test_phantom_spatial10 test_phantom_pair test_phantom_peripherals
if [ -d recordings/phase7/P7-S01 ]; then
  stamp="$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
  out="deploy/pi5/benchmark-$stamp.json"
  .venv/bin/python phantom_live8.py experiments/phase8-adaptive-20261128/run-01 \
    --recordings recordings/phase7/P7-S01 --benchmark "$out"
  echo "Benchmark written to $out"
  out9="deploy/pi5/benchmark-phase9-$stamp.json"
  .venv/bin/python phantom_live9.py experiments/phase8-adaptive-20261128/run-01 \
    --recordings recordings/phase7/P7-S01 --run experiments/phase9-intelligence-20261129/run-01 --benchmark "$out9"
  echo "Phase 9 benchmark written to $out9"
fi
.venv/bin/python phantom_pi.py check --data-dir "${PHANTOM_DATA_DIR:-$HOME/phantom-data}"
