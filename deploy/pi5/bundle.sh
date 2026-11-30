#!/bin/sh
# Run on the Mac. Packs what the Pi needs into dist/phantom-pi5-<UTC time>.tar.gz.
#   ./deploy/pi5/bundle.sh                  code, phase 8 models and the P7-S01 replay recordings
#   ./deploy/pi5/bundle.sh --no-recordings  without the 95 MB replay recordings (live mode only)
set -eu
with_recordings=1
[ "${1:-}" = --no-recordings ] && with_recordings=0
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p dist
out="dist/phantom-pi5-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
set -- phantom_*.py csi_*.py phantom_*.html phantom_wifi_ui.js generate_evaluation_figures.py \
  test_phantom_adaptive.py test_phantom_live8.py test_phantom_live9.py test_phantom_spatial10.py test_phantom_pair.py test_phantom_peripherals.py \
  test_phantom_phase6.py test_phantom_pi.py test_phantom_app.py test_phantom_uncertainty.py test_phantom_wifi.py test_phantom_live_session.py \
  deploy/pi5 experiments/phase8-adaptive-20261128/run-01 \
  experiments/phase9-intelligence-20261129/run-01 docs
[ -f PHASE8_RESULTS.md ] && set -- "$@" PHASE8_RESULTS.md
[ -f PHASE9_RESULTS.md ] && set -- "$@" PHASE9_RESULTS.md
[ -f PHASE10_RESULTS.md ] && set -- "$@" PHASE10_RESULTS.md
[ -f PHANTOM_SCIENTIFIC_EVALUATION.md ] && set -- "$@" PHANTOM_SCIENTIFIC_EVALUATION.md
[ -f PHANTOM_PI5_DEPLOYMENT.md ] && set -- "$@" PHANTOM_PI5_DEPLOYMENT.md
[ "$with_recordings" = 1 ] && set -- "$@" recordings/phase7/P7-S01
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf "$out" \
  --exclude '__pycache__' --exclude '.DS_Store' --exclude 'deploy/pi5/99-phantom-serial.rules' \
  --exclude 'deploy/pi5/benchmark-*.json' "$@"
ls -lh "$out"
echo "Copy to the Pi:  scp $out <user>@<pi-host>.local:"
