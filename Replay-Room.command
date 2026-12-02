#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python phantom_usb_zones.py --replay recordings/web-tests/20261201-195258-027598/trial-8.txt
