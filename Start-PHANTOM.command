#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python phantom_app.py --mode PUBLIC --http-port 8777
