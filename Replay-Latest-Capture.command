#!/bin/zsh
set -eu
cd "${0:A:h}"
captures=(recordings/crossing-sessions/*/frames.jsonl(Nom))
if (( ${#captures} == 0 )); then
  echo 'No two-link captures are available yet.'
  exit 1
fi
dest="${captures[1]:h}/Two-Link-Replay.html"
.venv/bin/python phantom_dual_replay.py "${captures[1]}" --out "$dest"
open "$dest"
