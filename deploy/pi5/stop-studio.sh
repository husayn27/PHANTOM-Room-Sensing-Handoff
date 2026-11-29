#!/bin/sh
# Stops the PHANTOM Unified Studio gracefully via SIGTERM.
set -eu

PORT="${PHANTOM_STUDIO_PORT:-8776}"
echo "Stopping PHANTOM Studio on port ${PORT}..."
pkill -TERM -f "phantom_app.py.*--http-port ${PORT}" || true
sleep 1
