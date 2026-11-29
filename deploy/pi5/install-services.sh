#!/bin/sh
# Installs the udev rules, disk guard and systemd units, then starts the collector and both dashboards.
#   sudo ./deploy/pi5/install-services.sh          install and start
#   ./deploy/pi5/install-services.sh --render DIR  only render units and env into DIR and verify them
set -eu
here=$(cd "$(dirname "$0")" && pwd)
app=$(cd "$here/../.." && pwd)
render=
if [ "${1:-}" = --render ]; then
  render=${2:?--render needs a directory}
  user=${PHANTOM_USER:-$(id -un)}
else
  [ "$(id -u)" = 0 ] || { echo "Run with sudo: sudo $0" >&2; exit 1; }
  user=${PHANTOM_USER:-${SUDO_USER:-}}
  if [ -z "$user" ] || [ "$user" = root ]; then
    echo "Run through sudo from the account that owns $app" >&2; exit 1
  fi
fi
home=$(getent passwd "$user" | cut -d: -f6)
data=${PHANTOM_DATA_DIR:-$home/phantom-data}
if [ -z "$render" ] && [ -f /etc/phantom/phantom.env ]; then
  data=$(sed -n 's/^PHANTOM_DATA_DIR=//p' /etc/phantom/phantom.env)
fi
case "$app$data" in
  *[!A-Za-z0-9/._-]*) echo "Paths must not contain spaces or special characters: $app $data" >&2; exit 1 ;;
esac

units="phantom-collector.service phantom-dashboard.service phantom-intelligence.service phantom-studio.service phantom-diskguard.service phantom-diskguard.timer"
fill() { sed -e "s#@USER@#$user#g" -e "s#@APP_DIR@#$app#g" -e "s#@DATA_DIR@#$data#g" "$1"; }

if [ -n "$render" ]; then
  mkdir -p "$render"
  for unit in $units; do fill "$here/$unit" > "$render/$unit"; done
  fill "$here/phantom.env.example" > "$render/phantom.env"
  verify=$units
  if [ ! -x /usr/local/sbin/phantom-diskguard ]; then
    verify="phantom-collector.service phantom-dashboard.service phantom-intelligence.service phantom-studio.service"
    echo "Disk guard units not verified: /usr/local/sbin/phantom-diskguard is installed only by a real install"
  fi
  if command -v systemd-analyze >/dev/null; then
    (cd "$render" && systemd-analyze verify $verify)
    echo "Rendered and verified units in $render"
  else
    echo "Rendered units in $render (systemd-analyze not available, not verified)"
  fi
  exit 0
fi

[ -x "$app/.venv/bin/python" ] || { echo "Run ./deploy/pi5/setup.sh first" >&2; exit 1; }
rules="$here/99-phantom-serial.rules"
[ -f "$rules" ] || { echo "Identify the boards first: .venv/bin/python phantom_pi.py ports" >&2; exit 1; }

install -d -o "$user" -g "$(id -gn "$user")" "$data"
# The phase 9 dashboard and studio writable folders; systemd refuses to start if missing.
install -d -o "$user" -g "$(id -gn "$user")" "$data/intelligence"
install -d -o "$user" -g "$(id -gn "$user")" "$data/studio"
install -m 0644 "$rules" /etc/udev/rules.d/99-phantom-serial.rules
udevadm control --reload-rules
udevadm trigger --subsystem-match=tty
install -m 0755 "$here/diskguard.sh" /usr/local/sbin/phantom-diskguard
install -d /etc/phantom
if [ ! -f /etc/phantom/phantom.env ]; then
  fill "$here/phantom.env.example" > /etc/phantom/phantom.env
fi
for unit in $units; do fill "$here/$unit" > "/etc/systemd/system/$unit"; done
(cd /etc/systemd/system && systemd-analyze verify $units)
systemctl daemon-reload
systemctl enable --now phantom-collector.service phantom-dashboard.service phantom-intelligence.service phantom-studio.service phantom-diskguard.timer
systemctl --no-pager --lines=5 status phantom-collector.service phantom-dashboard.service phantom-intelligence.service phantom-studio.service || true
port=$(sed -n 's/^PHANTOM_DASHBOARD_PORT=//p' /etc/phantom/phantom.env)
port9=$(sed -n 's/^PHANTOM_INTELLIGENCE_PORT=//p' /etc/phantom/phantom.env)
portS=$(sed -n 's/^PHANTOM_STUDIO_PORT=//p' /etc/phantom/phantom.env)
port=${port:-8774} port9=${port9:-8775} portS=${portS:-8776}
echo
echo "Studio & Dashboards: on your laptop run:  ssh -L $port:127.0.0.1:$port -L $port9:127.0.0.1:$port9 -L $portS:127.0.0.1:$portS $user@$(hostname).local"
echo "then open http://127.0.0.1:$portS/ (PHANTOM Studio), http://127.0.0.1:$port9/ (Phase 9/10), or http://127.0.0.1:$port/ (Phase 8)."
