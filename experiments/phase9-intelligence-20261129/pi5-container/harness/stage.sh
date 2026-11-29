#!/bin/sh
# Test harness only, run as root inside a Debian arm64 container on the Mac (not a Pi).
#   STAGE=<name> INTEGRATION=1|0 sh /bundle/stage.sh
set -eu
: "${STAGE:?}"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq python3 python3-venv systemd udev procps curl >/dev/null 2>&1
echo "== platform"; python3 --version; ldd --version | head -1; uname -m; nproc; systemctl --version | head -1
useradd -m pi
mkdir -p /home/pi/phantom
tar xzf /bundle/phantom-pi5.tar.gz -C /home/pi/phantom
chown -R pi:pi /home/pi/phantom
echo "== setup.sh"
su pi -c 'cd ~/phantom && ./deploy/pi5/setup.sh' 2>&1 | grep -vE '^\s*(Collecting|Downloading|Using cached|━)' | grep -vE '^\s+"'
echo "== render and verify units (disk guard installed as a real install would)"
install -m 0755 /home/pi/phantom/deploy/pi5/diskguard.sh /usr/local/sbin/phantom-diskguard
su pi -c 'cd ~/phantom && ./deploy/pi5/install-services.sh --render /tmp/units'
mkdir -p "/out/$STAGE/units"
cp /tmp/units/phantom-intelligence.service /tmp/units/phantom-dashboard.service /tmp/units/phantom.env "/out/$STAGE/units/"
for f in /home/pi/phantom/deploy/pi5/benchmark-*.json; do
  case "$f" in
    *benchmark-phase9-*) cp "$f" "/out/$STAGE/benchmark-phase9.json" ;;
    *) cp "$f" "/out/$STAGE/benchmark-phase8.json" ;;
  esac
done
if [ "${INTEGRATION:-0}" = 1 ]; then
  echo "== integration (emulated boards)"
  mkdir -p "/out/$STAGE/integration" && chown pi "/out/$STAGE/integration"
  su pi -c "OUT=/out/$STAGE/integration sh /bundle/integration9.sh"
fi
echo "== done"
