#!/bin/sh
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq python3 python3-venv systemd udev procps >/dev/null 2>&1
echo "== platform"; python3 --version; ldd --version | head -1; uname -m; systemctl --version | head -1
useradd -m pi
mkdir -p /home/pi/phantom
tar xzf /bundle/phantom-pi5.tar.gz -C /home/pi/phantom
chown -R pi:pi /home/pi/phantom
su pi -c 'cd ~/phantom && ./deploy/pi5/setup.sh' 2>&1 | grep -vE '^\s*(Collecting|Downloading|Using cached|━)' | grep -vE '^\s+"'
install -m 0755 /home/pi/phantom/deploy/pi5/diskguard.sh /usr/local/sbin/phantom-diskguard
su pi -c 'cd ~/phantom && ./deploy/pi5/install-services.sh --render /tmp/units'
echo "== udev rules syntax (generated from test fixtures)"
su pi -c 'cd ~/phantom && .venv/bin/python -c "
import phantom_pi as P, test_phantom_pi as T
open(\"/tmp/99-phantom-serial.rules\", \"w\").write(P.render_rules(T.TX, T.RX, \"fixture\"))"'
cat /tmp/99-phantom-serial.rules
udevadm verify /tmp/99-phantom-serial.rules
su pi -c 'cd ~/phantom && cat deploy/pi5/benchmark-*.json' > /out/benchmark-trixie-py313.json
echo "== done"
