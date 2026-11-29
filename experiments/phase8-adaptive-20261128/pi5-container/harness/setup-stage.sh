#!/bin/sh
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq python3 python3-venv systemd procps curl >/dev/null 2>&1
echo "== platform"; python3 --version; ldd --version | head -1; uname -m; nproc
useradd -m pi
mkdir -p /home/pi/phantom
tar xzf /bundle/phantom-pi5.tar.gz -C /home/pi/phantom
chown -R pi:pi /home/pi/phantom
echo "== setup.sh"
su pi -c 'cd ~/phantom && ./deploy/pi5/setup.sh' 2>&1 | grep -vE '^\s*(Collecting|Downloading|Using cached|━)'
echo "== render (guard not installed)"
su pi -c 'cd ~/phantom && ./deploy/pi5/install-services.sh --render /tmp/units-a'
echo "== render (guard installed as a real install would)"
install -m 0755 /home/pi/phantom/deploy/pi5/diskguard.sh /usr/local/sbin/phantom-diskguard
su pi -c 'cd ~/phantom && ./deploy/pi5/install-services.sh --render /tmp/units-b'
cp /home/pi/phantom/deploy/pi5/benchmark-*.json /out/benchmark-bookworm-py311.json
cp /tmp/units-b/phantom-collector.service /tmp/units-b/phantom-dashboard.service /tmp/units-b/phantom.env /out/
