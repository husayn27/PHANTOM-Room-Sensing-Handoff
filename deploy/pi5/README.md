# PHANTOM on a Raspberry Pi 5

Runs the existing five-stream collector (`phantom_pair.py`) and the Phase 8 adaptive dashboard
(`phantom_live8.py`) as systemd services. Firmware is unchanged. Status: this package was tested
on the Mac and in Debian arm64 containers; it has **not yet been run on real Pi hardware**.

## What you need

- Raspberry Pi 5 with 64-bit Raspberry Pi OS (Bookworm, Python 3.11, or Trixie, Python 3.13).
- The official 27 W (5 V / 5 A) power supply, or a powered USB hub. With a 3 A supply the Pi 5
  limits all USB ports together to 600 mA, which two ESP32 boards with radars can exceed.
- Data storage: about 0.55 GB per connected hour (13 GB per day) was measured on the Mac.
  A USB or NVMe SSD is recommended for `PHANTOM_DATA_DIR`.

## Steps

1. On the Mac: `./deploy/pi5/bundle.sh` and copy the printed `dist/phantom-pi5-*.tar.gz` to the Pi.
2. On the Pi:
   ```
   mkdir ~/phantom && tar xzf phantom-pi5-*.tar.gz -C ~/phantom && cd ~/phantom
   ./deploy/pi5/setup.sh
   ```
   This creates `.venv`, installs the pinned packages (no torch), runs the self-tests, writes an
   on-device timing benchmark to `deploy/pi5/benchmark-*.json`, and prints a pre-flight check.
3. Identify the boards (plug in one at a time when asked; no serial port is opened):
   ```
   .venv/bin/python phantom_pi.py ports
   ```
   Keep each board in the USB port it was identified in afterwards.
4. Install and start the services: `sudo ./deploy/pi5/install-services.sh`
5. View the dashboard from your laptop through SSH (it only listens on the Pi's 127.0.0.1):
   ```
   ssh -L 8774:127.0.0.1:8774 <user>@<pi-host>.local
   ```
   then open http://127.0.0.1:8774/. Use the same port number on both ends.

## Day to day

- Status: `systemctl status phantom-collector phantom-dashboard`; logs: `journalctl -u phantom-collector -f`
- Check again at any time: `.venv/bin/python phantom_pi.py check --data-dir ~/phantom-data`
- Settings: `/etc/phantom/phantom.env` (never overwritten by the installer), then
  `sudo systemctl restart phantom-collector phantom-dashboard`.
- Unplugging a board is reported as disconnected on the dashboard; the collector keeps retrying and
  resumes in a new segment when the board is plugged back in. Nothing needs restarting.
- Each collector start writes a new folder under `~/phantom-data/acquisitions/`; `current` points at
  the active one. Nothing is ever deleted automatically. When free space falls below
  `PHANTOM_MIN_FREE_GB`, the disk guard stops the collector cleanly (manifests sealed); free space,
  then `sudo systemctl start phantom-collector`.

## Notes

- The phase 8 models were saved with scikit-learn 1.8.0 and are refused under another major.minor
  version. Keep the pins in `requirements-pi5.txt`, or retrain on the Pi with `phantom_adaptive.py`.
- The phase 7 CNN baseline is optional on the Pi. Install torch into `.venv` and set
  `PHANTOM_BASELINE` to show it beside the adaptive engine.
- The dashboard service has a read-only file system and no device nodes, so it cannot write the
  journals or open a serial port.
