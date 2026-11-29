# PHANTOM on a Raspberry Pi 5

Runs the existing five-stream collector (`phantom_pair.py`), the Phase 8 adaptive dashboard
(`phantom_live8.py`) and the Phase 9 environmental intelligence dashboard (`phantom_live9.py`) as
systemd services. Firmware is unchanged. Status: this package was tested on the Mac and in Debian
arm64 containers; it has **not yet been run on real Pi hardware**.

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
   This creates `.venv`, installs the pinned packages (no torch), runs the self-tests, writes
   on-device timing benchmarks to `deploy/pi5/benchmark-*.json` (phase 8) and
   `deploy/pi5/benchmark-phase9-*.json`, and prints a pre-flight check.
3. Identify the boards (plug in one at a time when asked; no serial port is opened):
   ```
   .venv/bin/python phantom_pi.py ports
   ```
   Keep each board in the USB port it was identified in afterwards.
4. Install and start the services: `sudo ./deploy/pi5/install-services.sh`
5. View the dashboards from your laptop through SSH (they only listen on the Pi's 127.0.0.1):
   ```
   ssh -L 8774:127.0.0.1:8774 -L 8775:127.0.0.1:8775 <user>@<pi-host>.local
   ```
   then open http://127.0.0.1:8774/ (phase 8) or http://127.0.0.1:8775/ (phase 9). Use the same
   port numbers on both ends.

## Day to day

- Status: `systemctl status phantom-collector phantom-dashboard phantom-intelligence`; logs: `journalctl -u phantom-collector -f`
- Check again at any time: `.venv/bin/python phantom_pi.py check --data-dir ~/phantom-data`
- Settings: `/etc/phantom/phantom.env` (never overwritten by the installer), then
  `sudo systemctl restart phantom-collector phantom-dashboard phantom-intelligence`.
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

## Phase 9 dashboard (`phantom-intelligence`)

- Same read-only journal tail and no device access as the phase 8 dashboard. Its only writable folder is
  `PHANTOM_DATA_DIR/intelligence`: the append-only event log (`events.jsonl`), accepted calibration
  baselines (`calibration/`) and the room layout (`room.json`). Nothing there is ever deleted automatically.
- Building automation on this dashboard is SIMULATED: it controls no real device.
- To calibrate after moving the boards: open the Calibration section, make sure the room is empty, tick both
  boxes, press Start and leave within 15 s. Accept the result only if all checks pass. This updates the health
  references; it does not retrain or revalidate the occupancy models for the new placement.
- If you upgrade an existing install, `/etc/phantom/phantom.env` is kept as it was. The phase 9 settings have
  defaults (port 8775), so it works without editing; add the lines from `phantom.env.example` to change them.
- To run only the phase 8 dashboard: `sudo systemctl disable --now phantom-intelligence`.

## Phase 10 stabilized room view

- Part of the same `phantom-intelligence` service; no new service, port, setting or writable folder. The Room view
  shows the phase 9 raw zone and the phase 10 stabilized zone side by side, with zone-change counters and each
  radar's raw and filtered ranges. Both are ESTIMATED from range only on an ILLUSTRATIVE layout; see
  `PHASE10_RESULTS.md`.
- `setup.sh` also runs `test_phantom_spatial10`, and the phase 9 benchmark now reports `spatial10_median_ms`.
