"""Install, monitor, or restore the three known USB boards."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from phantom_usb_zones import identify, TX_MAC, RX_MAC, THIRD
from phantom_ble_map import monitor

ROOT = Path(__file__).resolve().parent
STORE = Path.home() / "Library/Application Support/PHANTOM/ble-originals"
MANIFEST = STORE / "manifest.json"
CLI = ROOT / ".device-tools/arduino-cli"
BUILD = ROOT / ".device-tools/ble-build"
SKETCH = ROOT / "firmware-experiments/BleAnchor"
MACS = (TX_MAC, RX_MAC, THIRD)


def esp(port, *args, capture=False):
    return subprocess.run(["esptool", "--port", port, *map(str, args)],
                          check=True, text=True, capture_output=capture)


def backup_path(mac):
    return STORE / (mac.replace(":", "") + ".bin")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backup(ports):
    STORE.mkdir(mode=0o700, parents=True, exist_ok=True)
    hashes = {}
    for mac, port in ports.items():
        info = esp(port, "flash-id", capture=True).stdout
        match = re.search(r"Detected flash size:\s*(\d+)\s*MB", info, re.I)
        if not match:
            raise SystemExit("Could not determine flash capacity on " + port)
        size = int(match[1]) * 1024 * 1024
        path = backup_path(mac)
        temp = path.with_suffix(".partial")
        for baud in ("115200", "57600"):
            temp.unlink(missing_ok=True)
            print(f"Backing up {port} at {baud} baud. A full read can take several minutes.", flush=True)
            try:
                esp(port, "--baud", baud, "read-flash", "0", size, temp)
                if temp.stat().st_size != size:
                    raise ValueError("Incomplete flash read")
                esp(port, "--baud", baud, "verify-flash", "0", temp)
                break
            except (subprocess.CalledProcessError, ValueError) as exc:
                if baud == "57600":
                    raise SystemExit(f"Backup failed on {port}. Try a different USB data cable or a direct Mac port, then rerun install. No BLE firmware was written.") from exc
                print("Backup did not verify. Retrying at 57600 baud.", flush=True)
                time.sleep(1)
        temp.replace(path)
        hashes[mac] = digest(path)
    temp = MANIFEST.with_suffix(".partial")
    temp.write_text(json.dumps(hashes))
    temp.replace(MANIFEST)


def main():
    os.umask(0o077)
    default = "monitor" if MANIFEST.exists() else "install"
    mode = sys.argv[1] if len(sys.argv) == 2 else default
    if mode not in ("install", "restore", "monitor"):
        raise SystemExit("Use install, monitor, or restore.")
    if mode == "restore" and not MANIFEST.exists():
        raise SystemExit("No original firmware backup exists.")
    if mode != "monitor":
        print("Install switches all three boards to BLE. Restore puts their saved Wi-Fi firmware back.")
        if input("Type " + mode.upper() + " to continue: ").strip() != mode.upper():
            return
    for port in Path("/dev").glob("cu.usbserial*"):
        if subprocess.run(["lsof", "-t", str(port)], capture_output=True).stdout.strip():
            raise SystemExit(f"{port} is busy. Stop the USB dashboard or serial monitor with Ctrl-C first.")
    ports = identify()
    if mode == "install" and not MANIFEST.exists():
        backup(ports)
    if mode != "monitor":
        expected = json.loads(MANIFEST.read_text())
        for mac in MACS:
            if digest(backup_path(mac)) != expected[mac]:
                raise SystemExit("Backup integrity check failed for " + mac)
        fqbn = ["--fqbn", "esp32:esp32:esp32"]
        if mode == "install":
            subprocess.run([CLI, "compile", *fqbn, "--build-path", BUILD, SKETCH], check=True)
        for mac in MACS:
            if identify()[mac] != ports[mac]:
                raise SystemExit("USB assignment changed. Restart with the same mode.")
            if mode == "restore":
                esp(ports[mac], "--baud", "115200", "write-flash", "0", backup_path(mac))
            else:
                subprocess.run([CLI, "upload", *fqbn, "--upload-property", "upload.speed=115200", "--port", ports[mac],
                                "--input-dir", BUILD, SKETCH], check=True)
    if mode == "restore":
        print("Restored all three originals. You can start the Wi-Fi dashboard.")
    else:
        monitor([ports[mac] for mac in MACS])


if __name__ == "__main__":
    main()
