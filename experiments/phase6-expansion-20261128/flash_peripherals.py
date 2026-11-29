"""Approved second-board application-only update, guarded by verified backup/MAC."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import esptool
from esptool.targets.esp32 import ESP32ROM

ROOT = Path(__file__).resolve().parent
MAC = "e0:8c:fe:e6:79:d0"
PORT = "/dev/cu.usbserial-4"
IMAGE_SHA = "55a63c61e13c6dee14123aa609ff4e6966a7d8202e1f11dfc3108d5b660a1a14"


def preflight():
    backup_root = ROOT/"second-pre-peripherals-backup"
    verified = json.loads((backup_root/"verified.json").read_text())
    backup = (backup_root/"flash.bin").read_bytes()
    image_path = ROOT/"firmware/rx-peripherals-v1/build/phantom_rx_aux.bin"
    image = image_path.read_bytes()
    table = (image_path.parent/"partition_table/partition-table.bin").read_bytes()
    if (verified["mac"] != MAC or not verified["full_flash"]
            or not verified["device_digest_verified"] or len(backup) != 0x400000
            or hashlib.sha256(backup).hexdigest() != verified["sha256"]
            or hashlib.md5(backup).hexdigest() != verified["md5"]):
        raise ValueError("Verified full-flash backup required")
    if hashlib.sha256(image).hexdigest() != IMAGE_SHA:
        raise ValueError("Unexpected application binary")
    if backup[0xa000:0xa000+len(table)] != table:
        raise ValueError("Partition table differs")
    factory = None
    for pos in range(0, len(table), 32):
        magic, kind, subtype, offset, size, name, flags = struct.unpack(
            "<HBBII16sI", table[pos:pos+32])
        if magic == 0x50aa and kind == 0 and subtype == 0:
            factory = (offset, size)
    if factory != (0x20000, 0x100000) or not 0 < len(image) <= factory[1]:
        raise ValueError("Unexpected application partition")
    previous = (ROOT/"firmware/rx-radar-passive-v1/build/phantom_rx_radar.bin").read_bytes()
    if backup[factory[0]:factory[0]+len(previous)] != previous:
        raise ValueError("Backup does not contain the known working radar/CSI application")
    return backup, verified, image_path, image


def main(write=False):
    backup, verified, image_path, image = preflight()
    if not write:
        print(json.dumps(dict(preflight=True, mac=MAC, app_offset=0x20000,
                              image_sha256=IMAGE_SHA, image_bytes=len(image))))
        return
    esp = ESP32ROM(PORT, 115200)
    try:
        esp.connect(attempts=2)
        mac = ":".join(f"{v:02x}" for v in esp.read_mac())
        if mac != MAC:
            raise ValueError("Wrong board; no flash writes permitted")
        esp = esp.run_stub()
        esp.flash_spi_attach(0)
        if esp.flash_md5sum(0, len(backup)) != verified["md5"]:
            raise ValueError("Device changed since backup; no flash writes permitted")
        # Exactly one application target. Keep all existing flash parameters.
        esptool.main(["--chip", "esp32", "--port", PORT, "--baud", "115200",
                      "--no-stub", "--after", "no_reset_stub", "write_flash",
                      "--flash_mode", "keep", "--flash_freq", "keep",
                      "--flash_size", "keep", "0x20000", str(image_path)], esp=esp)
        if esp.flash_md5sum(0x20000, len(image)) != hashlib.md5(image).hexdigest():
            raise ValueError("Application device digest mismatch")
        erase_end = 0x20000 + ((len(image)+4095)//4096)*4096
        for start, end in [(0, 0x20000), (erase_end, len(backup))]:
            if esp.flash_md5sum(start, end-start) != hashlib.md5(backup[start:end]).hexdigest():
                raise ValueError("Flash outside application erase region changed")
        result = dict(mac=mac, port=PORT, image_sha256=IMAGE_SHA,
                      backup_sha256=verified["sha256"], app_offset=0x20000,
                      image_bytes=len(image), device_app_digest_verified=True,
                      outside_app_erase_region_unchanged=True,
                      first_board_touched=False)
        with (ROOT/"outputs/peripheral-flash-verified.json").open("x") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result))
    finally:
        try:
            esp.hard_reset()
        finally:
            esp._port.close()


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--approved-write"]):
        raise SystemExit("Only --approved-write is accepted")
    main(write=sys.argv[1:] == ["--approved-write"])
