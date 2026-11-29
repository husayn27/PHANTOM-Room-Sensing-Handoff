"""Read-only flash backup using esptool's stub READ_FLASH with one block in flight.

The standard reader requests 64 blocks in flight. This uses 1 KiB blocks/window 1
for the observed USB serial corruption. No flash erase/write commands are used.
Every chunk's stub MD5 and the complete device MD5 must match before approval.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

from esptool.targets.esp32 import ESP32ROM


def read_window(esp, offset, size):
    esp.check_command("read flash", esp.ESP_READ_FLASH,
                      struct.pack("<IIII", offset, size, 1024, 1))
    data = bytearray()
    while len(data) < size:
        packet = esp.read()
        if len(packet) != min(1024, size-len(data)):
            raise ValueError("Corrupt read packet length")
        data.extend(packet)
        esp.write(struct.pack("<I", len(data)))
    digest = esp.read()
    if digest != hashlib.md5(data).digest():
        raise ValueError("Flash chunk digest mismatch")
    return data


def main(root, size):
    root = Path(root)
    root.mkdir(mode=0o700, exist_ok=False)
    esp = ESP32ROM("/dev/cu.usbserial-0001", 115200)
    try:
        esp.connect(attempts=2)
        mac = ":".join(f"{v:02x}" for v in esp.read_mac())
        if mac != "30:76:f5:94:40:f8":
            raise ValueError("Wrong board; refusing backup")
        esp = esp.run_stub()
        esp.flash_spi_attach(0)
        md5, sha = hashlib.md5(), hashlib.sha256()
        with (root/"flash.bin").open("xb") as f:
            os.chmod(root/"flash.bin", 0o600)
            for offset in range(0, size, 65536):
                data = read_window(esp, offset, min(65536, size-offset))
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                md5.update(data)
                sha.update(data)
                print(f"Verified {offset+len(data)}/{size} bytes", flush=True)
        device_md5 = esp.flash_md5sum(0, size)
        if device_md5 != md5.hexdigest():
            raise ValueError("Full device digest does not match backup")
        result = dict(mac=mac, bytes=size, sha256=sha.hexdigest(), md5=device_md5,
                      device_digest_verified=True, full_flash=size == 4194304,
                      baud=115200, block_size=1024, max_in_flight=1)
        with (root/"verified.json").open("x") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result))
    finally:
        try:
            esp.hard_reset()
        finally:
            esp._port.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2], 0))
