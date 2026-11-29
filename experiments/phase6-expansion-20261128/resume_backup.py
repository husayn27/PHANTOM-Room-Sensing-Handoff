"""Resume a partial read only after a device-side digest verifies its entire prefix."""
import hashlib
import json
import os
from pathlib import Path

from esptool.targets.esp32 import ESP32ROM
from backup_second import read_window

BASE = Path(__file__).resolve().parent
partial = BASE/"second-full-backup/flash.bin"
root = BASE/"second-full-backup-resumed"
root.mkdir(mode=0o700, exist_ok=False)
prefix = partial.read_bytes()
assert 0 < len(prefix) < 4194304 and len(prefix) % 65536 == 0
esp = ESP32ROM("/dev/cu.usbserial-4", 115200)
try:
    esp.connect(attempts=2)
    mac = ":".join(f"{n:02x}" for n in esp.read_mac())
    assert mac == "e0:8c:fe:e6:79:d0", "Wrong board"
    esp = esp.run_stub()
    esp.flash_spi_attach(0)
    assert esp.flash_md5sum(0, len(prefix)) == hashlib.md5(prefix).hexdigest(), "Existing prefix changed"
    print("Existing prefix independently matches device:", len(prefix), flush=True)
    data = bytearray(prefix)
    with (root/"flash.bin").open("xb") as f:
        os.chmod(root/"flash.bin", 0o600)
        f.write(prefix)
        for offset in range(len(prefix), 4194304, 65536):
            block = read_window(esp, offset, 65536)
            data.extend(block)
            f.write(block)
            f.flush()
            os.fsync(f.fileno())
            print("Verified", len(data), flush=True)
    digest = esp.flash_md5sum(0, 4194304)
    assert digest == hashlib.md5(data).hexdigest(), "Complete backup digest mismatch"
    result = dict(mac=mac, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                  md5=digest, device_digest_verified=True, full_flash=True,
                  independently_verified_prefix_bytes=len(prefix))
    with (root/"verified.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
finally:
    try:
        esp.hard_reset()
    finally:
        esp._port.close()
