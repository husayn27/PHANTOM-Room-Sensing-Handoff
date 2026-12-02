"""Commission the USB-connected third board without putting credentials in shell history."""
import getpass
import re
import sys
import time

import serial

password = getpass.getpass("PHANTOM-LOCAL Wi-Fi password: ")
key = getpass.getpass("Team telemetry key (64 hex characters): ").strip()
if not re.fullmatch(r"[0-9a-fA-F]{64}",key) or not 8 <= len(password.encode()) <= 63:
    sys.exit("Check password length and the 64-character telemetry key.")
with serial.Serial(sys.argv[1],115200,timeout=.4) as port:
    port.dtr=False
    port.rts=False
    deadline=time.monotonic()+18
    while time.monotonic()<deadline:
        port.write(b"STATUS\n")
        if port.readline().startswith(b"PHANTOM3 "):
            break
    else:
        sys.exit("Board 3 firmware did not answer over USB.")
    port.write(f"SET {key} {password}\n".encode())
    deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        line=port.readline().strip()
        if line==b"PHANTOM3 JOINED CSI=0":
            print("Board 3 joined PHANTOM-LOCAL. CSI capture started. Return it to wall power.")
            break
        if line in (b"INVALID",b"SAVE_FAILED") or (line.startswith(b"PHANTOM3 JOINED CSI=") and line!=b"PHANTOM3 JOINED CSI=0"):
            sys.exit("Board reported "+line.decode())
        if not line:
            port.write(b"STATUS\n")
    else:
        sys.exit("Join not confirmed. Check that board 1 is powered and the Wi-Fi password is correct. Rerun setup_third_station.py with the USB port to retry without flashing.")
