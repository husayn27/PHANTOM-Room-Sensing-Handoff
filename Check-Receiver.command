#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python - <<'PY'
from datetime import datetime
from pathlib import Path
from threading import Event
import re
import time
import serial
from csi_serial import open_no_reset
from csi_packet import compact_row, decode

path = '/dev/cu.usbserial-0001'
folder = Path('recordings/receiver-diagnostics')
folder.mkdir(parents=True, exist_ok=True)
log = folder / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.txt')
with log.open('x', encoding='utf-8') as out, open_no_reset(serial.Serial, path, Event(), lambda _: None, attempts=1) as port:
    print('Listening on', path, 'for 20 seconds.', flush=True)
    start = time.monotonic()
    valid = invalid = 0
    while time.monotonic() - start < 20:
        raw = port.readline(2048)
        if not raw:
            continue
        line = re.sub(r'\x1b\[[0-9;]*m', '', raw.decode(errors='backslashreplace')).strip()
        if line.startswith('CSI_B64,'):
            try:
                decode(compact_row(line))
                valid += 1
            except ValueError:
                invalid += 1
        else:
            out.write(f'{time.monotonic()-start:.2f}s {line}\n')
    summary = f'Valid CSI packets: {valid}. Invalid compact packets: {invalid}.'
    out.write(summary+'\n')
print(summary, 'Saved', log)
PY
