#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python - <<'PY'
import csv
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from threading import Event

import serial
from csi_packet import compact_row, decode
from csi_serial import open_no_reset
from phantom_hardware import CSI_HEADER

folder = Path('recordings/receiver-diagnostics') / datetime.now().strftime('baud-%Y%m%d-%H%M%S-%f')
folder.mkdir(parents=True)
with (folder/'summary.txt').open('x') as summary, open_no_reset(serial.Serial, '/dev/cu.usbserial-0001', Event(), lambda _: None, attempts=1) as port:
    for rate in (921600, 460800, 115200):
        port.baudrate = rate
        time.sleep(1)
        port.reset_input_buffer()
        end = time.monotonic()+10
        counts = Counter()
        pending = b''
        with (folder/f'{rate}-csi.txt').open('x') as raw:
            while time.monotonic()<end:
                block = port.read(4096)
                counts['bytes'] += len(block)
                *lines, pending = (pending+block).split(b'\n')
                pending = pending[-4096:]
                for line in lines:
                    s=line.strip().decode('ascii', errors='replace')
                    if s.startswith('PHANTOM_'):
                        counts[s.split(',')[0][:50]] += 1
                    if not s.startswith(('CSI_B64,','CSI_DATA,')):
                        continue
                    try:
                        if s.startswith('CSI_B64,'):
                            decode(compact_row(s))
                        else:
                            cols = next(csv.reader([s]))
                            if len(cols)!=len(CSI_HEADER):
                                raise ValueError('column count')
                            decode(dict(zip(CSI_HEADER,cols)))
                    except (ValueError, KeyError, csv.Error, TypeError):
                        counts['rejected CSI'] += 1
                        continue
                    counts['valid CSI'] += 1
                    raw.write(s+'\n')
        msg=f'{rate} baud: {dict(counts)}'
        print(msg, flush=True)
        print(msg, file=summary, flush=True)
        if counts['valid CSI']>=10:
            break
print('Saved',folder)
PY
