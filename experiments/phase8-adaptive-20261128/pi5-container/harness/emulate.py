"""Test harness only: two pseudo-terminals replay recorded ESP32 serial bytes at their original receipt timing.

Plug/unplug follows a schedule. Bytes due while a board is unplugged, or while nobody reads the port,
are dropped, as they would be with real hardware. This is not new sensor data.
"""
import fcntl
import json
import os
from pathlib import Path
import pty
import sys
import time
import tty

chunks_path, devdir, log_path, start_file = sys.argv[1:5]
DATA_AT = 8.
SCHEDULE = [(8., "plug", "radar1"), (8., "plug", "radar2"), (75., "unplug", "radar1"), (90., "plug", "radar1"),
            (129., "unplug", "radar1"), (129., "unplug", "radar2")]
NAMES = dict(radar1="phantom-tx", radar2="phantom-rx")
lines = Path(chunks_path).read_text().splitlines()
meta = json.loads(lines[0])
rows = [json.loads(l) for l in lines[1:]]
ports, stats = {}, {b: dict(written=0, dropped=0) for b in NAMES}
log = open(log_path, "w")
t0 = time.time()
Path(start_file).write_text(json.dumps(dict(t0=t0, data_at_s=DATA_AT, trial_start_tau=DATA_AT+meta["trial_start_s"],
                                            trial_end_tau=DATA_AT+meta["trial_end_s"], schedule=SCHEDULE)))


def note(**kw):
    log.write(json.dumps(dict(tau=round(time.time()-t0, 3), **kw))+"\n")
    log.flush()


def plug(b):
    m, s = pty.openpty()
    tty.setraw(s)
    fcntl.fcntl(m, fcntl.F_SETFL, fcntl.fcntl(m, fcntl.F_GETFL) | os.O_NONBLOCK)
    link, tmp = Path(devdir)/NAMES[b], Path(devdir)/(NAMES[b]+".new")
    if tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(os.ttyname(s))
    os.replace(tmp, link)
    ports[b] = (m, s)
    note(action="plug", board=b, pts=os.ttyname(s))


def unplug(b):
    m, s = ports.pop(b)
    (Path(devdir)/NAMES[b]).unlink()
    os.close(m)
    os.close(s)
    note(action="unplug", board=b, **stats[b])


events = sorted(SCHEDULE)
i = 0
for t_ns, board, hexdata in rows:
    due = DATA_AT+t_ns/1e9
    while events and events[0][0] <= due:
        at, action, b = events.pop(0)
        time.sleep(max(0., t0+at-time.time()))
        (plug if action == "plug" else unplug)(b)
    time.sleep(max(0., t0+due-time.time()))
    data = bytes.fromhex(hexdata)
    if board not in ports:
        stats[board]["dropped"] += len(data)
        continue
    try:
        n = os.write(ports[board][0], data)
    except BlockingIOError:
        n = 0
    stats[board]["written"] += n
    stats[board]["dropped"] += len(data)-n
for at, action, b in events:
    time.sleep(max(0., t0+at-time.time()))
    (plug if action == "plug" else unplug)(b)
note(action="end", **{b: v for b, v in stats.items()})
