"""Record timestamped room decisions at 1 Hz independently of dashboard clients."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time


def run(hub, stop, directory):
    path=Path(directory)/'motion-history.sqlite'
    path.parent.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY, utc_ms INTEGER, monotonic_s REAL, motion TEXT, rate TEXT, variation TEXT)')
        db.execute('CREATE INDEX IF NOT EXISTS observations_time ON observations(utc_ms)')
        next_prune=0
        while not stop.is_set():
            now=time.monotonic()
            state=hub.state(now)
            utc_ms=time.time_ns()//1_000_000
            try:
                with db:
                    db.execute('INSERT INTO observations(utc_ms,monotonic_s,motion,rate,variation) VALUES(?,?,?,?,?)',
                               (utc_ms,now,json.dumps(state['motion']),json.dumps(state['rate']),
                                json.dumps(state['trace'][-1] if state['trace'] else [None,None])))
                    if now>=next_prune:
                        db.execute('DELETE FROM observations WHERE utc_ms<?',(utc_ms-7*86400000,))
                        next_prune=now+3600
            except sqlite3.Error as e:
                print(f'Motion history write failed: {e}',flush=True)
            stop.wait(max(0,now+1-time.monotonic()))


def recent_events(directory, now_ms=None):
    """Summarize onsets from the last hour, breaking events on missing observations."""
    path=Path(directory)/'motion-history.sqlite'
    if not path.is_file():
        return []
    end=time.time_ns()//1_000_000 if now_ms is None else now_ms
    events=[]
    bed_start=last=None
    event=None
    with closing(sqlite3.connect(path)) as db:
        rows=db.execute('SELECT utc_ms,motion FROM observations WHERE utc_ms BETWEEN ? AND ? ORDER BY utc_ms,id',
                        (end-3600000,end))
        for t,raw in rows:
            m=json.loads(raw)
            door=m.get('Table receiver')=='Moving'
            bed=m.get('Door receiver')=='Moving'
            if last is None or not 0<t-last<=2000:
                bed_start=event=None
            if not bed:
                bed_start=None
            elif bed_start is None:
                bed_start=t
            confirmed_bed=bed_start is not None and t-bed_start>=2000
            if door or confirmed_bed:
                if event is None:
                    event=dict(start=t,last=t,door=False,bed=False)
                    events.append(event)
                event.update(last=t,door=event['door'] or door,bed=event['bed'] or confirmed_bed)
            else:
                event=None
            last=t
    return list(reversed(events))
