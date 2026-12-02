"""Persist browser crossing observations idempotently across phones and restarts."""
import json
import math
from pathlib import Path
import sqlite3

LOCATIONS=('1 → 2 midpoint','1 → 2 near board 2','1 → 3 midpoint','Chair gap','Table gap')
OUTCOMES=('Board 1 → 2 first','Board 1 → 3 first','Both links together','Incomplete coverage','No motion detected')


def save(directory,record):
    start=record.get('start')
    if type(start) is not int or not 0<start<10**14:
        raise ValueError('Invalid start timestamp')
    gap,result=record.get('gap'),record.get('result')
    if gap not in LOCATIONS or result not in OUTCOMES:
        raise ValueError('Invalid location or outcome')
    peaks=record.get('peaks',[None,None])
    if not isinstance(peaks,list) or len(peaks)!=2 or any(x is not None and
            (type(x) not in (float,int) or not math.isfinite(x) or not 0<=x<=200) for x in peaks):
        raise ValueError('Invalid CSI peaks')
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(directory/'crossings.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS trials(start_ms INTEGER,location TEXT,outcome TEXT,peak_12 REAL,peak_13 REAL,PRIMARY KEY(start_ms,location))')
        db.execute('INSERT OR IGNORE INTO trials VALUES(?,?,?,?,?)',(start,gap,result,*peaks))
