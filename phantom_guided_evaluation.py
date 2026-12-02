"""Score a guided two-link capture against reviewed cues and observer transitions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from phantom_usb_zones import Hub, NAMES, RX_MAC, THIRD
from phantom_crossing_session import STEPS


def summarize(folder):
    protocol=json.loads((folder/'protocol.json').read_text())
    if protocol.get('ground_truth') is False:
        raise ValueError('Unlabeled session. Use phantom_dual_replay.py for receiver and inference diagnostics.')
    cues=protocol['cues']
    ends=np.cumsum([seconds for _,seconds in cues])
    counters={name:Counter() for name,_ in cues}
    events=[]
    active=False
    macs={NAMES[m]:m for m in (RX_MAC,THIRD)}
    next_tick=0
    last=0
    with TemporaryDirectory() as tmp:
        hub=Hub(tmp)
        def tick(t):
            nonlocal active
            cue_index=int(np.searchsorted(ends,t,side='right'))
            if cue_index>=len(cues):
                return
            stats=counters[cues[cue_index][0]]
            motion=hub.state(t)['motion']
            ready=[motion.get(name) in ('Moving','Quiet') for name in macs]
            stats['ticks']+=1
            stats['paired']+=int(all(ready))
            moving='Moving' in motion.values()
            for name in macs:
                if motion.get(name)=='Moving':
                    stats[name+' moving']+=1
            if moving and not active:
                events.append([t,None])
            if not moving and active:
                events[-1][1]=t
            active=moving
        for line in (folder/'frames.jsonl').open():
            t,name,frame=json.loads(line)
            if name not in macs:
                continue
            # Concurrent callbacks can arrive slightly out of order in host time.
            t=max(t,last)
            while next_tick<t:
                tick(next_tick)
                next_tick+=.25
            hub.accept(macs[name],frame,t)
            last=t
        if active:
            events[-1][1]=last
    report=dict(observed_seconds=round(last,2),scheduled_seconds=sum(x[1] for x in cues),
                tick_seconds=.25,cue_counts=counters,detected_intervals=events)
    marks=folder/'annotations.jsonl'
    if marks.exists():
        truth=[]
        for line in marks.read_text().splitlines():
            t,on=json.loads(line)
            if on:
                truth.append([t,None])
            elif truth:
                truth[-1][1]=t
        complete=[(a,b) for a,b in truth if b is not None]
        used=set()
        delays=[]
        for a,b in complete:
            for i,(x,y) in enumerate(events):
                if i not in used and a<=x<=b:
                    used.add(i)
                    delays.append(x-a)
                    break
        report['observer_scoring']=dict(complete_intervals=len(complete),matched=len(used),
            precision=len(used)/len(events) if events else None,
            recall=len(used)/len(complete) if complete else None,
            median_onset_s=float(np.median(delays)) if delays else None,
            p95_onset_s=float(np.percentile(delays,95)) if delays else None,
            method='One alert onset within each annotated interval. Assumes exhaustive observer annotations.')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    print(json.dumps(summarize(p.parse_args().folder),indent=2))
