"""Replay an actual two-link capture with a deliberate, timed receiver dropout."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from phantom_dual_replay import frames
from phantom_usb_zones import Hub,NAMES,RX_MAC,THIRD


def evaluate(path,missing):
    other=THIRD if missing==RX_MAC else RX_MAC
    stop,start=12,24
    assessed=0
    recovered=None
    with TemporaryDirectory() as tmp:
        baseline=Hub(tmp)
        impaired=Hub(tmp)
        for t,mac,line in frames(path):
            baseline.accept(mac,line,t)
            if mac!=missing or not stop<=t<start:
                impaired.accept(mac,line,t)
            if mac==other and stop+3<t<start:
                healthy=baseline.state(t)['motion'].get(NAMES[other])
                degraded=impaired.state(t)['motion']
                if degraded.get(NAMES[missing],'Waiting')!='Waiting' or degraded.get(NAMES[other])!=healthy:
                    raise AssertionError('Stale receiver decision or interference with healthy link')
                assessed+=int(healthy in ('Quiet','Moving'))
            if t>start and impaired.state(t)['motion'].get(NAMES[missing]) in ('Quiet','Moving') and recovered is None:
                recovered=t-start
            if t>start+8:
                break
    if assessed==0 or recovered is None:
        raise AssertionError('Insufficient healthy decisions or failed recovery')
    return round(recovered,2)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('capture',type=Path)
    path=parser.parse_args().capture
    for m in (RX_MAC,THIRD):
        print(NAMES[m],evaluate(path,m),'seconds to fresh inference after frames resumed')
