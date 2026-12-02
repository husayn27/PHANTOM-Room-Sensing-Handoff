"""Read simultaneous receiver captures and export an interactive offline dashboard."""
import argparse
from collections import Counter
import json
import math
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from phantom_usb_zones import Hub, NAMES, RX_MAC, THIRD

RECEIVERS = {NAMES[RX_MAC]: RX_MAC, NAMES[THIRD]: THIRD}


def frames(path):
    previous = 0
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                when, name, payload = json.loads(line)
                if not math.isfinite(when) or when < 0 or name not in RECEIVERS or not isinstance(payload,str):
                    raise ValueError('invalid receiver record')
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path.name} line {number}: {exc}') from exc
            previous = max(previous, when)
            yield previous, RECEIVERS[name], payload


def analyze(path):
    rows, counts = [], Counter()
    next_tick = 0
    last = 0
    with TemporaryDirectory() as folder:
        hub = Hub(folder)
        spectra = {m:[] for m in RECEIVERS.values()}
        columns = {m:[] for m in RECEIVERS.values()}
        for t, receiver, line in frames(path):
            while next_tick < t:
                state = hub.state(next_tick)
                trace = state['trace']
                for m,buf in spectra.items():
                    if buf:
                        columns[m].append(np.round(np.median(buf,axis=0),1).tolist())
                    else:
                        columns[m].append(None)
                    buf.clear()
                rows.append(dict(t=next_tick, variation=trace[-1] if trace else [None,None],
                                 fast=[state['fast_motion'].get(n,'Waiting') for n in RECEIVERS],
                                 motion=[state['motion'].get(n,'Waiting') for n in RECEIVERS],
                                 rate=[state['rate'][n] for n in RECEIVERS]))
                next_tick += .5
            before=hub.detectors[receiver].previous
            hub.accept(receiver,line,t)
            if hub.detectors[receiver].previous!=before and receiver in hub.latest:
                spectra[receiver].append(20*np.log10(np.maximum(1,hub.latest[receiver]['spectrum'])))
            counts[receiver] += 1
            last = t
        summary = dict(seconds=round(last,2),links={NAMES[m]:dict(records=counts[m],
                       rejected=hub.rejected[m],counter_gaps=hub.gaps[m]) for m in RECEIVERS.values()})
    # A per-carrier median over the capture is a display reference only.
    heatmaps=[]
    for m in RECEIVERS.values():
        cols=columns[m]
        present=[v for v in cols if v is not None]
        reference=np.median(present,axis=0) if present else []
        heatmaps.append([None if v is None else np.round(v-reference,1).tolist() for v in cols])
    return dict(summary=summary,rows=rows,heatmaps=heatmaps)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    data=analyze(args.capture)
    template=Path(__file__).with_name('phantom_dual_replay.html').read_text()
    args.out.write_text(template.replace('CAPTURE_DATA',json.dumps(data,allow_nan=False)))
    print(json.dumps(data['summary']))


if __name__=='__main__':
    main()
