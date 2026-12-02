"""Replay confirmed USB trials through the shipping streaming inference path."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
from phantom_usb_zones import Hub, RX_MAC, NAMES


def evaluate(folder):
    rows = []
    trials = json.loads((folder / 'results.json').read_text())
    with TemporaryDirectory() as tmp:
        for i, trial in enumerate(trials, 1):
            if not trial['confirmed']:
                continue
            hub = Hub(tmp)
            observations, timestamps, predictions = [], [], []
            rejected = 0
            for line in (folder / f'trial-{i}.txt').read_text().splitlines():
                if not line.startswith('CSI_B64,'):
                    continue
                try:
                    now = int(line.split(',')[11]) / 1e6
                except (IndexError, ValueError):
                    rejected += 1
                    continue
                hub.accept(RX_MAC, line, now)
                if hub.detectors[RX_MAC].previous != now:
                    continue
                timestamps.append(now)
                current = hub.motion_predictions.get(RX_MAC)
                if current and current[0] == now:
                    predictions.append(current[1])
                    observations.append([round(now-timestamps[0], 2),current[1]])
            span = timestamps[-1]-timestamps[0] if len(timestamps)>1 else 0
            rows.append(dict(scenario=trial['scenario'], expected=trial['expected'],
                             packets=len(timestamps), seconds=round(span,2),
                             valid_hz=round((len(timestamps)-1)/span,2) if span else None,
                             rejected=rejected+hub.rejected[RX_MAC],
                             moving=predictions.count('Moving'),quiet=predictions.count('Quiet'),
                             decisions=observations))
            if timestamps:
                assert hub.state(timestamps[-1]+3)['occupancy']=='Sensor unreliable'
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    rows=evaluate(args.folder)
    for row in rows:
        print({k:v for k,v in row.items() if k!='decisions'})
    if args.out:
        args.out.write_text(json.dumps(rows,indent=2)+'\n')
