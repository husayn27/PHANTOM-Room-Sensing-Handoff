"""Compare simultaneous fast and primary decisions on confirmed local recordings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from phantom_usb_zones import Hub,RX_MAC,NAMES
from csi_packet import compact_row,decode


def evaluate(folder):
    rows=[]
    with TemporaryDirectory() as temp:
        for i,trial in enumerate(json.loads((folder/'results.json').read_text()),1):
            if not trial['confirmed']:
                continue
            hub=Hub(temp)
            first_time=None
            last_tick=-1
            votes={'both_moving':0,'only_fast':0,'only_primary':0,'both_quiet':0}
            for line in (folder/f'trial-{i}.txt').read_text().splitlines():
                if not line.startswith('CSI_B64,'):
                    continue
                try:
                    t=decode(compact_row(line))['device_us']/1e6
                except ValueError:
                    continue
                if first_time is None:
                    first_time=t
                hub.accept(RX_MAC,line,t)
                tick=int(t-first_time)
                if tick==last_tick:
                    continue
                last_tick=tick
                state=hub.state(t)
                name=NAMES[RX_MAC]
                fast=state['fast_motion'].get(name)
                primary=state['motion'].get(name)
                if fast not in ('Moving','Quiet') or primary not in ('Moving','Quiet'):
                    continue
                if fast=='Moving':
                    votes['both_moving' if primary=='Moving' else 'only_fast']+=1
                else:
                    votes['only_primary' if primary=='Moving' else 'both_quiet']+=1
            rows.append(dict(trial=trial['scenario'],expected=trial['expected'],**votes))
    return rows


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    result=evaluate(root/'recordings/web-tests/20261201-195258-027598')
    (root/'public_csi/detector-comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
