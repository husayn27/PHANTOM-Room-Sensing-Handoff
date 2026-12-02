"""Bounded hardware health history. Sample the collector independently of browser polling."""
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


class HealthHistory:
    def __init__(self, path):
        self.path = Path(path)
        self.samples = deque(maxlen=720)
        self.started = time.monotonic()

    def observe(self, state, now):
        self.samples.append(dict(t=round(now-self.started,2), rate=state['rate'],
                                 rejected=state['rejected'], motion=state['motion']))
        observed = list(self.samples)
        # Each sample represents a snapshot of the preceding two seconds.
        rates = {name:[item['rate'][name] for item in observed] for name in state['rate']}
        return dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                    first_sample_s=observed[0]['t'], last_sample_s=observed[-1]['t'],
                    elapsed_s=round(now-self.started,2), samples=len(observed),
                    longest_sample_interval_s=round(max((b['t']-a['t'] for a,b in zip(observed,observed[1:])),default=0),2),
                    links={name:dict(current_hz=values[-1],minimum_hz=min(values),
                                     mean_hz=round(sum(values)/len(values),2),
                                     zero_rate_samples=values.count(0)) for name,values in rates.items()},
                    history=observed)

    def run(self, hub, stop):
        self.path.parent.mkdir(exist_ok=True,parents=True)
        tmp=self.path.with_suffix('.tmp')
        while not stop.wait(5):
            now=time.monotonic()
            report=self.observe(hub.state(now),now)
            try:
                tmp.write_text(json.dumps(report))
                os.replace(tmp,self.path)
            except OSError as exc:
                print(f'Health report unavailable: {exc}',flush=True)
