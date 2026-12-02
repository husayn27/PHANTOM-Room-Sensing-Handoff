"""Timed, operator-labelled trials on the same authenticated CSI feed as the monitor."""
import json
import math
import threading
import time
from datetime import datetime

from phantom_room_test import ROOT, score

SCENARIOS = {
    'Empty baseline': 'empty', 'One sitting': 'static', 'One standing': 'static',
    'One walking': 'moving', 'Two sitting': 'static', 'Two walking': 'moving',
    'One sitting and one walking': 'moving', 'Empty again': 'empty',
}


class Trials:
    def __init__(self, model, root=None):
        self.model = model
        self.folder = (root or ROOT/'recordings/web-tests') / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.history = []
        self.active = None
        self.lock = threading.Lock()

    def start(self, name):
        with self.lock:
            if name not in SCENARIOS or self.active:
                raise ValueError('Finish the current trial first or choose a listed scenario.')
            if name != 'Empty baseline' and not any(r['scenario']=='Empty baseline' and r['confirmed'] and r['predictions'] for r in self.history):
                raise ValueError('Record and confirm an empty baseline first.')
            self.folder.mkdir(parents=True, exist_ok=True)
            self.active = dict(name=name, start=time.monotonic()+15, lines=[], result=None)

    def accept(self, now, lines):
        with self.lock:
            a = self.active
            if a and a['start'] <= now < a['start']+25:
                a['lines'].extend(line for line in lines if line.startswith(('CSI_B64,','CSI_DATA,')))

    def state(self):
        with self.lock:
            a = self.active
            phase, remaining = 'Ready', 0
            if a:
                elapsed = time.monotonic()-a['start']
                if elapsed < 0:
                    phase, remaining = 'Prepare', math.ceil(-elapsed)
                elif elapsed < 25:
                    phase, remaining = 'Recording', math.ceil(25-elapsed)
                else:
                    phase = 'Review'
                    if a['result'] is None:
                        try:
                            result = score(a['lines'], self.model)
                        except ValueError:
                            result = dict(predictions=[], error='Discontinuous packet timestamps')
                        a['result'] = dict(scenario=a['name'], expected=SCENARIOS[a['name']], **result)
                        (self.folder/f'trial-{len(self.history)+1}.txt').write_text('\n'.join(a['lines']))
            return dict(phase=phase, seconds=remaining, scenario=a['name'] if a else None,
                        result=a['result'] if a else None, history=list(self.history))

    def finish(self, confirm):
        with self.lock:
            if not self.active or self.active['result'] is None:
                raise ValueError('Wait for the capture to finish.')
            result = dict(self.active['result'], confirmed=confirm)
            records = self.history + [result]
            tmp = self.folder/'results.tmp'
            tmp.write_text(json.dumps(records,indent=2))
            tmp.replace(self.folder/'results.json')
            self.history = records
            self.active = None
