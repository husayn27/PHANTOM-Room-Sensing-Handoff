"""Streaming motion alerts for the original PHANTOM CSI link."""
from collections import deque
import json
from pathlib import Path
import time
import numpy as np
from csi_packet import compact_row, decode


class MotionSentry:
    def __init__(self):
        self.threshold = None
        self.calibration = None
        self.history = deque(maxlen=30)
        self.last_window = None
        self.reset_stream()

    def reset_stream(self):
        self.frames = []
        self.start = self.previous = None
        self.high = self.low = 0
        self.active = False
        self.last_window = None

    def calibrate(self):
        self.reset_stream()
        self.calibration = []
        self.threshold = None

    def accept(self, line, now):
        if not line.startswith('CSI_B64,'):
            return
        try:
            p = decode(compact_row(line))
        except (ValueError, KeyError, TypeError):
            return
        t = p['device_us'] / 1e6
        if self.previous is not None and not 0 < t-self.previous <= .25:
            self.reset_stream()
            if self.calibration is not None:
                self.calibration.clear()
        self.previous = t
        if self.start is None:
            self.start = t
        if t-self.start >= 1:
            if len(self.frames) >= 14:
                self.evaluate(now)
            else:
                self.reset_stream()
                if self.calibration is not None:
                    self.calibration.clear()
                self.start = t-1
            self.start += 1
            self.previous = t
            self.frames = []
        self.frames.append(p['spectrum'])
        return p

    def evaluate(self, now):
        x = 20*np.log10(np.maximum(self.frames,1))
        x -= np.median(x,axis=1,keepdims=True)
        # Typical carrier amplitude swing within the most recent second.
        swing = float(np.median(np.quantile(x,.9,axis=0)-np.quantile(x,.1,axis=0)))
        self.last_swing = swing
        self.last_window = now
        if self.calibration is not None:
            self.calibration.append(swing)
            if len(self.calibration) == 20:
                self.threshold = max(.5, 1.5*max(self.calibration))
                self.calibration = None
            return
        if self.threshold is None:
            return
        self.high = self.high+1 if swing>self.threshold else 0
        self.low = self.low+1 if swing<.8*self.threshold else 0
        if self.high>=2 and not self.active:
            self.active = True
            self.history.append(time.strftime('%H:%M:%S'))
        if self.low>=3:
            self.active = False

    def state(self, now):
        if self.calibration is not None:
            label = f'Calibrating · {len(self.calibration)}/20 usable seconds'
        elif self.threshold is None:
            label = 'Disarmed'
        elif self.last_window is None or now-self.last_window>2:
            label = 'Signal unavailable'
        else:
            label = 'Motion alert' if self.active else 'Armed · quiet'
        return dict(label=label,events=list(self.history),threshold=self.threshold)


def replay(folder):
    sentry = MotionSentry()
    trials = json.loads((folder/'results.json').read_text())
    if not trials[0]['confirmed'] or trials[0]['scenario']!='Empty baseline':
        raise ValueError('A confirmed empty baseline is required')
    sentry.calibrate()
    out=[]
    for i,trial in enumerate(trials,1):
        if not trial['confirmed']:
            continue
        sentry.reset_stream()
        sentry.history.clear()
        for line in (folder/f'trial-{i}.txt').read_text().splitlines():
            sentry.accept(line,0)
        out.append((trial['scenario'],len(sentry.history),sentry.threshold))
    return out

if __name__=='__main__':
    import sys
    for row in replay(Path(sys.argv[1])):
        print(*row)
