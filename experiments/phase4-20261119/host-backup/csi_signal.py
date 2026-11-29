"""Provisional signal motion, not a trained human/activity/occupancy classifier."""
import math
import statistics
import time
from collections import deque

from csi_metrics import decibels

WINDOW_S = 4
LOW_DB = 0.35
HIGH_DB = 0.75


class MotionIndicator:
    def __init__(self):
        self.latest = None
        self.history = deque(maxlen=120)

    def update(self, packets, now):
        began = time.perf_counter()
        points = [p for p in packets if now - WINDOW_S <= p['t'] < now]
        reasons = []
        gaps = [WINDOW_S] if not points else [points[0]['t'] - (now - WINDOW_S), now - points[-1]['t']]
        for a, b in zip(points, points[1:]):
            gaps.append(b['t'] - a['t'])
            if b['id'] <= a['id'] or b['t'] <= a['t']:
                reasons.append('counter/time reversal')
            if 'device_unwrapped_us' in b and 'device_unwrapped_us' in a:
                dt = (b['device_unwrapped_us'] - a['device_unwrapped_us']) / 1e6
                gaps.append(dt)
                if dt <= 0:
                    reasons.append('device clock reversal')
        if len(points) < 15:
            reasons.append('fewer than 15 of 20 expected packets')
        if max(gaps) > 1:
            reasons.append('gap over 1 s')
        if len({p['channel'] for p in points}) > 1:
            reasons.append('channel changed')
        result = {'t': now, 'kind': 'provisional_signal_not_rf', 'label': 'INSUFFICIENT_DATA',
                  'probabilities': None, 'score_db': None, 'low_db': LOW_DB, 'high_db': HIGH_DB,
                  'packets': len(points), 'max_gap_s': max(gaps), 'reasons': reasons}
        if not reasons:
            db = [decibels(p['spectrum']) for p in points]
            common = [statistics.median(a) for a in db]
            shape = [[a - level for a in row] for row, level in zip(db, common)]
            score = statistics.median(statistics.pstdev(col) for col in zip(*shape))
            result.update(score_db=score, common_std_db=statistics.pstdev(common),
                          label='MOTION_LIKELY' if score >= HIGH_DB else 'LOW_MOTION' if score <= LOW_DB else 'UNCERTAIN')
        result['latency_ms'] = (time.perf_counter() - began) * 1000
        self.latest = result
        self.history.append({'t': now, 'label': result['label'], 'score_db': result['score_db']})
        return result

    def state(self):
        return {'latest': self.latest, 'history': list(self.history), 'window_s': WINDOW_S,
                'disclaimer': 'Unvalidated fixed signal thresholds. Low motion is not proof of an empty room; no people count.'}
