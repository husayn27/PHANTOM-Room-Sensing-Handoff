"""Experimental multi-RX alignment/fusion. Never interprets amplitude as person count."""
from collections import deque

import numpy as np

from csi_packet import packet_error
from csi_quality import normalized_spectrum


class ClockMap:
    """Affine device-time to common host-monotonic time from past sync anchors.

    Cross-host wall-clock timestamps are NOT interchangeable with a common monotonic
    clock. Callers must provide a verified common time domain and uncertainty.
    """
    def __init__(self, anchors, time_domain, max_error_s=.1):
        a = np.asarray(anchors, dtype=float)
        if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or not np.isfinite(a).all()
                or not time_domain or not np.isfinite(max_error_s) or not 0 < max_error_s <= .15
                or (np.diff(a[:, 0]) <= 0).any() or (np.diff(a[:, 1]) <= 0).any()):
            raise ValueError('Need monotonic device_us/common-host anchors')
        self.device_origin, self.host_origin = a[0]
        x, y = (a[:, 0]-self.device_origin)/1e6, a[:, 1]-self.host_origin
        self.slope, self.intercept = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
        self.error_s = float(np.max(np.abs(self.slope*x+self.intercept-y)))
        if not .999 <= self.slope <= 1.001 or self.error_s > max_error_s:
            raise ValueError('Clock drift or synchronization residual out of bounds')
        self.time_domain = time_domain
        self.learned_until = float(a[-1, 1])

    def transform(self, device_us):
        if not np.isfinite(device_us):
            raise ValueError('Non-finite device clock')
        return float(self.host_origin+self.intercept+self.slope*(device_us-self.device_origin)/1e6)


class ReceiverAligner:
    def __init__(self, receivers, clocks, baselines, tolerance_s=.15, window_s=4.):
        self.receivers = tuple(receivers)
        if (not self.receivers or len(set(self.receivers)) != len(self.receivers)
                or set(clocks) != set(self.receivers) or set(baselines) != set(self.receivers)
                or len({c.time_domain for c in clocks.values()}) != 1
                or not np.isfinite([tolerance_s, window_s]).all() or not 0 < tolerance_s <= .2
                or window_s not in (2., 4., 8., 12.)
                or any(baselines[r].get('time_domain') != clocks[r].time_domain for r in self.receivers)):
            raise ValueError('Explicit receiver clocks/baselines in one time domain required')
        self.clocks, self.baselines = dict(clocks), dict(baselines)
        self.tolerance_s, self.window_s = tolerance_s, window_s
        self.buffers = {r: deque(maxlen=600) for r in receivers}
        self.last = {}
        self.failed = set()

    def add(self, receiver, packet):
        if receiver not in self.buffers or packet_error(packet) or packet.get('receiver_id') != receiver:
            raise ValueError('Unknown receiver or malformed packet')
        if receiver in self.failed:
            raise ValueError('Receiver needs explicit clock/baseline reinitialization')
        previous = self.last.get(receiver)
        if previous and (packet['id'] <= previous['id'] or packet['device_unwrapped_us'] <= previous['device_unwrapped_us']):
            self.buffers[receiver].clear()
            self.failed.add(receiver)
            raise ValueError('Receiver counter/clock reset')
        aligned = self.clocks[receiver].transform(packet['device_unwrapped_us'])
        self.buffers[receiver].append((aligned, dict(packet)))
        self.last[receiver] = dict(packet)

    def snapshot(self, end):
        if not np.isfinite(end):
            raise ValueError('Non-finite aligned decision')
        grid = end-self.window_s + (np.arange(round(self.window_s*5))+.5)/5
        arrays, masks = [], []
        for r in self.receivers:
            if end <= self.clocks[r].learned_until:
                raise ValueError('Clock fitting uses future anchors for this decision')
            if self.baselines[r]['end_t'] >= end-self.window_s:
                raise ValueError('Receiver baseline overlaps/follows the aligned window')
            data = [(t, p) for t, p in self.buffers[r] if end-self.window_s <= t < end]
            values, mask = np.zeros((len(grid), 56)), np.zeros(len(grid), dtype=bool)
            used = set()
            for i, target in enumerate(grid):
                candidates = [(abs(t-target), j, p) for j, (t, p) in enumerate(data)
                              if j not in used and abs(t-target) <= self.tolerance_s]
                if candidates:
                    _, j, packet = min(candidates, key=lambda x: x[0])
                    if packet['channel'] != self.baselines[r]['channel']:
                        continue
                    values[i] = normalized_spectrum(packet['spectrum'], self.baselines[r])
                    mask[i] = True
                    used.add(j)
            arrays.append(values)
            masks.append(mask)
        masks = np.asarray(masks)
        return {'receivers': list(self.receivers), 'grid': grid.tolist(), 'values': np.asarray(arrays),
                'mask': masks, 'coverage': masks.mean(axis=1).tolist(),
                'missing_receivers': [r for r, m in zip(self.receivers, masks) if not m.any()],
                'time_domain': next(iter(self.clocks.values())).time_domain}


def feature_fusion(snapshot):
    """Explicit receiver-order mean/std plus coverage masks, not a trained detector."""
    features = []
    for values, mask in zip(snapshot['values'], snapshot['mask']):
        valid = values[mask]
        features.extend(valid.mean(axis=0) if len(valid) else np.zeros(56))
        features.extend(valid.std(axis=0) if len(valid) else np.zeros(56))
        features.append(float(mask.mean()))
    return np.asarray(features, dtype=float)


def decision_fusion(decisions, expected_receivers, classes, now, max_age_s=2.):
    """Late fusion requires every receiver and agreement; no independence multiplication."""
    if (not expected_receivers or len(set(expected_receivers)) != len(expected_receivers)
            or len(classes) < 2 or len(set(classes)) != len(classes)
            or not np.isfinite([now, max_age_s]).all() or max_age_s <= 0):
        raise ValueError('Invalid fusion schema/time')
    valid, reasons = [], []
    for r in expected_receivers:
        d = decisions.get(r)
        if (not d or not d.get('quality_valid') or d.get('classes') != list(classes)
                or not 0 <= now-d.get('t', float('-inf')) <= max_age_s):
            reasons.append('missing/stale/invalid receiver: '+r)
            continue
        p = np.asarray(d.get('probabilities'), dtype=float)
        if p.shape != (len(classes),) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
            reasons.append('invalid probability schema: '+r)
            continue
        valid.append(p)
    if reasons or not valid:
        return {'label': 'UNKNOWN', 'probabilities': None, 'reasons': reasons, 'experimental': True}
    p = np.mean(valid, axis=0)
    agree = len({int(v.argmax()) for v in valid}) == 1
    return {'label': classes[int(p.argmax())] if agree and p.max() >= .6 else 'UNKNOWN',
            'probabilities': p.tolist(), 'reasons': [] if agree else ['receivers disagree'],
            'experimental': True, 'calibrated': False}


class ExperimentalOccupancy:
    """Disabled zero/one/multiple head over labeled fused features, never raw intensity."""
    def __init__(self):
        self.model = None

    def fit(self, x, labels, sessions, scenarios):
        from sklearn.ensemble import RandomForestClassifier
        if (set(labels) != {'ZERO', 'ONE', 'MULTIPLE'} or len(set(sessions)) < 3
                or not {'BOTH_STANDING', 'ONE_WALKING', 'BOTH_WALKING'} <= set(scenarios)):
            raise ValueError('Need independent sessions, all counts and multiple-person scenarios')
        if len(x) != len(labels) or len(labels) != len(sessions) or len(labels) != len(scenarios):
            raise ValueError('Occupancy labels/provenance misaligned')
        self.model = RandomForestClassifier(n_estimators=100, min_samples_leaf=4,
                                           class_weight='balanced', random_state=1729, n_jobs=1).fit(x, labels)
        return self

    def predict(self, x):
        return {'label': 'UNKNOWN', 'enabled': False,
                'reason': 'Experimental counting is disabled pending independent physical validation and approval'}

    def research_probabilities(self, x):
        if self.model is None:
            raise ValueError('Occupancy model not trained')
        return self.model.predict_proba(x)
