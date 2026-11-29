"""Opt-in causal temporal RF context. No global feature-set/default changes."""
from collections import deque

import numpy as np

TEMPORAL_VERSION = 'trailing_context_v1'
CONTEXT_FEATURES = ('shape_tstd_mean_db', 'ref_shape_median_db', 'profile_smoothness_db')


class CausalContext:
    def __init__(self, length=3, max_gap_s=2.01):
        if length < 1 or max_gap_s <= 0:
            raise ValueError('Invalid context configuration')
        self.history = deque(maxlen=length)
        self.max_gap_s = max_gap_s
        self.key = None
        self.last_t = None

    def reset(self):
        self.history.clear()
        self.key = self.last_t = None

    def update(self, features, now, recording_key):
        if (features is None or self.key != recording_key or self.last_t is not None
                and not 0 < now-self.last_t <= self.max_gap_s):
            self.reset()
        if features is None:
            return None
        values = np.array([features.get(k, 0.) for k in CONTEXT_FEATURES])
        if not np.isfinite(values).all() or not np.isfinite(now):
            raise ValueError('Non-finite temporal input')
        self.history.append(values)
        self.key, self.last_t = recording_key, now
        matrix = np.asarray(self.history)
        # Includes only completed windows at/before now; never centered/future context.
        return np.concatenate((matrix.mean(axis=0), matrix.std(axis=0),
                               matrix[-1]-matrix[0], [len(matrix)])).tolist()


def temporal_matrix(rows, feature_names):
    context, output = CausalContext(), [None]*len(rows)
    for index in sorted(range(len(rows)), key=lambda i: (
            rows[i]['session_id'], rows[i]['recording_id'], rows[i]['end_t'])):
        row = rows[index]
        extra = context.update(row['features'], row['end_t'], (row['session_id'], row['recording_id']))
        if extra is not None:
            output[index] = [row['features'][k] for k in feature_names] + extra
    return output
