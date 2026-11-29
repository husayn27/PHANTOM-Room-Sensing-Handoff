"""Phase 4: honest model comparison on the original cohort S01.

Leave-one-RECORDING-out cross-validation (15 folds; whole recordings held out, no
window leakage). Compares:
  - trial-style two-feature nearest-centroid detector (the design that failed),
  - RandomForest on within+reference (original pipeline features),
  - RandomForest on enhanced+reference,
  - RandomForest on enhanced+spatial+reference (new set),
  - the existing threshold monitor rule (binary presence task only).

Framing: ONE session, one room, one person, overlapping windows within recordings.
This is feature-set research, NOT deployment accuracy. Frozen S05/S06 are untouched
(they do not exist yet). RF hyperparameters fixed a priori (no tuning on any data).
"""
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_sessions, windows
from csi_features import FEATURE_SETS, vector
from csi_metrics import compare, median
from presence_ml import metrics

OUT = ROOT / 'experiments/overnight-20261119/outputs/p4_models.json'
DATASET = ROOT / 'datasets/presence'
CLASSES = ('EMPTY', 'PERSON_STANDING', 'PERSON_WALKING')
RF_CONFIG = dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features='sqrt',
                 class_weight='balanced_subsample', random_state=0, n_jobs=-1)


def trial_window_features(row):
    """The two per-second medians used by the failed placement detector, per window."""
    seconds = defaultdict(list)
    for p in row['packets']:
        c = compare(p['spectrum'], row['reference']['reference_db'])
        seconds[int(p['t'] - row['start_t'])].append((c['shape_db'], c['level_db']))
    values = [(np.median([s for s, _ in v]), np.median([l for _, l in v]))
              for _, v in sorted(seconds.items()) if len(v) >= 3]
    if not values:
        return None
    return np.array([np.median([v[0] for v in values]), np.median([v[1] for v in values])])


class TrialCentroid:
    """3-class generalization of csi_trial's nearest-centroid-with-abstention."""

    def fit(self, x, y):
        self.centers = {c: np.median(x[[i for i, v in enumerate(y) if v == c]], axis=0) for c in CLASSES}
        devs = np.abs(x - np.array([self.centers[v] for v in y]))
        self.scales = np.maximum([0.25, 0.75], 1.4826 * np.median(devs, axis=0))
        dists = [self.distance(v, self.centers[c]) for v, c in zip(x, y)]
        self.radius = max(3.0, 2 * max(dists))
        return self

    def distance(self, v, center):
        return math.sqrt(sum(((a - b) / s) ** 2 for a, b, s in zip(v, center, self.scales)))

    def predict(self, v):
        dists = {c: self.distance(v, center) for c, center in self.centers.items()}
        ranked = sorted(dists.values())
        if ranked[0] > self.radius or (ranked[1] - ranked[0]) < 0.5:
            return 'UNCERTAIN'
        return min(dists, key=dists.get)


def loro(rows, fit_predict):
    """Leave-one-recording-out predictions for rows."""
    predicted = {}
    for held in sorted({r['recording_id'] for r in rows}):
        train = [r for r in rows if r['recording_id'] != held]
        test = [r for r in rows if r['recording_id'] == held]
        predicted.update(fit_predict(train, test))
    return predicted


def rf_detector(feature_set):
    names = FEATURE_SETS[feature_set]

    def fit_predict(train, test):
        model = RandomForestClassifier(**RF_CONFIG)
        model.fit(np.array([vector(r['features'], names) for r in train]), [r['label'] for r in train])
        prob = model.predict_proba(np.array([vector(r['features'], names) for r in test]))
        out = {}
        for r, p in zip(test, prob):
            out[id(r)] = {'label': model.classes_[int(np.argmax(p))], 'confidence': float(p.max())}
        return out
    return fit_predict


def trial_detector():
    def fit_predict(train, test):
        x = np.array([trial_window_features(r) for r in train])
        model = TrialCentroid().fit(x, [r['label'] for r in train])
        out = {}
        for r in test:
            out[id(r)] = {'label': model.predict(trial_window_features(r)), 'confidence': None}
        return out
    return fit_predict


def report(rows, predicted, abstains):
    y_true = [r['label'] for r in rows]
    y_pred = [predicted[id(r)]['label'] for r in rows]
    result = {'windows': len(rows),
              'abstain_rate': float(np.mean([p == 'UNCERTAIN' for p in y_pred])) if abstains else 0.0}
    if abstains:
        kept = [(t, p) for t, p in zip(y_true, y_pred) if p != 'UNCERTAIN']
        result['coverage'] = len(kept) / len(rows)
        if kept:
            result['metrics_when_confident'] = metrics([t for t, _ in kept], [p for _, p in kept], CLASSES)
        result['abstain_by_true_class'] = dict(Counter(t for t, p in zip(y_true, y_pred) if p == 'UNCERTAIN'))
        y_pred = [p if p != 'UNCERTAIN' else 'EMPTY' for p in y_pred]  # forced, reported separately
        result['forced_choice'] = 'UNCERTAIN counted as EMPTY below'
    result['metrics'] = metrics(y_true, y_pred, CLASSES)
    return result


def main():
    sessions = load_sessions(DATASET)
    output = {}
    for window_s in (4.0, 8.0):
        rows = [r for r in windows(sessions, ['S01'], ROOT, hop_s=2.0, window_s=window_s,
                                   enhanced=True, spatial=True) if r['features']]
        print(f'{window_s:g} s: {len(rows)} valid windows '
              f'{dict(Counter(r["label"] for r in rows))}', flush=True)
        detectors = {'trial_two_feature': (trial_detector(), True)}
        for fs in ('within+reference', 'enhanced+reference', 'enhanced+spatial+reference'):
            detectors[f'rf_{fs}'] = (rf_detector(fs), False)
        section = {}
        for name, (fn, abstains) in detectors.items():
            began = time.perf_counter()
            predicted = loro(rows, fn)
            section[name] = report(rows, predicted, abstains)
            section[name]['loro_seconds'] = time.perf_counter() - began
            print(f'  {name}: macro-F1 {section[name]["metrics"]["macro_f1"]:.3f}'
                  + (f' (abstain {section[name]["abstain_rate"]:.2f})' if abstains else ''), flush=True)
        # Binary threshold monitor rule on the presence task.
        y_bin = ['EMPTY' if r['label'] == 'EMPTY' else 'PERSON' for r in rows]
        p_bin = ['EMPTY' if r['baseline'] is None else r['baseline'] for r in rows]
        section['threshold_monitor_presence'] = {'metrics': metrics(y_bin, p_bin, ('EMPTY', 'PERSON'))}
        # Latency: extraction + predict for the spatial RF on a sample.
        sample = rows[:: max(1, len(rows) // 60)]
        names = FEATURE_SETS['enhanced+spatial+reference']
        model = RandomForestClassifier(**RF_CONFIG).fit(
            np.array([vector(r['features'], names) for r in rows]), [r['label'] for r in rows])
        times = []
        from csi_features import window_features
        for r in sample:
            t0 = time.perf_counter()
            _, f = window_features(r['packets'], r['start_t'], r['end_t'], r['reference'],
                                   enhanced=True, spatial=True)
            model.predict_proba(np.array([vector(f, names)]))
            times.append((time.perf_counter() - t0) * 1000)
        section['latency_ms'] = {'median': float(np.median(times)), 'p95': float(np.percentile(times, 95)),
                                 'max': float(np.max(times)), 'samples': len(times),
                                 'includes': 'window_features(enhanced+spatial) + RF predict_proba, one window'}
        output[f'{window_s:g}s'] = section
    OUT.write_text(json.dumps(output, indent=1, default=float))
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
