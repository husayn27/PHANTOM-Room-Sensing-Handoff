"""Frozen-protocol evaluation utilities. Whole-session partitions, recording summaries."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

SEED = 1729


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_partition(fit, assessment, session_level=True):
    """Final/calibration partitions may not share sessions, raw sources or recordings.

    session_level=False is explicitly exploratory LORO, never final evaluation.
    Overlapping sample intervals are rejected in either case. Final source
    separation covers shared references too; exploratory LORO may share a reference.
    """
    if not fit or not assessment:
        raise ValueError('Empty fitting or assessment partition')
    key = lambda r: (r['session_id'], r['recording_id'])
    if {key(r) for r in fit} & {key(r) for r in assessment}:
        raise ValueError('Recording crosses partitions')
    if session_level:
        if {r['session_id'] for r in fit} & {r['session_id'] for r in assessment}:
            raise ValueError('Session crosses partitions')
        if any(not r.get('source') for r in fit + assessment):
            raise ValueError('Source provenance required for session evaluation')
        if {str(Path(r['source']).resolve()) for r in fit} & {str(Path(r['source']).resolve()) for r in assessment}:
            raise ValueError('Raw source crosses partitions, even if spans do not overlap')
    by_source = defaultdict(list)
    for side, rows in enumerate((fit, assessment)):
        for r in rows:
            source = str(Path(r['source']).resolve()) if r.get('source') else r['session_id']
            if not np.isfinite([r['start_t'], r['end_t']]).all() or r['start_t'] >= r['end_t']:
                raise ValueError('Invalid window bounds')
            by_source[source].append((side, r['start_t'], r['end_t']))
    for spans in by_source.values():
        for side, start, end in spans:
            if any(other != side and max(start, a) < min(end, b) for other, a, b in spans):
                raise ValueError('Temporal overlap across partitions')


def validate_source_separation(train_intervals, assessment_intervals):
    fit = {str(Path(r['source']).resolve()) for r in train_intervals}
    held = {str(Path(r['source']).resolve()) for r in assessment_intervals}
    if fit & held:
        raise ValueError('Raw recording source crosses final train/test boundaries')


def classification_metrics(truth, predicted, classes):
    """UNKNOWN remains a miss/abstention; it never disappears from denominators."""
    truth, predicted, classes = list(truth), list(predicted), list(classes)
    if len(truth) != len(predicted) or not set(truth) <= set(classes):
        raise ValueError('Invalid truth/prediction alignment')
    columns = classes + ['UNKNOWN']
    predicted = [p if p in classes else 'UNKNOWN' for p in predicted]
    matrix = [[sum(t == c and p == d for t, p in zip(truth, predicted)) for d in columns] for c in classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0)
    per = {}
    for i, c in enumerate(classes):
        negative = sum(t != c for t in truth)
        per[c] = dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                      support=int(support[i]),
                      false_positive_rate=sum(t != c and p == c for t, p in zip(truth, predicted))/negative if negative else None,
                      false_negative_rate=float(1-recall[i]) if support[i] else None)
    empty = [(t, p) for t, p in zip(truth, predicted) if t == 'EMPTY']
    return {'classes': classes, 'columns': columns, 'confusion': matrix, 'n': len(truth),
            'macro_f1': float(np.mean(f1)) if truth else None, 'per_class': per,
            'unknown_rate': predicted.count('UNKNOWN')/len(truth) if truth else None,
            'empty_false_positive_rate': sum(p not in ('EMPTY', 'UNKNOWN') for _, p in empty)/len(empty) if empty else None,
            'empty_unknown_rate': sum(p == 'UNKNOWN' for _, p in empty)/len(empty) if empty else None}


def recording_report(rows, predicted, classes, repetitions=2000, seed=SEED):
    if len(rows) != len(predicted):
        raise ValueError('Prediction length mismatch')
    groups = defaultdict(list)
    for row, p in zip(rows, predicted):
        groups[(row['session_id'], row['recording_id'])].append((row['label'], p))
    per = []
    for (sid, rid), pairs in sorted(groups.items()):
        truth = {t for t, _ in pairs}
        if len(truth) != 1:
            raise ValueError('A guarded recording has conflicting labels')
        label = next(iter(truth))
        counts = {c: sum(p == c for _, p in pairs) for c in classes}
        best = max(counts, key=counts.get)
        # A strict majority of ALL windows, including missing/unknown, is required.
        aggregate = best if counts[best] > len(pairs)/2 else 'UNKNOWN'
        per.append({'session_id': sid, 'recording_id': rid, 'truth': label, 'prediction': aggregate,
                    'windows': len(pairs), 'window_correct_fraction': sum(p == label for _, p in pairs)/len(pairs),
                    'window_unknown_fraction': sum(p not in classes for _, p in pairs)/len(pairs)})
    summary = classification_metrics([r['truth'] for r in per], [r['prediction'] for r in per], classes)
    rng = np.random.default_rng(seed)
    # Stratified recording bootstrap, never independent-window bootstrap.
    by_class = [[r for r in per if r['truth'] == c] for c in classes]
    samples = []
    for _ in range(repetitions if per else 0):
        selected = [group[i] for group in by_class if group for i in rng.integers(len(group), size=len(group))]
        samples.append(classification_metrics([r['truth'] for r in selected], [r['prediction'] for r in selected], classes)['macro_f1'])
    return {'recordings': per, 'recording_metrics': summary,
            'macro_f1_recording_bootstrap_95': np.percentile(samples, [2.5, 97.5]).tolist() if samples else None,
            'sessions': sorted({r['session_id'] for r in rows}), 'bootstrap_seed': seed,
            'uncertainty_caveat': 'Within-session recording clusters are still dependent. Not a cross-session population interval.',
            'latency': None, 'latency_reason': 'No operator-annotated transitions provided.'}


def probability_metrics(probabilities, truth, classes, weights=None):
    p = np.asarray(probabilities, dtype=float)
    y = np.array([list(classes).index(t) for t in truth])
    if (p.shape != (len(y), len(classes)) or not len(y) or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError('Invalid probability matrix')
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Invalid recording weights')
    w = w/w.sum()
    onehot = np.eye(len(classes))[y]
    confidence, correct = p.max(axis=1), p.argmax(axis=1) == y
    ece, bins = 0., []
    for lo in np.arange(0., 1., .1):
        mask = (confidence >= lo) & (confidence < lo+.1 if lo < .9-1e-8 else confidence <= 1)
        mass = float(w[mask].sum())
        if mass:
            acc, conf = float(np.average(correct[mask], weights=w[mask])), float(np.average(confidence[mask], weights=w[mask]))
            ece += mass*abs(acc-conf)
            bins.append({'lo': float(lo), 'weight': mass, 'accuracy': acc, 'confidence': conf})
    return {'brier_multiclass': float(np.sum(w*np.sum((p-onehot)**2, axis=1))),
            'log_loss': float(-np.sum(w*np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)))),
            'ece_10_bins': ece, 'reliability_bins': bins}


class TemperatureCalibration:
    """Research utility. Fit only on a dedicated session, never on final test truth."""
    def fit(self, probabilities, rows, fit_rows, frozen_test_sessions):
        validate_partition(fit_rows, rows)
        if set(frozen_test_sessions) & {r['session_id'] for r in rows + fit_rows}:
            raise ValueError('Frozen test cannot calibrate confidence')
        self.classes = sorted({r['label'] for r in fit_rows})
        if set(self.classes) != {r['label'] for r in rows}:
            raise ValueError('Calibration needs every class')
        p = np.asarray(probabilities, dtype=float)
        counts = defaultdict(int)
        for r in rows:
            counts[(r['session_id'], r['recording_id'])] += 1
        weights = [1/counts[(r['session_id'], r['recording_id'])] for r in rows]
        truth = [r['label'] for r in rows]
        probability_metrics(p, truth, self.classes, weights)
        self.temperature = 1.
        candidates = np.geomspace(.5, 5., 41)
        losses = []
        for t in candidates:
            self.temperature = float(t)
            losses.append(probability_metrics(self.transform(p), truth, self.classes, weights)['log_loss'])
        self.temperature = float(candidates[int(np.argmin(losses))])
        self.sessions = sorted({r['session_id'] for r in rows})
        return self

    def transform(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        if (p.ndim != 2 or p.shape[1] != len(self.classes) or not np.isfinite(p).all()
                or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
            raise ValueError('Invalid calibration probabilities')
        logits = np.log(np.maximum(p, 1e-12))/self.temperature
        ex = np.exp(logits-logits.max(axis=1, keepdims=True))
        return ex/ex.sum(axis=1, keepdims=True)


def select_threshold(probabilities, rows, classes, *, fit_rows, calibration_sessions,
                     frozen_test_sessions, thresholds=(.6, .7, .8, .9), max_empty_fpr=.05):
    """Dedicated-calibration-session use only; never call to optimize a final test."""
    validate_partition(fit_rows, rows)
    sessions = {r['session_id'] for r in rows}
    if (not sessions <= set(calibration_sessions)
            or {r['session_id'] for r in rows + fit_rows} & set(frozen_test_sessions)
            or {r['session_id'] for r in fit_rows} & set(calibration_sessions)
            or set(classes) != {r['label'] for r in rows}
            or not thresholds or any(not .5 <= t <= 1 for t in thresholds)
            or not 0 <= max_empty_fpr <= 1):
        raise ValueError('Invalid calibration partition or threshold policy')
    p = np.asarray(probabilities)
    probability_metrics(p, [r['label'] for r in rows], classes)
    candidates = []
    for threshold in thresholds:
        labels = [classes[int(v.argmax())] if v.max() >= threshold else 'UNKNOWN' for v in p]
        report = recording_report(rows, labels, classes, repetitions=0)['recording_metrics']
        coverage = 1-report['unknown_rate']
        candidates.append({'threshold': threshold, 'coverage': coverage, 'metrics': report})
    feasible = [r for r in candidates if r['coverage'] > 0
                and r['metrics']['empty_false_positive_rate'] is not None
                and r['metrics']['empty_false_positive_rate'] <= max_empty_fpr]
    best = max(feasible, key=lambda r: (r['coverage'], r['threshold'])) if feasible else None
    return {'selected': best, 'candidates': candidates,
            'warning': 'Calibration selection is optimistic. Report FNR/abstention on untouched sessions; no promotion implied.'}
