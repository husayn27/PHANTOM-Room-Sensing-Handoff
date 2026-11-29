"""Live presence inference using a bundle produced by presence_ml.py train."""
import json
import hashlib
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from csi_features import FEATURE_VERSION, FEATURE_SETS, WINDOW_CHOICES, build_reference, select, vector, window_features

SMOOTH_WINDOWS = 3
SMOOTH_MAX_AGE_S = 5.0
MIN_CONFIDENCE = 0.6
HISTORY_S = 120


def load_bundle(model_dir, expected_cohort=None):
    """Trusted local joblib files only. Metadata is a consistency check, not a sandbox."""
    model_dir = Path(model_dir)
    bundle = joblib.load(model_dir/'model.joblib')
    if bundle['feature_version'] != FEATURE_VERSION:
        raise ValueError(f'Model features v{bundle["feature_version"]} do not match extractor v{FEATURE_VERSION}')
    if (bundle.get('window_s') not in WINDOW_CHOICES
            or list(bundle['feature_names']) != list(FEATURE_SETS.get(bundle.get('feature_set'), ()))
            or list(bundle['model'].classes_) != bundle['classes']):
        raise ValueError('Model feature schema, window or class order is inconsistent')
    if not bundle.get('train_sessions') or not bundle.get('train_intervals') or not bundle.get('validation_summary'):
        raise ValueError('Model is missing training provenance or validation')
    from csi_dataset import validate_intervals
    allowed = {'EMPTY', 'PERSON_STANDING', 'PERSON_WALKING', 'TWO_PEOPLE'}
    feature_set = bundle['feature_set']
    if (not set(bundle['classes']) <= allowed or len(set(bundle['classes'])) < 2
            or bundle.get('uses_reference') != feature_set.endswith('+reference')
            or bundle.get('enhanced', False) != feature_set.startswith('enhanced')
            or bundle.get('spatial', False) != ('spatial' in feature_set)
            or getattr(bundle['model'], 'n_features_in_', None) != len(bundle['feature_names'])):
        raise ValueError('Model feature schema or extractor flags are inconsistent')
    train = set(bundle['train_sessions'])
    if (bundle.get('data_origin') != 'operator_labeled_csi' or not bundle.get('cohort')
            or len(train) < 2 or not bundle.get('split_sha256')
            or not bundle.get('frozen_test_sessions')
            or train & set(bundle['frozen_test_sessions'])
            or {s['session_id'] for s in bundle['train_intervals']} != train):
        raise ValueError('Model is missing real, session-separated training provenance')
    if expected_cohort is not None and bundle['cohort'] != expected_cohort:
        raise ValueError('Model firmware cohort does not match the live dataset')
    validate_intervals(bundle['train_intervals'])
    bundle['model_id'] = hashlib.sha256((model_dir/'model.joblib').read_bytes()).hexdigest()[:16]
    evaluations = sorted(model_dir.glob('evaluation-*.json'))
    bundle['latest_evaluation'] = json.loads(evaluations[-1].read_text())['summary'] if evaluations else None
    bundle['model_dir'] = str(model_dir)
    return bundle


def smooth(entries, classes, min_confidence=MIN_CONFIDENCE):
    """Mean of recent valid window probabilities; returns label or UNCERTAIN."""
    probabilities = np.mean([e['probabilities'] for e in entries], axis=0)
    best = int(np.argmax(probabilities))
    newest = entries[-1]['probabilities']
    label = classes[best] if (probabilities[best] >= min_confidence
                             and max(newest) >= min_confidence
                             and int(np.argmax(newest)) == best) else 'UNCERTAIN'
    return [float(p) for p in probabilities], label


class LiveClassifier:
    def __init__(self, bundle, policy=None):
        self.bundle = bundle
        self.policy = {'smoothing_windows': SMOOTH_WINDOWS, 'max_age_s': SMOOTH_MAX_AGE_S,
                       'min_confidence': MIN_CONFIDENCE, 'confirm_switches': 2}
        if policy:
            if set(policy)-set(self.policy):
                raise ValueError('Unknown temporal policy option')
            self.policy.update(policy)
        if (type(self.policy['smoothing_windows']) is not int or not 1 <= self.policy['smoothing_windows'] <= 10
                or type(self.policy['confirm_switches']) is not int or not 1 <= self.policy['confirm_switches'] <= 10
                or not 0 < self.policy['max_age_s'] <= 10
                or not .5 <= self.policy['min_confidence'] <= 1):
            raise ValueError('Invalid temporal policy')
        self.model = bundle['model']
        self.classes = list(bundle['classes'])
        self.recent = deque()
        self.history = deque()
        self.reference = None
        self.reference_source = None
        self.latest = None
        # Hysteresis state: a confident class switch must repeat once before it is displayed.
        self._displayed = None
        self._challenger = None
        self._challenger_count = 0

    def set_reference(self, packets, source):
        if self.bundle['uses_reference'] and source != 'empty_room_dataset':
            self.clear_reference()
            return
        candidate = build_reference(packets, duration_s=self.bundle.get('baseline_s'))
        self.clear_reference()
        self.reference = candidate
        self.reference_source = source
        self.recent.clear()
        self.latest = None

    def clear_reference(self):
        self.reference = None
        self.reference_source = None
        self.recent.clear()
        self.latest = None
        self._displayed = None
        self._challenger = None
        self._challenger_count = 0

    def _hysteresis(self, raw_label):
        """Uncertainty is shown immediately; a confident class switch must repeat once.

        The displayed label is UNCERTAIN while a switch is pending, so a transition is
        never silently delayed or hidden. Adds at most one update interval of delay,
        and only to confident class-to-class switches.
        """
        if raw_label == 'UNCERTAIN':
            self._challenger = None
            self._challenger_count = 0
            return 'UNCERTAIN'
        if self._displayed is None or raw_label == self._displayed:
            self._challenger = None
            self._challenger_count = 0
            self._displayed = raw_label
            return raw_label
        if raw_label == self._challenger:
            self._challenger_count += 1
        else:
            self._challenger = raw_label
            self._challenger_count = 1
        if self._challenger_count >= self.policy['confirm_switches']:
            self._displayed = raw_label
            self._challenger = None
            self._challenger_count = 0
            return raw_label
        return 'UNCERTAIN'

    def update(self, packets, now):
        window = self.bundle['window_s']
        start = now - window
        result = {'t': now, 'status': 'ok', 'probabilities': None, 'smoothed': None, 'label': None, 'raw_label': None}
        if self.bundle['uses_reference'] and self.reference is None:
            result.update(status='reference_needed', detail=f'This model needs a guided empty-room reference of at least {self.bundle.get("baseline_s") or 10} seconds.')
        else:
            began = time.perf_counter()
            quality, features = window_features(select(packets, start, now), start, now,
                                                self.reference if self.bundle['uses_reference'] else None,
                                                enhanced=self.bundle.get('enhanced', False),
                                                spatial=self.bundle.get('spatial', False))
            if features is None:
                result.update(status='insufficient', detail='; '.join(quality['reasons']))
            else:
                probabilities = self.model.predict_proba(np.array([vector(features, self.bundle['feature_names'])]))[0]
                if (np.shape(probabilities) != (len(self.classes),)
                        or not np.isfinite(probabilities).all()
                        or (probabilities < 0).any() or (probabilities > 1).any()
                        or not np.isclose(np.sum(probabilities), 1)):
                    self.clear_reference()
                    raise ValueError('Model returned invalid probabilities')
                result['latency_ms'] = (time.perf_counter() - began) * 1000
                result['probabilities'] = [float(p) for p in probabilities]
                result['raw_label'] = self.classes[int(np.argmax(probabilities))]
                self.recent.append({'t': now, 'probabilities': result['probabilities']})
            result['quality'] = {k: quality[k] for k in ('packets', 'required_packets', 'max_gap_s', 'counter_gaps')}
        if result['probabilities'] is None:
            # A missing window breaks the smoothing chain so stale confidence is never carried across a gap.
            self.recent.clear()
            self._displayed = self._challenger = None
            self._challenger_count = 0
        while self.recent and (now - self.recent[0]['t'] > self.policy['max_age_s']
                               or len(self.recent) > self.policy['smoothing_windows']):
            self.recent.popleft()
        if self.recent:
            result['smoothed'], raw_label = smooth(self.recent, self.classes, self.policy['min_confidence'])
            result['smoothed_windows'] = len(self.recent)
            result['smoothed_label_raw'] = raw_label
            result['label'] = self._hysteresis(raw_label)
            if result['label'] != raw_label:
                result['transition_pending'] = raw_label
        self.history.append({'t': now, 'label': result['label'] or result['status'].upper(), 'smoothed': result['smoothed']})
        while self.history and now - self.history[0]['t'] > HISTORY_S:
            self.history.popleft()
        self.latest = result
        result['reference_age_s'] = max(0, now - self.reference['end_t']) if self.reference else None
        result['confidence_kind'] = 'uncalibrated_model_score'
        result['confidence_warning'] = 'Model votes are not a validated probability of correctness.'
        return result

    def state(self):
        b = self.bundle
        return {'model_dir': b['model_dir'], 'task': b['task'], 'classes': self.classes, 'window_s': b['window_s'],
                'model_id': b.get('model_id'), 'cohort': b.get('cohort'),
                'reference_quality': self.reference.get('quality') if self.reference else None,
                'baseline_s': b.get('baseline_s'), 'feature_set': b.get('feature_set'), 'architecture': b.get('architecture', 'flat'),
                'uses_reference': b['uses_reference'], 'reference_source': self.reference_source,
                'trained_sessions': b['train_sessions'], 'validation': b.get('validation_summary'),
                'latest_evaluation': b['latest_evaluation'], 'min_confidence': self.policy['min_confidence'],
                'smooth_windows': self.policy['smoothing_windows'], 'policy': dict(self.policy),
                'latest': self.latest, 'history': list(self.history)}
