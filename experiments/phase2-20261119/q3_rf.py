"""Training-cohort-only RF sensitivity. No checkpoint or generalization claim."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from csi_dataset import load_sessions, windows, PacketCache
from csi_features import FEATURE_SETS, vector

CLASSES = ['EMPTY', 'PERSON_STANDING', 'PERSON_WALKING']
BASE = dict(n_estimators=300, max_depth=None, min_samples_leaf=1,
            max_features='sqrt', class_weight='balanced_subsample',
            random_state=0, n_jobs=1)


def score(y, pred):
    return {'macro_f1': float(f1_score(y, pred, labels=CLASSES, average='macro')),
            'classes': CLASSES, 'confusion': confusion_matrix(y, pred, labels=CLASSES).tolist(),
            'empty_standing': confusion_matrix(y[y != CLASSES[2]], pred[y != CLASSES[2]],
                                               labels=CLASSES).tolist(),
            'standing_walking': confusion_matrix(y[y != 'EMPTY'], pred[y != 'EMPTY'],
                                                 labels=CLASSES).tolist(),
            'pair_note': 'All three prediction columns retained, including out-of-pair misses.'}


def evaluate(rows, config, names, hierarchy=False):
    x = np.array([vector(r['features'], names) for r in rows])
    y = np.array([r['label'] for r in rows])
    g = np.array([r['recording_id'] for r in rows])
    pred = np.empty_like(y)
    start = time.perf_counter()
    for held in sorted(set(g)):
        tr, te = g != held, g == held
        if hierarchy:
            presence = RandomForestClassifier(**config).fit(x[tr], y[tr] != 'EMPTY')
            occupied = tr & (y != 'EMPTY')
            motion = RandomForestClassifier(**config).fit(x[occupied], y[occupied] == CLASSES[2])
            p = presence.predict_proba(x[te])[:, list(presence.classes_).index(True)]
            m = motion.predict_proba(x[te])[:, list(motion.classes_).index(True)]
            probs = np.column_stack((1-p, p*(1-m), p*m))
            pred[te] = np.array(CLASSES)[probs.argmax(axis=1)]
        else:
            pred[te] = RandomForestClassifier(**config).fit(x[tr], y[tr]).predict(x[te])
    return {**score(y, pred), 'seconds': time.perf_counter()-start, 'windows': len(rows),
            'per_recording_accuracy': {h: float(np.mean(y[g == h] == pred[g == h])) for h in sorted(set(g))}}


def main():
    sessions, cache = load_sessions(ROOT/'datasets/presence'), PacketCache(ROOT)
    output = {'scope': 'S01 original cohort only; LORO is selection-biased, not session validation',
              'configs': [], 'paired_windows': {}, 'best_is_not_deployment_choice': True}
    rows4 = [r for r in windows(sessions, ['S01'], ROOT, cache=cache, enhanced=True, spatial=True)
             if r['features']]
    candidates = [('base', BASE)]
    for key, choices in [('max_depth', [4, 8, 12]), ('min_samples_leaf', [2, 4, 8]),
                         ('n_estimators', [100, 600]), ('class_weight', [None, 'balanced']),
                         ('max_features', [.5, 1.])]:
        candidates += [(f'{key}={v}', {**BASE, key: v}) for v in choices]
    names = FEATURE_SETS['enhanced+spatial+reference']
    for tag, config in candidates:
        result = evaluate(rows4, config, names)
        output['configs'].append({'name': tag, 'config': config, **result})
        print(tag, result['macro_f1'], flush=True)
    # Feature subsets fixed by names, never selected by whole-dataset importance.
    for feature_set in ('within', 'within+reference', 'enhanced'):
        result = evaluate(rows4, BASE, FEATURE_SETS[feature_set])
        output['configs'].append({'name': feature_set, **result})
    # Identical endpoints valid across all durations (12 s maximum observation).
    variants = {w: windows(sessions, ['S01'], ROOT, cache=cache, window_s=w,
                           aligned_end_offset=12., enhanced=True, spatial=True) for w in (2., 4., 8., 12.)}
    def key(r):
        return r['recording_id'], round(r['end_t'], 6)
    common = set.intersection(*[{key(r) for r in rows if r['features']} for rows in variants.values()])
    for w, rows in variants.items():
        paired = [r for r in rows if key(r) in common]
        output['paired_windows'][str(w)] = {
            'flat': evaluate(paired, BASE, names),
            'presence_then_motion': evaluate(paired, BASE, names, hierarchy=True)}
    output['selection_note'] = ('One-factor sensitivity, not exhaustive grid or nested validation. '
                               'Same-session feature selection and repeated comparisons remain optimistic.')
    path = Path(__file__).with_name('outputs')/'q3_rf.json'
    path.write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    main()
