"""Presence classifier pipeline: verify raw data, report dataset status, freeze a session split,
train Random Forests with leave-one-session-out validation, and evaluate once on held-out sessions.

Run with a Python that has numpy, scikit-learn and joblib (the system python3 on this Mac).
"""
import argparse
import hashlib
import itertools
import json
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from csi_collect import ID_PATTERN, LABELS, ALL_LABELS, TARGET_PER_CLASS, dataset_counts, read_jsonl, usable
from csi_dataset import HOP_S, PacketCache, interval_manifest, load_sessions, validate_intervals, verify_raw, windows
from csi_features import FEATURE_SETS, FEATURE_VERSION, WINDOW_S, WINDOW_CHOICES, vector, window_features
from csi_hierarchy import HierarchicalRF, motion_labels
from csi_live_model import LiveClassifier, load_bundle
from csi_provenance import dataset_cohort
from csi_evaluation import validate_source_separation

ROOT = Path(__file__).resolve().parent
DATASET = ROOT/'datasets'/'presence'
TASKS = {'walk-vs-empty': ('EMPTY', 'PERSON_WALKING'), 'three-class': LABELS, 'four-class': ALL_LABELS}
GRID = {'feature_set': tuple(FEATURE_SETS), 'max_depth': (None, 8), 'min_samples_leaf': (1, 4), 'max_features': ('sqrt', 0.5)}
TARGETS = {'recall_PERSON_WALKING': 0.90, 'recall_PERSON_STANDING': 0.90, 'empty_false_positive_rate_max': 0.05}
MIN_TRAIN_SESSIONS = 2


def now_tag():
    return datetime.now().strftime('%Y%m%d-%H%M%S-%f')


def split_path(dataset):
    return Path(dataset)/'split.json'


def load_split(dataset):
    path = split_path(dataset)
    if not path.exists():
        raise SystemExit(f'No frozen split at {path}. Run: presence_ml.py split --test-sessions ...')
    split = json.loads(path.read_text())
    split['sha256'] = hashlib.sha256(json.dumps(sorted(split['test_sessions'])).encode()).hexdigest()
    return split


def metrics(y_true, y_pred, classes):
    y_true, y_pred = list(y_true), list(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=list(classes), zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=list(classes)) if y_true else np.zeros((len(classes),) * 2, int)
    per_class = {}
    for i, c in enumerate(classes):
        fp = int(matrix[:, i].sum() - matrix[i, i])
        negatives = int(matrix.sum() - matrix[i].sum())
        per_class[c] = {'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1[i]),
                        'support': int(support[i]), 'false_positive_rate': fp / negatives if negatives else None}
    empty = [p for t, p in zip(y_true, y_pred) if t == 'EMPTY']
    return {'classes': list(classes), 'per_class': per_class, 'confusion_matrix': matrix.tolist(),
            'confusion_rows_true_cols_pred': True, 'windows': len(y_true),
            'accuracy': float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if y_true else None,
            'macro_f1': float(np.mean(f1)) if y_true else None,
            'empty_false_positive_rate': sum(p != 'EMPTY' for p in empty) / len(empty) if empty else None}


def presence(labels):
    return ['EMPTY' if label == 'EMPTY' else 'PERSON' for label in labels]


def baseline_report(rows, task):
    truth = [r['label'] for r in rows]
    predicted = [r['baseline'] for r in rows]
    if task == 'walk-vs-empty':
        return metrics(truth, ['PERSON_WALKING' if p == 'PERSON' else p for p in predicted], TASKS[task])
    return metrics(presence(truth), predicted, ('EMPTY', 'PERSON'))


def activity_diagnostics(rows, predicted, classes):
    result = {}
    pairs = [(r['label'], p) for r, p in zip(rows, predicted)
             if r['label'] in ('PERSON_STANDING', 'PERSON_WALKING')]
    if pairs:
        report = metrics([t for t, _ in pairs], [p for _, p in pairs], classes)
        report['standing_called_walking'] = sum(t == 'PERSON_STANDING' and p == 'PERSON_WALKING' for t, p in pairs)
        report['walking_called_standing'] = sum(t == 'PERSON_WALKING' and p == 'PERSON_STANDING' for t, p in pairs)
        result['standing_walking'] = report
    if 'TWO_PEOPLE' in classes:
        def count(label):
            return 'ZERO' if label == 'EMPTY' else 'TWO' if label == 'TWO_PEOPLE' else 'ONE'
        result['occupancy'] = metrics([count(r['label']) for r in rows], [count(p) for p in predicted], ('ZERO', 'ONE', 'TWO'))
        occupied = [(r, p) for r, p in zip(rows, predicted) if r['label'] != 'EMPTY']
        result['one_vs_two'] = metrics([count(r['label']) for r, _ in occupied],
                                      [count(p) for _, p in occupied], ('ZERO', 'ONE', 'TWO'))
        result['one_vs_two']['note'] = 'True occupied windows; ZERO predictions remain misses, not dropped.'
    return result


def model_for(config, jobs=-1):
    if config.get('architecture') == 'hierarchical':
        return HierarchicalRF(config, n_jobs=jobs)
    return RandomForestClassifier(n_estimators=300, max_depth=config['max_depth'], min_samples_leaf=config['min_samples_leaf'],
                                  max_features=config['max_features'], class_weight='balanced_subsample', random_state=0, n_jobs=jobs)


def matrix(rows, names):
    return np.array([vector(r['features'], names) for r in rows])


def fit_model(config, rows, jobs=-1):
    model = model_for(config, jobs)
    x = matrix(rows, FEATURE_SETS[config['feature_set']])
    y = [r['label'] for r in rows]
    if config.get('architecture') == 'hierarchical':
        return model.fit(x, y, motion_labels(rows))
    return model.fit(x, y)


def task_windows(sessions, session_ids, task, cache, window_s=WINDOW_S, baseline_s=None):
    rows = windows(sessions, session_ids, cache.root, cache=cache, window_s=window_s,
                   baseline_s=baseline_s, enhanced=True, spatial=True)
    rows = [r for r in rows if r['label'] in TASKS[task]]
    return [r for r in rows if r['features']], [r for r in rows if not r['features']]


def reason_kind(reason):
    return 'too few packets' if 'required packets' in reason else 'gap too long' if 'gap' in reason else reason


def invalid_summary(rows):
    reasons = Counter(reason_kind(reason) for r in rows for reason in r['quality']['reasons'])
    return {'by_class': dict(Counter(r['label'] for r in rows)), 'windows': len(rows), 'reasons': dict(reasons)}


def excluded_recordings(sessions, ids):
    return {sid: {'flagged': sum(bool(r.get('flagged')) for r in sessions[sid]['recordings']),
                  'low_quality': sum(not r.get('quality_ok', False) for r in sessions[sid]['recordings']),
                  'rejected_references': sum(e['event'] == 'reference_failed' for e in sessions[sid]['events']),
                  'aborted': sum(e['event'] == 'recording_aborted' for e in sessions[sid]['events'])}
            for sid in ids}


def cmd_verify_raw(args):
    reports = [verify_raw(path) for path in args.recordings]
    for report in reports:
        print(json.dumps(report))
    return 0 if all(r['ok'] for r in reports) else 1


def cmd_status(args):
    sessions = load_sessions(args.dataset)
    split = json.loads(split_path(args.dataset).read_text()) if split_path(args.dataset).exists() else None
    counts = dataset_counts(args.dataset)
    test = set(split['test_sessions']) if split else set()
    print(f'Dataset {args.dataset}')
    print(f'Frozen split: {"test sessions " + ", ".join(sorted(test)) if split else "NOT CREATED"}')
    for sid, meta in sessions.items():
        recs = meta['recordings']
        per = Counter(r['label'] for r in recs if usable(r))
        flagged = sum(1 for r in recs if r.get('flagged'))
        low = sum(1 for r in recs if not r.get('quality_ok'))
        aborted = sum(1 for e in meta['events'] if e['event'] == 'recording_aborted')
        role = 'TEST' if sid in test else 'train'
        print(f'  {sid} [{role}] person {meta["person_id"]} layout {meta["layout_id"]}: ' +
              ', '.join(f'{label} {per[label]}' for label in ALL_LABELS) + f' | excluded {flagged}, low-quality {low}, aborted {aborted}')
    print('Usable recordings per class (target %d):' % TARGET_PER_CLASS)
    for label in ALL_LABELS:
        have = counts['total'][label]
        print(f'  {label}: {have} (need {max(0, TARGET_PER_CLASS - have)} more)')
    test_counts = Counter(r['label'] for sid in test if sid in sessions for r in sessions[sid]['recordings'] if usable(r))
    train_ids = [s for s in sessions if s not in test]
    populated_train_ids = [s for s in train_ids if any(usable(r) for r in sessions[s]['recordings'])]
    needs = []
    if not split:
        needs.append('Freeze the split before training: presence_ml.py split --test-sessions S05,S06')
    if len(populated_train_ids) < 3:
        needs.append(f'{3 - len(populated_train_ids)} more training session(s) with usable recordings; aim for at least 3 for leave-one-session-out validation')
    for label in ALL_LABELS:
        if split and test_counts[label] < 10:
            needs.append(f'{10 - test_counts[label]} more {label} recordings in test sessions (aim for at least 10)')
    if len({m['person_id'] for m in sessions.values()}) < 2:
        needs.append('Fewer than two person IDs: results cannot claim generalization to other people')
    print('Still needed:' if needs else 'Collection targets met.')
    for need in needs:
        print('  - ' + need)
    if args.windows and sessions:
        cache = PacketCache(args.root)
        rows = windows(sessions, train_ids, args.root, cache=cache)
        bad = [r for r in rows if not r['features']]
        print(f'Training windows only: {len(rows)} total, {len(bad)} invalid {invalid_summary(bad)}')
    return 0


def cmd_split(args):
    path = split_path(args.dataset)
    if path.exists():
        raise SystemExit(f'{path} already exists. A frozen split is never overwritten; inspect it instead.')
    test = sorted({s.strip() for s in args.test_sessions.split(',') if s.strip()})
    if not test:
        raise SystemExit('Name at least one test session')
    if any(not ID_PATTERN.fullmatch(s) for s in test):
        raise SystemExit('Invalid test session ID')
    sessions = load_sessions(args.dataset)
    already = {s: len(sessions[s]['recordings']) for s in test if s in sessions}
    split = {'test_sessions': test, 'created': datetime.now().astimezone().isoformat(),
             'rule': 'All other sessions are training/validation. Test sessions are read only by evaluate.',
             'test_sessions_with_recordings_at_freeze': already}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as file:
        file.write(json.dumps(split, indent=2) + '\n')
    print(json.dumps(split, indent=2))
    return 0


def loso(rows, config, classes):
    names = FEATURE_SETS[config['feature_set']]
    groups = np.array([r['session_id'] for r in rows])
    y = np.array([r['label'] for r in rows])
    x = matrix(rows, names)
    predicted = np.empty(len(rows), dtype=object)
    for held in sorted(set(groups)):
        train, test = groups != held, groups == held
        if len(set(y[train])) < len(classes):
            raise SystemExit(f'Training folds without session {held} lack a class; collect every class in every session')
        fold_rows = [r for r, include in zip(rows, train) if include]
        predicted[test] = fit_model(config, fold_rows).predict(x[test])
    return list(predicted)


def cmd_train(args):
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f'{output} exists. Models are never overwritten; choose a new --output.')
    split = load_split(args.dataset)
    sessions = load_sessions(args.dataset)
    # Phase 3 protocol reserves S04 for calibration, even in legacy entry points.
    train_ids = sorted(s for s in sessions if s not in split['test_sessions'] and s != 'S04')
    if len(train_ids) < MIN_TRAIN_SESSIONS:
        raise SystemExit(f'Need at least {MIN_TRAIN_SESSIONS} training sessions, have {len(train_ids)}')
    classes = TASKS[args.task]
    if args.architecture == 'hierarchical' and args.task != 'four-class':
        raise SystemExit('The hierarchy is a four-class occupancy experiment')
    cache = PacketCache(args.root)
    rows, invalid = task_windows(sessions, train_ids, args.task, cache, args.window_s, args.baseline_s)
    valid_ids = {r['session_id'] for r in rows}
    if len(valid_ids) < MIN_TRAIN_SESSIONS:
        raise SystemExit('Need at least two sessions with valid windows, not just session metadata')
    missing = [c for c in classes if not any(r['label'] == c for r in rows)]
    if missing:
        raise SystemExit(f'No valid training windows for {missing}')
    configs = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    if args.feature_set != 'auto':
        configs = [c for c in configs if c['feature_set'] == args.feature_set]
    for config in configs:
        config['architecture'] = args.architecture
    results = []
    for config in configs:
        predicted = loso(rows, config, classes)
        report = metrics([r['label'] for r in rows], predicted, classes)
        results.append({'config': config, 'macro_f1': report['macro_f1'], 'report': report, 'predicted': predicted})
        print(f'LOSO {config}: macro-F1 {report["macro_f1"]:.3f}', flush=True)
    best = max(results, key=lambda r: r['macro_f1'])
    names = FEATURE_SETS[best['config']['feature_set']]
    model = fit_model(best['config'], rows)
    model.n_jobs = 1
    importances = sorted(zip(names, model.feature_importances_), key=lambda p: -p[1])
    validation = {'method': 'leave-one-session-out over training sessions; test sessions untouched',
                  'caveat': 'Hyperparameters selected using these folds; validation is selection-biased, not a held-out result.',
                  'random_forest': best['report'], 'threshold_baseline': baseline_report(rows, args.task),
                  'invalid_windows': invalid_summary(invalid),
                  'excluded_recordings': excluded_recordings(sessions, train_ids)}
    validation.update(activity_diagnostics(rows, best['predicted'], classes))
    if args.task != 'walk-vs-empty':
        validation['random_forest_presence'] = metrics(presence([r['label'] for r in rows]), presence(best['predicted']), ('EMPTY', 'PERSON'))
    recordings = sorted({r['recording_id'] for r in rows + invalid})
    bundle = {'model': model, 'classes': list(model.classes_), 'task': args.task, 'feature_names': list(names),
              'feature_set': best['config']['feature_set'], 'uses_reference': best['config']['feature_set'].endswith('+reference'),
              'enhanced': best['config']['feature_set'].startswith('enhanced'),
              'spatial': 'spatial' in best['config']['feature_set'],
              'baseline_s': args.baseline_s, 'architecture': args.architecture,
              'data_origin': 'operator_labeled_csi',
              'cohort': dataset_cohort(args.dataset), 'frozen_test_sessions': split['test_sessions'],
              'feature_version': FEATURE_VERSION, 'window_s': args.window_s, 'hop_s': HOP_S, 'config': best['config'],
              'train_sessions': train_ids, 'split_sha256': split['sha256'], 'train_recordings': recordings,
              'train_intervals': interval_manifest(sessions, train_ids, args.root),
              'validation_summary': {'macro_f1': best['macro_f1'], 'empty_false_positive_rate': best['report']['empty_false_positive_rate'],
                                     'recall': {c: best['report']['per_class'][c]['recall'] for c in classes}}}
    output.mkdir(parents=True)
    joblib.dump(bundle, output/'model.joblib')
    meta = {k: v for k, v in bundle.items() if k != 'model'}
    meta.update(created=datetime.now().astimezone().isoformat(), validation=validation,
                grid=[{'config': r['config'], 'macro_f1': r['macro_f1']} for r in results],
                top_features=[[n, float(v)] for n, v in importances[:15]], training_windows=len(rows),
                class_windows=dict(Counter(r['label'] for r in rows)),
                versions={'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__})
    (output/'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print_report('VALIDATION (leave-one-session-out on training sessions)', validation, args.task)
    print(f'Saved {output}')
    return 0


def bootstrap(rows, predicted, classes, reps=2000):
    """Recording-cluster bootstrap; windows from the same recording are not independent."""
    by_rec = defaultdict(list)
    for r, p in zip(rows, predicted):
        by_rec[(r['label'], r['recording_id'])].append((r['label'], p))
    per_label = defaultdict(list)
    for (label, _), items in by_rec.items():
        per_label[label].append(items)
    rng = random.Random(0)
    samples = defaultdict(list)
    for _ in range(reps):
        drawn = [item for label in per_label for rec in rng.choices(per_label[label], k=len(per_label[label])) for item in rec]
        for c in classes:
            truth = [p for t, p in drawn if t == c]
            if truth:
                value = np.mean([p != 'EMPTY' for p in truth]) if c == 'EMPTY' else np.mean([p == c for p in truth])
                samples['empty_false_positive_rate' if c == 'EMPTY' else f'recall_{c}'].append(value)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def replay_report(rows, bundle):
    """Replay the same live policy at a one-second hop, resetting at each guarded recording."""
    classes = bundle['classes']
    columns = list(classes) + ['UNCERTAIN', 'MISSING']
    counts = {label: Counter() for label in classes}
    last_recording = None
    for row in rows:
        if row['label'] not in classes:
            continue
        key = (row['session_id'], row['recording_id'])
        if key != last_recording:
            live = LiveClassifier(bundle)
            live.reference = row['reference'] if bundle['uses_reference'] else None
            last_recording = key
        result = live.update(row['packets'] or [], row['end_t'])
        counts[row['label']][result['label'] or 'MISSING'] += 1
    per_class = {}
    for label in classes:
        c = counts[label]
        total = sum(c.values())
        per_class[label] = {'decisions': total, 'correct': c[label],
                            'wrong': sum(c[k] for k in classes if k != label),
                            'uncertain': c['UNCERTAIN'], 'missing': c['MISSING'],
                            'recall_all_decisions': c[label] / total if total else None}
    empty = counts['EMPTY']
    decisions = sum(sum(c.values()) for c in counts.values())
    return {'method': f'{bundle["window_s"]} s windows, 1 s hop, same live smoothing; reset at recording boundaries',
            'uncertainty_rate': sum(c['UNCERTAIN'] for c in counts.values()) / decisions if decisions else None,
            'missing_rate': sum(c['MISSING'] for c in counts.values()) / decisions if decisions else None,
            'per_class': per_class, 'confusion_rows': list(classes), 'confusion_columns': columns,
            'confusion_matrix': [[counts[c][p] for p in columns] for c in classes],
            'empty_false_positive_rate': sum(empty[c] for c in classes if c != 'EMPTY') / sum(empty.values())
            if empty else None,
            'caveat': 'Guarded steady-state intervals only; transition latency and continuous-room false alarms need separate testing.'}


def cmd_evaluate(args):
    model_dir = Path(args.model)
    bundle = load_bundle(model_dir, expected_cohort=dataset_cohort(args.dataset))
    split = load_split(args.dataset)
    if bundle['split_sha256'] != split['sha256']:
        raise SystemExit('Model was trained against a different split; refusing to evaluate')
    test_ids = sorted(split['test_sessions'])
    if set(bundle['train_sessions']) & set(test_ids):
        raise SystemExit('Leakage: a test session was used for training')
    sessions = load_sessions(args.dataset)
    missing = [s for s in test_ids if s not in sessions]
    if missing:
        raise SystemExit(f'Test sessions not collected yet: {missing}')
    test_intervals = interval_manifest(sessions, test_ids, args.root)
    validate_source_separation(bundle['train_intervals'], test_intervals)
    validate_intervals(bundle['train_intervals'] + test_intervals)
    classes = TASKS[bundle['task']]
    rows, invalid = task_windows(sessions, test_ids, bundle['task'], PacketCache(args.root),
                                bundle['window_s'], bundle.get('baseline_s'))
    if set(r['recording_id'] for r in rows + invalid) & set(bundle['train_recordings']):
        raise SystemExit('Leakage: a test recording was used for training')
    if not rows:
        raise SystemExit('No valid test windows')
    if set(r['label'] for r in rows) != set(TASKS[bundle['task']]):
        raise SystemExit('Held-out windows must contain every target class; collect missing classes before evaluation')
    names = bundle['feature_names']
    model = bundle['model']
    predicted = list(model.predict(matrix(rows, names)))
    probabilities = model.predict_proba(matrix(rows, names))
    report = {'random_forest': metrics([r['label'] for r in rows], predicted, classes),
              'threshold_baseline': baseline_report(rows, bundle['task']), 'invalid_windows': invalid_summary(invalid),
              'excluded_recordings': excluded_recordings(sessions, test_ids),
              'per_session': {sid: metrics([r['label'] for r in rows if r['session_id'] == sid],
                                          [p for r, p in zip(rows, predicted) if r['session_id'] == sid], classes)
                              for sid in test_ids}}
    if bundle['task'] != 'walk-vs-empty':
        report['random_forest_presence'] = metrics(presence([r['label'] for r in rows]), presence(predicted), ('EMPTY', 'PERSON'))
    confident = probabilities.max(axis=1) >= 0.6
    report['confidence_0.6'] = {'coverage': float(confident.mean()),
                                'accuracy_when_confident': float(np.mean([p == r['label'] for p, r, c in zip(predicted, rows, confident) if c])) if confident.any() else None}
    votes = defaultdict(list)
    for r, p in zip(rows, predicted):
        votes[(r['recording_id'], r['label'])].append(p)
    report['recording_majority'] = metrics([label for _, label in votes], [Counter(v).most_common(1)[0][0] for v in votes.values()], classes)
    report['bootstrap_95ci'] = bootstrap(rows, predicted, classes)
    report['bootstrap_caveat'] = ('Recording clusters, conditional on these sessions, not evidence of '
                                  'generalization to unseen rooms/people. Small or perfect samples can give degenerate intervals.')
    report.update(activity_diagnostics(rows, predicted, classes))
    replay_rows = windows(sessions, test_ids, args.root, hop_s=1.0, window_s=bundle['window_s'],
                          baseline_s=bundle.get('baseline_s'), enhanced=bundle.get('enhanced', False),
                          spatial=bundle.get('spatial', False))
    report['live_policy'] = replay_report(replay_rows, bundle)
    timings = []
    sample = rows[:: max(1, len(rows) // 200)]
    for r in sample:
        began = time.perf_counter()
        _, features = window_features(r['packets'], r['start_t'], r['end_t'], r['reference'] if bundle['uses_reference'] else None,
                                      enhanced=bundle.get('enhanced', False), spatial=bundle.get('spatial', False))
        model.predict_proba(np.array([vector(features, names)]))
        timings.append((time.perf_counter() - began) * 1000)
    report['latency_ms'] = {'windows_timed': len(timings), 'median': float(np.median(timings)), 'p95': float(np.percentile(timings, 95)),
                            'max': float(np.max(timings)), 'includes': 'feature extraction + predict_proba for one window, one thread',
                            'decision_delay_note': f'Each decision also waits for a {bundle["window_s"]:.0f} s window plus live smoothing.'}
    rf = report['random_forest']
    fpr = rf['empty_false_positive_rate']
    targets = {'empty_false_positive_rate': {'target': f'< {TARGETS["empty_false_positive_rate_max"]}', 'observed': fpr,
                                             'met': fpr is not None and fpr < TARGETS['empty_false_positive_rate_max']}}
    for c in classes[1:]:
        if 'recall_' + c not in TARGETS:
            continue  # No invented success target for two-person counting.
        recall = rf['per_class'][c]['recall']
        targets[f'recall_{c}'] = {'target': f'>= {TARGETS["recall_" + c]}', 'observed': recall, 'met': recall >= TARGETS['recall_' + c]}
    report['targets'] = targets
    previous = len(list(model_dir.glob('evaluation-*.json')))
    previous_dataset = len(read_jsonl(Path(args.dataset)/'evaluations.jsonl'))
    summary = {'model': str(model_dir), 'task': bundle['task'], 'test_sessions': test_ids, 'test_windows': len(rows),
               'test_recordings': len(votes), 'previous_evaluations_of_this_model': previous,
               'previous_evaluations_of_this_dataset': previous_dataset,
               'target_scope': 'raw valid-window predictions, not the smoothed live policy',
               'macro_f1': rf['macro_f1'], 'empty_false_positive_rate': rf['empty_false_positive_rate'],
               'recall': {c: rf['per_class'][c]['recall'] for c in classes}, 'targets_met': all(t['met'] for t in targets.values())}
    result = {'summary': summary, 'report': report, 'created': datetime.now().astimezone().isoformat(),
              'window_predictions': [
                  {**{k: r[k] for k in ('session_id', 'recording_id', 'label', 'start_t', 'end_t', 'quality')},
                   'prediction': p, 'probabilities': dict(zip(bundle['classes'], map(float, prob)))}
                  for r, p, prob in zip(rows, predicted, probabilities)]}
    path = model_dir/f'evaluation-{now_tag()}.json'
    if path.exists():
        raise SystemExit(f'{path} exists')
    path.write_text(json.dumps(result, indent=2) + '\n')
    with (Path(args.dataset)/'evaluations.jsonl').open('a') as file:
        file.write(json.dumps(summary) + '\n')
    print_report(f'HELD-OUT TEST ({", ".join(test_ids)})', report, bundle['task'])
    if previous:
        print(f'WARNING: this model has been evaluated on the test set {previous} time(s) before. Repeated tuning against it invalidates the hold-out.')
    if previous_dataset:
        print(f'WARNING: this dataset has already been evaluated {previous_dataset} time(s), including other models. Do not tune on test results.')
    print(f'Saved {path}')
    return 0


def print_report(title, report, task):
    def block(name, m):
        print(f'\n{name}: {m["windows"]} windows, accuracy {fmt(m["accuracy"])}, macro-F1 {fmt(m["macro_f1"])}, '
              f'empty-room false-positive rate {fmt(m["empty_false_positive_rate"])}')
        print(f'  {"class":<16}{"precision":>10}{"recall":>8}{"F1":>8}{"FPR":>8}{"support":>9}')
        for c, v in m['per_class'].items():
            print(f'  {c:<16}{fmt(v["precision"]):>10}{fmt(v["recall"]):>8}{fmt(v["f1"]):>8}{fmt(v["false_positive_rate"]):>8}{v["support"]:>9}')
        print('  confusion (rows true, cols predicted): ' + ' | '.join(f'{c}: {row}' for c, row in zip(m['classes'], m['confusion_matrix'])))
    print(f'\n=== {title} · task {task} ===')
    block('Random Forest', report['random_forest'])
    if 'random_forest_presence' in report:
        block('Random Forest collapsed to presence', report['random_forest_presence'])
    block('Existing threshold baseline' + (' (presence only; cannot separate standing from walking)' if task == 'three-class' else ''),
          report['threshold_baseline'])
    print(f'\nInvalid windows excluded (missing packets/gaps/resets): {report["invalid_windows"]}')
    for key in ('excluded_recordings', 'confidence_0.6', 'bootstrap_95ci', 'standing_walking', 'occupancy', 'one_vs_two',
                'live_policy', 'latency_ms', 'targets'):
        if key in report:
            print(f'{key}: {json.dumps(report[key])}')


def fmt(value):
    return '—' if value is None else f'{value:.3f}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--root', type=Path, default=ROOT, help='directory that recording paths in labels are relative to')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('verify-raw', help='check raw CSI rows are preserved and timed')
    p.add_argument('recordings', nargs='+', type=Path)
    p.set_defaults(func=cmd_verify_raw)
    p = sub.add_parser('status', help='dataset counts and what still needs collecting')
    p.add_argument('--windows', action='store_true', help='also extract windows and count invalid ones')
    p.set_defaults(func=cmd_status)
    p = sub.add_parser('split', help='freeze held-out test sessions (never overwritten)')
    p.add_argument('--test-sessions', required=True)
    p.set_defaults(func=cmd_split)
    p = sub.add_parser('train', help='LOSO model selection on training sessions, then fit and save')
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--window-s', type=float, choices=WINDOW_CHOICES, default=4.)
    p.add_argument('--baseline-s', type=int, choices=(10, 30), default=10,
                   help='Use this prefix of the recorded baseline, with contamination checks')
    p.add_argument('--feature-set', choices=('auto', *FEATURE_SETS), default='auto')
    p.add_argument('--architecture', choices=('flat', 'hierarchical'), default='flat')
    p.set_defaults(func=cmd_train)
    p = sub.add_parser('evaluate', help='one evaluation on the frozen held-out sessions')
    p.add_argument('--model', required=True, type=Path)
    p.set_defaults(func=cmd_evaluate)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
