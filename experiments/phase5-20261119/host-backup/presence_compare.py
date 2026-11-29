"""Paired RF benchmark, frozen using training-session LOSO before held-out evaluation.

Every variant uses the same decision endpoints and common valid windows. Requires
separate 30-second empty references; their first 10 seconds form the short condition.
The test command never selects a model or changes the validation recommendation.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from csi_collect import usable, read_jsonl
from csi_dataset import PacketCache, windows, load_sessions, interval_manifest, validate_intervals
from csi_features import FEATURE_SETS, FEATURE_VERSION, vector, window_features
from csi_live_model import load_bundle
from csi_provenance import dataset_cohort
from csi_evaluation import validate_source_separation
from presence_ml import (ROOT, DATASET, TASKS, load_split, loso, fit_model, matrix, metrics,
                         baseline_report, activity_diagnostics, replay_report, now_tag, excluded_recordings)


def variants(task):
    architectures = ('flat', 'hierarchical') if task == 'four-class' else ('flat',)
    return [{'baseline_s': b, 'window_s': w, 'feature_set': f, 'architecture': a,
             'max_depth': None, 'min_samples_leaf': 4, 'max_features': 'sqrt'}
            for b in (10, 30) for w in (2., 4., 8.)
            for f in ('within+reference', 'enhanced+reference') for a in architectures]


def key(row):
    return (row['session_id'], row['recording_id'], round(row['end_t'], 6))


def paired_windows(sessions, ids, root, configs, task):
    cache = PacketCache(root)
    all_rows, sets = [], []
    for c in configs:
        rows = windows(sessions, ids, root, window_s=c['window_s'], baseline_s=c['baseline_s'],
                       enhanced=c['feature_set'].startswith('enhanced'), aligned_end_offset=8., cache=cache,
                       spatial='spatial' in c['feature_set'])
        rows = [r for r in rows if r['label'] in TASKS[task]]
        all_rows.append(rows)
        sets.append({key(r) for r in rows if r['features']})
    common = set.intersection(*sets) if sets else set()
    if not common:
        raise ValueError('No common valid windows. Collect all classes with separate 30-second empty references.')
    return [[r for r in rows if key(r) in common] for rows in all_rows], [
        {'candidate_windows': len(rows), 'invalid_windows': sum(not r['features'] for r in rows),
         'common_windows': len(common), 'excluded_for_pairing': len(rows) - len(common)} for rows in all_rows]


def baseline_summary(rows):
    references = {(r['session_id'], r['reference']['start_t']): r['reference'] for r in rows}
    refs = list(references.values())
    empty = [r for r in rows if r['label'] == 'EMPTY']
    return {'references': len(refs),
            'median_carrier_mad_db': float(np.median([np.median(r['robust']['mad_db']) for r in refs])),
            'median_carrier_iqr_db': float(np.median([np.median(r['robust']['iqr_db']) for r in refs])),
            'median_within_reference_shape_drift_db': float(np.median([r['quality']['shape_drift_db'] for r in refs])),
            'median_empty_offset_shape_db': float(np.median([r['features']['ref_shape_median_db'] for r in empty])) if empty else None,
            'median_empty_offset_level_db': float(np.median([r['features']['ref_level_db'] for r in empty])) if empty else None}


def latency(model, rows, config):
    times = []
    for r in rows[:20]:
        began = time.perf_counter()
        _, f = window_features(r['packets'], r['start_t'], r['end_t'], r['reference'],
                               enhanced=config['feature_set'].startswith('enhanced'),
                               spatial='spatial' in config['feature_set'])
        model.predict_proba(np.array([vector(f, FEATURE_SETS[config['feature_set']])]))
        times.append((time.perf_counter() - began) * 1000)
    return {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
            'samples': len(times), 'observation_window_s': config['window_s'],
            'note': 'CPU extraction + inference; excludes observation and smoothing delay'}


def train(args):
    if args.output.exists():
        raise ValueError('Experiment output exists; choose a new directory')
    split, sessions = load_split(args.dataset), load_sessions(args.dataset)
    # Dedicated calibration must never participate in feature/model selection.
    ids = sorted(s for s in sessions if s not in split['test_sessions'] and s != 'S04')
    if len(ids) < 2:
        raise ValueError('Need at least two completed training sessions before comparison; no test data will be read')
    configs = variants(args.task)
    rows_by_config, quality = paired_windows(sessions, ids, args.root, configs, args.task)
    classes = TASKS[args.task]
    for rows in rows_by_config:
        if len({r['session_id'] for r in rows}) < 2 or set(r['label'] for r in rows) != set(classes):
            raise ValueError('Common windows need all target classes and at least two training sessions')
    args.output.mkdir(parents=True, exist_ok=False)
    reports = []
    for i, (config, rows, q) in enumerate(zip(configs, rows_by_config, quality)):
        predicted = loso(rows, config, classes)
        report = metrics([r['label'] for r in rows], predicted, classes)
        model = fit_model(config, rows, jobs=1)
        bundle = {'model': model, 'classes': list(model.classes_), 'task': args.task,
                  'feature_set': config['feature_set'], 'feature_names': list(FEATURE_SETS[config['feature_set']]),
                  'feature_version': FEATURE_VERSION, 'uses_reference': True,
                  'enhanced': config['feature_set'].startswith('enhanced'),
                  'spatial': 'spatial' in config['feature_set'],
                  'window_s': config['window_s'], 'baseline_s': config['baseline_s'], 'hop_s': 2.,
                  'architecture': config['architecture'], 'config': config, 'data_origin': 'operator_labeled_csi',
                  'cohort': dataset_cohort(args.dataset), 'frozen_test_sessions': split['test_sessions'],
                  'train_sessions': ids, 'train_recordings': sorted({r['recording_id'] for r in rows}),
                  'train_intervals': interval_manifest(sessions, ids, args.root), 'split_sha256': split['sha256'],
                  'validation_summary': {'macro_f1': report['macro_f1'], 'empty_false_positive_rate': report['empty_false_positive_rate']}}
        folder = args.output/f'candidate-{i:02d}'
        folder.mkdir()
        joblib.dump(bundle, folder/'model.joblib')
        details = {'candidate': folder.name, 'config': config, 'random_forest': report,
                   'threshold_baseline': baseline_report(rows, args.task), 'quality': q,
                   'baseline_stability': baseline_summary(rows), 'latency': latency(model, rows, config),
                   **activity_diagnostics(rows, predicted, classes)}
        (folder/'metadata.json').write_text(json.dumps({**{k: v for k, v in bundle.items() if k != 'model'},
                                                      'validation': details}, indent=2)+'\n')
        reports.append(details)
        print(f'{folder.name}: training-session LOSO F1={report["macro_f1"]:.3f}, {config}', flush=True)
    # Never select from test scores. Prefer shorter observation/calibration when validation is tied.
    best = max(reports, key=lambda r: (r['random_forest']['macro_f1'], -r['config']['window_s'], -r['config']['baseline_s']))
    plan = {'task': args.task, 'split_sha256': split['sha256'], 'train_sessions': ids,
            'selected_on_validation': best['candidate'], 'candidates': reports,
            'selection_rule': 'Highest training LOSO macro-F1, ties prefer shorter window then baseline; test results never select.',
            'caveat': 'Validation used for selection. Not held-out accuracy; baseline gates cannot prove room emptiness.',
            'excluded_recordings': excluded_recordings(sessions, ids)}
    (args.output/'comparison.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(f'Frozen validation choice: {best["candidate"]}. No held-out recordings read.')


def evaluate(args):
    if args.output.exists():
        raise ValueError('Report exists; choose a new output file')
    plan = json.loads((args.experiment/'comparison.json').read_text())
    split, sessions = load_split(args.dataset), load_sessions(args.dataset)
    if plan['split_sha256'] != split['sha256'] or set(plan['train_sessions']) & set(split['test_sessions']):
        raise ValueError('Split/provenance mismatch')
    ids = split['test_sessions']
    if any(s not in sessions for s in ids):
        raise ValueError('Held-out sessions are not collected yet')
    configs = [r['config'] for r in plan['candidates']]
    rows_by_config, quality = paired_windows(sessions, ids, args.root, configs, plan['task'])
    if any(set(r['label'] for r in rows) != set(TASKS[plan['task']]) for rows in rows_by_config):
        raise ValueError('Held-out common windows must contain every target class; no counting claim from missing TWO_PEOPLE')
    reports = []
    for item, config, rows, q in zip(plan['candidates'], configs, rows_by_config, quality):
        bundle = load_bundle(args.experiment/item['candidate'], expected_cohort=dataset_cohort(args.dataset))
        validate_source_separation(bundle['train_intervals'], interval_manifest(sessions, ids, args.root))
        validate_intervals(bundle['train_intervals'] + interval_manifest(sessions, ids, args.root))
        predicted = bundle['model'].predict(matrix(rows, bundle['feature_names']))
        replay = windows(sessions, ids, args.root, window_s=config['window_s'], baseline_s=config['baseline_s'],
                         enhanced=bundle['enhanced'], hop_s=1., spatial=bundle.get('spatial', False))
        reports.append({'candidate': item['candidate'], 'config': config,
                        'random_forest': metrics([r['label'] for r in rows], predicted, TASKS[plan['task']]),
                        'threshold_baseline': baseline_report(rows, plan['task']), 'quality': q,
                        'baseline_stability': baseline_summary(rows), 'live_policy': replay_report(replay, bundle),
                        'latency': latency(bundle['model'], rows, config),
                        **activity_diagnostics(rows, predicted, TASKS[plan['task']])})
    result = {'test_sessions': ids, 'selected_on_validation': plan['selected_on_validation'],
              'test_does_not_select': True, 'reports': reports,
              'previous_dataset_evaluations': len(read_jsonl(args.dataset/'evaluations.jsonl')),
              'excluded_recordings': excluded_recordings(sessions, ids)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        file.write(json.dumps(result, indent=2)+'\n')
    with (args.dataset/'evaluations.jsonl').open('a') as file:
        file.write(json.dumps({'experiment': str(args.experiment), 'test_sessions': ids, 'report': str(args.output)})+'\n')
    print(f'Saved paired held-out report: {args.output}. Selection remains {plan["selected_on_validation"]}.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--root', type=Path, default=ROOT)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--task', choices=TASKS, default='three-class')
    t.add_argument('--output', type=Path, required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--experiment', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    try:
        (train if args.command == 'train' else evaluate)(args)
    except ValueError as exc:
        p.exit(2, f'Data/check needed: {exc}\n')


if __name__ == '__main__':
    main()
