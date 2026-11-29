"""Phase-3 protocol audit, fixed-seed research and explicit frozen final evaluation.

No training checkpoint is saved or deployed. Existing data and benchmarks are read-only.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from csi_collect import usable
from csi_dataset import load_sessions, windows, interval_manifest, validate_intervals
from csi_evaluation import (digest, recording_report, classification_metrics, validate_partition,
                            validate_source_separation, probability_metrics)
from csi_features import FEATURE_SETS, vector
from csi_live_model import LiveClassifier, load_bundle
from csi_provenance import dataset_cohort
from csi_temporal import temporal_matrix
from csi_quality import normalized_spectrum

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'experiments/phase3-20261119/evaluation_protocol.json'
CLASSES = ['EMPTY', 'PERSON_STANDING', 'PERSON_WALKING']


def audit(dataset, root, protocol):
    sessions = load_sessions(dataset)
    split = dataset/'split.json'
    split = json.loads(split.read_text()) if split.exists() else None
    if split and sorted(split['test_sessions']) != sorted(protocol['frozen_test_sessions']):
        raise ValueError('Existing frozen split conflicts with phase-3 protocol')
    spans = interval_manifest(sessions, list(sessions), root)
    validate_intervals(spans)
    reserved = set(protocol['frozen_test_sessions'] + protocol['calibration_sessions'])
    ids = sorted(s for s in sessions if s not in reserved and any(usable(r) for r in sessions[s]['recordings']))
    return sessions, ids, {
        'cohort': dataset_cohort(dataset), 'dataset': str(dataset.resolve()), 'split_present': split is not None,
        'frozen_test_sessions': protocol['frozen_test_sessions'], 'calibration_sessions': protocol['calibration_sessions'],
        'development_sessions': ids, 'validated_intervals': len(spans),
        'counts': {s: dict(Counter(r['label'] for r in m['recordings'] if usable(r))) for s, m in sessions.items()},
        'provenance_sha256': {str(p.relative_to(dataset)): digest(p) for p in
                              sorted(dataset.glob('*/*.json*')) + ([dataset/'split.json'] if split else [])},
        'independent_session_calibration_ready': len(ids) >= 2 and all(
            s in sessions and set(CLASSES) <= {r['label'] for r in sessions[s]['recordings'] if usable(r)}
            for s in protocol['calibration_sessions']),
        'final_ready': split is not None and all(s in sessions for s in protocol['frozen_test_sessions']),
        'default_model_changed': False}


def research(sessions, ids, root, protocol):
    all_rows = [r for r in windows(sessions, ids, root, hop_s=1., window_s=4., enhanced=True, spatial=True)
                if r['label'] in CLASSES]
    rows = [r for r in all_rows if r['features']]
    if set(r['label'] for r in rows) != set(CLASSES):
        return {'blocked': 'Development data lacks all three classes', 'checkpoint_created': False}
    names = FEATURE_SETS['enhanced+spatial+reference']  # historical benchmark, not deployed default
    x = np.asarray([vector(r['features'], names) for r in rows])
    temporal = np.asarray(temporal_matrix(rows, names))
    normalized = []
    for r in rows:
        z = np.asarray([normalized_spectrum(p['spectrum'], r['reference']) for p in r['packets']])
        normalized.append([float(np.median(np.abs(z))), float(np.percentile(np.abs(z), 90)),
                           float(np.median(np.std(z, axis=0)))])
    normalized = np.column_stack((x, np.asarray(normalized)))
    y = np.array([r['label'] for r in rows])
    session_level = len(ids) > 1
    groups = np.array([r['session_id'] if session_level else r['recording_id'] for r in rows])
    configs = [protocol['default_policy']] + protocol['experimental_policies']
    predictions = {name: ['UNKNOWN']*len(rows) for name in
                   ('flat_raw', 'temporal_rf', 'normalized_rf', 'default', 'fast', 'conservative')}
    proba = np.zeros((len(rows), 3))
    for held in sorted(set(groups)):
        tr, te = groups != held, groups == held
        fit_rows, test_rows = [r for r, flag in zip(rows, tr) if flag], [r for r, flag in zip(rows, te) if flag]
        validate_partition(fit_rows, test_rows, session_level=session_level)
        model = None
        for name, matrix in [('flat_raw', x), ('temporal_rf', temporal), ('normalized_rf', normalized)]:
            rf = RandomForestClassifier(n_estimators=300, max_features='sqrt',
                                        class_weight='balanced_subsample', random_state=0, n_jobs=1)
            rf.fit(matrix[tr], y[tr])
            if list(rf.classes_) != CLASSES:
                raise ValueError('A development fold lacks a class')
            pred = rf.predict(matrix[te])
            for i, v in zip(np.flatnonzero(te), pred):
                predictions[name][i] = str(v)
            if name == 'flat_raw':
                model = rf
                proba[te] = rf.predict_proba(x[te])
        bundle = {'model': model, 'classes': CLASSES, 'window_s': 4., 'uses_reference': True,
                  'feature_names': names, 'enhanced': True, 'spatial': True}
        for name, policy in zip(('default', 'fast', 'conservative'), configs):
            live, previous = None, None
            for i in sorted(np.flatnonzero(te), key=lambda j: (rows[j]['recording_id'], rows[j]['end_t'])):
                r = rows[i]
                if previous != r['recording_id']:
                    live, previous = LiveClassifier(bundle, policy=policy), r['recording_id']
                    live.reference = r['reference']
                predictions[name][i] = live.update(r['packets'], r['end_t'])['label'] or 'UNKNOWN'
    return {'scope': 'LOSO development' if session_level else 'Single-session exploratory LORO, not independent validation',
            'windows': len(rows), 'records': len(set(r['recording_id'] for r in rows)), 'rf_seed': 0,
            'excluded_invalid_windows': [{'session_id': r['session_id'], 'recording_id': r['recording_id'],
                                          'end_t': r['end_t'], 'quality': r['quality']}
                                         for r in all_rows if not r['features']],
            'bootstrap_seed': protocol['seed'], 'feature_set': 'enhanced+spatial+reference',
            'results': {name: {'windows': classification_metrics(y, pred, CLASSES),
                               **recording_report(rows, pred, CLASSES,
                                                  repetitions=protocol['uncertainty']['repetitions'], seed=protocol['seed'])}
                        for name, pred in predictions.items()},
            'uncalibrated_scores': probability_metrics(proba, y, CLASSES),
            'confidence_calibration': 'Not fitted to these folds; dedicated calibration session required.',
            'checkpoint_created': False, 'default_model_changed': False}


def frozen_inputs(args, bundle, protocol):
    split_path = args.dataset/'split.json'
    if not split_path.exists():
        raise ValueError('Dataset-specific split must be frozen before final evaluation')
    split = json.loads(split_path.read_text())
    split_id = hashlib.sha256(json.dumps(sorted(split['test_sessions'])).encode()).hexdigest()
    if (bundle['split_sha256'] != split_id
            or sorted(bundle['frozen_test_sessions']) != sorted(protocol['frozen_test_sessions'])
            or set(bundle['train_sessions']) & set(protocol['calibration_sessions'] + protocol['frozen_test_sessions'])):
        raise ValueError('Model split conflicts or training used calibration/test sessions')
    return {'model_sha256': digest(args.model/'model.joblib'), 'split_file_sha256': digest(split_path),
            'protocol_sha256': digest(args.protocol), 'cohort': dataset_cohort(args.dataset),
            'code_sha256': {p.name: digest(p) for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('test_')},
            'policy': 'raw model only, invalid windows UNKNOWN; no fitted calibration or threshold',
            'model_config': {k: bundle.get(k) for k in
                             ('feature_set', 'window_s', 'baseline_s', 'train_sessions', 'classes')}}


def final_evaluation(args, sessions, protocol):
    if not args.model or not args.allow_test_exposure or not args.freeze_manifest:
        raise ValueError('Final evaluation requires a freeze manifest, model and explicit --allow-test-exposure')
    ids = protocol['frozen_test_sessions']
    if any(s not in sessions for s in ids):
        raise ValueError('Frozen test sessions not collected')
    bundle = load_bundle(args.model, expected_cohort=dataset_cohort(args.dataset))
    frozen = frozen_inputs(args, bundle, protocol)
    if json.loads(args.freeze_manifest.read_text()).get('frozen_inputs') != frozen:
        raise ValueError('Model/config/code changed since pre-exposure freeze')
    spans = interval_manifest(sessions, ids, args.root)
    validate_intervals(bundle['train_intervals'] + spans)
    validate_source_separation(bundle['train_intervals'], spans)
    # Durable marker even if extraction later fails. Never hide a repeated exposure.
    with args.output.with_suffix('.exposure.json').open('x') as f:
        json.dump({'test_exposed': True, 'frozen_inputs': frozen, 'test_sessions': ids}, f, indent=2)
    rows = [r for r in windows(sessions, ids, args.root, hop_s=protocol['hop_s'], window_s=bundle['window_s'],
                               baseline_s=bundle.get('baseline_s'),
                               enhanced=bundle.get('enhanced'), spatial=bundle.get('spatial'))
            if r['label'] in bundle['classes']]
    if set(r['label'] for r in rows) != set(bundle['classes']):
        raise ValueError('Held-out data lacks a target class')
    pred = ['UNKNOWN']*len(rows)
    valid = [i for i, r in enumerate(rows) if r['features']]
    if valid:
        x = np.asarray([vector(rows[i]['features'], bundle['feature_names']) for i in valid])
        for i, p in zip(valid, bundle['model'].predict(x)):
            pred[i] = p
    return {'model_sha256': digest(args.model/'model.joblib'), 'test_exposed': True,
            'invalid_windows_counted_unknown': len(rows)-len(valid), 'freeze_manifest_sha256': digest(args.freeze_manifest),
            'recording_results': recording_report(rows, pred, bundle['classes'],
                                                  repetitions=protocol['uncertainty']['repetitions'], seed=protocol['seed']),
            'window_results': classification_metrics([r['label'] for r in rows], pred, bundle['classes']),
            'note': 'Raw model only; no threshold or model selected from this result. No deployment authorized.'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT/'datasets/presence-fixed-scale')
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--mode', choices=('audit', 'research', 'freeze', 'final'), default='audit')
    p.add_argument('--model', type=Path)
    p.add_argument('--freeze-manifest', type=Path)
    p.add_argument('--allow-test-exposure', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error('Results never overwrite; choose a versioned output')
    protocol = json.loads(args.protocol.read_text())
    if args.protocol.with_suffix('.sha256').read_text().split()[0] != digest(args.protocol):
        p.error('Protocol changed after freeze; use a separately reviewed versioned protocol')
    sessions, ids, result = audit(args.dataset, args.root, protocol)
    result.update(protocol_sha256=digest(args.protocol), mode=args.mode)
    if args.mode == 'research':
        result['research'] = research(sessions, ids, args.root, protocol)
    if args.mode == 'freeze':
        if not args.model:
            p.error('--model required for a pre-exposure freeze')
        bundle = load_bundle(args.model, expected_cohort=dataset_cohort(args.dataset))
        result['frozen_inputs'] = frozen_inputs(args, bundle, protocol)
    if args.mode == 'final':
        result['final'] = final_evaluation(args, sessions, protocol)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('research', 'provenance_sha256')}, indent=2))


if __name__ == '__main__':
    main()
