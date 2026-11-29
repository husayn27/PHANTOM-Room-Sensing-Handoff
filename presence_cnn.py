"""Optional offline, whole-session RF/CNN comparison. Never deploys a checkpoint.

Default is a readiness audit. --run compares only non-frozen training sessions.
Each outer held session is excluded from both fitting and early stopping; a
different whole session controls CNN stopping. RF fits the identical fitting rows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import csi_cnn
from csi_collect import usable
from csi_dataset import load_sessions, windows
from csi_features import FEATURE_SETS, vector, WINDOW_CHOICES
from csi_provenance import dataset_cohort
from presence_ml import metrics
from csi_temporal import temporal_matrix
from csi_evaluation import validate_partition, recording_report

CLASSES = ['EMPTY', 'PERSON_STANDING', 'PERSON_WALKING']


def paired_inputs(rows):
    """Drop invalid windows for BOTH models, preserving identical row order."""
    kept, tensors, excluded = [], [], []
    for row in rows:
        if not row['features']:
            excluded.append((row['recording_id'], row['end_t'], 'RF quality'))
            continue
        quality, tensor = csi_cnn.window_tensor(row['packets'], row['start_t'], row['end_t'])
        if not quality['valid']:
            excluded.append((row['recording_id'], row['end_t'], 'CNN quality'))
            continue
        kept.append(row)
        tensors.append(tensor)
    return kept, np.asarray(tensors, dtype=np.float32), excluded


def compare(rows, tensors, frozen, epochs=30):
    groups = np.array([r['session_id'] for r in rows])
    ids = sorted(set(groups))
    if len(ids) < 3 or set(ids) & set(frozen):
        raise ValueError('Need three populated non-frozen sessions for fit/stop/assessment')
    names = FEATURE_SETS['enhanced+spatial+reference']
    x = np.array([vector(r['features'], names) for r in rows])
    temporal_x = np.asarray(temporal_matrix(rows, names))
    y = np.array([CLASSES.index(r['label']) for r in rows])
    reports = []
    for index, held in enumerate(ids):
        validation = ids[(index + 1) % len(ids)]
        train = (groups != held) & (groups != validation)
        val, test = groups == validation, groups == held
        if any(set(y[mask]) != set(range(len(CLASSES))) for mask in (train, val, test)):
            raise ValueError('Each partition must contain every class')
        # Production rows include raw sources. Synthetic plumbing fixtures may not.
        if all(r.get('source') for r in rows):
            partition = lambda mask: [r for r, include in zip(rows, mask) if include]
            validate_partition(partition(train), partition(val))
            validate_partition(partition(train | val), partition(test))
        cnn = csi_cnn.build_model(len(CLASSES), seed=0)
        csi_cnn.fit(cnn, tensors[train], y[train], epochs=epochs,
                    validation=(tensors[val], y[val]),
                    train_sessions=sorted(set(groups[train])), validation_sessions=[validation])
        rf = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                    random_state=0, n_jobs=1).fit(x[train], y[train])
        temporal_rf = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                             random_state=0, n_jobs=1).fit(temporal_x[train], y[train])
        truth = np.array(CLASSES)[y[test]]
        predictions = {
            'cnn': np.array(CLASSES)[csi_cnn.probabilities(cnn, tensors[test]).argmax(axis=1)],
            'rf': np.array(CLASSES)[rf.predict(x[test])],
            'temporal_rf': np.array(CLASSES)[temporal_rf.predict(temporal_x[test])]}
        reports.append({
            'held_session': held, 'early_stopping_session': validation,
            'fit_sessions': sorted(set(groups[train])),
            'fit_windows': int(train.sum()), 'validation_windows': int(val.sum()),
            'assessment_windows': int(test.sum()),
            **{name: metrics(truth, pred, CLASSES) for name, pred in predictions.items()},
            'recording_results': {name: recording_report([r for r, flag in zip(rows, test) if flag],
                                                        pred, CLASSES)
                                  for name, pred in predictions.items()},
            'recording_scope': 'All models fit/evaluate identical sessions and windows; temporal history resets per recording.',
            'cnn_training': cnn.training_config, 'early_stopping': cnn.training_diagnostics})
    return reports


def main(argv=None):
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=root/'datasets/presence-fixed-scale')
    p.add_argument('--root', type=Path, default=root)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--window-s', type=float, choices=WINDOW_CHOICES, default=4.)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--run', action='store_true')
    args = p.parse_args(argv)
    if args.output.exists():
        p.error('Output exists; choose a versioned path')
    sessions = load_sessions(args.dataset)
    split_path = args.dataset/'split.json'
    split = json.loads(split_path.read_text()) if split_path.exists() else None
    frozen = split['test_sessions'] if split else ['S05', 'S06']
    calibration = ['S04']
    ids = [sid for sid in sessions if sid not in frozen + calibration
           and any(usable(r) for r in sessions[sid]['recordings'])]
    reasons = []
    if not split:
        reasons.append('No dataset-specific frozen split; S05/S06 reserved, never read for tuning')
    if len(ids) < 3:
        reasons.append('Need at least three populated sessions for fit, early stopping, and assessment')
    out = {'cohort': dataset_cohort(args.dataset), 'populated_training_sessions': ids,
           'frozen_test_sessions': frozen, 'calibration_sessions': calibration, 'blocked_reasons': reasons,
           'status': 'blocked' if reasons else 'ready', 'checkpoint_created': False,
           'normalization': csi_cnn.NORMALIZATION,
           'normalization_caveat': 'Per-window global scaling removes absolute response magnitude; '
                                   'shape is retained. Not assumed equivalent to reference-relative RF.',
           'config': {'window_s': args.window_s, 'epochs': args.epochs, 'seed': 0, 'device': 'cpu'}}
    if args.run and not reasons:
        # Metadata can be inspected, but no holdout packet files enter extraction.
        raw = windows(sessions, ids, args.root, window_s=args.window_s, enhanced=True, spatial=True)
        rows, tensors, excluded = paired_inputs([r for r in raw if r['label'] in CLASSES])
        out.update(status='research_comparison', excluded_windows=excluded,
                   folds=compare(rows, tensors, frozen, args.epochs),
                   caveat='Training-session model comparison only; frozen holdout untouched.')
    with args.output.open('x') as f:
        f.write(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    main()
