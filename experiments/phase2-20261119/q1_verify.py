"""Phase-2 night, Phase 1: independent re-verification of headline numbers + leakage audit.

Fresh code paths (no reuse of the overnight scripts beyond the shared library):
  1. R001 standing capture: per-subcarrier significance vs reference-adjacent empty span
     (Mann-Whitney per p1, plus an independent Welch t-test variant).
  2. profile_smoothness candidate AUC (standing vs empty, 12 s windows, tie-correct).
  3. Reference drift between the three empty-room references of the evening.
  4. Overlapping vs non-overlapping window LORO (overlap inflation check).
  5. Reference-contamination structural check on both datasets.
  6. Per-fold LORO spread (recording-specific artifact check).
Item 3 of the mission (RF macro-F1 ~0.84) is verified by bit-identical reproduction of
p4_models.json (only wall-clock fields differ) and is not re-run here.

Output: experiments/phase2-20261119/outputs/q1_verify.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_collect import usable
from csi_dataset import (load_packets, load_sessions, interval_manifest,
                         validate_intervals, windows, PacketCache,
                         recording_reference)
from csi_features import (FEATURE_SETS, window_features, select, vector)
from csi_metrics import compare, decibels, reference_from

OUT = ROOT / 'experiments/phase2-20261119/outputs/q1_verify.json'
REC = ROOT / 'recordings/live-20261118-235845'
DATASET = ROOT / 'datasets/presence'
FIXED = ROOT / 'datasets/presence-fixed-scale'

REF10 = (473.1511626249412, 483.19892312493175)
REF30 = (276.5738235419849, 306.71124858397525)
CAL = (783.07, 813.27)
R001_STANDING = (511.6152374589583, 537.6152374589583)


def tie_correct_auc(pos, neg):
    pos = list(pos); neg = list(neg)
    pooled = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    pooled.sort(key=lambda t: t[0])
    ranks = [0.0] * len(pooled)
    i = 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = sum(r for r, (_, c) in zip(ranks, pooled) if c)
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return u / (len(pos) * len(neg))


def db_matrix(packets, span):
    inside = [p for p in packets if span[0] <= p['t'] < span[1]]
    return np.array([decibels(p['spectrum']) for p in inside])


def main():
    results = {}
    packets = load_packets(REC, until_t=918)

    # ---- 1. R001 per-subcarrier significance --------------------------------
    empty_near_span = (REF10[1], REF10[1] + 15)
    a = db_matrix(packets, empty_near_span)          # empty, reference-adjacent
    b = db_matrix(packets, R001_STANDING)            # standing
    a_shape = a - np.median(a, axis=1)[:, None]
    b_shape = b - np.median(b, axis=1)[:, None]
    mw = [stats.mannwhitneyu(a_shape[:, k], b_shape[:, k]).pvalue for k in range(56)]
    mw_sig = sum(p < 0.05 / 56 for p in mw)
    # Independent variant: Welch t-test on the same shape matrices.
    welch = [stats.ttest_ind(a_shape[:, k], b_shape[:, k], equal_var=False).pvalue
             for k in range(56)]
    welch_sig = sum(p < 0.05 / 56 for p in welch)
    ref_vec, _, _ = reference_from(
        [p['spectrum'] for p in packets if REF10[0] <= p['t'] < REF10[1]])
    shapes_stand = np.array([compare(p['spectrum'], ref_vec)['shape_db']
                             for p in packets if R001_STANDING[0] <= p['t'] < R001_STANDING[1]])
    results['r001_significance'] = {
        'mannwhitney_bonferroni_significant_of_56': int(mw_sig),
        'welch_bonferroni_significant_of_56': int(welch_sig),
        'claim_51': mw_sig == 51,
        'standing_packets': int(b.shape[0]), 'empty_packets': int(a.shape[0]),
        'standing_shape_db_median': float(np.median(shapes_stand)),
        'note': 'Packet-level tests reproduce, but both assume independent samples. '
                'Autocorrelated packets and a single pair of spans do not establish person detection.'}
    # Sensitivity to temporal aggregation, not an independent replication.
    block_results = {}
    for seconds in (1, 2, 4):
        def blocks(span):
            selected = [p for p in packets if span[0] <= p['t'] < span[1]]
            db = np.array([decibels(p['spectrum']) for p in selected])
            shape = db - np.median(db, axis=1, keepdims=True)
            ts = np.array([p['t'] for p in selected])
            return np.array([np.median(shape[(ts >= t) & (ts < t + seconds)], axis=0)
                             for t in np.arange(span[0], span[1] - seconds + 1e-9, seconds)])
        aa, bb = blocks(empty_near_span), blocks(R001_STANDING)
        pv = stats.mannwhitneyu(aa, bb, axis=0).pvalue
        block_results[str(seconds)] = {'empty_blocks': len(aa), 'standing_blocks': len(bb),
                                       'bonferroni_significant': int((pv < .05 / 56).sum())}
    results['temporal_block_sensitivity'] = block_results
    results['temporal_dependence_note'] = ('Disjoint time blocks can still be dependent. '
        'There is only one contiguous standing span and one unverified adjacent comparison span; '
        'no independent-session significance or causal inference is available.')

    # ---- 2. profile_smoothness candidate AUC (12 s) --------------------------
    sessions = load_sessions(DATASET)
    cache = PacketCache(ROOT)
    pos, neg = [], []
    for record in sessions['S01']['recordings']:
        if record['label'] not in ('PERSON_STANDING', 'EMPTY') or not usable(record):
            continue
        pk = cache.get(record['recording_dir'])
        reference = recording_reference(record, pk)
        start = record['usable_start_t']
        while start + 12.0 <= record['usable_end_t'] + 1e-9:
            quality, features = window_features(pk, start, start + 12.0, reference, enhanced=True)
            if features is not None:
                sel = select(pk, start, start + 12.0)
                residuals = np.array([compare(p['spectrum'], reference['reference_db'])['residual_db']
                                      for p in sel])
                med = np.median(residuals, axis=0)
                smooth = float(np.abs(np.diff(med)).mean())
                (pos if record['label'] == 'PERSON_STANDING' else neg).append(smooth)
            start += 2.0
    auc = tie_correct_auc(pos, neg)
    results['profile_smoothness_auc_12s'] = {
        'auc': auc, 'n_standing': len(pos), 'n_empty': len(neg),
        'matches_original_12s': abs(auc - 0.940625) < 1e-10,
        'caveat': 'single session, overlapping windows: exploratory rank only'}

    # ---- 3. Reference drift ---------------------------------------------------
    def refvec(span):
        inside = [p for p in packets if span[0] <= p['t'] < span[1]]
        v, _, _ = reference_from([p['spectrum'] for p in inside])
        return np.array(v)
    r30, r10, rcal = refvec(REF30), refvec(REF10), refvec(CAL)
    d1 = np.abs(r10 - r30); d2 = np.abs(rcal - r10)
    results['reference_drift_db'] = {
        'ref30_to_ref10': {'median': float(np.median(d1)), 'max': float(d1.max()),
                           'elapsed_s': REF10[0] - REF30[1]},
        'ref10_to_cal': {'median': float(np.median(d2)), 'max': float(d2.max()),
                         'elapsed_s': CAL[0] - REF10[1]},
        'claim_0.19_0.30': (0.15 <= float(np.median(d1)) <= 0.35
                            and 0.15 <= float(np.median(d2)) <= 0.35)}

    # ---- 4. Overlap inflation: LORO with hop 2 (50% overlap) vs hop 4 (disjoint)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    names = FEATURE_SETS['enhanced+spatial+reference']
    for tag, hop in (('hop2_overlap', 2.0), ('hop4_disjoint', 4.0)):
        rows = [r for r in windows(sessions, ['S01'], ROOT, hop_s=hop, window_s=4.0,
                                   enhanced=True, spatial=True) if r['features']]
        y = np.array([r['label'] for r in rows])
        X = np.array([vector(r['features'], names) for r in rows])
        g = np.array([r['recording_id'] for r in rows])
        preds = np.empty_like(y)
        per_fold = {}
        for held in sorted(set(g)):
            tr, te = g != held, g == held
            rf = RandomForestClassifier(n_estimators=300, max_features='sqrt',
                                        class_weight='balanced_subsample',
                                        random_state=0, n_jobs=-1)
            rf.fit(X[tr], y[tr])
            p = rf.predict(X[te])
            preds[te] = p
            per_fold[held] = float(np.mean(p == y[te]))
        results[f'loro_{tag}'] = {
            'windows': int(len(y)), 'macro_f1': float(f1_score(y, preds, average='macro')),
            'per_recording_accuracy_min': float(min(per_fold.values())),
            'per_recording_accuracy_max': float(max(per_fold.values())),
            'per_recording_accuracy_spread': float(max(per_fold.values()) - min(per_fold.values())),
            'per_recording_accuracy': per_fold,
            'labels_by_recording': {r: sorted(set(y[g == r])) for r in sorted(set(g))}}
    results['overlap_inflation'] = {
        'macro_f1_delta': results['loro_hop2_overlap']['macro_f1'] - results['loro_hop4_disjoint']['macro_f1'],
        'interpretation': 'Hop sensitivity only; whole-capture folds prevent shared windows, '
                          'but same-session/reference dependence remains.'}
    ranking = json.loads((ROOT / 'experiments/overnight-20261119/outputs/p2_feature_benchmark.json').read_text())
    results['multiplicity'] = {
        'feature_counts_by_window': {w: len(r['auc']) for w, r in ranking.items()},
        'auc_comparisons': sum(len(v) for r in ranking.values() for v in r['auc'].values()),
        'note': 'AUC rankings are not p-values. Searching features, signs and windows '
                'requires nested session selection or independent validation, not a retroactive alpha.'}

    # ---- 5. Reference contamination structural check --------------------------
    contamination = {}
    for name, ds in (('presence', DATASET), ('presence-fixed-scale', FIXED)):
        s = load_sessions(ds)
        spans = interval_manifest(s, list(s), ROOT)
        try:
            validate_intervals(spans)
            contamination[name] = {'spans': len(spans), 'valid': True}
        except ValueError as e:
            contamination[name] = {'spans': len(spans), 'valid': False, 'error': str(e)}
    contamination['note'] = ('interval_manifest requires reference < capture ordering and '
                             'validate_intervals rejects any reference/capture overlap; '
                             'recording_reference raises if a reference reaches into capture')
    results['reference_contamination'] = contamination

    def clean(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, (np.integer, np.floating)):
            return float(o)
        raise TypeError(type(o).__name__)
    OUT.write_text(json.dumps(results, indent=1, default=clean))
    print(json.dumps(results, indent=1, default=clean))


if __name__ == '__main__':
    main()
