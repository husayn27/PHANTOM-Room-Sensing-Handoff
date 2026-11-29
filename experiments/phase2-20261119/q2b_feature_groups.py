"""Phase 2: training-only CV benchmark of candidate feature groups for standing detection.

Data: original cohort S01 ONLY (the sole populated training session). Frozen S05/S06
do not exist and are never touched. All candidate features are computed in-script;
production feature sets are unchanged. This is exploratory group screening, with
selection bias and no independent-session validation.

Groups:
  G0 within+reference                    (original pipeline)
  G1 enhanced+spatial+reference          (current default)
  G2 G1 + robust-z profile features      (delta normalized by per-subcarrier reference MAD)
  G3 G1 + band-edge-excluded spatial     (profile features from subcarriers 0..47 only)
  G4 G1 + covariance candidates          (adjacent-subcarrier corr, lag-1 autocorr)
  G5 enhanced (no reference-relative)    (control: how much do reference features add?)

Output: experiments/phase2-20261119/outputs/q2b_feature_groups.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_sessions, windows
from csi_features import FEATURE_SETS, vector
from csi_metrics import compare

OUT = ROOT / 'experiments/phase2-20261119/outputs/q2b_feature_groups.json'
DATASET = ROOT / 'datasets/presence'
RF = dict(n_estimators=300, max_features='sqrt', class_weight='balanced_subsample',
          random_state=0, n_jobs=-1)
EDGE = 48


def candidate_features(row):
    """Candidate additions computed from the window's own packets."""
    packets = row['packets']
    reference = row['reference']
    comps = [compare(p['spectrum'], reference['reference_db']) for p in packets]
    residuals = np.array([c['residual_db'] for c in comps])
    profile = np.median(residuals, axis=0)
    # Fixed numerical floor in dB, not tuned on evaluation labels.
    mad_ref = np.maximum(np.array(reference['robust']['mad_db']), 0.05)
    z = np.abs(profile) / mad_ref
    # Band-edge-excluded profile stats (subcarriers 0..EDGE-1).
    inner = profile[:EDGE]
    feats = {
        'z_top5': float(np.sort(z)[::-1][:5].mean()),
        'z_smoothness': float(np.abs(np.diff(z)).mean()),
        'z_count_gt_3': float((z > 3).sum()),
        'inner_top5_abs_db': float(np.sort(np.abs(inner))[::-1][:5].mean()),
        'inner_smoothness_db': float(np.abs(np.diff(inner)).mean()),
        'inner_selectivity_db': float(inner.std()),
    }
    # Covariance-style candidates.
    if residuals.shape[0] >= 4:
        centered = residuals - residuals.mean(axis=0)
        norms = np.sqrt((centered ** 2).sum(axis=0))
        c = centered.T @ centered / np.maximum(np.outer(norms, norms), 1e-12)
        adj = [abs(c[k, k + 1]) for k in range(55)]
        feats['adj_subcarrier_corr_mean'] = float(np.mean(adj))
        lag1 = []
        for k in range(56):
            col = residuals[:, k]
            if col[:-1].std() > 1e-12 and col[1:].std() > 1e-12:
                lag1.append(np.corrcoef(col[:-1], col[1:])[0, 1])
        feats['temporal_autocorr_median'] = float(np.median(lag1)) if lag1 else 0.0
    else:
        feats['adj_subcarrier_corr_mean'] = 0.0
        feats['temporal_autocorr_median'] = 0.0
    return feats


def loro(X, y, groups):
    preds = np.empty_like(y)
    for held in sorted(set(groups)):
        tr, te = groups != held, groups == held
        model = RandomForestClassifier(**RF)
        model.fit(X[tr], y[tr])
        preds[te] = model.predict(X[te])
    return preds


def report(y, preds):
    return {
        'macro_f1': float(f1_score(y, preds, average='macro')),
        'recall_EMPTY': float(recall_score(y, preds, labels=['EMPTY'], average='macro')),
        'recall_STANDING': float(recall_score(y, preds, labels=['PERSON_STANDING'], average='macro')),
        'recall_WALKING': float(recall_score(y, preds, labels=['PERSON_WALKING'], average='macro')),
    }


def main():
    sessions = load_sessions(DATASET)
    rows = [r for r in windows(sessions, ['S01'], ROOT, hop_s=2.0, window_s=4.0,
                               enhanced=True, spatial=True) if r['features']]
    print(f'{len(rows)} windows', flush=True)
    y = np.array([r['label'] for r in rows])
    groups = np.array([r['recording_id'] for r in rows])
    cand = np.array([list(candidate_features(r).values()) for r in rows])
    cand_names = list(candidate_features(rows[0]).keys())
    z_idx = [cand_names.index(k) for k in ('z_top5', 'z_smoothness', 'z_count_gt_3')]
    inner_idx = [cand_names.index(k) for k in ('inner_top5_abs_db', 'inner_smoothness_db',
                                               'inner_selectivity_db')]
    cov_idx = [cand_names.index(k) for k in ('adj_subcarrier_corr_mean', 'temporal_autocorr_median')]

    def base_matrix(feature_set):
        names = FEATURE_SETS[feature_set]
        return np.array([vector(r['features'], names) for r in rows])

    groups_def = {
        'G0_within+reference': base_matrix('within+reference'),
        'G1_enhanced+spatial+reference': base_matrix('enhanced+spatial+reference'),
        'G2_G1+robust_z': np.hstack([base_matrix('enhanced+spatial+reference'), cand[:, z_idx]]),
        'G3_G1+band_edge_excluded': np.hstack([base_matrix('enhanced+spatial+reference'), cand[:, inner_idx]]),
        'G4_G1+covariance': np.hstack([base_matrix('enhanced+spatial+reference'), cand[:, cov_idx]]),
        'G5_enhanced_no_reference': base_matrix('enhanced'),
    }
    out = {}
    for name, X in groups_def.items():
        preds = loro(X, y, groups)
        out[name] = {'features': int(X.shape[1]), **report(y, preds)}
        print(f"{name}: macro-F1 {out[name]['macro_f1']:.3f} "
              f"(E {out[name]['recall_EMPTY']:.2f} S {out[name]['recall_STANDING']:.2f} "
              f"W {out[name]['recall_WALKING']:.2f})", flush=True)
    out['note'] = ('15-fold LORO on S01 only; no significance threshold established; '
                   'single session, one person/room: screening, not validation')
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
