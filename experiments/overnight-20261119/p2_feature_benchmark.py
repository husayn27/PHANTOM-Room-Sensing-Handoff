"""Phase 2: per-feature discrimination benchmark on the original cohort S01.

Ranks every existing window feature plus candidate new features by single-feature
ROC AUC for EMPTY vs STANDING, EMPTY vs WALKING and STANDING vs WALKING, at
2/4/8/12 s windows. Research ranking only: windows overlap within a capture, so
absolute AUCs are optimistic; used to choose feature families, never to claim
deployment accuracy. Original cohort only (auto-scale firmware); never pooled
with the fixed-scale cohort.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_sessions, windows, recording_reference, PacketCache
from csi_features import select, window_quality, window_features
from csi_metrics import compare, median

OUT = ROOT / 'experiments/overnight-20261119/outputs/p2_feature_benchmark.json'
DATASET = ROOT / 'datasets/presence'
TRAIN_SESSIONS = ['S01']  # only populated session; S05/S06 do not exist and are never touched


# ---------- candidate new features (winners get ported into csi_features.py) ----------

def candidate_features(packets, start, end, reference):
    inside = select(packets, start, end)
    if not inside:
        return None
    comps = [compare(p['spectrum'], reference['reference_db']) for p in inside]
    delta = np.array([c['delta_db'] for c in comps])            # per-packet dB delta vs reference
    shape_res = np.array([c['residual_db'] for c in comps])     # common level removed
    med_delta = np.median(shape_res, axis=0)                    # steady spatial shift profile
    abs_sorted = np.sort(np.abs(med_delta))[::-1]
    # Per-second shape scores for persistence features
    seconds = {}
    for p, c in zip(inside, comps):
        seconds.setdefault(int(p['t'] - start), []).append(c['shape_db'])
    sec_scores = np.array([np.median(v) for _, v in sorted(seconds.items()) if len(v) >= 3])
    limit = reference['limit_db']
    above = sec_scores > limit if len(sec_scores) else np.array([])
    # run lengths of exceedances
    longest = cur = 0
    for flag in above:
        cur = cur + 1 if flag else 0
        longest = max(longest, cur)
    # temporal first differences per subcarrier (robust)
    tdiff = np.abs(np.diff(shape_res, axis=0))
    # adjacent-subcarrier smoothness of the steady profile
    adj = np.abs(np.diff(med_delta))
    out = {
        'cand_top5_abs_delta_db': float(abs_sorted[:5].mean()),
        'cand_top10_abs_delta_db': float(abs_sorted[:10].mean()),
        'cand_max_abs_delta_db': float(abs_sorted[0]),
        'cand_spatial_selectivity_db': float(np.std(med_delta)),
        'cand_profile_smoothness_db': float(adj.mean()),
        'cand_tdiff_median_db': float(np.median(tdiff)) if len(tdiff) else 0.0,
        'cand_tdiff_p90_db': float(np.percentile(tdiff, 90)) if len(tdiff) else 0.0,
        'cand_mad_tstd_median_db': float(np.median(
            np.median(np.abs(shape_res - np.median(shape_res, axis=0)), axis=0))),
        'cand_exceed_fraction': float(above.mean()) if len(above) else 0.0,
        'cand_longest_exceed_run_s': float(longest),
        'cand_score_autocorr1': float(np.corrcoef(sec_scores[:-1], sec_scores[1:])[0, 1])
        if len(sec_scores) > 3 else 0.0,
        'cand_score_iqr_db': float(np.percentile(sec_scores, 75) - np.percentile(sec_scores, 25))
        if len(sec_scores) else 0.0,
    }
    return out


def auc(scores_pos, scores_neg):
    """ROC AUC via Mann-Whitney U with proper tie handling (average ranks)."""
    from scipy.stats import rankdata
    pos = np.asarray([s for s in scores_pos if np.isfinite(s)])
    neg = np.asarray([s for s in scores_neg if np.isfinite(s)])
    if not len(pos) or not len(neg):
        return None
    ranks = rankdata(np.concatenate([pos, neg]), method='average')
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def contrasts(windows_list, key):
    labels = [w['label'] for w in windows_list]
    out = {}
    for name, pos, neg in (('WALKING_vs_EMPTY', 'PERSON_WALKING', 'EMPTY'),
                           ('STANDING_vs_EMPTY', 'PERSON_STANDING', 'EMPTY'),
                           ('WALKING_vs_STANDING', 'PERSON_WALKING', 'PERSON_STANDING')):
        p = [w[key] for w, l in zip(windows_list, labels) if l == pos]
        n = [w[key] for w, l in zip(windows_list, labels) if l == neg]
        out[name] = auc(p, n)
    return out


def main():
    sessions = load_sessions(DATASET)
    report = {}
    for window_s in (2.0, 4.0, 8.0, 12.0):
        rows = []
        if window_s in (2.0, 4.0, 8.0):
            wins = windows(sessions, TRAIN_SESSIONS, ROOT, hop_s=2.0, window_s=window_s, enhanced=True)
            for w in wins:
                if w['features'] is None:
                    continue
                cand = candidate_features(w['packets'], w['start_t'], w['end_t'], w['reference'])
                rows.append({'label': w['label'], **w['features'], **(cand or {})})
        else:
            # 12 s: same guarded spans and quality gates, local loop (WINDOW_CHOICES unchanged)
            cache = PacketCache(ROOT)
            for record in sessions['S01']['recordings']:
                cache.require(record['recording_dir'], record['usable_end_t'])
            for record in sessions['S01']['recordings']:
                if record.get('discard') or not record.get('quality_ok'):
                    continue
                packets = cache.get(record['recording_dir'])
                reference = recording_reference(record, packets)
                start = record['usable_start_t']
                while start + window_s <= record['usable_end_t'] + 1e-9:
                    quality, features = window_features(packets, start, start + window_s,
                                                        reference, enhanced=True)
                    if features is not None:
                        cand = candidate_features(select(packets, start, start + window_s),
                                                  start, start + window_s, reference)
                        rows.append({'label': record['label'], **features, **(cand or {})})
                    start += 2.0
        n_by_label = {}
        for r in rows:
            n_by_label[r['label']] = n_by_label.get(r['label'], 0) + 1
        keys = sorted(k for k in rows[0] if k != 'label')
        ranking = {k: contrasts(rows, k) for k in keys}
        report[f'{window_s:g}s'] = {'windows': n_by_label, 'auc': ranking}
        print(f'\n=== {window_s:g} s windows: {n_by_label} ===')
        for contrast in ('STANDING_vs_EMPTY', 'WALKING_vs_EMPTY', 'WALKING_vs_STANDING'):
            best = sorted(((v[contrast], k) for k, v in ranking.items() if v[contrast] is not None),
                          key=lambda x: -abs(x[0] - 0.5))
            print(f'  {contrast}:')
            for value, k in best[:8]:
                print(f'    AUC {value:.3f}  {k}')

    OUT.write_text(json.dumps(report, indent=1))
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
