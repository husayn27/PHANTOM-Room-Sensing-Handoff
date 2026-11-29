"""Phase 1 forensic: reproduce the failed standing-person trial from recorded packets.

Reproduces the logged trial features, then compares the clear and objects intervals
at per-subcarrier, per-packet resolution, checks reference drift across the evening's
three empty-room references, and repeats the analysis on dataset capture S01-R001
(same standing position). Read-only: never modifies recordings or datasets.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_packets
from csi_metrics import compare, reference_from, decibels, median
from csi_trial import feature as trial_feature, MIN_PACKETS_PER_SECOND

REC = ROOT / 'recordings/live-20261118-235845'
OUT = ROOT / 'experiments/overnight-20261119/outputs/p1_forensic_standing.json'

# Intervals from events.jsonl (verified against the log before running).
CAL_INTERVAL = (783.07, 813.27)      # manual 30 s calibration, empty room
CLEAR = (841.5540947089903, 856.5540947089903)    # trial interval 1 score span
OBJECTS = (901.5123392919777, 916.5123392919777)  # trial interval 2 score span
REF10 = (473.1511626249412, 483.19892312493175)   # 10 s dataset reference
REF30 = (276.5738235419849, 306.71124858397525)   # 30 s dataset reference
R001_REF = REF10
R001_STANDING = (511.6152374589583, 537.6152374589583)  # usable span, S1 midpoint


def span_packets(packets, span):
    return [p for p in packets if span[0] <= p['t'] < span[1]]


def per_second_features(packets, reference_db, span):
    """Recompute csi_trial per-second features from raw packets."""
    out = []
    for second in range(int(span[1] - span[0])):
        rows = [compare(p['spectrum'], reference_db) for p in packets
                if span[0] + second <= p['t'] < span[0] + second + 1]
        if len(rows) >= MIN_PACKETS_PER_SECOND:
            out.append(trial_feature(rows))
    return out


def interval_stats(packets, span, reference_db):
    inside = span_packets(packets, span)
    db = np.array([decibels(p['spectrum']) for p in inside])
    comps = [compare(p['spectrum'], reference_db) for p in inside]
    shapes = np.array([c['shape_db'] for c in comps])
    levels = np.array([c['level_db'] for c in comps])
    gaps = [b['t'] - a['t'] for a, b in zip(inside, inside[1:])]
    return {
        'packets': len(inside),
        'channels': sorted({p['channel'] for p in inside}),
        'max_gap_s': max(gaps) if gaps else None,
        'rssi_median': float(median([p['rssi'] for p in inside])),
        'rssi_range': [min(p['rssi'] for p in inside), max(p['rssi'] for p in inside)],
        'shape_db_per_packet': {'median': float(np.median(shapes)), 'p90': float(np.percentile(shapes, 90)),
                                'max': float(shapes.max())},
        'level_db_per_packet': {'median': float(np.median(levels)), 'p90': float(np.percentile(levels, 90)),
                                'iqr': float(np.percentile(levels, 75) - np.percentile(levels, 25))},
        'per_subcarrier_median_db': np.median(db, axis=0),
        'per_subcarrier_std_db': db.std(axis=0),
        'per_subcarrier_mad_db': np.median(np.abs(db - np.median(db, axis=0)), axis=0),
        'db_matrix': db,
    }


def reference_vector(packets, span):
    inside = span_packets(packets, span)
    reference, noise, limit = reference_from([p['spectrum'] for p in inside])
    return np.array(reference), noise, limit, len(inside)


def compare_intervals(clear, objects):
    """Per-subcarrier and per-packet discrimination between the two intervals."""
    a, b = clear['db_matrix'], objects['db_matrix']
    # Common-level removed so shape (not overall gain) is compared.
    a_shape = a - np.median(a, axis=1)[:, None]
    b_shape = b - np.median(b, axis=1)[:, None]
    delta_med = np.median(b, axis=0) - np.median(a, axis=0)
    pooled_mad = (clear['per_subcarrier_mad_db'] + objects['per_subcarrier_mad_db']) / 2
    effect = np.abs(delta_med) / np.maximum(pooled_mad, 1e-9)
    pvals = [stats.mannwhitneyu(a_shape[:, k], b_shape[:, k]).pvalue for k in range(56)]
    return {
        'delta_median_db_per_subcarrier': delta_med,
        'effect_size_per_subcarrier': effect,
        'max_effect_size': float(effect.max()),
        'subcarriers_effect_gt_1': int((effect > 1).sum()),
        'mannwhitney_min_p': float(min(pvals)),
        'mannwhitney_p_lt_0.01': int(sum(p < 0.01 for p in pvals)),
        'bonferroni_significant': int(sum(p < 0.05 / 56 for p in pvals)),
    }


def main():
    packets = load_packets(REC, until_t=918)
    print(f'loaded {len(packets)} packets (t {packets[0]["t"]:.1f}..{packets[-1]["t"]:.1f})')

    cal_ref, cal_noise, cal_limit, cal_n = reference_vector(packets, CAL_INTERVAL)
    print(f'manual calibration reference: {cal_n} packets, noise {cal_noise:.3f} dB, limit {cal_limit:.3f} dB')

    # 1. Reproduce the logged trial features from raw packets.
    repro_clear = per_second_features(packets, cal_ref, CLEAR)
    repro_objects = per_second_features(packets, cal_ref, OBJECTS)
    logged_clear = [[0.14363888797495666, 0.04844978297599667], [0.1443802899046364, 0.4524389640194215]]
    ok = all(abs(r - l) < 1e-9 for repro, logged in zip(repro_clear[:2], logged_clear) for r, l in zip(repro, logged))
    print('trial feature reproduction matches log:', ok)
    shape_clear = [f[0] for f in repro_clear]
    shape_objects = [f[0] for f in repro_objects]
    print(f'reproduced per-second shape_db: clear median {median(shape_clear):.3f}, objects median {median(shape_objects):.3f}')

    # 2. Per-subcarrier comparison of the two trial intervals.
    clear_stats = interval_stats(packets, CLEAR, cal_ref)
    objects_stats = interval_stats(packets, OBJECTS, cal_ref)
    disc = compare_intervals(clear_stats, objects_stats)
    print('\n--- trial intervals, per-subcarrier discrimination ---')
    print(f"max |delta median| effect size (vs pooled MAD): {disc['max_effect_size']:.2f}")
    print(f"subcarriers with effect > 1: {disc['subcarriers_effect_gt_1']}/56")
    print(f"Mann-Whitney Bonferroni-significant subcarriers: {disc['bonferroni_significant']}/56 (min p {disc['mannwhitney_min_p']:.2e})")
    print(f"shape_db per packet: clear median {clear_stats['shape_db_per_packet']['median']:.3f} "
          f"(p90 {clear_stats['shape_db_per_packet']['p90']:.3f}) vs objects median "
          f"{objects_stats['shape_db_per_packet']['median']:.3f} (p90 {objects_stats['shape_db_per_packet']['p90']:.3f})")
    print(f"RSSI: clear {clear_stats['rssi_median']} {clear_stats['rssi_range']} vs objects {objects_stats['rssi_median']} {objects_stats['rssi_range']}")

    # 3. Reference drift across the evening (empty room all three times).
    ref30, n30, _, c30 = reference_vector(packets, REF30)
    ref10, n10, _, c10 = reference_vector(packets, REF10)
    drift_30_10 = np.abs(ref10 - ref30)
    drift_10_cal = np.abs(cal_ref - ref10)
    drift_30_cal = np.abs(cal_ref - ref30)
    print('\n--- empty-room reference drift (per-subcarrier |dB|) ---')
    print(f'30 s ref (00:03) -> 10 s ref (00:06): median {np.median(drift_30_10):.3f}, max {drift_30_10.max():.3f}')
    print(f'10 s ref (00:06) -> manual cal (00:13): median {np.median(drift_10_cal):.3f}, max {drift_10_cal.max():.3f}')
    print(f'30 s ref (00:03) -> manual cal (00:13): median {np.median(drift_30_cal):.3f}, max {drift_30_cal.max():.3f}')

    # 4. Dataset capture S01-R001 (standing, same position) vs its own reference.
    r001_ref, r001_noise, r001_limit, _ = reference_vector(packets, R001_REF)
    r001 = interval_stats(packets, R001_STANDING, r001_ref)
    empty_near = interval_stats(packets, (R001_REF[1], R001_REF[1] + 15), r001_ref)
    r001_disc = compare_intervals(empty_near, r001)
    print('\n--- S01-R001 standing vs empty (reference-adjacent 15 s) ---')
    print(f"standing shape_db per packet median {r001['shape_db_per_packet']['median']:.3f} "
          f"vs empty {empty_near['shape_db_per_packet']['median']:.3f}")
    print(f"max per-subcarrier effect: {r001_disc['max_effect_size']:.2f}, "
          f"Bonferroni-significant: {r001_disc['bonferroni_significant']}/56")

    results = {
        'recording': str(REC.name), 'packets_loaded': len(packets),
        'trial_reproduction_matches_log': ok,
        'trial': {
            'clear_shape_db_seconds': shape_clear, 'objects_shape_db_seconds': shape_objects,
            'clear_level_db_seconds': [f[1] for f in repro_clear],
            'objects_level_db_seconds': [f[1] for f in repro_objects],
            'per_subcarrier': {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in disc.items()},
            'clear_interval': {k: v for k, v in clear_stats.items() if k not in ('db_matrix',)},
            'objects_interval': {k: v for k, v in objects_stats.items() if k not in ('db_matrix',)},
        },
        'reference_drift_db': {
            'ref30_to_ref10': {'median': float(np.median(drift_30_10)), 'max': float(drift_30_10.max())},
            'ref10_to_cal': {'median': float(np.median(drift_10_cal)), 'max': float(drift_10_cal.max())},
            'ref30_to_cal': {'median': float(np.median(drift_30_cal)), 'max': float(drift_30_cal.max())},
        },
        'r001_standing': {
            'per_subcarrier': {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r001_disc.items()},
            'standing_interval': {k: v for k, v in r001.items() if k != 'db_matrix'},
            'empty_interval': {k: v for k, v in empty_near.items() if k != 'db_matrix'},
        },
    }
    def sanitize(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [sanitize(v) for v in obj]
        return obj

    OUT.write_text(json.dumps(sanitize(results), indent=1))
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
