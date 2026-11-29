"""Phase 3: 10 s vs 30 s empty-room references, false alarms, drift handling.

Uses (a) the 15 paired 30 s references of the original cohort S01 (auto-scale
firmware, within-cohort only) and (b) the three verified empty-room references
of the fixed-scale evening. Never changes csi_baseline; analysis only.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_collect import usable
from csi_dataset import PacketCache, load_sessions, recording_reference
from csi_features import baseline_subset, build_reference, select, trailing_median_scores
from csi_metrics import compare, reference_from, median

OUT = ROOT / 'experiments/overnight-20261119/outputs/p3_baselines.json'
DATASET = ROOT / 'datasets/presence'
FIXED_REC = ROOT / 'recordings/live-20261118-235845'


def per_second_exceed_fraction(packets, reference, start, end):
    scores = trailing_median_scores(select(packets, start, end), reference['reference_db'])
    return (float(np.mean([s > reference['limit_db'] for s in scores])) if scores else None,
            float(median(scores)) if scores else None)


def ref_summary(reference):
    return {'noise_db': reference['noise_db'], 'limit_db': reference['limit_db'],
            'mad_median_db': float(np.median(reference['robust']['mad_db'])),
            'iqr_median_db': float(np.median(reference['robust']['iqr_db']))}


def main():
    sessions = load_sessions(DATASET)
    cache = PacketCache(ROOT)
    records = [r for r in sessions['S01']['recordings'] if usable(r)]
    for r in records:
        cache.require(r['recording_dir'], r['usable_end_t'])

    paired, cross_fa = [], []
    empty_records = [r for r in records if r['label'] == 'EMPTY']
    for r in records:
        packets = cache.get(r['recording_dir'])
        span = (r['reference']['start_t'], r['reference']['end_t'])
        inside = select(packets, *span)
        ref30 = build_reference(inside, duration_s=30)
        ref10 = build_reference(baseline_subset(inside, 10), duration_s=10)
        diff = np.abs(np.array(ref30['reference_db']) - np.array(ref10['reference_db']))
        paired.append({'recording_id': r['recording_id'], 'label': r['label'],
                       'ref10': ref_summary(ref10), 'ref30': ref_summary(ref30),
                       'vector_diff_median_db': float(np.median(diff)), 'vector_diff_max_db': float(diff.max())})
        # Within-own-capture false-alarm rate (fresh reference, same room minutes)
        fa10, _ = per_second_exceed_fraction(packets, ref10, r['usable_start_t'], r['usable_end_t'])
        fa30, _ = per_second_exceed_fraction(packets, ref30, r['usable_start_t'], r['usable_end_t'])
        cross_fa.append({'recording_id': r['recording_id'], 'label': r['label'],
                         'own_capture_fa10': fa10, 'own_capture_fa30': fa30})

    # Cross-recording: each EMPTY reference tested on every other EMPTY capture (stale by minutes).
    stale = []
    for ref_rec in empty_records:
        ref_packets = select(cache.get(ref_rec['recording_dir']),
                             ref_rec['reference']['start_t'], ref_rec['reference']['end_t'])
        ref30 = build_reference(ref_packets, duration_s=30)
        ref10 = build_reference(baseline_subset(ref_packets, 10), duration_s=10)
        for target in empty_records:
            if target is ref_rec:
                continue
            tp = cache.get(target['recording_dir'])
            fa30, _ = per_second_exceed_fraction(tp, ref30, target['usable_start_t'], target['usable_end_t'])
            fa10, _ = per_second_exceed_fraction(tp, ref10, target['usable_start_t'], target['usable_end_t'])
            stale.append({'reference': ref_rec['recording_id'], 'target': target['recording_id'],
                          'fa30': fa30, 'fa10': fa10,
                          'age_s': target['usable_start_t'] - ref_rec['reference']['end_t']})

    # Intra-reference drift: thirds of each 30 s reference.
    intra = []
    for r in records:
        packets = select(cache.get(r['recording_dir']), r['reference']['start_t'], r['reference']['end_t'])
        third = len(packets) // 3
        first = np.median([p['spectrum'] for p in packets[:third]], axis=0)
        last = np.median([p['spectrum'] for p in packets[-third:]], axis=0)
        diff = np.abs(20 * np.log10(np.maximum(1., last)) - 20 * np.log10(np.maximum(1., first)))
        intra.append(float(np.median(diff)))

    # Fixed-scale evening: three verified empty references and drift extrapolation.
    from csi_dataset import load_packets
    fp = load_packets(FIXED_REC, until_t=918)
    spans = {'ref30_0003': (276.5738235419849, 306.71124858397525),
             'ref10_0006': (473.1511626249412, 483.19892312493175),
             'cal30_0013': (783.07, 813.27)}
    refs = {}
    for name, span in spans.items():
        inside = select(fp, *span)
        vec, noise, limit = reference_from([p['spectrum'] for p in inside])
        refs[name] = {'t_mid': (span[0] + span[1]) / 2, 'vec': np.array(vec), 'noise': noise,
                      'limit': limit, 'packets': len(inside)}
    a, b, c = refs['ref30_0003'], refs['ref10_0006'], refs['cal30_0013']
    rate = (b['vec'] - a['vec']) / (b['t_mid'] - a['t_mid'])
    extrap = b['vec'] + rate * (c['t_mid'] - b['t_mid'])
    drift_test = {
        'stale_ref10_error_median_db': float(np.median(np.abs(c['vec'] - b['vec']))),
        'stale_ref30_error_median_db': float(np.median(np.abs(c['vec'] - a['vec']))),
        'linear_extrapolation_error_median_db': float(np.median(np.abs(c['vec'] - extrap))),
        'note': 'Three references, one evening; hypothesis-level evidence only.',
    }
    fixed_summaries = {k: {'noise_db': v['noise'], 'limit_db': v['limit'], 'packets': v['packets']}
                       for k, v in refs.items()}
    # Verified empty span 815-880 false alarm vs each fixed-scale reference.
    empty_scores = {}
    for name, v in refs.items():
        reference = {'reference_db': v['vec'].tolist(), 'limit_db': v['limit']}
        fa, med = per_second_exceed_fraction(fp, reference, 815, 880)
        empty_scores[name] = {'empty_815_880_fa': fa, 'empty_815_880_median_score_db': med,
                              'reference_age_s': 847.5 - v['t_mid']}

    result = {
        'original_cohort_s01': {
            'paired_10v30': paired,
            'own_capture_false_alarm': cross_fa,
            'stale_cross_empty_false_alarm': stale,
            'intra_reference_drift_median_db_thirds': intra,
            'summary': {
                'noise10_median': float(np.median([p['ref10']['noise_db'] for p in paired])),
                'noise30_median': float(np.median([p['ref30']['noise_db'] for p in paired])),
                'limit10_median': float(np.median([p['ref10']['limit_db'] for p in paired])),
                'limit30_median': float(np.median([p['ref30']['limit_db'] for p in paired])),
                'stale_fa10_median': float(np.median([s['fa10'] for s in stale])),
                'stale_fa30_median': float(np.median([s['fa30'] for s in stale])),
                'own_empty_fa30_median': float(np.median([c['own_capture_fa30'] for c in cross_fa
                                                          if c['label'] == 'EMPTY'])),
                'intra_drift_median_db': float(np.median(intra)),
            },
        },
        'fixed_scale_evening': {'reference_summaries': fixed_summaries,
                                'drift_extrapolation_test': drift_test,
                                'empty_span_false_alarm': empty_scores},
    }
    OUT.write_text(json.dumps(result, indent=1, default=float))
    s = result['original_cohort_s01']['summary']
    print('=== original cohort S01 (auto-scale), 15 paired references ===')
    print(f"noise 10s vs 30s: {s['noise10_median']:.3f} vs {s['noise30_median']:.3f} dB")
    print(f"limit 10s vs 30s: {s['limit10_median']:.3f} vs {s['limit30_median']:.3f} dB")
    print(f"own-capture EMPTY false alarm (30s ref): {s['own_empty_fa30_median']:.3f}")
    print(f"stale cross-EMPTY false alarm 10s vs 30s: {s['stale_fa10_median']:.3f} vs {s['stale_fa30_median']:.3f}")
    print(f"intra-reference drift (thirds, 20 s apart): {s['intra_drift_median_db']:.3f} dB")
    print('\n=== fixed-scale evening ===')
    print(json.dumps(drift_test, indent=1))
    for name, v in empty_scores.items():
        print(f"{name}: age {v['reference_age_s']:.0f}s -> empty FA {v['empty_815_880_fa']:.3f} "
              f"(median score {v['empty_815_880_median_score_db']:.3f} dB)")
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
