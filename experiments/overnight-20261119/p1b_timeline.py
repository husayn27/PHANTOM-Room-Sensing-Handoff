"""Phase 1b: per-second shape/level timeline around R001 and the trial.

The trial (00:16) saw almost no standing response while capture R001 (00:07)
showed a strong one. This script prints per-second shape_db/level_db timelines
for both spans plus the truly-empty pre-prep gap, to separate real presence
response from reference drift, contamination, or interval-boundary mistakes.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_packets
from csi_metrics import compare, reference_from, median

REC = ROOT / 'recordings/live-20261118-235845'
OUT = ROOT / 'experiments/overnight-20261119/outputs/p1b_timeline.json'

REF10 = (473.1511626249412, 483.19892312493175)
CAL = (783.07, 813.27)
R001_USABLE = (511.6152374589583, 537.6152374589583)
PREP_START = 494.6152374589583
CAPTURE_START = 509.6152374589583
TRIAL_CLEAR = (841.5540947089903, 856.5540947089903)
TRIAL_OBJECTS = (901.5123392919777, 916.5123392919777)


def per_second(packets, reference_db, t0, t1):
    rows = []
    for sec in range(int(t1 - t0)):
        comps = [compare(p['spectrum'], reference_db) for p in packets if t0 + sec <= p['t'] < t0 + sec + 1]
        if comps:
            rows.append({'t': t0 + sec, 'n': len(comps),
                         'shape_db': median([c['shape_db'] for c in comps]),
                         'level_db': median([c['level_db'] for c in comps])})
    return rows


def show(rows, markers, title):
    print(f'\n=== {title} ===')
    for row in rows:
        mark = ''.join(m for cond, m in markers if cond(row['t']))
        bar = '#' * int(min(row['shape_db'], 3) / 0.05)
        print(f"t={row['t']:7.0f} n={row['n']} shape={row['shape_db']:6.3f} level={row['level_db']:7.3f} {bar} {mark}")


def main():
    packets = load_packets(REC, until_t=918)
    ref10, noise10, limit10, _ = (lambda s: (*reference_from([p['spectrum'] for p in s]), len(s)))(
        [p for p in packets if REF10[0] <= p['t'] <= REF10[1]])
    cal, _, _, _ = (lambda s: (*reference_from([p['spectrum'] for p in s]), len(s)))(
        [p for p in packets if CAL[0] <= p['t'] <= CAL[1]])

    markers_r001 = [
        (lambda t: REF10[0] <= t < REF10[1], ' REF10'),
        (lambda t: abs(t - PREP_START) < 1, ' <- PREP START (user enters)'),
        (lambda t: PREP_START < t < CAPTURE_START, ' prep'),
        (lambda t: abs(t - CAPTURE_START) < 1, ' <- CAPTURE START'),
        (lambda t: R001_USABLE[0] <= t < R001_USABLE[1], ' USABLE(STANDING)'),
    ]
    rows = per_second(packets, ref10, 470, 545)
    show(rows, markers_r001, 'per-second shape vs 10 s reference, t 470-545 (R001 standing capture)')

    markers_trial = [
        (lambda t: TRIAL_CLEAR[0] <= t < TRIAL_CLEAR[1], ' TRIAL-CLEAR'),
        (lambda t: TRIAL_OBJECTS[0] <= t < TRIAL_OBJECTS[1], ' TRIAL-OBJECTS(standing)'),
        (lambda t: 893.5 <= t < 901.5, ' settle(user walks in)'),
    ]
    rows2 = per_second(packets, cal, 815, 920)
    show(rows2, markers_trial, 'per-second shape vs manual calibration, t 815-920 (trial)')

    # Quantitative: truly empty pre-prep span vs standing usable span, same reference.
    def shape_values(t0, t1, ref):
        return [compare(p['spectrum'], ref)['shape_db'] for p in packets if t0 <= p['t'] < t1]

    empty_gap = shape_values(484.0, PREP_START, ref10)       # room empty, user outside
    usable = shape_values(*R001_USABLE, ref10)
    prep = shape_values(PREP_START, CAPTURE_START, ref10)    # user walking to position
    summary = {
        'empty_484_494': {'n': len(empty_gap), 'median': float(np.median(empty_gap)),
                          'p90': float(np.percentile(empty_gap, 90))},
        'prep_walk_in': {'n': len(prep), 'median': float(np.median(prep)),
                         'p90': float(np.percentile(prep, 90))},
        'usable_standing': {'n': len(usable), 'median': float(np.median(usable)),
                            'p90': float(np.percentile(usable, 90))},
    }
    print('\n--- R001 span summary (shape_db per packet vs 10 s reference) ---')
    for k, v in summary.items():
        print(f"{k}: n={v['n']} median={v['median']:.3f} p90={v['p90']:.3f}")

    OUT.write_text(json.dumps({'r001_timeline': rows, 'trial_timeline': rows2, 'r001_summary': summary}, indent=1))
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
