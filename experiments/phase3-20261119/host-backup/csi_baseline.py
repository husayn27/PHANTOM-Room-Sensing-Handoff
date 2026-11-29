"""Fixed, predeclared baseline quality rules. Cannot certify that a stationary person is absent."""
import math
import statistics

BASELINE_DURATIONS = (10, 30)
QUALITY_VERSION = 1


def quantile(values, fraction):
    ordered = sorted(values)
    p = (len(ordered) - 1) * fraction
    lo = int(p)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (p - lo)


def robust_stats(spectra):
    db = [[20 * math.log10(max(1., a)) for a in row] for row in spectra]
    med = [statistics.median(c) for c in zip(*db)]
    mad = [statistics.median(abs(a - m) for a in c) for c, m in zip(zip(*db), med)]
    iqr = [quantile(c, .75) - quantile(c, .25) for c in zip(*db)]
    return {'median_db': med, 'mad_db': mad, 'iqr_db': iqr}


def assess_baseline(points, duration_s):
    if duration_s not in BASELINE_DURATIONS:
        raise ValueError('Baseline duration must be 10 or 30 seconds')
    reasons = []
    result = {'quality_version': QUALITY_VERSION, 'duration_s': duration_s, 'packets': len(points),
              'expected_packets': int(duration_s * 5), 'reasons': reasons}
    if not points:
        return {**result, 'accepted': False, 'reasons': ['No baseline packets']}
    db = [[20 * math.log10(max(1., a)) for a in p['spectrum']] for p in points]
    levels = [statistics.median(r) for r in db]
    shapes = [[a - level for a in r] for r, level in zip(db, levels)]
    variation = statistics.median(statistics.pstdev(c) for c in zip(*shapes))
    steps = [math.sqrt(statistics.mean((y - x) ** 2 for x, y in zip(a, b))) for a, b in zip(shapes, shapes[1:])]
    level_steps = [abs(b - a) for a, b in zip(levels, levels[1:])]
    gaps = [b['t'] - a['t'] for a, b in zip(points, points[1:])]
    span = points[-1]['t'] - points[0]['t']
    # One sample period of endpoint tolerance, never accept a short dense burst.
    if span < duration_s - .25 or len(points) < math.ceil(.8 * duration_s * 5):
        reasons.append('Excessive packet loss or incomplete baseline duration')
    if gaps and (min(gaps) <= 0 or max(gaps) > 1):
        reasons.append('Baseline time reversal or gap over 1 s')
    if len({p.get('channel') for p in points}) > 1:
        reasons.append('Channel changed during baseline')
    if any(b.get('id', 1) <= a.get('id', 0) for a, b in zip(points, points[1:]) if 'id' in a and 'id' in b):
        reasons.append('Packet counter restarted')
    p90_step = quantile(steps, .9) if steps else 0.
    p90_level = quantile(level_steps, .9) if level_steps else 0.
    # These gates are signal-contamination heuristics, not validated human-motion classifiers.
    if variation > 2.0 or p90_step > 2.0 or p90_level > 4.0 or max(steps, default=0.) > 6.0:
        reasons.append('Likely motion or unstable channel during baseline')
    width = min(10, len(shapes) // 2)
    early = [statistics.median(c) for c in zip(*shapes[:width])]
    late = [statistics.median(c) for c in zip(*shapes[-width:])]
    drift = math.sqrt(statistics.mean((b - a) ** 2 for a, b in zip(early, late)))
    level_drift = abs(statistics.median(levels[-width:]) - statistics.median(levels[:width]))
    if drift > 2.0 or level_drift > 6.0:
        reasons.append('Excessive within-baseline drift')
    result.update(accepted=not reasons, shape_temporal_std_db=variation, step_p90_db=p90_step,
                  max_shape_step_db=max(steps, default=0.),
                  level_step_p90_db=p90_level, shape_drift_db=drift, level_drift_db=level_drift,
                  max_gap_s=max(gaps, default=duration_s), robust=robust_stats([p['spectrum'] for p in points]))
    return result
