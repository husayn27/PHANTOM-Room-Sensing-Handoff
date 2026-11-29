"""Fixed-length window features for presence classification from HT-LTF CSI amplitudes.

Training, evaluation and live inference must all call window_features() so that a model
is never applied to features computed differently from the ones it was fitted on.

A packet is a dict with host time 't' (s), 'device_unwrapped_us', 'id', 'rssi' and
'spectrum' (56 HT-LTF amplitudes from csi_metrics.spectrum).
"""
import math

import numpy as np

from csi_metrics import compare, median, reference_from
from csi_baseline import assess_baseline, robust_stats
from csi_packet import packet_error

FEATURE_VERSION = 3
WINDOW_CHOICES = (2.0, 4.0, 8.0, 12.0)
NOMINAL_RATE_HZ = 5.0
WINDOW_S = 4.0
MIN_PACKET_FRACTION = 0.75
MAX_GAP_S = 1.0
MIN_REFERENCE_PACKETS = 30
# At 5 packets/s the Nyquist limit is 2.5 Hz. Body motion at walking speed produces
# Doppler components far above that, so these bands measure aliased motion energy,
# not true motion frequencies.
FFT_BANDS_HZ = ((0.2, 0.6), (0.6, 1.4), (1.4, 2.6))
REFERENCE_BANDS = 7

WITHIN_FEATURES = (
    'tstd_mean_db', 'tstd_median_db', 'tstd_p90_db', 'tstd_max_db', 'trange_mean_db',
    'lin_cv_mean', 'common_std_db', 'shape_tstd_mean_db', 'step_abs_mean_db',
    'adj_diff_tstd_mean_db', 'adj_diff_tstd_max_db', 'adj_diff_abs_mean_db',
    'pc1_ratio', 'pc1_std_db', 'rssi_std_db', 'rssi_range_db',
    'fft_log_power', 'fft_centroid_hz',
    *(f'fft_band{i}_frac' for i in range(len(FFT_BANDS_HZ))),
    *(f'fft_pc1_band{i}_frac' for i in range(len(FFT_BANDS_HZ))),
)
REFERENCE_FEATURES = (
    'ref_level_db', 'ref_shape_median_db', 'ref_shape_max_db', 'ref_shape_over_limit',
    'ref_changed_fraction', 'ref_rssi_delta_db', 'ref_band_abs_mean_db',
    *(f'ref_band{i}_db' for i in range(REFERENCE_BANDS)),
)
FEATURE_SETS = {'within': WITHIN_FEATURES, 'within+reference': WITHIN_FEATURES + REFERENCE_FEATURES}
MOTION_FEATURES = ('rolling_std_mean_db', 'rolling_std_p90_db', 'derivative_rms_db_s',
                   'derivative_p90_db_s', 'acceleration_rms_db_s2', 'shape_derivative_rms_db_s',
                   'fft_energy_per_sample', 'fft_peak_hz', 'fft_entropy',
                   'autocorr_lag1', 'autocorr_lag2', 'autocorr_lag5')
FEATURE_SETS.update({'enhanced': WITHIN_FEATURES + MOTION_FEATURES,
                     'enhanced+reference': WITHIN_FEATURES + MOTION_FEATURES + REFERENCE_FEATURES})
# Spatial/persistence features (v3 additive, measured in experiments/overnight-20261119):
# Spatial structure and persistence are candidates, not unique signatures of a person.
SPATIAL_FEATURES = ('top5_abs_delta_db', 'top10_abs_delta_db', 'max_abs_delta_db',
                    'profile_selectivity_db', 'profile_smoothness_db',
                    'tdiff_median_db', 'tdiff_p90_db', 'mad_tstd_median_db',
                    'longest_exceed_run_s', 'score_autocorr1', 'score_iqr_db')
FEATURE_SETS['enhanced+spatial+reference'] = (WITHIN_FEATURES + MOTION_FEATURES
                                              + REFERENCE_FEATURES + SPATIAL_FEATURES)


def baseline_subset(packets, duration_s):
    if duration_s not in (10, 30):
        raise ValueError('Baseline duration must be 10 or 30')
    if not packets or packets[-1]['t'] - packets[0]['t'] < duration_s - .25:
        raise ValueError(f'A recorded {duration_s}-second empty-room reference is required')
    return [p for p in packets if p['t'] <= packets[0]['t'] + duration_s + 1e-9]


def build_reference(packets, duration_s=None):
    """Empty-room reference from packets recorded before any labeled interval."""
    if any(not isinstance(p, dict) or packet_error(dict(p, channel=p.get('channel', 11))) for p in packets):
        raise ValueError('Malformed reference packets')
    if duration_s is not None:
        packets = baseline_subset(packets, duration_s)
        quality = assess_baseline(packets, duration_s)
        if not quality['accepted']:
            raise ValueError('Baseline rejected: ' + '; '.join(quality['reasons']))
    else:
        quality = None  # Legacy recordings retain their original reference protocol.
    if len(packets) < MIN_REFERENCE_PACKETS:
        raise ValueError(f'Reference needs at least {MIN_REFERENCE_PACKETS} packets, got {len(packets)}')
    if len({p.get('channel') for p in packets}) > 1 or any(
            b['id'] <= a['id'] or not 0 < b['t'] - a['t'] <= 2
            or not 0 < b['device_unwrapped_us'] - a['device_unwrapped_us'] <= 2000000
            for a, b in zip(packets, packets[1:])):
        raise ValueError('Reference contains a channel change, clock reset or stream gap')
    reference, noise, limit = reference_from([p['spectrum'] for p in packets])
    return {'reference_db': reference, 'noise_db': noise, 'limit_db': limit,
            'robust': robust_stats([p['spectrum'] for p in packets]), 'quality': quality,
            'duration_s': duration_s,
            'rssi_dbm': median([p['rssi'] for p in packets]), 'packets': len(packets),
            'start_t': packets[0]['t'], 'end_t': packets[-1]['t']}


def select(packets, start, end):
    return [p for p in packets if start <= p['t'] < end]


def window_quality(packets, start, end):
    """Explicit missing-data accounting. Invalid windows must be reported, never guessed."""
    if not math.isfinite(end - start) or end <= start:
        raise ValueError('Window duration must be positive and finite')
    expected = (end - start) * NOMINAL_RATE_HZ
    required = math.ceil(MIN_PACKET_FRACTION * expected)
    quality = {'packets': len(packets), 'expected_packets': expected, 'required_packets': required,
               'missing_fraction': max(0.0, 1 - len(packets) / expected), 'counter_gaps': 0,
               'counter_resets': 0, 'max_gap_s': end - start, 'reasons': []}
    if any(not isinstance(p, dict) or packet_error(dict(p, channel=p.get('channel', 11))) for p in packets):
        return {**quality, 'valid': False, 'reasons': ['malformed packet fields']}
    if packets:
        gaps = [packets[0]['t'] - start, end - packets[-1]['t']]
        for a, b in zip(packets, packets[1:]):
            device_dt = (b['device_unwrapped_us'] - a['device_unwrapped_us']) / 1e6
            host_dt = b['t'] - a['t']
            gaps.append(host_dt)
            if b['id'] <= a['id'] or device_dt <= 0 or host_dt <= 0:
                quality['counter_resets'] += 1
            else:
                quality['counter_gaps'] += b['id'] - a['id'] - 1
                gaps.append(device_dt)
        quality['max_gap_s'] = max(gaps)
    if len({p.get('channel') for p in packets}) > 1:
        quality['reasons'].append('channel changed inside window')
    if any(len(p['spectrum']) != 56 or not np.isfinite(p['spectrum']).all()
           or not math.isfinite(p['rssi']) for p in packets):
        quality['reasons'].append('invalid amplitudes or RSSI')
    if len(packets) < required:
        quality['reasons'].append(f'{len(packets)} of {required} required packets')
    if quality['max_gap_s'] > MAX_GAP_S:
        quality['reasons'].append(f'gap {quality["max_gap_s"]:.2f} s exceeds {MAX_GAP_S} s')
    if quality['counter_resets']:
        quality['reasons'].append('device counter or clock restarted inside window')
    quality['valid'] = not quality['reasons']
    return quality


def _uniform_series(packets, start, end, values):
    """Resample onto the nominal packet grid using device time; returns series and interpolated fraction."""
    count = int(round((end - start) * NOMINAL_RATE_HZ))
    t0 = packets[0]['t']
    device = np.array([(p['device_unwrapped_us'] - packets[0]['device_unwrapped_us']) / 1e6 for p in packets])
    grid = (start - t0) + (np.arange(count) + 0.5) / NOMINAL_RATE_HZ
    nearest = np.min(np.abs(grid[:, None] - device[None, :]), axis=1)
    interpolated = float(np.mean(nearest > 0.5 / NOMINAL_RATE_HZ))
    series = np.column_stack([np.interp(grid, device, values[:, k]) for k in range(values.shape[1])])
    return series, interpolated


def _band_fractions(series):
    centered = series - series.mean(axis=0)
    n = centered.shape[0]
    x = np.arange(n) - (n - 1) / 2
    slope = (x[:, None] * centered).sum(axis=0) / (x * x).sum()
    detrended = centered - x[:, None] * slope
    power = np.abs(np.fft.rfft(detrended * np.hanning(n)[:, None], axis=0)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / NOMINAL_RATE_HZ)
    power, freqs = power[1:], freqs[1:]
    total = power.sum(axis=0) + 1e-12
    fractions = [float(np.mean(power[(freqs >= lo) & (freqs < hi)].sum(axis=0) / total)) for lo, hi in FFT_BANDS_HZ]
    centroid = float(np.mean((freqs[:, None] * power).sum(axis=0) / total))
    return fractions, centroid, float(np.log10(np.mean(power) + 1e-12))


def within_features(packets, start, end):
    amps = np.array([p['spectrum'] for p in packets], dtype=float)
    db = 20 * np.log10(np.maximum(1.0, amps))
    common = np.median(db, axis=1)
    shape = db - common[:, None]
    tstd = db.std(axis=0)
    adjacent = np.diff(db, axis=1)
    centered = db - db.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    variance = singular ** 2
    uniform, interpolated = _uniform_series(packets, start, end, db)
    _, _, vt = np.linalg.svd(uniform - uniform.mean(axis=0), full_matrices=False)
    pc1 = (uniform - uniform.mean(axis=0)) @ vt[0]
    fractions, centroid, log_power = _band_fractions(uniform)
    pc1_fractions, _, _ = _band_fractions(pc1[:, None])
    rssi = np.array([p['rssi'] for p in packets], dtype=float)
    values = {
        'tstd_mean_db': tstd.mean(), 'tstd_median_db': np.median(tstd), 'tstd_p90_db': np.percentile(tstd, 90),
        'tstd_max_db': tstd.max(),
        'trange_mean_db': (np.percentile(db, 90, axis=0) - np.percentile(db, 10, axis=0)).mean(),
        'lin_cv_mean': (amps.std(axis=0) / np.maximum(1.0, amps.mean(axis=0))).mean(),
        'common_std_db': common.std(), 'shape_tstd_mean_db': shape.std(axis=0).mean(),
        'step_abs_mean_db': np.abs(np.diff(uniform, axis=0)).mean(),
        'adj_diff_tstd_mean_db': adjacent.std(axis=0).mean(), 'adj_diff_tstd_max_db': adjacent.std(axis=0).max(),
        'adj_diff_abs_mean_db': np.abs(adjacent).mean(),
        'pc1_ratio': variance[0] / max(variance.sum(), 1e-12), 'pc1_std_db': math.sqrt(variance[0] / len(packets)),
        'rssi_std_db': rssi.std(), 'rssi_range_db': rssi.max() - rssi.min(),
        'fft_log_power': log_power, 'fft_centroid_hz': centroid,
    }
    for i, value in enumerate(fractions):
        values[f'fft_band{i}_frac'] = value
    for i, value in enumerate(pc1_fractions):
        values[f'fft_pc1_band{i}_frac'] = value
    return {k: float(v) for k, v in values.items()}, interpolated


def trailing_median_scores(packets, reference_db):
    """The monitor's one-second median pattern change, restricted to packets inside the window."""
    shapes = [compare(p['spectrum'], reference_db)['shape_db'] for p in packets]
    times = [p['t'] for p in packets]
    return [median([s for t, s in zip(times, shapes) if now - 1 <= t <= now]) for now in times]


def reference_features(packets, reference):
    comparisons = [compare(p['spectrum'], reference['reference_db']) for p in packets]
    shapes = np.array([c['shape_db'] for c in comparisons])
    scores = trailing_median_scores(packets, reference['reference_db'])
    residual = np.median(np.array([c['residual_db'] for c in comparisons]), axis=0)
    bands = np.array_split(residual, REFERENCE_BANDS)
    values = {
        'ref_level_db': median([c['level_db'] for c in comparisons]),
        'ref_shape_median_db': float(np.median(shapes)), 'ref_shape_max_db': float(shapes.max()),
        'ref_shape_over_limit': float(np.median(shapes)) / reference['limit_db'],
        'ref_changed_fraction': float(np.mean([s > reference['limit_db'] for s in scores])),
        'ref_rssi_delta_db': float(np.mean([p['rssi'] for p in packets])) - reference['rssi_dbm'],
        'ref_band_abs_mean_db': float(np.abs(residual).mean()),
    }
    for i, band in enumerate(bands):
        values[f'ref_band{i}_db'] = float(band.mean())
    return values


def motion_features(packets, start, end):
    db = 20 * np.log10(np.maximum(1., [p['spectrum'] for p in packets]))
    uniform, _ = _uniform_series(packets, start, end, db)
    dt = 1 / NOMINAL_RATE_HZ
    derivative = np.diff(uniform, axis=0) / dt
    shape = uniform - np.median(uniform, axis=1)[:, None]
    rolling = np.array([uniform[i:i + 5].std(axis=0).mean() for i in range(len(uniform) - 4)])
    centered = uniform - uniform.mean(axis=0)
    power = np.mean(np.abs(np.fft.rfft(centered * np.hanning(len(uniform))[:, None], axis=0)) ** 2, axis=1)[1:]
    freqs = np.fft.rfftfreq(len(uniform), dt)[1:]
    total = float(power.sum())
    normalized = power / max(total, 1e-12)
    out = {'rolling_std_mean_db': rolling.mean(), 'rolling_std_p90_db': np.percentile(rolling, 90),
           'derivative_rms_db_s': np.sqrt(np.mean(derivative ** 2)),
           'derivative_p90_db_s': np.percentile(np.abs(derivative), 90),
           'acceleration_rms_db_s2': np.sqrt(np.mean((np.diff(derivative, axis=0) / dt) ** 2)),
           'shape_derivative_rms_db_s': np.sqrt(np.mean((np.diff(shape, axis=0) / dt) ** 2)),
           'fft_energy_per_sample': total / len(uniform) ** 2,
           'fft_peak_hz': freqs[np.argmax(power)] if total > 1e-12 else 0.,
           'fft_entropy': -np.sum(normalized * np.log2(np.maximum(normalized, 1e-12)))}
    for lag in (1, 2, 5):
        a, b = centered[:-lag], centered[lag:]
        denom = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
        out[f'autocorr_lag{lag}'] = np.mean(np.divide(np.sum(a * b, axis=0), denom,
                                                    out=np.zeros(56), where=denom > 1e-12))
    return {k: float(v) for k, v in out.items()}


def spatial_features(packets, start, end, reference):
    """Reference-relative spatial structure and temporal persistence of the per-second score.

    All values come from common-level-removed residuals, so common-mode gain artifacts
    (see experiments/overnight-20261119) cannot move them. Seconds with fewer than three
    packets are skipped, never interpolated.
    """
    inside = select(packets, start, end)
    comparisons = [compare(p['spectrum'], reference['reference_db']) for p in inside]
    residuals = np.array([c['residual_db'] for c in comparisons])
    profile = np.median(residuals, axis=0)
    strongest = np.sort(np.abs(profile))[::-1]
    tdiff = np.abs(np.diff(residuals, axis=0))
    mad = np.median(np.abs(residuals - profile), axis=0)
    seconds = {}
    for p, c in zip(inside, comparisons):
        seconds.setdefault(int(p['t'] - start), []).append(c['shape_db'])
    scores = np.array([np.median(v) for _, v in sorted(seconds.items()) if len(v) >= 3])
    longest = current = 0
    for flag in scores > reference['limit_db']:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return {
        'top5_abs_delta_db': float(strongest[:5].mean()),
        'top10_abs_delta_db': float(strongest[:10].mean()),
        'max_abs_delta_db': float(strongest[0]),
        'profile_selectivity_db': float(profile.std()),
        'profile_smoothness_db': float(np.abs(np.diff(profile)).mean()),
        'tdiff_median_db': float(np.median(tdiff)) if len(tdiff) else 0.0,
        'tdiff_p90_db': float(np.percentile(tdiff, 90)) if len(tdiff) else 0.0,
        'mad_tstd_median_db': float(np.median(mad)),
        'longest_exceed_run_s': float(longest),
        'score_autocorr1': float(np.corrcoef(scores[:-1], scores[1:])[0, 1])
        if len(scores) > 3 and scores[:-1].std() > 1e-12 and scores[1:].std() > 1e-12 else 0.0,
        'score_iqr_db': float(np.percentile(scores, 75) - np.percentile(scores, 25)) if len(scores) else 0.0,
    }


def window_features(packets, start, end, reference=None, enhanced=False, spatial=False):
    """Returns (quality, features). features is None when the window is invalid."""
    if spatial and reference is None:
        raise ValueError('Spatial features require a reference')
    inside = select(packets, start, end)
    quality = window_quality(inside, start, end)
    if not quality['valid']:
        return quality, None
    features, interpolated = within_features(inside, start, end)
    if enhanced:
        features.update(motion_features(inside, start, end))
    quality['interpolated_fraction'] = interpolated
    if reference is not None:
        features.update(reference_features(inside, reference))
    if spatial:
        features.update(spatial_features(inside, start, end, reference))
    return quality, features


def threshold_baseline(packets, start, end, reference):
    """Existing monitor rule over a window: PERSON when most one-second medians exceed the reference threshold."""
    inside = select(packets, start, end)
    scores = trailing_median_scores(inside, reference['reference_db'])
    fraction = float(np.mean([s > reference['limit_db'] for s in scores]))
    return ('PERSON' if fraction >= 0.5 else 'EMPTY'), fraction


def vector(features, names):
    return [features[name] for name in names]
