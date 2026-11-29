"""Causal, read-only health diagnostics. Warnings are not occupancy or drift attribution."""
import math
import statistics

from csi_baseline import robust_stats
from csi_metrics import decibels, compare, reference_from
from csi_packet import packet_error

NORMALIZATION = 'reference_median_mad_v1'
MAD_FLOOR_DB = .05


def approved_baseline(packets, source, quality=None):
    """Snapshot a caller-approved reference. Never performs automatic recalibration."""
    if not packets or any(packet_error(p) for p in packets):
        raise ValueError('Invalid baseline packets')
    if len({p['channel'] for p in packets}) != 1 or any(
            b['t'] <= a['t'] or b['id'] <= a['id'] or b['device_unwrapped_us'] <= a['device_unwrapped_us']
            or b['t']-a['t'] > 1 for a, b in zip(packets, packets[1:])):
        raise ValueError('Discontinuous baseline')
    ref, noise, limit = reference_from([p['spectrum'] for p in packets])
    return {'reference_db': ref, 'robust': robust_stats([p['spectrum'] for p in packets]),
            'start_t': packets[0]['t'], 'end_t': packets[-1]['t'], 'channel': packets[0]['channel'],
            'source': source, 'quality': quality, 'noise_db': noise, 'limit_db': limit}


def normalized_spectrum(spectrum, baseline):
    """Fixed per-carrier median/MAD scale from the approved reference, never this window."""
    stats = baseline['robust']
    center, mad = stats['median_db'], stats['mad_db']
    if (len(spectrum) != 56 or len(center) != 56 or len(mad) != 56
            or any(not math.isfinite(v) for v in list(spectrum) + list(center) + list(mad))
            or any(v < 0 for v in mad)):
        raise ValueError('Invalid per-subcarrier normalization schema')
    return [(v-c)/max(MAD_FLOOR_DB, 1.4826*m) for v, c, m in zip(decibels(spectrum), center, mad)]


def assess_signal(packets, now, baseline=None, window_s=4., connected=True, expected_receiver=None):
    if not math.isfinite(now) or window_s <= 0:
        raise ValueError('Invalid health time/window')
    reasons, warnings, valid = [], [], []
    malformed = future = 0
    for p in packets:
        timestamp = p.get('t') if isinstance(p, dict) else None
        if isinstance(timestamp, (int, float)) and math.isfinite(timestamp) and timestamp < now-window_s:
            continue
        if packet_error(p):
            malformed += 1
        elif p['t'] >= now:
            future += 1
        elif now-window_s <= p['t']:
            valid.append(p)
    if malformed:
        reasons.append('malformed packets')
    if not connected:
        reasons.append('receiver disconnected')
    if expected_receiver and any(p.get('receiver_id', expected_receiver) != expected_receiver for p in valid):
        reasons.append('receiver identity changed')
    expected = window_s*5
    if len(valid) < math.ceil(.75*expected):
        reasons.append('excessive packet loss')
    gaps = [window_s] if not valid else [valid[0]['t']-(now-window_s), now-valid[-1]['t']]
    lost, resets = 0, 0
    for a, b in zip(valid, valid[1:]):
        host_dt, device_dt = b['t']-a['t'], (b['device_unwrapped_us']-a['device_unwrapped_us'])/1e6
        gaps.extend([host_dt, device_dt])
        if min(host_dt, device_dt) <= 0 or b['id'] <= a['id']:
            resets += 1
        else:
            lost += max(0, b['id']-a['id']-1)
    if resets:
        reasons.append('counter or timestamp reversal')
    if max(gaps) > 1:
        reasons.append('stream gap over 1 s')
    channels = {p['channel'] for p in valid}
    if len(channels) > 1 or (baseline and channels and channels != {baseline['channel']}):
        reasons.append('channel changed')
    age = now-baseline['end_t'] if baseline else None
    if baseline and baseline['end_t'] >= now-window_s:
        reasons.append('baseline overlaps current decision window')
    if age is not None and age > 300:
        warnings.append('baseline older than 300 s; request an operator-controlled empty reference')
    if lost:
        warnings.append('packet counter gaps')
    shift = level = z90 = variation = None
    if valid and not reasons:
        db = [decibels(p['spectrum']) for p in valid]
        levels = [statistics.median(row) for row in db]
        shape = [[v-level for v in row] for row, level in zip(db, levels)]
        variation = statistics.median(statistics.pstdev(col) for col in zip(*shape))
        if variation > 2:
            warnings.append('high channel variability; motion or receiver/environment instability unresolved')
        if baseline:
            comps = [compare(p['spectrum'], baseline['reference_db']) for p in valid]
            shift = statistics.median(c['shape_db'] for c in comps)
            level = statistics.median(c['level_db'] for c in comps)
            z = sorted(abs(v) for p in valid for v in normalized_spectrum(p['spectrum'], baseline))
            z90 = z[int(.9*(len(z)-1))]
            if shift > baseline['limit_db'] or abs(level) > 4:
                warnings.append('baseline-relative shift; occupancy, environmental drift and gain cannot be distinguished')
    return {'valid': not reasons, 'status': 'invalid' if reasons else 'warning' if warnings else 'ok',
            'reasons': list(dict.fromkeys(reasons)), 'warnings': warnings, 'packets': len(valid),
            'expected_packets': expected, 'missing_fraction': max(0., 1-len(valid)/expected),
            'counter_gaps': lost, 'counter_resets': resets, 'max_gap_s': max(gaps),
            'malformed_packets': malformed, 'future_packets_ignored': future, 'connected': connected,
            'baseline_status': 'missing' if baseline is None else 'approved_snapshot',
            'baseline_age_s': age, 'shape_shift_db': shift, 'common_shift_db': level,
            'shape_variability_db': variation, 'normalized_abs_p90': z90,
            'normalization': NORMALIZATION, 'automatic_recalibration': False}
