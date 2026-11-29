"""Profile-stability diagnostics for reference-relative CSI responses.

A static-person response is only trustworthy if it is (a) temporally stable,
(b) not concentrated in a few unstable subcarriers, and (c) not aligned with the
measured empty-room drift mode. These diagnostics quantify that from raw packets.
Read-only: never modifies recordings, references, or features.
"""
import numpy as np

from csi_features import select
from csi_metrics import compare

BAND_EDGE_START = 48  # subcarriers 48..55 (of 0..55) sit at the band edge


def residual_profile(packets, start, end, reference):
    """Median common-level-removed profile and per-subcarrier temporal MAD."""
    inside = select(packets, start, end)
    if not inside:
        raise ValueError('No packets in the requested interval')
    residuals = np.array([compare(p['spectrum'], reference['reference_db'])['residual_db']
                          for p in inside])
    profile = np.median(residuals, axis=0)
    mad = np.median(np.abs(residuals - profile), axis=0)
    return profile, mad, len(inside)


def _corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def split_half_correlation(packets, start, end, reference):
    """Correlation between first-half and second-half profiles; 1.0 = temporally stable."""
    inside = select(packets, start, end)
    mid = start + (end - start) / 2
    half = [p['t'] for p in inside]
    first = [p for p in inside if p['t'] < mid]
    second = [p for p in inside if p['t'] >= mid]
    if len(first) < 3 or len(second) < 3:
        return None
    r1 = np.array([compare(p['spectrum'], reference['reference_db'])['residual_db'] for p in first])
    r2 = np.array([compare(p['spectrum'], reference['reference_db'])['residual_db'] for p in second])
    return _corr(np.median(r1, axis=0), np.median(r2, axis=0))


def profile_diagnostics(packets, start, end, reference, drift_vector=None):
    """Summarize whether the interval's steady profile is stable and trustworthy.

    Returns dict with:
      rms_db: overall profile magnitude (common level removed),
      top5_energy_fraction: share of squared profile energy in the strongest 5 subcarriers,
      band_edge_energy_fraction: share in subcarriers 48..55 (most drift/AGC-sensitive),
      split_half_correlation: temporal stability (None if too few packets),
      temporal_mad_median_db / temporal_mad_max_db: per-subcarrier instability,
      unstable_subcarriers / strongest_subcarriers: index lists (worst/strongest 5),
      overlap_strong_unstable: count of subcarriers in both lists (red flag if high),
      drift_alignment_r: correlation with a supplied drift vector, else None,
      flags: human-readable warnings.
    """
    profile, mad, packets_used = residual_profile(packets, start, end, reference)
    energy = profile ** 2
    total = max(energy.sum(), 1e-12)
    order = np.argsort(np.abs(profile))[::-1]
    strongest = [int(k) for k in order[:5]]
    unstable = [int(k) for k in np.argsort(mad)[::-1][:5]]
    flags = []
    top5 = float(energy[order[:5]].sum() / total)
    band = float(energy[BAND_EDGE_START:].sum() / total)
    overlap = len(set(strongest) & set(unstable))
    shc = split_half_correlation(packets, start, end, reference)
    if overlap >= 3:
        flags.append('strongest subcarriers are also the most unstable')
    if band > 0.5:
        flags.append('response concentrated in band-edge subcarriers (drift/AGC-prone)')
    if shc is not None and shc < 0.5:
        flags.append('profile not temporally stable within the interval')
    drift_r = _corr(profile, np.asarray(drift_vector)) if drift_vector is not None else None
    if drift_r is not None and abs(drift_r) > 0.8:
        flags.append('profile aligned with empty-room drift mode')
    return {
        'packets': packets_used,
        'rms_db': float(np.sqrt(energy.mean())),
        'top5_energy_fraction': top5,
        'band_edge_energy_fraction': band,
        'split_half_correlation': shc,
        'temporal_mad_median_db': float(np.median(mad)),
        'temporal_mad_max_db': float(mad.max()),
        'unstable_subcarriers': unstable,
        'strongest_subcarriers': strongest,
        'overlap_strong_unstable': overlap,
        'drift_alignment_r': drift_r,
        'flags': flags,
    }
