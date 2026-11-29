"""Phase 2: why did the same nominal standing position give 0.66 dB (R001) vs 0.20 dB (trial)?

All from recording live-20261118-235845 (fixed-scale). Spans (verified in events.jsonl):
  REF30 276.57-306.71, REF10 473.15-483.20, CAL 783.07-813.27 (all empty room)
  CLEAR 841.55-856.55 (trial interval 1, empty)
  R001 standing 511.62-537.62 (S1 midpoint, dataset capture)
  OBJECTS 901.51-916.51 (trial interval 2, same nominal position)

Analyses:
  A. Adjacent-control contrasts: R001 vs its reference-adjacent span;
     OBJECTS vs CLEAR. Noncontemporaneous controls cannot isolate the person.
  B. Temporal evolution inside each standing span (thirds): settling/motion (H1) vs stable shift.
  C. Drift alignment (H2): correlation of each person profile with the empty-room drift vector.
  D. Per-subcarrier noise exceedance: how many subcarriers rise above reference noise in each case.
  E. Profile stability diagnostics: split-half correlation, top-5 energy concentration,
     per-subcarrier temporal MAD (does the response rest on a few unstable subcarriers?).
Output: experiments/phase2-20261119/outputs/q2_standing.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_packets
from csi_metrics import compare, decibels, reference_from, median

REC = ROOT / 'recordings/live-20261118-235845'
OUT = ROOT / 'experiments/phase2-20261119/outputs/q2_standing.json'

REF30 = (276.5738235419849, 306.71124858397525)
REF10 = (473.1511626249412, 483.19892312493175)
CAL = (783.07, 813.27)
CLEAR = (841.5540947089903, 856.5540947089903)
R001 = (511.6152374589583, 537.6152374589583)
OBJECTS = (901.5123392919777, 916.5123392919777)


def span_ref(packets, span):
    inside = [p for p in packets if span[0] <= p['t'] < span[1]]
    ref, noise, limit = reference_from([p['spectrum'] for p in inside])
    return np.array(ref), noise, limit, len(inside)


def residual_matrix(packets, span, reference_db):
    inside = [p for p in packets if span[0] <= p['t'] < span[1]]
    comps = [compare(p['spectrum'], reference_db) for p in inside]
    return (np.array([c['residual_db'] for c in comps]),
            np.array([c['shape_db'] for c in comps]),
            np.array([p['rssi'] for p in inside]))


def profile_stats(residuals):
    profile = np.median(residuals, axis=0)
    mad = np.median(np.abs(residuals - profile), axis=0)
    return profile, mad


def corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def split_half_corr(residuals):
    half = len(residuals) // 2
    p1, _ = profile_stats(residuals[:half])
    p2, _ = profile_stats(residuals[half:])
    return corr(p1, p2)


def diagnostics(residuals):
    profile, mad = profile_stats(residuals)
    energy = np.sort(np.abs(profile))[::-1]
    return {
        'rms_db': float(np.sqrt((profile ** 2).mean())),
        'top5_energy_fraction': float((energy[:5] ** 2).sum() / max((energy ** 2).sum(), 1e-12)),
        'split_half_correlation': split_half_corr(residuals),
        'temporal_mad_median_db': float(np.median(mad)),
        'temporal_mad_max_db': float(mad.max()),
        'unstable_subcarriers': [int(k) for k in np.argsort(mad)[::-1][:5]],
        'strongest_subcarriers': [int(k) for k in np.argsort(np.abs(profile))[::-1][:5]],
    }


def main():
    packets = load_packets(REC, until_t=918)
    ref10_vec, ref10_noise, ref10_limit, _ = span_ref(packets, REF10)
    cal_vec, cal_noise, cal_limit, _ = span_ref(packets, CAL)
    ref30_vec, _, _, _ = span_ref(packets, REF30)

    # Empty-room drift vectors (median per-subcarrier change between references).
    drift_early = ref10_vec - ref30_vec      # ~2.8 min apart
    drift_late = cal_vec - ref10_vec         # ~5 min apart

    res_r001, shape_r001, rssi_r001 = residual_matrix(packets, R001, ref10_vec)
    res_r001_empty, shape_r001_empty, _ = residual_matrix(
        packets, (REF10[1], REF10[1] + 15), ref10_vec)
    res_obj, shape_obj, rssi_obj = residual_matrix(packets, OBJECTS, cal_vec)
    res_clear, shape_clear, _ = residual_matrix(packets, CLEAR, cal_vec)

    prof_r001, _ = profile_stats(res_r001)
    prof_r001_empty, _ = profile_stats(res_r001_empty)
    prof_obj, _ = profile_stats(res_obj)
    prof_clear, _ = profile_stats(res_clear)

    # A. Drift-controlled person profiles: subtract the matched empty profile.
    person_r001 = prof_r001 - prof_r001_empty
    person_obj = prof_obj - prof_clear
    results = {'A_drift_controlled': {
        'r001_person_profile_rms_db': float(np.sqrt((person_r001 ** 2).mean())),
        'objects_person_profile_rms_db': float(np.sqrt((person_obj ** 2).mean())),
        'r001_raw_profile_rms_db': float(np.sqrt((prof_r001 ** 2).mean())),
        'objects_raw_profile_rms_db': float(np.sqrt((prof_obj ** 2).mean())),
        'person_profiles_correlation': corr(person_r001, person_obj),
        'interpretation': 'Legacy person/drift-controlled keys denote subtraction of a '
                          'noncontemporaneous control, NOT causal isolation. Adjacent-span '
                          'occupancy is not independently verified; drift and transitions remain confounded.'}}

    # B. Temporal evolution in thirds (settling/motion vs stable shift).
    def thirds(res):
        n = len(res) // 3
        return [float(np.median(np.sqrt((np.median(res[i * n:(i + 1) * n], axis=0) ** 2).mean())))
                for i in range(3)]

    def thirds_shape(shapes):
        n = len(shapes) // 3
        return [float(np.median(shapes[i * n:(i + 1) * n])) for i in range(3)]

    results['B_temporal_evolution'] = {
        'r001_shape_db_thirds': thirds_shape(shape_r001),
        'objects_shape_db_thirds': thirds_shape(shape_obj),
        'clear_shape_db_thirds': thirds_shape(shape_clear),
        'r001_empty_shape_db_thirds': thirds_shape(shape_r001_empty),
        'interpretation': 'Third medians describe time variation only. R001 is not monotonically '
                          'rising in this summary; motion, drift and body effects cannot be separated.'}

    # C. Drift alignment of the raw and drift-controlled profiles.
    results['C_drift_alignment'] = {
        'r001_raw_vs_drift_early_r': corr(prof_r001, drift_early),
        'r001_raw_vs_drift_late_r': corr(prof_r001, drift_late),
        'r001_person_vs_drift_early_r': corr(person_r001, drift_early),
        'objects_raw_vs_drift_late_r': corr(prof_obj, drift_late),
        'objects_person_vs_drift_late_r': corr(person_obj, drift_late),
        'clear_vs_drift_late_r': corr(prof_clear, drift_late),
        'interpretation': 'High correlation flags a possible confound, not proof of a shared cause. '
                          'These residual-profile correlations use a different transform from p1c.'}

    # D. Noise exceedance per subcarrier (|profile| > 2x per-subcarrier temporal MAD).
    _, mad_r001_empty = profile_stats(res_r001_empty)
    _, mad_clear = profile_stats(res_clear)
    for name, person, mad in (('r001', person_r001, mad_r001_empty),
                              ('objects', person_obj, mad_clear)):
        exc = np.abs(person) > 2 * np.maximum(mad, 1e-9)
        results.setdefault('D_noise_exceedance', {})[name] = {
            'subcarriers_above_2x_empty_mad': int(exc.sum()),
            'person_rms_db': float(np.sqrt((person ** 2).mean()))}

    # E. Stability diagnostics for both standing spans.
    results['E_stability'] = {
        'r001': diagnostics(res_r001),
        'objects': diagnostics(res_obj),
        'clear_empty_control': diagnostics(res_clear),
        'r001_empty_control': diagnostics(res_r001_empty),
        'rssi': {'r001_median': float(median(rssi_r001)), 'objects_median': float(median(rssi_obj))}}

    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
