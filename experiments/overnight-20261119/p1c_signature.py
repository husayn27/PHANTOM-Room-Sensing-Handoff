"""Phase 1c: is the weak trial-objects response the same spatial signature as R001 standing?

Computes per-subcarrier shape profiles (common level removed) for:
  standing  = R001 usable span vs its 10 s reference
  objects   = trial objects interval vs manual calibration reference
  clear     = trial clear interval vs manual calibration reference
  inroom    = t 484-494 (person at computer, off link line) vs 10 s reference
Correlates the profiles. A high standing-objects correlation means both are the
same body-shadow pattern at different strengths; a near-zero clear correlation
means empty-room drift is unstructured by comparison.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_packets
from csi_metrics import reference_from, decibels

REC = ROOT / 'recordings/live-20261118-235845'
OUT = ROOT / 'experiments/overnight-20261119/outputs/p1c_signature.json'
REF10 = (473.1511626249412, 483.19892312493175)
CAL = (783.07, 813.27)


def profile(packets, span, reference):
    db = np.array([decibels(p['spectrum']) for p in packets if span[0] <= p['t'] < span[1]])
    delta = np.median(db, axis=0) - np.array(reference)
    return delta - np.median(delta)  # shape space: remove common level


def main():
    packets = load_packets(REC, until_t=918)
    ref10, _, _ = reference_from([p['spectrum'] for p in packets if REF10[0] <= p['t'] <= REF10[1]])
    cal, _, _ = reference_from([p['spectrum'] for p in packets if CAL[0] <= p['t'] <= CAL[1]])

    standing = profile(packets, (511.6152374589583, 537.6152374589583), ref10)
    objects = profile(packets, (901.5123392919777, 916.5123392919777), cal)
    clear = profile(packets, (841.5540947089903, 856.5540947089903), cal)
    inroom = profile(packets, (484.0, 494.0), ref10)

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def norm(a):
        return float(np.sqrt(np.sum(a ** 2)) / np.sqrt(56))  # rms per subcarrier

    result = {
        'rms_db': {'standing': norm(standing), 'objects': norm(objects),
                   'clear': norm(clear), 'inroom': norm(inroom)},
        'corr': {'standing_vs_objects': corr(standing, objects),
                 'standing_vs_clear': corr(standing, clear),
                 'standing_vs_inroom': corr(standing, inroom),
                 'objects_vs_inroom': corr(objects, inroom),
                 'clear_vs_inroom': corr(clear, inroom)},
        'standing_profile_db': standing.tolist(), 'objects_profile_db': objects.tolist(),
        'clear_profile_db': clear.tolist(), 'inroom_profile_db': inroom.tolist(),
    }
    print('RMS per-subcarrier shape delta (dB):')
    for k, v in result['rms_db'].items():
        print(f'  {k:9s} {v:.3f}')
    print('\nprofile correlations:')
    for k, v in result['corr'].items():
        print(f'  {k:22s} r = {v:+.3f}')
    OUT.write_text(json.dumps(result, indent=1))
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
