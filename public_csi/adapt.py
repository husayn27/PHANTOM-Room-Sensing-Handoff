"""Fine-tune on eligible PHANTOM training trials when the classroom export is available."""
import argparse
import json
from pathlib import Path
import numpy as np
from train import fit, windows, LABELS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset', type=Path, help='Directory containing dataset.npz and dataset-meta.json')
    cli.add_argument('--init', type=Path, required=True, help='BUET model .npz')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    doc = json.loads((args.dataset/'dataset-meta.json').read_text())
    if doc['schema'] != 'phantom-classroom-dataset-v1':
        raise ValueError('Expected a PHANTOM classroom export')
    rows = []
    with np.load(args.dataset/'dataset.npz', allow_pickle=False) as data:
        for t in doc['trials']:
            if t['split'] != 'train' or t['verdict'] != 'valid' or t['status'] != 'done':
                continue
            label = None
            if t['occupant_count'] == 0 and t['activity'] == 'empty_room':
                label = 'empty'
            if t['occupant_count'] == 1 and len(t['participants']) == 1:
                human = next(iter(t['participants'].values()))
                label = {'standing':'static', 'sitting':'static', 'walking':'moving',
                         'fast_walking':'moving'}.get(human)
            if label is None:
                continue
            tid = t['trial_id']
            time = data[tid+'__csi_t'] / 1e9
            z = data[tid+'__csi_z']
            carriers = np.asarray(doc['csi_subcarriers'])
            if z.shape != (len(time), len(carriers)):
                raise ValueError(f'Invalid CSI shape in {tid}')
            use = (abs(carriers)>=6) & (abs(carriers)<=25)
            if use.sum() != 40:
                raise ValueError('Expected 40 common interior carriers')
            for f in windows(time, abs(z[:,use])):
                rows.append((tid,label,'train',f))
    with np.load(args.init, allow_pickle=False) as previous:
        model = fit(rows, LABELS, previous)
    model['iq_bins'] = 64 + carriers[use] % 64
    with args.out.open('xb') as out:
        np.savez(out, **model)
    print(f"Fitted {len(rows)} windows across {len(set(r[0] for r in rows))} trials. Evaluate on fresh rooms.")

if __name__ == '__main__':
    main()
