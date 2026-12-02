"""Replay the deployed classifier on classroom scenarios and BUET test sessions."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from train import ROOT, evaluate, read_trial, windows

def main():
    model = np.load(ROOT/'public_csi/classroom-htltf.npz', allow_pickle=False)
    dataset = ROOT/'experiments/overnight-20261201/dataset'
    meta = json.loads((dataset/'dataset-meta.json').read_text())
    carriers = np.asarray(meta['csi_subcarriers'])
    groups = {}
    with np.load(dataset/'dataset.npz', allow_pickle=False) as data:
        for t in meta['trials']:
            if t['status'] != 'done' or t['verdict'] != 'valid':
                continue
            activity = t['two_person_activity']
            if activity:
                target = 'static' if activity in ('both_sitting','both_standing') else 'moving'
            elif t['split'] == 'test':
                activity = next(iter(t['participants'].values()), None)
                target = {'walking':'moving','fast_walking':'moving','sitting':'static','standing':'static'}.get(activity)
                if target is None:
                    continue
            else:
                continue
            tid = t['trial_id']
            feats = windows(data[tid+'__csi_t']/1e9, abs(data[tid+'__csi_z'][:, (abs(carriers)>=6)&(abs(carriers)<=25)]))
            group = groups.setdefault(activity.replace('_',' '), [])
            group.extend((tid,target,'test',f) for f in feats)
    with zipfile.ZipFile(sys.argv[1]) as archive:
        manifest, = [n for n in archive.namelist() if n.endswith('/phase2/data/manifest.csv')]
        prefix = manifest.split('/phase2/')[0]+'/'
        with archive.open(manifest) as stream:
            trials = list(csv.DictReader(io.TextIOWrapper(stream)))
        for t in trials:
            if t['split']=='test':
                feats = read_trial(archive,prefix+t['rx1_csv'],True,bins=model['iq_bins'])
                group = groups.setdefault('BUET '+t['label'], [])
                group.extend((t['session_id'],t['label'],'test',f) for f in feats)
    results = {name:evaluate(model,rows,'test') if rows else {'windows':0,'trials':0,'predictions':[]} for name,rows in groups.items()}
    (ROOT/'public_csi/scenario-results.json').write_text(json.dumps(results,indent=1))
    for name,r in results.items():
        print(name, sum(a==p for _,a,p in r['predictions']), '/',r['windows'])
if __name__ == '__main__':
    main()
