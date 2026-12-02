"""Train and replay a Wi-Fi-only, one-second classroom activity candidate."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODEL = ROOT/'public_csi/classroom-activities.npz'


def features(times, spectra):
    if len(times) < 12:
        return []
    t = np.asarray(times) - times[0]
    a = np.asarray(spectra, dtype=float)
    rows = []
    for sec in range(int(t[-1]+0.05)):
        i,j = np.searchsorted(t,[sec,sec+1])
        if j-i < 12 or np.diff(np.r_[sec,t[i:j],sec+1]).max() > .23:
            continue
        x = a[i:j]
        x = x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1)
        rows.append(np.concatenate([x.mean(0), x.std(0), np.abs(np.diff(x,axis=0)).mean(0)]))
    return rows


def fit(x,y):
    scale = StandardScaler().fit(x)
    clf = LogisticRegression(class_weight='balanced',C=.1,max_iter=1500).fit(scale.transform(x),y)
    return dict(mu=scale.mean_,sd=scale.scale_,w=clf.coef_,b=clf.intercept_,labels=clf.classes_)


def predict(model, rows):
    if not len(rows):
        return []
    x=(np.asarray(rows)-model['mu'])/model['sd']
    return model['labels'][(x@model['w'].T+model['b']).argmax(axis=1)].tolist()


def train():
    ds=ROOT/'experiments/overnight-20261201/dataset'
    doc=json.loads((ds/'dataset-meta.json').read_text())
    trials=[]
    skipped=[]
    with np.load(ds/'dataset.npz') as data:
        for r in doc['trials']:
            label=r['two_person_activity'] or r['activity'] or next(iter(r['participants'].values()),None)
            tid=r['trial_id']
            if not label or r['verdict']!='valid' or r['status']!='done':
                skipped.append([tid,label,r['verdict']])
                continue
            rows=features(data[tid+'__csi_t']*1e-9,abs(data[tid+'__csi_z']))
            if rows:
                trials.append((tid,label,r['split'],rows))
            else:
                skipped.append([tid,label,'insufficient CSI'])
    def fitted(trials):
        return fit(np.vstack([r[3] for r in trials]),np.repeat([r[1] for r in trials],[len(r[3]) for r in trials]))
    dev=[r for r in trials if r[2]=='train']
    final=fitted(dev)
    np.savez(MODEL,**final)
    results=[]
    for tid,label,split,rows in trials:
        others=[r for r in dev if r[0]!=tid]
        if split=='train' and not any(r[1]==label for r in others):
            results.append(dict(trial=tid,label=label,split='single training trial',predictions=[]))
            continue
        m=final if split=='test' else fitted(others)
        results.append(dict(trial=tid,label=label,split=split,predictions=predict(m,rows)))
    report=dict(labels=final['labels'].tolist(),excluded=skipped,trials=results)
    (MODEL.parent/'activity-trial-scores.json').write_text(json.dumps(report,indent=1))
    print('Labels:',report['labels'])
    for split in ('train','test'):
        rs=[r for r in results if r['split']==split]
        hits=sum(Counter(r['predictions']).most_common(1)[0][0]==r['label'] for r in rs)
        print(split,'trial majority:',hits,'/',len(rs))
if __name__=='__main__':
    train()
