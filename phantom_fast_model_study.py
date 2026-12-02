"""Fit a short-window motion model on classroom CSI and evaluate recordings by trial."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from csi_packet import decode, compact_row
from csi_metrics import CARRIERS

ROOT=Path(__file__).resolve().parent
MASK=(abs(np.array(CARRIERS))>=6)&(abs(np.array(CARRIERS))<=25)
MOVING={'walking','fast_walking','both_walking','one_sitting_one_walking','one_standing_one_walking','same_direction'}
QUIET={'empty_room','sitting','standing','both_sitting','both_standing'}


def features(t,a):
    t=np.asarray(t)
    x=20*np.log10(np.maximum(1,np.asarray(a)[:,MASK]))
    ids=np.floor((t-t[0])/.75).astype(int)
    result=[]
    for i in np.unique(ids):
        idx=ids==i
        if idx.sum()<11 or np.ptp(t[idx])<.6 or np.diff(t[idx]).max()>.2:
            continue
        sample=x[idx]
        level=np.median(sample,axis=1)
        shape=sample-level[:,None]
        swing=np.percentile(shape,90,axis=0)-np.percentile(shape,10,axis=0)
        step=np.mean(np.abs(np.diff(shape,axis=0)),axis=0)
        result.append([*np.quantile(swing,[.25,.5,.75,.9]),*np.quantile(step,[.25,.5,.75,.9]),np.std(level)])
    return result


def classroom_and_room():
    data=ROOT/'experiments/overnight-20261201/dataset'
    meta=json.loads((data/'dataset-meta.json').read_text())
    assert meta['csi_subcarriers']==list(CARRIERS)
    rows=[]
    with np.load(data/'dataset.npz') as z:
        for t in meta['trials']:
            label=t['two_person_activity'] or t['activity'] or next(iter(t['participants'].values()),None)
            if t['verdict']!='valid' or t['status']!='done' or label not in MOVING|QUIET:
                continue
            k=t['trial_id']
            rows.extend((t['split'],k,int(label in MOVING),f) for f in features(z[k+'__csi_t']/1e9,abs(z[k+'__csi_z'])))
    folder=ROOT/'recordings/web-tests/20261201-195258-027598'
    for i,t in enumerate(json.loads((folder/'results.json').read_text()),1):
        if not t['confirmed']:
            continue
        frames=[decode(compact_row(line)) for line in (folder/f'trial-{i}.txt').read_text().splitlines() if line.startswith('CSI_B64,')]
        rows.extend(('room',t['scenario'],int(t['expected']=='moving'),f)
                    for f in features([p['device_us']/1e6 for p in frames],[p['spectrum'] for p in frames]))
    return rows


def main():
    rows=classroom_and_room()
    def pack(split):
        batch=[r for r in rows if r[0]==split]
        return tuple(np.array([r[i] for r in batch]) for i in (3,2,1))
    x,y,g=pack('train')
    candidates={'forest':RandomForestClassifier(n_estimators=120,min_samples_leaf=5,class_weight='balanced',random_state=4764),
                'svm':make_pipeline(StandardScaler(),SVC(class_weight='balanced')),
                'boost':HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,random_state=4764)}
    cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=4764).split(x,y,g))
    scores={n:balanced_accuracy_score(y,cross_val_predict(m,x,y,cv=cv)) for n,m in candidates.items()}
    best=max(scores,key=scores.get)
    model=candidates[best].fit(x,y)
    out=ROOT/'public_csi'
    joblib.dump(model,out/'experimental-fast-motion.joblib')
    report=dict(grouped_training_cv=scores,selected=best,training_trials=len(set(g)),window_s=.75)
    for split in ('test','room'):
        xx,yy,gg=pack(split)
        pred=model.predict(xx)
        report[split]=dict(trials=len(set(gg)),confusion=confusion_matrix(yy,pred).tolist(),
                           balanced_accuracy=balanced_accuracy_score(yy,pred))
    (out/'experimental-fast-results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__=='__main__':
    main()
