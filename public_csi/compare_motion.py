"""Compare pooled Wi-Fi motion models using recording-level splits."""
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import ROOT,windows,read_trial

sys.path.insert(0,str(ROOT))
from csi_packet import compact_row,decode
from csi_metrics import CARRIERS


def datasets(archive):
    rows=[]
    def add(source,split,tid,label,features):
        rows.extend((source,split,tid,int(label),f) for f in features)
    carriers=np.array(CARRIERS)
    use=(abs(carriers)>=6)&(abs(carriers)<=25)
    bins=64+carriers[use]%64
    with zipfile.ZipFile(archive) as z:
        manifest,=[n for n in z.namelist() if n.endswith('/phase2/data/manifest.csv')]
        prefix=manifest.split('/phase2/')[0]+'/'
        with z.open(manifest) as f:
            trials=list(csv.DictReader(io.TextIOWrapper(f)))
        for t in trials:
            add('BUET',t['split'],t['session_id'],t['label']=='moving',
                read_trial(z,prefix+t['rx1_csv'],True,bins))
    folder=ROOT/'experiments/overnight-20261201/dataset'
    meta=json.loads((folder/'dataset-meta.json').read_text())
    assert meta['csi_subcarriers']==list(CARRIERS)
    labels={'empty_room':0,'sitting':0,'standing':0,'both_sitting':0,'both_standing':0,
            'walking':1,'fast_walking':1,'both_walking':1,'one_sitting_one_walking':1,
            'one_standing_one_walking':1,'same_direction':1}
    with np.load(folder/'dataset.npz') as z:
        for t in meta['trials']:
            label=t['two_person_activity'] or t['activity'] or next(iter(t['participants'].values()),None)
            if t['verdict']!='valid' or t['status']!='done' or label not in labels:continue
            k=t['trial_id']
            add('Classroom',t['split'],k,labels[label],windows(z[k+'__csi_t']/1e9,abs(z[k+'__csi_z'][:,use])))
    for manifest in (ROOT/'recordings/web-tests').glob('*/results.json'):
        for i,t in enumerate(json.loads(manifest.read_text()),1):
            if not t['confirmed']:continue
            ts,amps=[],[]
            for line in (manifest.parent/f'trial-{i}.txt').read_text().splitlines():
                if not line.startswith('CSI_B64,'):continue
                try:p=decode(compact_row(line))
                except ValueError:continue
                ts.append(p['device_us']/1e6);amps.append(np.array(p['spectrum'])[use])
            add('Room','test',manifest.parent.name+'/'+t['scenario'],t['expected']=='moving',windows(ts,amps,centered=True))
    return rows


def main():
    rows=datasets(sys.argv[1])
    train=[r for r in rows if r[1]=='train']
    candidates={'logistic regression':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)),
                'random forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=4,random_state=4764)}
    counts=Counter((r[0],r[3]) for r in train)
    weights=np.array([1/counts[r[0],r[3]] for r in train]);weights/=weights.mean()
    report={}
    for name,model in candidates.items():
        key='logisticregression__sample_weight' if name=='logistic regression' else 'sample_weight'
        model.fit([r[4] for r in train],[r[3] for r in train],**{key:weights})
        scores={}
        for source,split in [('BUET','val'),('BUET','test'),('Classroom','test'),('Room','test')]:
            group=[r for r in rows if r[:2]==(source,split)]
            y=[r[3] for r in group];p=model.predict([r[4] for r in group])
            scores[source+' '+split]=dict(balanced_accuracy=float(balanced_accuracy_score(y,p)),
                confusion=confusion_matrix(y,p,labels=[0,1]).tolist(),windows=len(y),trials=len(set(r[2] for r in group)))
        report[name]=scores
    selected=max(candidates,key=lambda name:report[name]['BUET val']['balanced_accuracy'])
    joblib.dump(candidates[selected],ROOT/'public_csi/pooled-motion.joblib')
    result=dict(selected_by_BUET_validation=selected,training_windows=len(train),training_trials=len(set((r[0],r[2]) for r in train)),scores=report)
    (ROOT/'public_csi/pooled-motion-results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__':main()
