"""Train short-window classifiers on paired BUET and classroom recordings."""
import csv
import io
import json
import sys
import zipfile
from collections import Counter
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from phantom_fast_model_study import ROOT, features, classroom_and_room, CARRIERS


def read_public(archive):
    rows=[]
    bins=64+np.asarray(CARRIERS)%64
    with zipfile.ZipFile(archive) as z:
        manifest,=[n for n in z.namelist() if n.endswith('/phase2/data/manifest.csv')]
        prefix=manifest.split('/phase2/')[0]+'/'
        for trial in csv.DictReader(io.TextIOWrapper(z.open(manifest))):
            for receiver in ('rx1_csv','rx2_csv'):
                t,a=[],[]
                with z.open(prefix+trial[receiver]) as f:
                    for p in csv.DictReader(io.TextIOWrapper(f)):
                        if p['sig_mode']!='1' or p['csi_len']!='256':
                            continue
                        iq=np.fromstring(p['csi_data'].strip('[] '),sep=',')
                        if len(iq)!=256 or not np.isfinite(iq).all():
                            continue
                        t.append(float(p['pc_elapsed_s']))
                        a.append(np.hypot(iq[2*bins],iq[2*bins+1]))
                if len(t)>1:
                    rows.extend(('buet-'+trial['split'],trial['session_id'],int(trial['label']=='moving'),f) for f in features(t,a))
    return rows


def main():
    rows=classroom_and_room()+read_public(sys.argv[1])
    train=[r for r in rows if r[0] in ('train','buet-train')]
    counts=Counter((s,y) for s,_,y,_ in train)
    w=np.array([1/counts[s,y] for s,_,y,_ in train]);w/=w.mean()
    candidates={'forest':RandomForestClassifier(n_estimators=160,min_samples_leaf=5,random_state=4764),
                'boost':HistGradientBoostingClassifier(max_leaf_nodes=12,max_iter=100,random_state=4764)}
    report={}
    for name,model in candidates.items():
        model.fit([r[3] for r in train],[r[2] for r in train],sample_weight=w)
        report[name]={}
        for split in ('buet-val','buet-test','test','room'):
            group=[r for r in rows if r[0]==split]
            y=[r[2] for r in group];pred=model.predict([r[3] for r in group])
            report[name][split]=dict(balanced_accuracy=balanced_accuracy_score(y,pred),confusion=confusion_matrix(y,pred).tolist(),
                                     trials=len(set(r[1] for r in group)))
    selected=max(candidates,key=lambda n:report[n]['buet-val']['balanced_accuracy'])
    out=ROOT/'public_csi'
    joblib.dump(candidates[selected],out/'pooled-fast.joblib')
    (out/'pooled-fast-results.json').write_text(json.dumps(dict(selected=selected,metrics=report),indent=2))
    print(selected,report[selected])
if __name__=='__main__':
    main()
