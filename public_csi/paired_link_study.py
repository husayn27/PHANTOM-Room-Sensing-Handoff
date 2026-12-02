"""Evaluate one and two receivers on paired BUET recordings with original splits."""
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,balanced_accuracy_score

from train import read_trial
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from csi_metrics import CARRIERS


def main():
    trials=[]
    split_for_file={}
    carriers=np.asarray(CARRIERS)
    bins=64+carriers[(abs(carriers)>=6)&(abs(carriers)<=25)]%64
    with zipfile.ZipFile(sys.argv[1]) as archive:
        manifest,=[n for n in archive.namelist() if n.endswith('/phase2/data/manifest.csv')]
        prefix=manifest.split('/phase2/')[0]+'/'
        for row in csv.DictReader(io.TextIOWrapper(archive.open(manifest))):
            links=[]
            for key in ('rx1_csv','rx2_csv'):
                path=prefix+row[key]
                if split_for_file.setdefault(path,row['split'])!=row['split']:
                    raise ValueError('Recording crosses split boundary')
                links.append(read_trial(archive,path,True,bins))
            trials.append((row['session_id'],row['split'],int(row['label']=='moving'),links))
    x,y,weights=[],[],[]
    for _,split,label,links in trials:
        if split=='train':
            for data in links:
                if data:
                    x.extend(data);y.extend([label]*len(data));weights.extend([1/len(data)]*len(data))
    model=RandomForestClassifier(n_estimators=150,min_samples_leaf=4,random_state=4764,class_weight='balanced')
    model.fit(x,y,sample_weight=np.array(weights)*len(x)/sum(weights))
    report={}
    for split in ('val','test'):
        rows=[]
        for trial,group,label,links in trials:
            if group!=split:
                continue
            # Each file has its own elapsed-time origin. Compare whole-trial scores.
            scores=[float(model.predict_proba(data)[:,1].mean()) if data else None for data in links]
            rows.append(dict(trial=trial,label=label,scores=scores,windows=list(map(len,links))))
        paired=[r for r in rows if None not in r['scores']]
        score=np.asarray([r['scores'] for r in paired])
        truth=[r['label'] for r in paired]
        metrics={}
        for name,p in [('receiver1',score[:,0]),('receiver2',score[:,1]),('average',score.mean(axis=1)),('maximum',score.max(axis=1))]:
            pred=p>.5
            metrics[name]=dict(confusion=confusion_matrix(truth,pred,labels=[0,1]).tolist(),
                               balanced_accuracy=balanced_accuracy_score(truth,pred))
        report[split]=dict(paired_trials=len(paired),metrics=metrics,trials=rows)
    Path(__file__).with_name('paired-link-results.json').write_text(json.dumps(report,indent=2))
    print({split:group['metrics'] for split,group in report.items()})
if __name__=='__main__':
    main()
