"""Measure the tradeoff between forest agreement and decision coverage by source."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from compare_motion import datasets, ROOT


def main():
    model=joblib.load(ROOT/'public_csi/pooled-motion.joblib')
    groups=defaultdict(list)
    for source, split, trial, label, x in datasets(sys.argv[1]):
        if split in ('test','val'):
            groups[(source,split)].append((trial,label,x))
    report={}
    for (source,split),rows in groups.items():
        scores=model.predict_proba([r[2] for r in rows])[:,1]
        truth=np.array([r[1] for r in rows])
        measured=[]
        for cutoff in (.50,.60,.70,.80,.90):
            keep=np.maximum(scores,1-scores)>=cutoff
            pred=(scores>.5)
            measured.append(dict(cutoff=cutoff,usable=int(keep.sum()),total=len(rows),
                                 correct=int((keep&(pred==truth)).sum()),
                                 missed_motion=int((keep&~pred&(truth==1)).sum()),
                                 rejected_motion=int((~keep&(truth==1)).sum())))
        report[f'{source} {split}']=measured
    dest=ROOT/'public_csi/vote-evaluation.json'
    dest.write_text(json.dumps(report,indent=2))
    print(json.dumps(report['Room test']))
if __name__=='__main__':
    main()
