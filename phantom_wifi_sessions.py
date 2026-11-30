"""Score explicitly marked live comparisons, separated by environment and calibration.

Selects at most one prediction per non-overlapping 4 s window within each manual
truth segment. Unmarked or simulated records never become evaluation labels.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

SOURCES=('wifi','radar','combined')
LABELS=('VACANT','OCCUPIED')


def evaluate(paths):
    groups=defaultdict(list);files=[];unlabeled=0
    for path in sorted(paths):
        header=None;segment=0;last=None
        for line in Path(path).read_text().splitlines():
            rec=json.loads(line)
            if rec['kind']=='header':header=rec
            elif rec['kind']=='truth':segment+=1;last=None
            elif rec['kind']=='decision':
                if not header:raise ValueError('Session header missing')
                if not rec.get('scored') or rec.get('simulated') or rec.get('truth') not in LABELS:
                    unlabeled+=1;continue
                if not rec.get('comparison'):continue
                if last is not None and rec['t_ns']-last<4_000_000_000:continue
                environment=(header.get('environment') or {}).get('id')
                if not environment:continue  # Relocated legacy files cannot establish room identity.
                last=rec['t_ns']
                calibrated=rec.get('wifi_reference') is not None
                key=(environment,calibrated,header.get('deployment_sha256','UNVERIFIED_MODEL'))
                groups[key].append(dict(segment=f'{path}:{segment}',truth=rec['truth'],predictions=rec['comparison']['predictions']))
        files.append(str(path))
    results=[]
    for (environment,calibrated,model),rows in groups.items():
        result=dict(environment=environment,empty_reference_recorded=calibrated,model_sha256=model,
                    independent_manual_segments=len({r['segment'] for r in rows}),sampled_windows=len(rows),sources={})
        for source in SOURCES:
            pairs=[(r['truth'],r['predictions'][source]['occupancy']) for r in rows]
            known=[p for p in pairs if p[1] in LABELS]
            metric=None
            if known:
                truth,pred=zip(*known)
                p,r,f,_=precision_recall_fscore_support(truth,pred,labels=LABELS,zero_division=0)
                metric=dict(accuracy=sum(a==b for a,b in known)/len(known),macro_f1=float(f.mean()),
                            precision=float(p.mean()),recall=float(r.mean()),
                            confusion_matrix=confusion_matrix(truth,pred,labels=LABELS).tolist())
            result['sources'][source]=dict(metrics=metric,decided=len(known),unknown=len(pairs)-len(known),coverage=len(known)/len(pairs))
        results.append(result)
    return dict(status='MEASURED_ON_OPERATOR_MARKS' if results else 'NOT_MEASURED',groups=results,files=files,
                excluded_unmarked_or_simulated=unlabeled,
                caveat='Ground truth is operator marking; occupancy only. Non-overlapping windows still share visits and manual segments. Cross-room differences require matched model versions, both occupancy classes and independent visits. Empty reference does not alter frozen-model probabilities.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sessions',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();paths=[]
    for item in args.sessions:paths.extend(item.glob('session-*.jsonl') if item.is_dir() else [item])
    report=evaluate(paths);args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2)
    print(report['status'],'groups',len(report['groups']))
