"""Compare CSI shape and RSSI fluctuation with an empty-room-only threshold."""
import json
from pathlib import Path
import numpy as np
from csi_packet import compact_row, decode
from csi_metrics import CARRIERS

ROOT=Path(__file__).resolve().parent
def features(path, seconds):
    times,shape,rssi=[],[],[]
    for line in path.read_text().splitlines():
        if not line.startswith('CSI_B64,'):
            continue
        try:
            p=decode(compact_row(line))
        except ValueError:
            continue
        times.append(p['device_us']/1e6)
        a=20*np.log10(np.maximum(1,p['spectrum']))
        mask=(abs(np.asarray(CARRIERS))>=6)&(abs(np.asarray(CARRIERS))<=25)
        shape.append(a[mask]-np.median(a[mask]))
        rssi.append(p['rssi'])
    times=np.array(times)
    groups=np.floor((times-times[0])/seconds).astype(int)
    for i in np.unique(groups):
        mask=groups==i
        if mask.sum()<seconds*15 or np.ptp(times[mask])<seconds-.12:
            continue
        q=np.quantile(np.array(shape)[mask],[.1,.9],axis=0)
        yield [np.median(q[1]-q[0]),np.std(np.array(rssi)[mask])]

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    trials=json.loads((args.folder/'results.json').read_text())
    assert trials[0]['scenario']=='Empty baseline' and trials[0]['confirmed']
    report=[]
    for seconds in (.5,1.,2.):
        ref=np.array(list(features(args.folder/'trial-1.txt',seconds)))
        thresholds=np.quantile(ref,.99,axis=0)
        matrix=np.zeros((2,2,2),int)
        for i,t in enumerate(trials[1:],2):
            if not t['confirmed']:
                continue
            for row in features(args.folder/f'trial-{i}.txt',seconds):
                for col,score in enumerate(row):
                    matrix[col,int(t['expected']=='moving'),int(score>thresholds[col])]+=1
        for i,name in enumerate(('CSI shape','RSSI')):
            report.append(dict(feature=name,seconds=seconds,threshold=thresholds[i],
                               confusion=matrix[i].tolist(),empty_calibration_windows=len(ref)))
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
