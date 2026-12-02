"""Compare room fingerprints to a confirmed empty reference on later trials."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from csi_packet import compact_row, decode


def fingerprints(path):
    points = [decode(compact_row(line)) for line in path.read_text().splitlines() if line.startswith('CSI_B64,')]
    if not points:
        return []
    t = np.array([p['device_us'] for p in points])/1e6
    db = 20*np.log10(np.maximum([p['spectrum'] for p in points],1))
    shape = db - np.median(db,axis=1,keepdims=True)
    relative = t-t[0]
    out=[]
    for start in np.arange(0,relative[-1]-3.95,4):
        mask=(relative>=start)&(relative<start+4)
        if mask.sum()>=64 and np.max(np.diff(np.r_[start,relative[mask],start+4]))<.25:
            out.append(np.median(shape[mask],axis=0))
    return out


def main():
    folder=Path(sys.argv[1])
    trials=json.loads((folder/'results.json').read_text())
    if not trials[0]['confirmed'] or trials[0]['scenario']!='Empty baseline':
        raise ValueError('First trial must be a confirmed empty baseline')
    base=np.array(fingerprints(folder/'trial-1.txt'))
    if len(base)<3:
        raise ValueError('Insufficient reference windows')
    ref=np.median(base,axis=0)
    def dist(a,b):
        return float(np.sqrt(np.mean((a-b)**2)))
    threshold=max(dist(x,np.median(np.delete(base,i,axis=0),axis=0)) for i,x in enumerate(base))
    print('Baseline-only cutoff (dB)',round(threshold,3))
    for i,r in enumerate(trials[1:],2):
        if r['confirmed']:
            ds=[dist(x,ref) for x in fingerprints(folder/f'trial-{i}.txt')]
            print(r['scenario'], sum(v>threshold for v in ds),'of',len(ds),'changed;', [round(v,2) for v in ds])
if __name__=='__main__':
    main()
