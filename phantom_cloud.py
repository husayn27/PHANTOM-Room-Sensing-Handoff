"""Build an offline CSI explorer and evaluate retrieval of registered room scans."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from csi_packet import compact_row, decode

ROOT = Path(__file__).resolve().parent


def capture(path):
    run = json.loads(path.read_text())
    times, spectra = [], []
    for t, line in run['packets']:
        packet = decode(compact_row(line))
        times.append(t)
        spectra.append(packet['spectrum'])
    if len(times) < 40 or np.any(np.diff(times) < 0):
        raise ValueError(f'Insufficient or unordered CSI in {path}')
    db = 20 * np.log10(np.maximum(spectra, 1))
    shape = db - np.median(db, axis=1, keepdims=True)
    return run, np.asarray(times), shape


def descriptor(shape):
    return np.concatenate([np.median(shape, axis=0),
                           np.quantile(shape, .9, axis=0)-np.quantile(shape, .1, axis=0)])


def read_cloud(path):
    """ASCII PLY with metre coordinates in a common physical frame."""
    with path.open() as f:
        if f.readline().strip() != 'ply' or f.readline().strip() != 'format ascii 1.0':
            raise ValueError(f'Expected ASCII PLY: {path}')
        fields, count, element = [], None, None
        for line in f:
            words = line.split()
            if words[:1] == ['element']:
                element = words[1]
                if element == 'vertex':
                    count = int(words[2])
                elif count is None and int(words[2]):
                    raise ValueError('Vertex data must come first')
            elif words[:1] == ['property'] and element == 'vertex':
                if words[1] == 'list':
                    raise ValueError('Unsupported list vertex property')
                fields.append(words[-1])
            elif words == ['end_header']:
                break
        if not count or count < 1:
            raise ValueError('Missing vertices')
        cols = [fields.index(k) for k in 'xyz']
        pts = np.array([[float(row[i]) for i in cols] for row in
                        (f.readline().split() for _ in range(count))])
    if not np.isfinite(pts).all():
        raise ValueError('Invalid XYZ')
    # One representative per 5 cm voxel, for comparable surface weighting.
    _, indices = np.unique(np.floor(pts/.05), axis=0, return_index=True)
    return pts[indices]


def distance(a,b):
    return .5*(cKDTree(a).query(b)[0].mean()+cKDTree(b).query(a)[0].mean())


def nearest(train, query):
    matrix = np.array([r['features'] for r in train])
    scale = np.maximum(np.quantile(matrix,.75,axis=0)-np.quantile(matrix,.25,axis=0),.5)
    return train[np.argmin(np.mean(abs(matrix-query)/scale,axis=1))]


def pairs(manifest):
    records = []
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if not row['session'].strip():
                raise ValueError('Each capture needs a session label')
            path = (manifest.parent/row['capture']).resolve()
            if any(r['path']==path for r in records):
                raise ValueError('Each CSI capture may appear only once')
            _,_,shape = capture(path)
            records.append(dict(path=path,session=row['session'],features=descriptor(shape),
                                cloud=read_cloud(manifest.parent/row['cloud'])))
    if not records:
        raise ValueError('No paired reference scans')
    return records


def evaluate(records):
    errors, fixed = [], []
    for session in sorted({r['session'] for r in records}):
        train = [r for r in records if r['session']!=session]
        if not train:
            raise ValueError('Evaluation needs independent capture sessions')
        constant = min(train,key=lambda a:sum(distance(a['cloud'],b['cloud']) for b in train))
        for r in records:
            if r['session']==session:
                pred = nearest(train,r['features'])
                errors.append(distance(pred['cloud'],r['cloud']))
                fixed.append(distance(constant['cloud'],r['cloud']))
                print(r['path'].name,'matched',pred['path'].name, 'CSI / fixed error (m)',
                      round(errors[-1],4),round(fixed[-1],4))
    print('Mean symmetric surface distance in metres, CSI / fixed:',np.mean(errors),np.mean(fixed))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--query',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'study-room-cloud.html')
    args=p.parse_args()
    plots=[]
    if args.manifest:
        records=pairs(args.manifest)
        if args.query:
            if args.query.resolve() in {r['path'] for r in records}:
                p.error('Use a query capture outside the reference library')
            _,_,shape=capture(args.query)
            match=nearest(records,descriptor(shape))
            pts=match['cloud']
            plots.append(dict(label='Estimated scene · '+args.query.stem,spatial=True,
                              source='Closest reference capture: '+match['path'].name,
                              points=pts[::max(1,int(np.ceil(len(pts)/18000)))].round(3).tolist()))
        else:
            evaluate(records)
            return
    else:
        if args.query: p.error('--query needs --manifest')
        reference=None
        for path in sorted((ROOT/'recordings/single-path-study').glob('*.json'),
                           key=lambda p:json.loads(p.read_text())['start_utc']):
            run,t,shape=capture(path)
            if run['mode']=='baseline' and run['result'].startswith('Reference ready'):
                reference=np.median(shape,axis=0)
            if reference is None: continue
            carriers=np.r_[np.arange(-28,0),np.arange(1,29)]
            points=[[round(float(sec),3),int(k),round(float(v),2)]
                    for sec,row in zip(t,shape-reference) for k,v in zip(carriers,row)]
            plots.append(dict(label=f"{len(plots)+1} · {run['mode']}",spatial=False,
                              source=f"{len(t)} packets · {run['result']}",points=points))
    if not plots: p.error('No usable captures')
    template=(ROOT/'phantom_cloud_view.html').read_text()
    args.output.write_text(template.replace('/*DATA*/null',json.dumps(plots,allow_nan=False).replace('<','\\u003c')))
    print(args.output)


if __name__=='__main__': main()
