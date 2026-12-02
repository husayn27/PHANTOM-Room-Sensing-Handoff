"""Room-specific zone classification from two host-time-aligned CSI links."""
from collections import deque
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

LABELS = ('Quiet', 'Table side', 'Door side')
VIEWS = ('Both links', 'Table link', 'Door link')


class Zones:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.records = [json.loads(p.read_text()) for p in sorted(self.directory.glob('*.json'))]
        self.buckets = {}
        self.slot = None
        self.trace = deque(maxlen=60)
        self.trial = None
        self.third_count = None
        self.fit()

    def fit(self):
        self.models = {}
        training = [r for r in self.records if r['mode']=='Train']
        if any(not any(r['label']==k for r in training) for k in LABELS):
            return
        for name,cols in zip(VIEWS,([0,1],[0],[1])):
            groups = [np.vstack([r['rows'] for r in training if r['label']==k])[:,cols] for k in LABELS]
            scale = np.maximum(np.std(np.vstack(groups),axis=0),.1)
            centers = np.array([np.median(x,axis=0) for x in groups])
            radii = [max(1.,float(np.quantile(np.linalg.norm((x-c)/scale,axis=1),.95))*1.5)
                     for x,c in zip(groups,centers)]
            self.models[name] = cols,scale,centers,radii

    def predict(self,row,view):
        if view not in self.models:
            return 'Awaiting training'
        cols,scale,centers,radii = self.models[view]
        distances = np.linalg.norm((np.asarray(row)[cols]-centers)/scale,axis=1)
        best,second = np.argsort(distances)[:2]
        if distances[best]>radii[best] or distances[second]-distances[best]<.15:
            return 'Uncertain'
        return LABELS[best]

    def sample(self,now,link,value):
        if np.isfinite(value) and value>=0:
            self.advance(now)
            self.buckets.setdefault(int(now),[[],[]])[link].append(float(value))

    def advance(self,now):
        end = int(now)
        if self.slot is None:
            self.slot=end
        for slot in range(max(self.slot,end-60),end):
            data = self.buckets.pop(slot,[[],[]])
            row = [float(np.median(x)) if x else None for x in data]
            self.trace.append(row)
            t = self.trial
            if t and t['start']<=slot<t['start']+20 and None not in row:
                t['rows'].append(row)
        self.slot=end
        if self.trial and now>=self.trial['start']+20:
            self.trial['done']=True

    def action(self,body,now):
        self.advance(now)
        t=self.trial
        action=body.get('action')
        if action=='discard' and t:
            self.trial=None
        elif action=='save' and t and t['done'] and len(t['rows'])>=12:
            record={k:t[k] for k in ('mode','label','rows')}
            if t['mode']=='Test':
                record['scores']={name:sum(self.predict(r,name)==t['label'] for r in t['rows']) for name in VIEWS}
            self.directory.mkdir(parents=True,exist_ok=True)
            dest=self.directory/(uuid4().hex+'.json')
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(record))
            tmp.replace(dest)
            self.records.append(record)
            self.trial=None
            if record['mode']=='Train':
                self.fit()
        elif action=='start' and not t and body.get('label') in LABELS and body.get('mode') in ('Train','Test'):
            if not self.trace or None in self.trace[-1]:
                raise ValueError('Wait for both sensing links to send fresh readings.')
            if body['mode']=='Test' and not self.models:
                raise ValueError('Save training recordings for all three zones first.')
            self.trial=dict(mode=body['mode'],label=body['label'],rows=[],start=int(now)+9,done=False)
        else:
            raise ValueError('That action is unavailable. A saved trial needs 12 paired seconds.')
        return self.state(now)

    def state(self,now):
        self.advance(now)
        t=self.trial
        label='Waiting for both links'
        if self.trace and None not in self.trace[-1]:
            label=self.predict(self.trace[-1],VIEWS[0])
        counts={k:sum(r['mode']=='Train' and r['label']==k for r in self.records) for k in LABELS}
        return dict(trace=list(self.trace),prediction=label,training=counts,trial=None if not t else
                    dict(label=t['label'],mode=t['mode'],usable=len(t['rows']),done=t['done'],
                         prepare=max(0,t['start']-int(now)),left=max(0,t['start']+20-int(now))),
                    tests=[dict(label=r['label'],total=len(r['rows']),scores=r['scores']) for r in self.records if r['mode']=='Test'])
