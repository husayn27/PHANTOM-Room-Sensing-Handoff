"""Reproducible CSI architecture and fusion research on existing labeled trials.

Whole blocks (and therefore whole trials) are held out before fitting. Phase 7
contains only one visit/person/room: these are exploratory within-session results,
never cross-room accuracy. No checkpoint is promoted or overwritten.
"""
import argparse
import io
import json
from pathlib import Path
import pickle
import platform
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import phantom_adaptive as A
import phantom_five_prelim as P7
from phantom_recording import sha
from phantom_train import cnn_model

SEED = 1729
FAMILIES = ("statistical_logistic", "existing_csi_rf", "cnn1d", "cnn2d", "tcn", "gru")


def tensor(points, end):
    pts=[p for p in points if end-4_000_000_000 < p['host_ns'] <= end and p['values'] is not None]
    if len(pts)<8 or len({p.get('epoch') for p in pts})>1:
        return None
    times=np.array([p['host_ns']-end for p in pts],dtype=float)/1e9
    if (times[0]>-3.55 or times[-1]<-.45 or np.max(np.diff(times),initial=0)>.65):
        return None
    a=np.array([p['values']['spectrum'] for p in pts],dtype=float)
    a=a/np.maximum(a.mean(1,keepdims=True),1e-6)-1
    grid=np.arange(-3.8,.01,.2)
    return np.stack([np.interp(grid,times,a[:,j]) for j in range(56)]).astype(np.float32)


def dataset(trials):
    rows=[]
    for t in trials:
        if t['kind']!='static':continue
        first=t['start_ns']+6_000_000_000
        for end in range(first,t['end_ns']-2_000_000_000+1,1_000_000_000):
            features={s:A.expert_features(s,A.clean(t['points'][s],end),end,'dynamic')[0] for s in A.EXPERTS}
            x=tensor(t['points']['csi1'],end)
            if x is None or any(v is None for v in features.values()):continue
            rows.append(dict(block=t['block'],trial=t['recording_id'],label=A.CLASSES.index(t['label']),
                             end_ns=end,eval=(end-first)%4_000_000_000==0,x=x,f=features))
    return rows


def partition(rows, held):
    train=[r for r in rows if r['block']!=held]
    test=[r for r in rows if r['block']==held and r['eval']]
    if {r['trial'] for r in train}&{r['trial'] for r in test}:
        raise ValueError('Trial leakage')
    if set(r['label'] for r in train)!=set(range(3)) or not test:
        raise ValueError('Incomplete labeled partition')
    return train,test


def neural(family):
    import torch
    from torch import nn
    torch.manual_seed(SEED)
    if family=='cnn1d':return cnn_model(56,3)
    if family=='cnn2d':
        class Expand(nn.Module):
            def forward(self,x):return x[:,None,:,:]
        return nn.Sequential(Expand(),nn.Conv2d(1,8,3,padding=1),nn.ReLU(),
                             nn.Conv2d(8,8,3,padding=1),nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(8,3))
    if family=='tcn':
        class Causal(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers=nn.ModuleList([nn.Conv1d(56,16,3),nn.Conv1d(16,16,3,dilation=2),nn.Conv1d(16,16,3,dilation=4)])
                self.head=nn.Linear(16,3)
            def forward(self,x):
                for i,layer in enumerate(self.layers):
                    x=torch.relu(layer(nn.functional.pad(x,(2*(2**i),0))))
                return self.head(x[:,:,-1])
        return Causal()
    if family=='gru':
        class Recurrent(nn.Module):
            def __init__(self):
                super().__init__();self.gru=nn.GRU(56,16,batch_first=True);self.head=nn.Linear(16,3)
            def forward(self,x):
                x,_=self.gru(x.transpose(1,2));return self.head(x[:,-1,:])
        return Recurrent()
    raise ValueError('Unknown family')


def metrics(y,p):
    pred=np.argmax(p,axis=1)
    prec,rec,f1,support=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    occupied=np.array(y)!=0
    occ_pred=(1-p[:,0])>=.5
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1.mean()),
                precision=float(prec.mean()),recall=float(rec.mean()),
                occupancy_accuracy=float(accuracy_score(occupied,occ_pred)),
                confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
                per_class={c:dict(precision=float(prec[i]),recall=float(rec[i]),f1=float(f1[i]),n=int(support[i])) for i,c in enumerate(A.CLASSES)},
                n=len(y))


def weighted(prob):
    weights=1+np.sum(prob*np.log(np.maximum(prob,1e-12)),axis=2)/np.log(3)
    weights=np.maximum(weights,.01)
    return (prob*weights[:,:,None]).sum(1)/weights.sum(1)[:,None]


def run(recordings,deployment,out,epochs=60):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    trials,excluded=P7.catalog(recordings)
    rows=dataset(trials)
    all_predictions={f:[] for f in FAMILIES}
    fusion_predictions={k:[] for k in ['wifi','radar','combined_legacy','confidence_weighted','learned_late']}
    failure_predictions={s:[] for s in ['radar1','radar2','csi1','both_radars']}
    latency={f:[] for f in FAMILIES};memory={f:[] for f in FAMILIES}
    split_manifest=[];records=[]
    blocks=sorted({r['block'] for r in rows})
    for held in blocks:
        train,test=partition(rows,held)
        print('Held-out block',held,'train',len(train),'test',len(test),flush=True)
        engine,dep=A.load_engine(deployment,f'holdout-B{held:02d}')
        if {r['trial'] for r in test}&set(engine.info.get('training_trials',[])):
            raise ValueError('Existing expert saw a held-out trial')
        split_manifest.append(dict(held=held,train_trials=sorted({r['trial'] for r in train}),test_trials=sorted({r['trial'] for r in test})))
        y=np.array([r['label'] for r in train]);yt=np.array([r['label'] for r in test])
        xf=np.stack([r['f']['csi1'] for r in train]);xtf=np.stack([r['f']['csi1'] for r in test])
        x=np.stack([r['x'] for r in train]);xt=np.stack([r['x'] for r in test])
        mean=x.mean((0,2),keepdims=True);scale=np.maximum(x.std((0,2),keepdims=True),1e-3)
        x=np.clip((x-mean)/scale,-10,10);xt=np.clip((xt-mean)/scale,-10,10)
        for family in FAMILIES:
            if family in ('statistical_logistic','existing_csi_rf'):
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=SEED)) if family=='statistical_logistic' else engine.models['csi1']
                if family=='statistical_logistic':model.fit(xf,y)
                p=model.predict_proba(xtf)
                measured=[]
                for sample in xtf[:min(20,len(xtf))]:
                    began=time.perf_counter();model.predict_proba(sample[None,:]);measured.append((time.perf_counter()-began)*1000)
                memory[family].append(len(pickle.dumps(model)))
            else:
                model=neural(family);optim=torch.optim.Adam(model.parameters(),lr=.003)
                tx=torch.tensor(x);target=torch.tensor(y)
                for _ in range(epochs):
                    model.train();optim.zero_grad();loss=torch.nn.functional.cross_entropy(model(tx),target);loss.backward();optim.step()
                model.eval();measured=[]
                with torch.inference_mode():
                    p=torch.softmax(model(torch.tensor(xt)),1).numpy()
                    for sample in xt[:min(20,len(xt))]:
                        began=time.perf_counter();model(torch.tensor(sample[None,:,:]));measured.append((time.perf_counter()-began)*1000)
                memory[family].append(sum(v.numel()*v.element_size() for v in model.parameters()))
            latency[family]+=measured
            all_predictions[family]+=[(int(t),list(map(float,q))) for t,q in zip(yt,p)]
            print(' ',family,'macro F1',round(metrics(yt,p)['macro_f1'],3),flush=True)
        # Outer test predictions from existing block-held-out experts.
        prob=np.stack([np.stack([engine.models[s].predict_proba(r['f'][s][None,:])[0] for s in A.EXPERTS]) for r in test])
        # Train the stacking model using inner whole-block out-of-fold predictions.
        meta_x=[];meta_y=[]
        for inner in sorted({r['block'] for r in train}):
            fit=[r for r in train if r['block']!=inner];valid=[r for r in train if r['block']==inner]
            models={s:A.train_expert([r['f'][s] for r in fit],[A.CLASSES[r['label']] for r in fit]) for s in A.EXPERTS}
            for r in valid:
                meta_x.append(np.concatenate([models[s].predict_proba(r['f'][s][None,:])[0] for s in A.EXPERTS]));meta_y.append(r['label'])
        late=LogisticRegression(C=1.,max_iter=1000,random_state=SEED).fit(meta_x,meta_y)
        late_p=late.predict_proba(prob.reshape(len(test),-1))
        for i,r in enumerate(test):
            ev=dict(experts={s:dict(p=prob[i,j],info={}) for j,s in enumerate(A.EXPERTS)},context={})
            radar,_=A.fuse(ev,'any_radar',engine.cfg);legacy,_=A.fuse(ev,'adaptive',engine.cfg)
            predictions=dict(wifi=prob[i,2],radar=radar,combined_legacy=legacy,confidence_weighted=weighted(prob[i:i+1])[0],learned_late=late_p[i])
            for k,p in predictions.items():fusion_predictions[k].append((r['label'],list(map(float,p))))
            for failure in failure_predictions:
                masked=set(A.RADARS) if failure=='both_radars' else {failure}
                failed=dict(experts={s:dict(p=None if s in masked else prob[i,j],info={}) for j,s in enumerate(A.EXPERTS)},context={})
                p,_=A.fuse(failed,'adaptive',engine.cfg)
                failure_predictions[failure].append((r['label'],list(map(float,p))))
            records.append(dict(trial=r['trial'],block=held,end_ns=r['end_ns'],truth=A.CLASSES[r['label']],probabilities={k:list(map(float,p)) for k,p in predictions.items()}))
    report=dict(schema='phantom-wifi-research-v1',status='EXPLORATORY_WITHIN_SESSION',
                caveat='One original-room visit/person/placement. Whole-trial block holdouts; not independent cross-room or cross-person validation. Architecture settings fixed before run. No deployment change.',
                cross_room=dict(status='NOT_MEASURED',reason='Bedroom recordings are unlabeled'),
                classes=list(A.CLASSES),epochs=epochs,seed=SEED,torch_version=torch.__version__,python=platform.python_version(),
                splits=split_manifest,normalization='Training-fold means/std only; per-packet amplitude gain normalization; time interpolation within gap-bounded 4 s windows',
                evaluation_hop_s=4,training_hop_s=1,common_valid_windows=True,
                excluded_trials=excluded,provenance=[dict(trial=t['recording_id'],manifest_sha256=t['manifest_sha256']) for t in trials],
                code_sha256=sha(Path(__file__)),models={},fusion={},sensor_failures={})
    for family,pairs in all_predictions.items():
        report['models'][family]=dict(metrics([v[0] for v in pairs],np.array([v[1] for v in pairs])),
            inference_median_ms=float(np.median(latency[family])),inference_p95_ms=float(np.quantile(latency[family],.95)),
            parameter_or_serialized_bytes=max(memory[family]),latency_scope='Model inference on precomputed input; excludes common feature extraction',
            memory_scope='Neural parameter bytes or serialized sklearn estimator bytes; not process RSS')
    for group,key in [(fusion_predictions,'fusion'),(failure_predictions,'sensor_failures')]:
        for name,pairs in group.items():
            y=[v[0] for v in pairs];p=np.array([v[1] for v in pairs]);m=metrics(y,p)
            confident=np.maximum(p[:,0],1-p[:,0])>=.65
            m['uncertainty_aware_coverage']=float(confident.mean())
            m['uncertainty_aware_occupancy_accuracy']=None if not confident.any() else float(accuracy_score(np.array(y)[confident]!=0,(1-p[confident,0])>=.5))
            report[key][name]=m
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    plot(report,out)
    return report


def plot(report,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(report['models']);f1=[report['models'][n]['macro_f1'] for n in names]
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    axs[0].bar(names,f1,color='#3276b5');axs[0].set_ylim(0,1);axs[0].set_ylabel('Macro F1');axs[0].tick_params(axis='x',rotation=35)
    axs[1].bar(names,[report['models'][n]['inference_median_ms'] for n in names],color='#37875d');axs[1].set_yscale('log');axs[1].set_ylabel('Median model inference (ms)');axs[1].tick_params(axis='x',rotation=35)
    fig.suptitle('CSI model comparison · whole-block holdouts · one original-room visit')
    fig.tight_layout();fig.savefig(out/'model-comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,name in zip(axes.flat,names):
        cm=np.array(report['models'][name]['confusion_matrix']);ax.imshow(cm,cmap='Blues');ax.set_title(name)
        ax.set_xticks(range(3),['Empty','Still','Walk']);ax.set_yticks(range(3),['Empty','Still','Walk'])
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
        ax.set_xlabel('Predicted');ax.set_ylabel('Actual')
    fig.suptitle('Held-out confusion matrices · exploratory within-session results');fig.tight_layout();fig.savefig(out/'confusion-matrices.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recordings',type=Path,default=Path('recordings/phase7/P7-S01'))
    p.add_argument('--deployment',type=Path,default=Path('experiments/phase8-adaptive-20261128/run-01'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=60)
    args=p.parse_args()
    run(args.recordings,args.deployment,args.output,args.epochs)
