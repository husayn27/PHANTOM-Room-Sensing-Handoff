import json, sys, numpy as np, collections
import phantom_five_prelim as P7
trials,_=P7.catalog("recordings/phase7/P7-S01")
T={t["recording_id"]:t for t in trials}
def arr(points,lo,hi):
    return np.array([(p["host_ns"],*(p["values"][k] for k in ("detection_distance_cm","moving_distance_cm","moving_energy","stationary_distance_cm","stationary_energy","reported_target_state"))) for p in points if p.get("values") and lo<=p["host_ns"]<=hi],float)
def live(root,b):
    out=[]
    for l in open(f"{root}/{b}/events.jsonl","rb"):
        if b'"kind":"packet"' not in l: continue
        p=json.loads(l)["payload"]; v=p.get("values")
        if v: out.append((p["host_ns"],*(v[k] for k in ("detection_distance_cm","moving_distance_cm","moving_energy","stationary_distance_cm","stationary_energy","reported_target_state"))))
    return np.array(out,float)
def report(name,a):
    d,md,me,sd,se,st=a[:,1],a[:,2],a[:,3],a[:,4],a[:,5],a[:,6]
    med=np.median(d[d>0]) if (d>0).any() else 0
    out=np.abs(d-med)>75
    runs=[];k=0
    for o in out:
        if o: k+=1
        elif k: runs.append(k);k=0
    if k: runs.append(k)
    g=lambda x:np.mean(np.isin(x,[75,150,225,300,375,450,525,600]))
    print(f"{name}: n={len(a)} med={med:.0f} zero={np.mean(d==0):.3f} >75cm-from-median={out.mean():.3f} runs(frames) med={np.median(runs) if runs else 0} max={max(runs) if runs else 0} n={len(runs)} | det on gate mult={g(d):.3f} stat on gate mult={g(sd):.3f} mov on gate mult={g(md):.3f} | det==stat {np.mean(d==sd):.2f} det==mov {np.mean(d==md):.2f}")
    # relation of det to stat/mov by state
    for s in (2,3):
        m=st==s
        if m.sum()>20: print(f"   state {s}: n={m.sum()} |det-stat| med {np.median(np.abs(d[m]-sd[m])):.0f} |det-mov| med {np.median(np.abs(d[m]-md[m])):.0f}  det-zero {np.mean(d[m]==0):.3f}")
    return d
for rid in ("B01-02-STATIONARY-A01","B02-02-STATIONARY-A01","B03-02-STATIONARY-A02","B03-06-ENVIRONMENT-A01","B02-06-ENVIRONMENT-A01"):
    t=T[rid]
    for r in ("radar1","radar2"):
        report(f"{rid[:22]} {r}",arr(t["points"][r],t["start_ns"]+2e9,t["end_ns"]-2e9))
for acq in ("acquisition-02","acquisition-03"):
    for r in ("radar1","radar2"):
        report(f"{acq} {r}",live(f"experiments/phase7-recovery-20261128/{acq}",r))
