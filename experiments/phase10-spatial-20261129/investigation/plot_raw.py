"""Raw LD2410C ranges, energies and target state for two still trials and two live acquisitions (run from the repo root)."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import phantom_five_prelim as P7
HERE=os.path.dirname(os.path.abspath(__file__))
trials,_=P7.catalog("recordings/phase7/P7-S01"); T={t["recording_id"]:t for t in trials}
K=("detection_distance_cm","moving_distance_cm","moving_energy","stationary_distance_cm","stationary_energy","reported_target_state")
def arr(points): return np.array([(p["host_ns"],*(p["values"][k] for k in K)) for p in points if p.get("values")],float)
def live(root,b):
    out=[]
    for l in open(f"{root}/{b}/events.jsonl","rb"):
        if b'"kind":"packet"' not in l: continue
        p=json.loads(l)["payload"]; v=p.get("values")
        if v: out.append((p["host_ns"],*(v[k] for k in K)))
    return np.array(out,float)
def fig(name,data,t0,out):
    f,ax=plt.subplots(4,1,figsize=(14,10),sharex=True)
    for i,r in enumerate(("radar1","radar2")):
        a=data[r]; t=(a[:,0]-t0)/1e9
        ax[2*i].plot(t,a[:,2]/100,".",ms=2,c="tab:orange",label="moving dist")
        ax[2*i].plot(t,a[:,4]/100,".",ms=2,c="tab:green",label="stationary dist")
        ax[2*i].plot(t,a[:,1]/100,"-",lw=.8,c="k",label="detection dist")
        ax[2*i].set_ylabel(f"{r} m"); ax[2*i].set_ylim(-.1,6.2); ax[2*i].legend(loc="upper right",fontsize=7)
        for g in np.arange(.75,6.1,.75): ax[2*i].axhline(g,c="grey",lw=.3)
        ax[2*i+1].plot(t,a[:,3],c="tab:orange",lw=.7,label="moving energy"); ax[2*i+1].plot(t,a[:,5],c="tab:green",lw=.7,label="stationary energy")
        ax[2*i+1].plot(t,a[:,6]*25,c="tab:purple",lw=.7,label="target state x25"); ax[2*i+1].legend(loc="upper right",fontsize=7)
    ax[0].set_title(name); ax[-1].set_xlabel("s")
    f.tight_layout(); f.savefig(out,dpi=80); plt.close(f)
for rid in ("B02-02-STATIONARY-A01","B03-02-STATIONARY-A02"):
    t=T[rid]; fig(rid,{r:arr(t["points"][r]) for r in ("radar1","radar2")},t["start_ns"],f"{HERE}/raw-{rid}.png")
for acq in ("acquisition-02","acquisition-03"):
    d={r:live(f"experiments/phase7-recovery-20261128/{acq}",r) for r in ("radar1","radar2")}
    fig(acq,d,min(d[r][0,0] for r in d),f"{HERE}/raw-{acq}.png")
