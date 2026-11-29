import numpy as np, phantom_five_prelim as P7
trials,_=P7.catalog("recordings/phase7/P7-S01")
tot=dict(gm=[0,0],ng=[0,0])
for t in trials:
    if t["label"]!="STATIONARY": continue
    for r in ("radar1","radar2"):
        v=[p["values"] for p in t["points"][r] if p.get("values") and t["start_ns"]+2e9<=p["host_ns"]<=t["end_ns"]-2e9]
        ds=np.array([x["stationary_distance_cm"] for x in v if x["reported_target_state"] in (2,3)]); med=np.median(ds)
        md=np.array([x["moving_distance_cm"] for x in v if x["reported_target_state"] in (1,3) and x["moving_energy"]>0])
        for arr in (ds,md):
            gm=arr%75==0; out=np.abs(arr-med)>60
            tot["gm"][0]+=int((gm&out).sum()); tot["gm"][1]+=int(gm.sum()); tot["ng"][0]+=int((~gm&out).sum()); tot["ng"][1]+=int((~gm).sum())
        jumps=np.abs(np.diff(ds)); print(t["recording_id"][:22],r,"stat-dist frame jumps>=75cm:",int((jumps>=75).sum()),"of",len(jumps),"| inlier std (|d-med|<=60) %.0f cm"%np.std(ds[np.abs(ds-med)<=60]))
print("outlier rate: gate-multiple values %d/%d = %.2f ; other values %d/%d = %.2f"%(tot["gm"][0],tot["gm"][1],tot["gm"][0]/tot["gm"][1],tot["ng"][0],tot["ng"][1],tot["ng"][0]/tot["ng"][1]))
