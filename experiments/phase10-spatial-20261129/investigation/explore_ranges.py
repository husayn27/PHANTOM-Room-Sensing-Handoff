import numpy as np, phantom_five_prelim as P7, collections
trials,_=P7.catalog("recordings/phase7/P7-S01")
for t in sorted(trials,key=lambda t:t["recording_id"]):
    print("==",t["recording_id"],t["kind"],t["label"],t["activity"],"dur",t["duration_s"])
    for r in ("radar1","radar2"):
        v=[p["values"] for p in t["points"][r] if p.get("values") and t["start_ns"]+2e9<=p["host_ns"]<=t["end_ns"]-2e9]
        dd=np.array([x["detection_distance_cm"] for x in v]); md=np.array([x["moving_distance_cm"] for x in v]); sd=np.array([x["stationary_distance_cm"] for x in v])
        me=np.array([x["moving_energy"] for x in v]); se=np.array([x["stationary_energy"] for x in v]); st=collections.Counter(x["reported_target_state"] for x in v)
        q=lambda a:np.percentile(a,[5,50,95]).round(0).tolist()
        jumps=np.abs(np.diff(dd)); 
        print(f"  {r} n={len(v)} state={dict(st)} det{q(dd)} sd={dd.std():.0f} | mov{q(md)} me{q(me)} | stat{q(sd)} se{q(se)} | det jumps>50cm {int((jumps>50).sum())} uniq det {len(set(dd))}")
