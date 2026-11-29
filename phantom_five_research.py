"""Real-only five-stream readiness and prespecified grouped RF/1D-CNN comparison.

Reuses existing fit, calibration, leakage validation, metrics and checkpoints.
No automatic deployment or claims from fixtures. Test exposure is one-shot.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import itertools
import time

import numpy as np

from phantom_five import SCHEMA, RATES, CLASSES, COHORT, aligned, inspect_trial
from phantom_recording import sha, write_new
from phantom_research import validate_split, PARTS
from phantom_train import fit_model, probabilities, predictions, save_checkpoint
from csi_evaluation import TemperatureCalibration, select_threshold, classification_metrics, recording_report

MODALITIES = dict(csi_only=["csi1"],radar1_only=["radar1"],radar2_only=["radar2"],
                  dual_radar=["radar1","radar2"],full=list(RATES))
WIDTHS = dict(radar1=8,radar2=8,csi1=57,accelerometer1=3,light1=1)
CODE = ("phantom_five.py","phantom_five_research.py","phantom_train.py","phantom_research.py","csi_evaluation.py")


def inventory(root):
    records=[];excluded=[]
    for file in sorted(Path(root).rglob("session.json")):
        folder=file.parent
        doc=json.loads(file.read_text())
        if doc.get("schema")!=SCHEMA:continue
        try:
            m=json.loads((folder/"manifest.json").read_text())
            review=json.loads((folder/"review.json").read_text())
            if (doc["mode"]!="LIVE" or doc["cohort"]!=COHORT or not m["quality"]["valid"]
                    or not review["followed"] or review["manifest_sha256"]!=sha(folder/"manifest.json")
                    or doc["metadata"]["static_label"] not in CLASSES):
                raise ValueError("Unapproved, failed-quality, or event/disturbance-only trial")
            meta=doc["metadata"]
            records.append(dict(source=str(folder.resolve()),session_id=meta["session"],room=meta["room"],
                participants=meta["participants"],recording_id=meta["recording"],label=meta["static_label"],
                start_t=m["start_ns"]/1e9,end_t=m["end_ns"]/1e9,
                acquisition_domain=doc["source"]["clock_domain"],
                files={n:sha(folder/n) for n in ("manifest.json","review.json","session.json")}))
        except (OSError,ValueError,KeyError) as exc:
            excluded.append(dict(source=str(folder),reason=str(exc)))
    return records,excluded


def checked_split(records,plan):
    parts=validate_split(records,plan)
    for a,b in itertools.combinations(parts.values(),2):
        for x in a:
            for y in b:
                if (x["acquisition_domain"]==y["acquisition_domain"]
                        and max(x["start_t"],y["start_t"])<min(x["end_t"],y["end_t"])):
                    raise ValueError("Overlapping acquisition time crosses partitions")
    return parts


def readiness(root):
    records,excluded=inventory(root)
    counts={}
    for r in records:counts.setdefault(r["session_id"],Counter())[r["label"]]+=1
    complete=[s for s,c in counts.items() if all(c[k]>=3 for k in CLASSES)]
    return dict(status="READY_FOR_EXPLICIT_SPLIT" if len(complete)>=5 else "BLOCKED",
                accepted_static_recordings=len(records),counts=counts,complete_sessions=complete,
                required="At least 5 independent visits, >=3 accepted trials of each static class per visit; 2 train + validation + calibration + held-out test",
                excluded=excluded,metrics=None,trained=False)


def channels(sid,v):
    if sid=="csi1":return v["spectrum"]+[v["rssi"]]
    if sid=="accelerometer1":return v["xyz_m_s2"]
    if sid=="light1":return [v["adc_raw"]]
    return [float(v["reported_presence"]),float(v["moving_target"]),float(v["stationary_target"]),
            v["moving_distance_cm"]/100,v["stationary_distance_cm"]/100,
            v["detection_distance_cm"]/100,v["moving_energy"]/100,v["stationary_energy"]/100]


def extract(records):
    rows=[]
    for r in records:
        checked=inspect_trial(r["source"])
        if not checked["review"] or not checked["review"]["followed"] or not checked["manifest"]["quality"]["valid"]:
            raise ValueError("Recording is no longer approved")
        m=checked["manifest"];points=checked["points"]
        # Four-second non-overlapping windows with two-second boundary guards.
        for begin in range(m["start_ns"]+2_000_000_000,m["end_ns"]-6_000_000_000+1,4_000_000_000):
            snaps=[aligned(points,begin+i*200_000_000) for i in range(20)]
            valid=all(s["valid"] for s in snaps)
            tensor=(np.array([[x for sid in RATES for x in channels(sid,s["values"][sid])]
                              for s in snaps],dtype=np.float32).T if valid else None)
            rows.append(dict(r,start_t=begin/1e9,end_t=(begin+4_000_000_000)/1e9,
                             valid=valid,tensor=tensor))
    return rows


def select_rows(rows,ids,mean=None,scale=None):
    ranges={};offset=0
    for sid,width in WIDTHS.items():ranges[sid]=list(range(offset,offset+width));offset+=width
    indices=[i for sid in ids for i in ranges[sid]]
    valid=[r for r in rows if r["valid"]]
    if not valid:raise ValueError("No complete aligned windows")
    if mean is None:
        data=np.concatenate([r["tensor"][indices] for r in valid],axis=1)
        mean=data.mean(axis=1);scale=np.maximum(data.std(axis=1),1e-6)
    out=[]
    for r in valid:
        tensor=((r["tensor"][indices]-mean[:,None])/scale[:,None]).astype(np.float32)
        features=np.concatenate([tensor.mean(1),tensor.std(1),tensor.max(1)-tensor.min(1)])
        out.append(dict(r,tensor=tensor,features=features))
    return out,mean,scale


def freeze(root,split,output,trees=200,epochs=30):
    records,_=inventory(root)
    ready=readiness(root)
    if ready["status"]!="READY_FOR_EXPLICIT_SPLIT":raise ValueError(ready["required"])
    plan=json.loads(Path(split).read_text())
    if plan.get("independent_visits_confirmed") is not True:
        raise ValueError("Operator must confirm separate visits, not renamed blocks")
    checked_split(records,plan)
    if not 1<=trees<=2000 or not 1<=epochs<=1000:raise ValueError("Invalid training budget")
    # A single ledger for this real dataset prevents resetting exposure via a new output name.
    ledger=Path(root).resolve()/"five-research-lock.json"
    if ledger.exists():raise ValueError("Dataset already frozen; do not reuse its test set for tuning")
    frozen=dict(schema="phantom-five-research-freeze-v1",dataset=str(Path(root).resolve()),
                records=records,plan=plan,trees=trees,epochs=epochs,
                modalities=MODALITIES,families=["rf","cnn"],
                code={n:sha(Path(__file__).with_name(n)) for n in CODE})
    write_new(output,frozen)
    write_new(ledger,dict(freeze_path=str(Path(output).resolve()),sha256=sha(output)))
    return frozen


def compare(frozen_path,output,allow_test_exposure=False):
    if not allow_test_exposure:raise ValueError("Explicit held-out test exposure approval required")
    frozen_path=Path(frozen_path);f=json.loads(frozen_path.read_text())
    ledger=Path(f["dataset"])/"five-research-lock.json"
    if json.loads(ledger.read_text())["sha256"]!=sha(frozen_path):raise ValueError("Freeze changed")
    if any(sha(Path(__file__).with_name(n))!=h for n,h in f["code"].items()):raise ValueError("Frozen code changed")
    records=f["records"]
    if any(sha(Path(r["source"])/n)!=h for r in records for n,h in r["files"].items()):
        raise ValueError("Frozen recording metadata changed")
    parts=checked_split(records,f["plan"])
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_new(Path(f["dataset"])/"five-test-exposure.json",
              dict(freeze_sha256=sha(frozen_path),output=str(output.resolve()),sessions=f["plan"]["test"]))
    # No model tuning, feature selection or normalization sees held-out test windows.
    rows={p:extract(parts[p]) for p in PARTS}
    classes=sorted(CLASSES)
    reports=[]
    for modality,ids in MODALITIES.items():
        train,mean,scale=select_rows(rows["train"],ids)
        selected={"train":train}
        for p in ("validation","calibration","test"):selected[p],_,_=select_rows(rows[p],ids,mean,scale)
        if any({r["label"] for r in v}!=set(classes) for v in selected.values()):
            raise ValueError("Every partition requires aligned windows of all four classes")
        for family in ("rf","cnn"):
            config=dict(trees=f["trees"],leaf=2,epochs=f["epochs"],lr=.001)
            model,diagnostics=fit_model(family,train,selected["validation"],classes,config)
            cal=selected["calibration"]
            raw=probabilities(model,family,cal,classes)
            calibration=TemperatureCalibration().fit(raw,cal,train+selected["validation"],f["plan"]["test"])
            policy=select_threshold(calibration.transform(raw),cal,classes,
                fit_rows=train+selected["validation"],calibration_sessions=f["plan"]["calibration"],
                frozen_test_sessions=f["plan"]["test"])
            threshold=policy["selected"]["threshold"] if policy["selected"] else None
            test=selected["test"];probs=calibration.transform(probabilities(model,family,test,classes))
            preds=predictions(probs,test,classes,threshold)
            # Missing/alignment-invalid test windows remain UNKNOWN in denominators.
            lookup={(r["source"],r["start_t"]):p for r,p in zip(test,preds)}
            all_test=rows["test"]
            all_preds=[lookup.get((r["source"],r["start_t"]),"UNKNOWN") for r in all_test]
            times=[]
            for i in range(23):
                start=time.perf_counter();probabilities(model,family,test[:1],classes)
                if i>=3:times.append((time.perf_counter()-start)*1000)
            name=modality+"-"+family
            save_checkpoint(output/name,model,family,dict(
                classes=classes,input_shape=list(train[0]["tensor"].shape) if family=="cnn" else [len(train[0]["features"])],
                modality=modality,sensors=ids,mean=mean.tolist(),scale=scale.tolist(),
                temperature=calibration.temperature,threshold=threshold,cohort=COHORT,
                freeze_sha256=sha(frozen_path),diagnostics=diagnostics,mode="LIVE",
                deployable=False,sensor_contributions=None))
            reports.append(dict(name=name,window_metrics=classification_metrics(
                [r["label"] for r in all_test],all_preds,classes),
                **recording_report(all_test,all_preds,classes,repetitions=0),
                latency_median_ms=float(np.median(times)),latency_p95_ms=float(np.percentile(times,95)),
                latency_scope="CPU inference from precomputed one-window input; excludes acquisition/preprocessing",
                threshold=threshold,calibration_policy=policy,
                alignment_rejected_windows={p:sum(not r["valid"] for r in rows[p]) for p in PARTS}))
    result=dict(reports=reports,real_held_out_recordings=True,deployable=False,
                group_by=f["plan"]["group_by"],partitions={p:f["plan"][p] for p in PARTS},
                participant_generalization="participant" in f["plan"]["group_by"],
                room_generalization="room" in f["plan"]["group_by"],
                contributions="Modality ablations, not causal per-sensor attribution",
                selection="Report every prespecified comparison; no selection on test results")
    write_new(output/"results.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("audit");a.add_argument("root",type=Path)
    a=sub.add_parser("freeze");a.add_argument("root",type=Path);a.add_argument("split",type=Path);a.add_argument("output",type=Path)
    a=sub.add_parser("compare");a.add_argument("frozen",type=Path);a.add_argument("output",type=Path)
    a.add_argument("--allow-test-exposure",action="store_true")
    args=p.parse_args()
    result=(readiness(args.root) if args.command=="audit" else freeze(args.root,args.split,args.output)
            if args.command=="freeze" else compare(args.frozen,args.output,args.allow_test_exposure))
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
