"""Phase 8 evaluation: preserved phase 7 models versus the adaptive engine on the same held-out windows.

Leave-one-block-out with complete trials assigned before windowing. Scenarios named sim_* are software
simulations applied to copies of recorded data and are labeled SIMULATED everywhere. Phase 7 checkpoints,
results and recordings are read only.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import phantom_five_prelim as P7
from csi_evaluation import classification_metrics
from phantom_adaptive import (CAVEAT, CLASSES, EXPERTS, FUSION, RADARS, STATUS, STEPS, STEP_NS, Engine,
                              csi_features, occupancy, radar_features, reference_context, save_models,
                              train_expert, versions, load_engine)
from phantom_recording import write_new
from phantom_train import fit_model, probabilities

PHASE7_RUN = Path(__file__).with_name("experiments")/"phase7-prelim-20261128"/"run-02"
ORIGINAL = dict(p7_dual_cnn=("dual_radar", "cnn"), p7_dual_rf=("dual_radar", "rf"),
                p7_full_rf=("full", "rf"), p7_csi_rf=("csi_only", "rf"))
CSI_VARIANTS = ("dynamic", "shape")
SCENARIOS = {
    "recorded": dict(simulated=False, description="Recorded data, unmodified"),
    "sim_radar1_missing": dict(simulated=True, kind="missing", sensors=["radar1"], description="SIMULATED: radar 1 stream removed"),
    "sim_radar2_missing": dict(simulated=True, kind="missing", sensors=["radar2"], description="SIMULATED: radar 2 stream removed"),
    "sim_radars_missing": dict(simulated=True, kind="missing", sensors=["radar1", "radar2"], description="SIMULATED: both radar streams removed"),
    "sim_csi_missing": dict(simulated=True, kind="missing", sensors=["csi1"], description="SIMULATED: CSI stream removed"),
    "sim_context_missing": dict(simulated=True, kind="missing", sensors=["accelerometer1", "light1"], description="SIMULATED: accelerometer and light removed"),
    "sim_csi_drop_30": dict(simulated=True, kind="drop", fraction=.3, description="SIMULATED: 30% of CSI packets randomly dropped"),
    "sim_csi_drop_50": dict(simulated=True, kind="drop", fraction=.5, description="SIMULATED: 50% of CSI packets randomly dropped"),
    "sim_radar1_blind": dict(simulated=True, kind="blind", sensor="radar1",
                             description="SIMULATED: radar 1 replaced by its same-block empty-room recording (person outside radar 1 coverage)"),
    "sim_radar2_blind": dict(simulated=True, kind="blind", sensor="radar2",
                             description="SIMULATED: radar 2 replaced by its same-block empty-room recording (person outside radar 2 coverage)"),
}
EVENT_SCENARIOS = ("recorded", "sim_radar1_missing", "sim_radar2_missing", "sim_radars_missing", "sim_csi_missing", "sim_csi_drop_50")
FUSED = ("adaptive", "any_radar", "mean", "firmware_or")
OCCUPANCY_ONLY = ("firmware_or",)


def apply(trial, name, empties):
    s, pts = SCENARIOS[name], dict(trial["points"])
    if s.get("kind") == "missing":
        for sid in s["sensors"]:
            pts[sid] = []
    elif s.get("kind") == "drop":
        seed = int(hashlib.sha256((trial["recording_id"]+name).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        pts["csi1"] = [p for p in pts["csi1"] if rng.random() >= s["fraction"]]
    elif s.get("kind") == "blind":
        sid, empty = s["sensor"], empties[trial["block"]]
        shift = trial["start_ns"]-empty["start_ns"]
        pts[sid] = [dict(p, host_ns=p["host_ns"]+shift) for p in empty["points"][sid]
                    if trial["start_ns"] <= p["host_ns"]+shift < trial["end_ns"]]
    return pts


def begins(trial, hop_ns):
    first = trial["start_ns"]+P7.GUARD_NS
    return list(range(first, trial["end_ns"]-P7.GUARD_NS-P7.WINDOW_NS+1, hop_ns))


def end_of(begin):
    return begin+(STEPS-1)*STEP_NS


def evidence_at(pts, end):
    """Expert features for both radars and every CSI variant, computed once per window."""
    out = {}
    for r in RADARS:
        out[r] = radar_features([p for p in pts[r] if p["values"] is not None], end)
    for v in CSI_VARIANTS:
        out["csi_"+v] = csi_features(pts["csi1"], end, v)
    return out


def assemble(features, models, variant, ctx):
    ex = {}
    for sid in EXPERTS:
        key = sid if sid in RADARS else "csi_"+variant
        f, info = features[key]
        if f is None:
            need = (f"{info['steps']}/{STEPS} fresh radar samples" if sid in RADARS
                    else f"{info['packets']}/{info['expected']} CSI packets")
            ex[sid] = dict(p=None, info=info, reason="Insufficient data: "+need)
        else:
            ex[sid] = dict(p=models[key].predict_proba(f[None, :])[0], info=info, reason=None)
    return dict(experts=ex, context=ctx)


def score(truth, pred, occupancy_only=False):
    """occupancy_only predictions are VACANT/OCCUPIED/UNKNOWN rather than class labels."""
    occupied = [i for i, t in enumerate(truth) if t != "EMPTY"]
    empty = [i for i, t in enumerate(truth) if t == "EMPTY"]
    occ = list(pred) if occupancy_only else [occupancy(p) for p in pred]
    out = dict(n=len(truth), unknown_rate=sum(o == "UNKNOWN" for o in occ)/len(truth),
               occupancy_accuracy=sum(occupancy(t) == o for t, o in zip(truth, occ))/len(truth),
               false_empty_rate=sum(occ[i] == "VACANT" for i in occupied)/len(occupied) if occupied else None,
               missed_occupied_rate=sum(occ[i] != "OCCUPIED" for i in occupied)/len(occupied) if occupied else None,
               false_occupied_rate=sum(occ[i] == "OCCUPIED" for i in empty)/len(empty) if empty else None,
               accuracy=None, macro_f1=None, confusion=None)
    if not occupancy_only:
        m = classification_metrics(truth, pred, CLASSES)
        out.update(accuracy=sum(t == p for t, p in zip(truth, pred))/len(truth), macro_f1=m["macro_f1"], confusion=m["confusion"])
    return out


def train_fold(train, feature_cache, rows7):
    models = {}
    for key in RADARS+tuple("csi_"+v for v in CSI_VARIANTS):
        x, y = [], []
        for t in train:
            for f, _ in feature_cache[t["recording_id"]][key]:
                if f is not None:
                    x.append(f)
                    y.append(t["label"])
        models[key] = train_expert(x, y)
    originals = {}
    rows = [r for t in train for r in rows7[t["recording_id"]]]
    for name, (modality, family) in ORIGINAL.items():
        ids = P7.MODALITIES[modality]
        prepared, mean, scale = P7.prepare(rows, ids)
        fit = [r for r in prepared if r["valid"]]
        model, _ = fit_model(family, fit, fit, list(CLASSES), P7.CONFIG)
        originals[name] = (model, family, ids, mean, scale)
    return models, originals


def original_predict(originals, streams):
    out = {}
    for name, (model, family, ids, mean, scale) in originals.items():
        if any(streams[s] is None for s in ids):
            out[name] = "UNKNOWN"
            continue
        rows, _, _ = P7.prepare([dict(streams=streams)], ids, mean, scale)
        out[name] = CLASSES[int(probabilities(model, family, rows, list(CLASSES))[0].argmax())]
    return out


def csi_investigation(static, feature_cache, rows7):
    from sklearn.ensemble import RandomForestClassifier
    table = []
    for t in static:
        c = [p["values"] for p in t["points"]["csi1"] if p["values"]]
        motions = [info["motion"] for f, info in feature_cache[t["recording_id"]]["csi_dynamic"] if f is not None]
        table.append(dict(recording_id=t["recording_id"], block=t["block"], label=t["label"],
                          rssi_dbm=float(np.mean([v["rssi"] for v in c])),
                          amplitude=float(np.mean([np.mean(v["spectrum"]) for v in c])),
                          motion_index=float(np.median(motions))))
    by = {(r["block"], r["label"]): r for r in table}
    blocks = sorted({t["block"] for t in static})
    effect = {f"B{b:02}": dict(rssi_stationary_minus_empty_db=by[(b, "STATIONARY")]["rssi_dbm"]-by[(b, "EMPTY")]["rssi_dbm"],
                               rssi_walking_minus_empty_db=by[(b, "WALKING")]["rssi_dbm"]-by[(b, "EMPTY")]["rssi_dbm"])
              for b in blocks}
    feature_sets = {"phase7_v1": {t["recording_id"]: [P7.features(r["streams"]["csi1"]) if r["streams"]["csi1"] is not None else None
                                                      for r in rows7[t["recording_id"]]] for t in static}}
    for v in CSI_VARIANTS:
        feature_sets["v2_"+v] = {t["recording_id"]: [f for f, _ in feature_cache[t["recording_id"]]["csi_"+v]] for t in static}
    identifiability, eta = {}, {}
    for name, sets in feature_sets.items():
        accs = []
        for held in CLASSES:
            x, y, tx, ty = [], [], [], []
            for t in static:
                for f in sets[t["recording_id"]]:
                    if f is None:
                        continue
                    (tx if t["label"] == held else x).append(f)
                    (ty if t["label"] == held else y).append(t["block"])
            m = RandomForestClassifier(n_estimators=200, random_state=1729, n_jobs=1).fit(x, y)
            accs.append(float(np.mean(m.predict(tx) == np.array(ty))))
        identifiability[name] = dict(per_held_out_class=dict(zip(CLASSES, accs)), mean=float(np.mean(accs)), chance=1/len(blocks))
        means = {(t["block"], t["label"]): np.mean([f for f in sets[t["recording_id"]] if f is not None], 0) for t in static}
        grid = np.array([[means[(b, c)] for c in CLASSES] for b in blocks])
        total = ((grid-grid.mean((0, 1)))**2).sum((0, 1))
        ok = total > 1e-12
        block_ss = (len(CLASSES)*((grid.mean(1)-grid.mean((0, 1)))**2).sum(0))[ok]/total[ok]
        class_ss = (len(blocks)*((grid.mean(0)-grid.mean((0, 1)))**2).sum(0))[ok]/total[ok]
        eta[name] = dict(median_block_share=float(np.median(block_ss)), median_class_share=float(np.median(class_ss)),
                         features=int(ok.sum()))
    return dict(per_trial=table, static_person_effect=effect, block_identifiability=identifiability,
                variance_share=eta,
                basis=("Block identifiability: random forest predicts the recording block from CSI windows, trained on two "
                       "classes and tested on the third. High accuracy means a block signature unrelated to the class. "
                       "Variance share: per-trial feature means in the 3 block x 3 class grid."))


def summarize(records, methods):
    out = {}
    for scenario in SCENARIOS:
        out[scenario] = {}
        for m in methods:
            rows = [r for r in records if r["scenario"] == scenario]
            out[scenario][m] = score([r["truth"] for r in rows], [r["pred"][m] for r in rows], m in OCCUPANCY_ONLY)
    return out


def events(event_trials, engine_models, variant, reference, phase7_run):
    scorers = {n: P7.Scorer(phase7_run/"models"/n) for n in ("dual_radar-cnn", "full-rf", "context_only-rf")}
    names = dict(p7_dual_cnn="dual_radar-cnn", p7_full_rf="full-rf", p7_context_rf="context_only-rf")
    engine = Engine({s: None for s in EXPERTS}, reference, variant)
    out = []
    for trial in event_trials:
        for scenario in EVENT_SCENARIOS:
            pts = apply(trial, scenario, {})
            timeline = []
            for begin in begins(trial, P7.TRAIN_HOP_NS):
                end = end_of(begin)
                f = evidence_at(pts, end)
                ctx = Engine.evidence(engine, {"accelerometer1": pts["accelerometer1"], "light1": pts["light1"]},
                                      end, mask=set(EXPERTS))["context"]
                ev = assemble(f, engine_models, variant, ctx)
                pred = {s: engine.decide(ev, s)["label"] if s not in OCCUPANCY_ONLY else engine.decide(ev, s)["occupancy"]
                        for s in FUSED}
                streams = P7.window(pts, begin)
                for m, n in names.items():
                    q, _ = scorers[n].score(streams)
                    pred[m] = "UNKNOWN" if q is None else CLASSES[int(q.argmax())]
                pred["csi_expert"] = "UNKNOWN" if ev["experts"]["csi1"]["p"] is None else CLASSES[int(ev["experts"]["csi1"]["p"].argmax())]
                timeline.append(dict(offset_s=(begin-trial["start_ns"])/1e9, eval=(begin-begins(trial, P7.TRAIN_HOP_NS)[0]) % P7.EVAL_HOP_NS == 0,
                                     pred=pred, context_flags=ctx["flags"]))
            methods = list(timeline[0]["pred"])
            item = dict(recording_id=trial["recording_id"], activity=trial["activity"], scenario=scenario,
                        simulated=SCENARIOS[scenario]["simulated"], notes=trial["notes"],
                        context_flag_fraction=sum(bool(t["context_flags"]) for t in timeline)/len(timeline))
            if trial["activity"] == "ENVIRONMENT":
                truth = "OCCUPIED" if trial["count"] else "VACANT"
                chosen = [t for t in timeline if t["eval"]]
                item.update(reference=truth, windows=len(chosen), occupancy_agreement={
                    m: sum((t["pred"][m] if m in OCCUPANCY_ONLY else occupancy(t["pred"][m])) == truth for t in chosen)/len(chosen)
                    for m in methods})
            else:
                phases = []
                for truth, a, b in P7.ENTRY_EXIT_REFERENCE:
                    chosen = [t for t in timeline if a <= t["offset_s"] and t["offset_s"]+P7.WINDOW_NS/1e9 <= b]
                    phases.append(dict(reference=truth, interval_s=[a, b], windows=len(chosen), agreement={
                        m: sum((t["pred"][m] if m in OCCUPANCY_ONLY else occupancy(t["pred"][m])) == truth for t in chosen)/len(chosen)
                        if chosen else None for m in methods}))
                item.update(phases=phases, basis="Planned cue times only, not measured crossings")
            item["timeline"] = timeline
            out.append(item)
    return out


def latency(engine, trial, repetitions=60):
    ends = [end_of(b) for b in begins(trial, P7.TRAIN_HOP_NS)]
    times = []
    for i in range(repetitions+5):
        out = engine.step(trial["points"], ends[i % len(ends)])
        if i >= 5:
            times.append(out["compute_ms"])
    return dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                scope="Engine step from raw receipt buffers: 3 expert feature extractions, 3 forests, context, fusion, explanation",
                host=versions())


def run(root, output, phase7_run=PHASE7_RUN):
    output, phase7_run = Path(output), Path(phase7_run)
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    trials, excluded = P7.catalog(root)
    static = [t for t in trials if t["kind"] == "static"]
    event_trials = [t for t in trials if t["kind"] == "event"]
    empties = {t["block"]: t for t in static if t["label"] == "EMPTY"}
    rows7 = {t["recording_id"]: P7.trial_windows(t) for t in static}
    feature_cache = {}
    for t in static:
        feature_cache[t["recording_id"]] = {}
        for b in begins(t, P7.TRAIN_HOP_NS):
            f = evidence_at(t["points"], end_of(b))
            for k, v in f.items():
                feature_cache[t["recording_id"]].setdefault(k, []).append(v)
    blocks = sorted({t["block"] for t in static})
    records, fold_models, phase7_check = [], {}, []
    for held in blocks:
        train = [t for t in static if t["block"] != held]
        test = [t for t in static if t["block"] == held]
        if {t["recording_id"] for t in train} & {t["recording_id"] for t in test}:
            raise ValueError("A trial appears in both training and test")
        models, originals = train_fold(train, feature_cache, rows7)
        fold_models[held] = (models, [t["recording_id"] for t in train])
        reference = reference_context(train)
        engine = Engine({s: None for s in EXPERTS}, reference)
        for scenario in SCENARIOS:
            for t in test:
                pts = apply(t, scenario, empties)
                for b in begins(t, P7.EVAL_HOP_NS):
                    end = end_of(b)
                    f = evidence_at(pts, end)
                    ctx = engine.evidence({"accelerometer1": pts["accelerometer1"], "light1": pts["light1"]},
                                          end, mask=set(EXPERTS))["context"]
                    pred = original_predict(originals, P7.window(pts, b))
                    for v in CSI_VARIANTS:
                        ev = assemble(f, models, v, ctx)
                        p = ev["experts"]["csi1"]["p"]
                        pred["csi_v2_"+v] = "UNKNOWN" if p is None else CLASSES[int(p.argmax())]
                        for s in FUSED:
                            d = engine.decide(ev, s)
                            pred[f"{s}@{v}"] = d["occupancy"] if s in OCCUPANCY_ONLY else d["label"]
                    for r in RADARS:
                        e = assemble(f, models, "dynamic", ctx)["experts"][r]["p"]
                        pred[r+"_expert"] = "UNKNOWN" if e is None else CLASSES[int(e.argmax())]
                    records.append(dict(scenario=scenario, held_out_block=held, recording_id=t["recording_id"],
                                        offset_s=(b-t["start_ns"])/1e9, truth=t["label"], pred=pred,
                                        context_flags=ctx["flags"]))
    csi_scores = {v: score([r["truth"] for r in records if r["scenario"] == "recorded"],
                           [r["pred"]["csi_v2_"+v] for r in records if r["scenario"] == "recorded"])["macro_f1"]
                  for v in CSI_VARIANTS}
    variant = max(CSI_VARIANTS, key=lambda v: (round(csi_scores[v], 2), v == "dynamic"))
    for r in records:
        for s in FUSED:
            r["pred"][s] = r["pred"][f"{s}@{variant}"]
    methods = list(ORIGINAL)+["csi_v2_dynamic", "csi_v2_shape", "radar1_expert", "radar2_expert"]+list(FUSED)
    static_results = summarize(records, methods)
    previous = json.loads((phase7_run/"results.json").read_text())
    original = {(w["recording_id"], w["offset_s"]): w["predicted"] for rep in previous["reports"]
                if rep["name"] == "dual_radar-cnn" for w in rep["window_predictions"]}
    mine = {(r["recording_id"], r["offset_s"]): r["pred"]["p7_dual_cnn"] for r in records if r["scenario"] == "recorded"}
    phase7_check = dict(windows=len(original), identical=mine == original)
    # Final experts (all static trials) for live use and events; hold-out sets for honest replay.
    final_models, _ = train_fold(static, feature_cache, rows7)
    reference = reference_context(static)
    sets = {"final": dict(experts=save_models(output/"models"/"final", {s: final_models[s if s in RADARS else "csi_"+variant] for s in EXPERTS}),
                          training_trials=[t["recording_id"] for t in static], held_out_block=None)}
    for held, (models, ids) in fold_models.items():
        sets[f"holdout-B{held:02}"] = dict(experts=save_models(output/"models"/f"holdout-B{held:02}",
                                                               {s: models[s if s in RADARS else "csi_"+variant] for s in EXPERTS}),
                                           training_trials=ids, held_out_block=held)
    deployment = dict(status=STATUS, caveat=CAVEAT, classes=list(CLASSES), csi_variant=variant, config=FUSION,
                      reference=reference, versions=versions(), model_sets=sets, strategy="adaptive",
                      replay_rule="Static trials of block k use holdout-Bk experts; event trials use final experts (never trained on events)")
    write_new(output/"deployment.json", deployment)
    engine, _ = load_engine(output)
    event_results = events(event_trials, {**{r: final_models[r] for r in RADARS}, "csi_"+variant: final_models["csi_"+variant]},
                           variant, reference, phase7_run)
    static_flags = sum(bool(r["context_flags"]) for r in records if r["scenario"] == "recorded")
    investigation = csi_investigation(static, feature_cache, rows7)
    timing = latency(engine, next(t for t in static if t["label"] == "WALKING"))
    rec = static_results["recorded"]
    headline = dict(
        status=STATUS, csi_variant=variant, phase7_reproduced=phase7_check["identical"],
        static_recorded={m: dict(macro_f1=rec[m]["macro_f1"], occupancy_accuracy=rec[m]["occupancy_accuracy"],
                                 unknown_rate=rec[m]["unknown_rate"]) for m in methods},
        single_radar_blind={s: {m: dict(macro_f1=static_results[s][m]["macro_f1"], false_empty_rate=static_results[s][m]["false_empty_rate"])
                                for m in ("p7_dual_cnn", "p7_dual_rf", "mean", "any_radar", "adaptive", "firmware_or")}
                            for s in ("sim_radar1_blind", "sim_radar2_blind")},
        b02_06=next(e["occupancy_agreement"] for e in event_results
                    if e["recording_id"].startswith("B02-06") and e["scenario"] == "recorded"),
        engine_latency_ms=timing["median_ms"])
    result = dict(status=STATUS, caveat=CAVEAT, independently_validated=False, dataset=str(Path(root).resolve()),
                  phase7_models=str(phase7_run.resolve()), excluded=[{k: v for k, v in x.items() if k != "source"} for x in excluded],
                  scenarios=SCENARIOS, methods=methods, csi_variant_selection=dict(
                      rule="Higher leave-one-block-out CSI-only macro F1 on recorded data (2 dp); tie keeps dynamic",
                      macro_f1=csi_scores, selected=variant),
                  static=static_results, static_windows=records, phase7_reproduction=phase7_check,
                  events=event_results, csi_investigation=investigation, latency=timing,
                  context=dict(static_recorded_windows_flagged=static_flags,
                               static_recorded_windows=sum(r["scenario"] == "recorded" for r in records),
                               rule="Light and accelerometer only set context flags; they never vote on occupancy"),
                  exploratory=("The any-radar occupancy rule and decision-level fusion were designed after examining the "
                               "B02-06 failure. B02-06 results are therefore not an independent test; simulated blind-radar "
                               "scenarios reuse the same session."),
                  elapsed_s=time.time()-started, headline=headline)
    write_new(output/"results.json", result)
    return result
