"""Preliminary within-session five-stream occupancy models: proof of concept only.

One visit, one room, one participant and one fixed placement. Complete trials
are assigned to leave-one-block-out folds before any windowing, and
normalization is fit on training trials only. These are within-session results,
not independently validated performance; the multi-visit gate in
phantom_five_research.py is unchanged and still governs any validation claim.
"""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

from csi_evaluation import classification_metrics, recording_report
from phantom_five import COHORT, RATES, SCHEMA, aligned, inspect_trial
from phantom_five_research import channels
from phantom_recording import sha, write_new
from phantom_train import fit_model, load_checkpoint, probabilities, save_checkpoint

CLASSES = ("EMPTY", "STATIONARY", "WALKING")
FUTURE = ("TWO_PEOPLE",)
EVENTS = ("ENTRY_EXIT", "ENVIRONMENT")
MODALITIES = dict(csi_only=["csi1"], radar1_only=["radar1"], radar2_only=["radar2"],
                  dual_radar=["radar1", "radar2"], full=list(RATES))
# Not eligible for selection: shows whether context sensors alone separate classes.
DIAGNOSTICS = dict(context_only=["accelerometer1", "light1"])
EVIDENCE = ("csi_only", "radar1_only", "radar2_only", "dual_radar")
FAMILIES = ("rf", "cnn")
STEP_NS, STEPS = 200_000_000, 20
WINDOW_NS, GUARD_NS = STEP_NS*STEPS, 2_000_000_000
TRAIN_HOP_NS, EVAL_HOP_NS = 1_000_000_000, WINDOW_NS
CONFIG = dict(trees=300, leaf=2, epochs=400, lr=.003)
CLIP = 10.
CONFIDENCE_DISPLAY = .6
# Planned cues only (seconds after start), with settling margins after each cue.
ENTRY_EXIT_REFERENCE = (("VACANT", 2, 9), ("OCCUPIED", 13, 29), ("VACANT", 36, 48))
STATUS = "PRELIMINARY_WITHIN_SESSION"
CAVEAT = ("Within-session proof of concept: one visit, one room, one participant, fixed placement "
          "and fixed trial order. Not independently validated; cross-visit performance unknown.")


def occupancy(label):
    return "UNKNOWN" if label not in CLASSES else "VACANT" if label == "EMPTY" else "OCCUPIED"


def catalog(root):
    """Every guided trial, either usable (integrity, quality and review pass) or excluded with a reason."""
    trials, excluded = [], []
    for folder in sorted(p for p in Path(root).iterdir() if (p/"session.json").is_file()):
        doc = json.loads((folder/"session.json").read_text())
        if doc.get("schema") != SCHEMA:
            continue
        meta = doc["metadata"]
        base = dict(recording_id=meta["recording"], session_id=meta["session"], room=meta["room"],
                    activity=meta["activity"], block=meta["block"], source=str(folder.resolve()))
        try:
            checked = inspect_trial(folder)
        except (OSError, ValueError, KeyError) as exc:
            excluded.append(dict(base, reason="Integrity check failed: "+str(exc)))
            continue
        m, review = checked["manifest"], checked["review"]
        reasons = []
        if doc["mode"] != "LIVE" or doc["cohort"] != COHORT:
            reasons.append("Not a live phase-6 sensor cohort recording")
        if not m["quality"]["valid"]:
            detail = list(m["quality"]["faults"])
            detail += [f"{s}: {'; '.join(h['reasons'])}" for s, h in m["quality"]["streams"].items() if h["reasons"]]
            if m["quality"]["aborted"]:
                detail.append(m["quality"]["aborted"])
            reasons.append("Failed acquisition quality: "+"; ".join(detail))
        if not review or review["followed"] is not True:
            reasons.append("Operator did not confirm the protocol")
        if meta["activity"] in FUTURE:
            reasons.append("Two-person detection deferred to a future extension")
        elif meta["activity"] not in CLASSES+EVENTS:
            reasons.append("Unsupported activity")
        if reasons:
            excluded.append(dict(base, reason="; ".join(reasons)))
            continue
        trials.append(dict(base, kind="static" if meta["activity"] in CLASSES else "event",
                           label=meta["static_label"], count=meta["count"], notes=meta["notes"],
                           start_ns=m["start_ns"], end_ns=m["end_ns"],
                           duration_s=(m["end_ns"]-m["start_ns"])/1e9, quality=m["quality"],
                           points=checked["points"], manifest_sha256=sha(folder/"manifest.json")))
    return trials, excluded


def window(points, begin_ns, cache=None):
    """Per-stream (channels, 20) arrays from the causal 5 Hz grid; None if any step is stale."""
    snaps = []
    for i in range(STEPS):
        t = begin_ns+i*STEP_NS
        if cache is None or t not in cache:
            snap = aligned(points, t)
            if cache is None:
                snaps.append(snap)
                continue
            cache[t] = snap
        snaps.append(cache[t])
    out = {}
    for sid in RATES:
        values = [s["values"][sid] for s in snaps]
        out[sid] = (None if any(v is None for v in values) else
                    np.array([channels(sid, v) for v in values], dtype=np.float32).T)
    return out


def trial_windows(trial, hop_ns=TRAIN_HOP_NS):
    first = trial["start_ns"]+GUARD_NS
    last = trial["end_ns"]-GUARD_NS-WINDOW_NS
    cache, rows = {}, []
    for begin in range(first, last+1, hop_ns):
        rows.append(dict(session_id=trial["session_id"], recording_id=trial["recording_id"],
                         block=trial["block"], label=trial["label"], activity=trial["activity"],
                         offset_s=(begin-trial["start_ns"])/1e9, begin_ns=begin,
                         eval=(begin-first) % EVAL_HOP_NS == 0, streams=window(trial["points"], begin, cache)))
    return rows


def features(tensor):
    return np.concatenate([tensor.mean(1), tensor.std(1), tensor.max(1)-tensor.min(1),
                           np.abs(np.diff(tensor, axis=1)).mean(1)])


def prepare(rows, ids, mean=None, scale=None):
    """Normalization is estimated only when mean/scale are absent, i.e. on training rows."""
    raw = []
    for r in rows:
        parts = [r["streams"][sid] for sid in ids]
        raw.append(None if any(p is None for p in parts) else np.concatenate(parts, 0))
    if mean is None:
        fit = [x for x in raw if x is not None]
        if not fit:
            raise ValueError("No complete training windows for "+"+".join(ids))
        data = np.concatenate(fit, 1)
        mean, scale = data.mean(1), np.maximum(data.std(1), 1e-3)
    mean, scale = np.asarray(mean, dtype=np.float32), np.asarray(scale, dtype=np.float32)
    out = []
    for r, x in zip(rows, raw):
        if x is None:
            out.append(dict(r, valid=False, tensor=None, features=None))
            continue
        t = np.clip((x-mean[:, None])/scale[:, None], -CLIP, CLIP).astype(np.float32)
        out.append(dict(r, valid=True, tensor=t, features=features(t)))
    return out, mean, scale


def summarize(truth, predicted, rows, confidences, repetitions):
    classes = list(CLASSES)
    window = classification_metrics(truth, predicted, classes)
    window["accuracy"] = sum(t == p for t, p in zip(truth, predicted))/len(truth)
    occ_truth, occ_pred = [occupancy(t) for t in truth], [occupancy(p) for p in predicted]
    occ = classification_metrics(occ_truth, occ_pred, ["VACANT", "OCCUPIED"])
    occ["accuracy"] = sum(t == p for t, p in zip(occ_truth, occ_pred))/len(truth)
    trial = recording_report(rows, predicted, classes, repetitions=repetitions)
    scored = [(c, t == p) for t, p, c in zip(truth, predicted, confidences) if c is not None]
    confident = [ok for c, ok in scored if c >= CONFIDENCE_DISPLAY]
    reliability = dict(
        mean_confidence_correct=float(np.mean([c for c, ok in scored if ok])) if any(ok for _, ok in scored) else None,
        mean_confidence_incorrect=float(np.mean([c for c, ok in scored if not ok])) if any(not ok for _, ok in scored) else None,
        below_display_threshold_fraction=sum(c < CONFIDENCE_DISPLAY for c, _ in scored)/len(scored) if scored else None,
        accuracy_at_or_above_threshold=sum(confident)/len(confident) if confident else None,
        threshold=CONFIDENCE_DISPLAY, note="Uncalibrated model scores; display flag only, not an abstention policy")
    return dict(window_metrics=window, occupancy_metrics=occ, trial_metrics=trial["recording_metrics"],
                trials=trial["recordings"], trial_macro_f1_bootstrap_95=trial["macro_f1_recording_bootstrap_95"],
                confidence=reliability)


def cross_validate(static_rows, config=CONFIG, families=FAMILIES, repetitions=2000):
    blocks = sorted({r["block"] for r in static_rows})
    if len(blocks) < 2:
        raise ValueError("Leave-one-block-out needs at least two blocks")
    for b in blocks:
        if {r["label"] for r in static_rows if r["block"] == b} != set(CLASSES):
            raise ValueError(f"Block {b} lacks a trial of every class")
    test_all = [r for r in static_rows if r["eval"]]
    reports = []
    for name, ids in {**MODALITIES, **DIAGNOSTICS}.items():
        for family in families:
            predicted, confidence, folds = {}, {}, []
            for held in blocks:
                train = [r for r in static_rows if r["block"] != held]
                test = [r for r in static_rows if r["block"] == held and r["eval"]]
                if {r["recording_id"] for r in train} & {r["recording_id"] for r in test}:
                    raise ValueError("A trial appears in both train and test")
                train, mean, scale = prepare(train, ids)
                test, _, _ = prepare(test, ids, mean, scale)
                fit = [r for r in train if r["valid"]]
                model, diag = fit_model(family, fit, fit, list(CLASSES), config)
                valid = [r for r in test if r["valid"]]
                p = probabilities(model, family, valid, list(CLASSES)) if valid else np.zeros((0, len(CLASSES)))
                for r, v in zip(valid, p):
                    predicted[(r["recording_id"], r["begin_ns"])] = CLASSES[int(v.argmax())]
                    confidence[(r["recording_id"], r["begin_ns"])] = float(v.max())
                fold_truth = [r["label"] for r in test]
                fold_pred = [predicted.get((r["recording_id"], r["begin_ns"]), "UNKNOWN") for r in test]
                folds.append(dict(held_out_block=held, train_trials=sorted({r["recording_id"] for r in fit}),
                                  test_trials=sorted({r["recording_id"] for r in test}),
                                  train_windows=len(fit), test_windows=len(test), invalid_test_windows=len(test)-len(valid),
                                  macro_f1=classification_metrics(fold_truth, fold_pred, list(CLASSES))["macro_f1"],
                                  cnn_best_epoch=diag.get("best_epoch")))
            keys = [(r["recording_id"], r["begin_ns"]) for r in test_all]
            truth = [r["label"] for r in test_all]
            preds = [predicted.get(k, "UNKNOWN") for k in keys]
            reports.append(dict(name=f"{name}-{family}", modality=name, family=family, sensors=ids,
                                selectable=name in MODALITIES, folds=folds,
                                window_predictions=[dict(recording_id=r["recording_id"], offset_s=r["offset_s"],
                                                         truth=t, predicted=p, confidence=confidence.get(k))
                                                    for r, k, t, p in zip(test_all, keys, truth, preds)],
                                **summarize(truth, preds, test_all, [confidence.get(k) for k in keys], repetitions)))
    return reports


def radar_disagreement(first, second):
    """Fixed display rule: the single-radar evidence models disagree on occupancy."""
    a, b = occupancy(first), occupancy(second)
    return "UNKNOWN" not in (a, b) and a != b


def disagreement_summary(reports, event_results):
    by = {r["name"]: r["window_predictions"] for r in reports}
    one, two = by["radar1_only-rf"], by["radar2_only-rf"]
    static = {}
    for c in CLASSES:
        pairs = [(a, b) for a, b in zip(one, two) if a["truth"] == c]
        static[c] = sum(radar_disagreement(a["predicted"], b["predicted"]) for a, b in pairs)/len(pairs)
    flags = [radar_disagreement(a["predicted"], b["predicted"]) for a, b in zip(one, two)]
    events = []
    for a, b in zip(event_results["radar1_only-rf"], event_results["radar2_only-rf"]):
        marks = [radar_disagreement(x["label"], y["label"]) for x, y in zip(a["timeline"], b["timeline"])]
        events.append(dict(recording_id=a["recording_id"], flagged_fraction=sum(marks)/len(marks),
                           flagged_offsets_s=[x["offset_s"] for x, m in zip(a["timeline"], marks) if m]))
    return dict(rule="Flag when radar1-only RF and radar2-only RF disagree on VACANT/OCCUPIED; fixed, not tuned",
                static_cv_flagged_fraction=sum(flags)/len(flags), static_cv_flagged_fraction_per_class=static,
                events=events, basis="Static: leave-one-block-out predictions. Events: final models, 1 s hop")


class Scorer:
    """Loads one preliminary checkpoint and scores raw per-stream windows identically to training."""
    def __init__(self, folder):
        self.model, self.meta = load_checkpoint(folder, trusted=True)
        if self.meta.get("status") != STATUS or tuple(self.meta["classes"]) != CLASSES:
            raise ValueError("Not a preliminary five-stream checkpoint")
        self.mean = np.asarray(self.meta["mean"], dtype=np.float32)
        self.scale = np.asarray(self.meta["scale"], dtype=np.float32)

    def score(self, streams):
        missing = [s for s in self.meta["sensors"] if streams[s] is None]
        if missing:
            return None, missing
        rows, _, _ = prepare([dict(streams=streams)], self.meta["sensors"], self.mean, self.scale)
        return probabilities(self.model, self.meta["family"], rows, list(CLASSES))[0], []


def train_final(static_rows, name, ids, family, folder, config, cv):
    rows, mean, scale = prepare(static_rows, ids)
    fit = [r for r in rows if r["valid"]]
    model, diag = fit_model(family, fit, fit, list(CLASSES), config)
    save_checkpoint(folder, model, family, dict(
        status=STATUS, preliminary=True, independently_validated=False, caveat=CAVEAT,
        classes=list(CLASSES), modality=name, sensors=ids, mean=mean.tolist(), scale=scale.tolist(),
        input_shape=list(fit[0]["tensor"].shape) if family == "cnn" else [len(fit[0]["features"])],
        window=dict(steps=STEPS, step_ns=STEP_NS, alignment_tolerance_ms=250, clip=CLIP,
                    features="per-channel mean, std, range, mean absolute first difference"),
        config=config, diagnostics=diag, cohort=COHORT, mode="LIVE",
        training_trials=sorted({r["recording_id"] for r in fit}), training_windows=len(fit),
        cross_validation=cv, sensor_contributions=None))
    return Scorer(folder)


def latency(scorer, points, begins, repetitions=40):
    """End-to-end live path from raw receipt buffers: 5 Hz alignment, features and inference."""
    end_to_end, model_only = [], []
    streams = window(points, begins[0])
    rows, _, _ = prepare([dict(streams=streams)], scorer.meta["sensors"], scorer.mean, scorer.scale)
    for i in range(repetitions+5):
        begin = begins[i % len(begins)]
        start = time.perf_counter()
        scorer.score(window(points, begin))
        middle = time.perf_counter()
        probabilities(scorer.model, scorer.meta["family"], rows, list(CLASSES))
        stop = time.perf_counter()
        if i >= 5:
            end_to_end.append((middle-start)*1000)
            model_only.append((stop-middle)*1000)
    return dict(end_to_end_median_ms=float(np.median(end_to_end)), end_to_end_p95_ms=float(np.percentile(end_to_end, 95)),
                model_only_median_ms=float(np.median(model_only)), model_only_p95_ms=float(np.percentile(model_only, 95)),
                scope="Single 4 s window, one CPU thread; end-to-end includes causal alignment from raw buffers",
                host=f"{platform.machine()} {platform.platform()}")


def evaluate_events(scorer, event_trials):
    out = []
    for trial in event_trials:
        rows = trial_windows(trial)
        labels, confs = [], []
        for r in rows:
            p, _ = scorer.score(r["streams"])
            labels.append("UNKNOWN" if p is None else CLASSES[int(p.argmax())])
            confs.append(None if p is None else float(p.max()))
        item = dict(recording_id=trial["recording_id"], activity=trial["activity"], notes=trial["notes"])
        if trial["activity"] == "ENVIRONMENT":
            truth = "OCCUPIED" if trial["count"] else "VACANT"
            chosen = [l for l, r in zip(labels, rows) if r["eval"]]
            item.update(declared_people=trial["count"], reference=truth, windows=len(chosen),
                        occupancy_agreement=sum(occupancy(l) == truth for l in chosen)/len(chosen),
                        unknown=chosen.count("UNKNOWN"),
                        predicted_activity={c: chosen.count(c) for c in CLASSES+("UNKNOWN",)},
                        basis="Declared people count; activity during disturbance not specified")
        else:
            phases = []
            for truth, a, b in ENTRY_EXIT_REFERENCE:
                chosen = [l for l, r in zip(labels, rows) if a <= r["offset_s"] and r["offset_s"]+WINDOW_NS/1e9 <= b]
                phases.append(dict(reference=truth, interval_s=[a, b], windows=len(chosen),
                                   agreement=sum(occupancy(l) == truth for l in chosen)/len(chosen) if chosen else None,
                                   unknown=chosen.count("UNKNOWN")))
            item.update(phases=phases, basis="Planned cue times only, not measured crossing times; 1 s hop, overlapping windows")
        item["timeline"] = [dict(offset_s=r["offset_s"], label=l, confidence=c) for r, l, c in zip(rows, labels, confs)]
        out.append(item)
    return out


def audit(trials, excluded):
    static = [t for t in trials if t["kind"] == "static"]
    per_class = {}
    for c in CLASSES:
        group = [t for t in static if t["label"] == c]
        per_class[c] = dict(trials=len(group), seconds=sum(t["duration_s"] for t in group),
                            blocks=sorted(t["block"] for t in group))
    streams = {}
    for sid in RATES:
        q = [t["quality"]["streams"][sid] for t in trials]
        streams[sid] = dict(samples=sum(h["samples"] for h in q), min_rate_hz=min(h["rate_hz"] for h in q),
                            max_gap_s=max(h["max_gap_s"] for h in q), sequence_gaps=sum(h["sequence_gaps"] for h in q),
                            min_coverage=min(h["coverage"] for h in q))
    return dict(usable_trials=len(trials), static_trials=len(static),
                event_trials=[dict(recording_id=t["recording_id"], activity=t["activity"], duration_s=t["duration_s"],
                                   declared_people=t["count"], notes=t["notes"]) for t in trials if t["kind"] == "event"],
                excluded=[{k: v for k, v in x.items() if k != "source"} for x in excluded],
                per_class=per_class, static_seconds=sum(t["duration_s"] for t in static),
                event_seconds=sum(t["duration_s"] for t in trials if t["kind"] == "event"),
                stream_quality=streams,
                min_alignment_coverage=min(t["quality"]["alignment_coverage"] for t in trials),
                trial_quality=[dict(recording_id=t["recording_id"], label=t["label"] or t["activity"], block=t["block"],
                                    duration_s=t["duration_s"], alignment_coverage=t["quality"]["alignment_coverage"],
                                    samples={s: h["samples"] for s, h in t["quality"]["streams"].items()},
                                    max_gap_s={s: h["max_gap_s"] for s, h in t["quality"]["streams"].items()})
                               for t in trials],
                sessions=sorted({t["session_id"] for t in trials}), rooms=sorted({t["room"] for t in trials}),
                deferred=list(FUTURE))


def run(root, output, config=CONFIG, repetitions=2000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trials, excluded = catalog(root)
    static = [t for t in trials if t["kind"] == "static"]
    events = [t for t in trials if t["kind"] == "event"]
    summary = audit(trials, excluded)
    rows = [r for t in static for r in trial_windows(t)]
    test_rows = [r for r in rows if r["eval"]]
    summary["windows"] = dict(
        training_hop_s=TRAIN_HOP_NS/1e9, evaluation_hop_s=EVAL_HOP_NS/1e9, window_s=WINDOW_NS/1e9, guard_s=GUARD_NS/1e9,
        training_windows=len(rows), evaluation_windows=len(test_rows),
        evaluation_windows_per_class={c: sum(r["label"] == c for r in test_rows) for c in CLASSES},
        complete_evaluation_windows={name: sum(all(r["streams"][s] is not None for s in ids) for r in test_rows)
                                     for name, ids in {**MODALITIES, **DIAGNOSTICS}.items()})
    reports = cross_validate(rows, config, repetitions=repetitions)
    scorers, latencies = {}, {}
    reference = next(t for t in static if t["label"] == "STATIONARY")
    begins = [r["begin_ns"] for r in trial_windows(reference)]
    for rep in reports:
        name = rep["name"]
        cv = dict(window_macro_f1=rep["window_metrics"]["macro_f1"], window_accuracy=rep["window_metrics"]["accuracy"],
                  occupancy_accuracy=rep["occupancy_metrics"]["accuracy"], trial_macro_f1=rep["trial_metrics"]["macro_f1"])
        scorers[name] = train_final(rows, rep["modality"], rep["sensors"], rep["family"], output/"models"/name, config, cv)
        latencies[name] = rep["latency"] = latency(scorers[name], reference["points"], begins)
    # Live and offline paths must produce the same scores for the same raw window.
    for name, scorer in scorers.items():
        prepared, _, _ = prepare(rows[:6], scorer.meta["sensors"], scorer.mean, scorer.scale)
        valid = [r for r in prepared if r["valid"]]
        offline = probabilities(scorer.model, scorer.meta["family"], valid, list(CLASSES))
        live = np.stack([scorer.score(r["streams"])[0] for r in rows[:6] if all(r["streams"][s] is not None for s in scorer.meta["sensors"])])
        if not np.allclose(offline, live, atol=1e-6):
            raise ValueError("Live/offline scoring parity failed for "+name)
    candidates = [r for r in reports if r["selectable"]]
    rule = ("Fixed before results: highest pooled window macro F1 (2 dp), then lower UNKNOWN rate, then higher "
            "trial macro F1 (2 dp), then lower end-to-end latency. Event trials are not used for selection.")
    best = min(candidates, key=lambda r: (-round(r["window_metrics"]["macro_f1"], 2), r["window_metrics"]["unknown_rate"],
                                          -round(r["trial_metrics"]["macro_f1"], 2), r["latency"]["end_to_end_median_ms"]))
    event_results = {name: evaluate_events(scorer, events) for name, scorer in scorers.items()}
    disagreement = disagreement_summary(reports, event_results)
    deployment = dict(status=STATUS, caveat=CAVEAT, selected=best["name"], selection_rule=rule,
                      disagreement_rule=disagreement["rule"],
                      evidence={m: f"{m}-rf" for m in EVIDENCE}, display_confidence_threshold=CONFIDENCE_DISPLAY,
                      classes=list(CLASSES), deferred=list(FUTURE),
                      ablation=[dict(name=r["name"], window_macro_f1=r["window_metrics"]["macro_f1"],
                                     occupancy_accuracy=r["occupancy_metrics"]["accuracy"], selectable=r["selectable"])
                                for r in reports],
                      checkpoints={n: sha(output/"models"/n/"checkpoint.json")
                                   for n in {best["name"], *(f"{m}-rf" for m in EVIDENCE)}})
    write_new(output/"deployment.json", deployment)
    result = dict(status=STATUS, caveat=CAVEAT, independently_validated=False,
                  strict_validation_gate="Unchanged: >=5 independent visits with grouped train/validation/calibration/test",
                  dataset=str(Path(root).resolve()), audit=summary, config=config,
                  split=dict(method="Leave-one-block-out; complete trials assigned before windowing",
                             normalization="Fit on training trials of each fold only",
                             cnn_stopping="Training loss plateau (no separate validation trials within one session)",
                             invalid_windows="Counted as UNKNOWN in every denominator",
                             dependence="Windows within a trial and trials within a session are dependent"),
                  reports=reports, selection=dict(rule=rule, selected=best["name"]),
                  event_evaluation=event_results, radar_disagreement=disagreement,
                  event_basis="Final models trained on all static trials; event trials were never used for training or selection")
    write_new(output/"results.json", result)
    return result


class LivePredictor:
    def __init__(self, folder):
        folder = Path(folder)
        self.deployment = json.loads((folder/"deployment.json").read_text())
        if self.deployment["status"] != STATUS:
            raise ValueError("Not a preliminary deployment")
        if set(self.deployment.get("evidence", {})) != set(EVIDENCE) or "disagreement_rule" not in self.deployment:
            raise ValueError("Deployment lacks per-radar evidence models or the disagreement rule")
        for name, digest in self.deployment["checkpoints"].items():
            if sha(folder/"models"/name/"checkpoint.json") != digest:
                raise ValueError("Deployment checkpoint changed: "+name)
        self.selected = Scorer(folder/"models"/self.deployment["selected"])
        if self.selected.meta["family"] == "cnn":
            import torch
            torch.set_num_threads(1)
        self.evidence = {m: Scorer(folder/"models"/n) for m, n in self.deployment["evidence"].items()}
        self.info = dict(status=STATUS, caveat=CAVEAT, model=self.deployment["selected"],
                         selection_rule=self.deployment["selection_rule"],
                         cross_validation=self.selected.meta["cross_validation"],
                         training_trials=self.selected.meta["training_trials"],
                         ablation=self.deployment["ablation"], deferred=self.deployment["deferred"],
                         display_confidence_threshold=self.deployment["display_confidence_threshold"])

    def predict(self, points, tick_ns):
        start = time.perf_counter()
        begin = tick_ns-(STEPS-1)*STEP_NS
        # Samples older than begin minus the 250 ms alignment tolerance can never be selected,
        # so trimming them changes no value and bounds the cost on long live buffers.
        recent = {sid: [p for p in points[sid] if begin-250_000_000 <= p["host_ns"] <= tick_ns] for sid in RATES}
        streams = window(recent, begin)
        p, missing = self.selected.score(streams)
        evidence = {}
        for name, scorer in self.evidence.items():
            q, gone = scorer.score(streams)
            evidence[name] = (dict(label="UNKNOWN", occupancy="UNKNOWN", confidence=None,
                                   reason="Missing in last 4 s: "+", ".join(gone))
                              if q is None else dict(label=CLASSES[int(q.argmax())], occupancy=occupancy(CLASSES[int(q.argmax())]),
                                                     confidence=float(q.max())))
        r1, r2 = evidence["radar1_only"]["label"], evidence["radar2_only"]["label"]
        agreement = dict(radar1=occupancy(r1), radar2=occupancy(r2), disagree=radar_disagreement(r1, r2),
                         rule=self.deployment["disagreement_rule"])
        if p is None:
            decision = dict(label="UNKNOWN", occupancy="UNKNOWN", confidence=None, probabilities=None,
                            low_confidence=None, reason="Missing or stale in last 4 s: "+", ".join(missing))
        else:
            label = CLASSES[int(p.argmax())]
            decision = dict(label=label, occupancy=occupancy(label), confidence=float(p.max()),
                            probabilities={c: float(v) for c, v in zip(CLASSES, p)},
                            low_confidence=bool(p.max() < CONFIDENCE_DISPLAY), reason=None)
        return dict(decision, window_end_ns=tick_ns, sensor_evidence=evidence, radar_agreement=agreement,
                    sensor_contributions=None, compute_ms=(time.perf_counter()-start)*1000, **self.info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Guided session folder containing accepted trials")
    p.add_argument("output", type=Path, help="New output folder for results and preliminary checkpoints")
    args = p.parse_args()
    result = run(args.root, args.output)
    print(json.dumps(dict(selected=result["selection"]["selected"],
                          ablation=[(r["name"], round(r["window_metrics"]["macro_f1"], 3),
                                     round(r["occupancy_metrics"]["accuracy"], 3)) for r in result["reports"]]), indent=1))


if __name__ == "__main__":
    main()
