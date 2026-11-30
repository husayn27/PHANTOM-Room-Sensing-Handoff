"""Phase 8 sensor ablation on identical labeled windows (ablation-01).

Every condition is evaluated on the same 54 EMPTY/STATIONARY/WALKING test windows from
run-02's three whole-block folds, using the deployed holdout engines
(A.load_engine(deployment, 'holdout-B0x')) with the guard that no engine saw a held-out
trial. Radar experts and the CSI expert were trained on this same single session's other
blocks, so all results are within-session and optimistic relative to a new room, person
or visit. Context (accelerometer/light) never votes on occupancy: in the adaptive rule
it can only zero the CSI activity weight when the accelerometer reports vibration, and
tilt only lowers the reported reliability label. Read-only: nothing is deployed.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

import phantom_adaptive as A
from phantom_wifi_study import ci, cluster_bootstrap, fast_macro_f1

SEED = 1729
BOOT_REPS = 5000
CLASSES = A.CLASSES
EMPTY_CONTEXT = dict(light=None, accelerometer=None, flags=[])
EVENT_HOP_NS = 400_000_000  # live engine cadence (phantom_live9.py)
HOLD_S = 2.0
CUES = ((10., "OCCUPIED", "occupancy"), (20., "STATIONARY", "label"), (30., "VACANT", "occupancy"))
CONDITIONS = dict(
    csi_only=dict(available=("csi1",), context=False),
    radar1_only=dict(available=("radar1",), context=False),
    radar2_only=dict(available=("radar2",), context=False),
    dual_radar=dict(available=("radar1", "radar2"), context=False),
    csi_radar1=dict(available=("csi1", "radar1"), context=False),
    csi_radar2=dict(available=("csi1", "radar2"), context=False),
    csi_dual_radar=dict(available=("csi1", "radar1", "radar2"), context=False),
    full_context=dict(available=("csi1", "radar1", "radar2"), context=True),
)
NAMES = list(CONDITIONS)
STRATEGY_ROWS = tuple(s for s in A.STRATEGIES if s != "adaptive")
STRATEGY_NAMES = [f"csi_dual_radar@{s}" for s in STRATEGY_ROWS]


# ------------------------------------------------------------------ core helpers

def mask_evidence(evidence, available, context):
    """Null out ablated experts exactly as Engine.evidence(mask=...) does; clear or keep context."""
    ex = {sid: (evidence["experts"][sid] if sid in available else dict(p=None, info={}, reason="Ablated sensor"))
          for sid in A.EXPERTS}
    return dict(experts=ex, context=evidence["context"] if context else dict(EMPTY_CONTEXT))


def window_evidence(engine, points, end_ns):
    """Expert probabilities and context for one window; mirrors Engine.evidence (checked per fold)."""
    ex, feats = {}, {}
    for sid in A.EXPERTS:
        f, info = A.expert_features(sid, A.clean(points.get(sid, []), end_ns), end_ns, engine.csi_variant)
        feats[sid] = f
        if f is None:
            need = (f"{info['steps']}/{A.STEPS} fresh radar samples" if sid in A.RADARS
                    else f"{info['packets']}/{info['expected']} CSI packets")
            ex[sid] = dict(p=None, info=info, reason="Insufficient data: "+need)
        else:
            ex[sid] = dict(p=engine.models[sid].predict_proba(f[None, :])[0], info=info, reason=None)
    ctx = A.context_features(A.clean(points.get("accelerometer1", []), end_ns),
                             A.clean(points.get("light1", []), end_ns), end_ns, engine.reference, engine.cfg)
    return dict(experts=ex, context=ctx), feats


def decision_latency(engine, feats, available, strategy, infos=None):
    """Median-scope latency: expert predict_proba on precomputed features plus A.fuse."""
    t0 = time.perf_counter()
    ex = {}
    for sid in A.EXPERTS:
        if sid in available and feats[sid] is not None:
            ex[sid] = dict(p=engine.models[sid].predict_proba(feats[sid][None, :])[0],
                           info=(infos or {}).get(sid, {}), reason=None)
        else:
            ex[sid] = dict(p=None, info={}, reason="Ablated sensor")
    A.fuse(dict(experts=ex, context=dict(EMPTY_CONTEXT)), strategy, engine.cfg)
    return (time.perf_counter()-t0)*1000


def summarize(y, pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    y, pred = np.asarray(y), np.asarray(pred)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    occ_y, occ_p = y != 0, pred != 0
    if abs(float(f1.mean())-fast_macro_f1(y, pred)) > 1e-12:
        raise AssertionError("Macro F1 implementations disagree")
    return dict(n=len(y), accuracy=float(accuracy_score(y, pred)), macro_f1=float(f1.mean()),
                confusion_matrix=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
                per_class={c: dict(precision=float(prec[i]), recall=float(rec[i]), f1=float(f1[i]), n=int(sup[i]))
                           for i, c in enumerate(CLASSES)},
                occupancy_accuracy=float(accuracy_score(occ_y, occ_p)),
                occupancy_fpr=float(occ_p[~occ_y].mean()) if (~occ_y).any() else None,
                occupancy_fnr=float((~occ_p[occ_y]).mean()) if occ_y.any() else None,
                stationary_recall=float(rec[1]),
                occupancy_rule="occupied iff fused label is not EMPTY (engine decide path)")


def first_sustained(times, matches, start_s, hold_s=HOLD_S):
    """First decision time >= start_s whose match holds for every decision in the next hold_s seconds."""
    for t, ok in zip(times, matches):
        if t < start_s or not ok:
            continue
        if times[-1] < t+hold_s-1e-9:
            return None
        if all(m for tt, m in zip(times, matches) if t <= tt <= t+hold_s+1e-9):
            return t
    return None


# ------------------------------------------------------------------------- study

def run(recordings, deployment, out, reps=BOOT_REPS):
    import phantom_five_prelim as P7
    import phantom_wifi_benchmark as B
    from phantom_recording import sha
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    trials, excluded = P7.catalog(recordings)
    by_id = {t["recording_id"]: t for t in trials}
    rows = B.dataset(trials)
    blocks = sorted({r["block"] for r in rows})
    all_names = NAMES+STRATEGY_NAMES
    records, lat = [], {n: [] for n in all_names}
    ctx_stats = {b: dict(windows=0, flagged=0, disturbed=0, moved=0) for b in blocks}
    splits = []
    for held in blocks:
        train, test = B.partition(rows, held)
        engine, _ = A.load_engine(deployment, f"holdout-B{held:02d}")
        if {r["trial"] for r in test} & set(engine.info.get("training_trials", [])):
            raise ValueError("Engine saw a held-out trial")
        splits.append(dict(held=held, train_trials=sorted({r["trial"] for r in train}),
                           test_trials=sorted({r["trial"] for r in test}), test_windows=len(test)))
        for i, r in enumerate(test):
            t = by_id[r["trial"]]
            ev, feats = window_evidence(engine, t["points"], r["end_ns"])
            if i == 0:  # prove window_evidence mirrors Engine.evidence for this fold
                check = engine.evidence(t["points"], r["end_ns"], mask=())
                for sid in A.EXPERTS:
                    p1, p2 = ev["experts"][sid]["p"], check["experts"][sid]["p"]
                    assert (p1 is None) == (p2 is None) and (p1 is None or np.allclose(p1, p2))
                assert ev["context"]["flags"] == check["context"]["flags"]
            ctx = ev["context"]
            ctx_stats[held]["windows"] += 1
            ctx_stats[held]["flagged"] += bool(ctx["flags"])
            ctx_stats[held]["disturbed"] += bool(ctx["accelerometer"] and ctx["accelerometer"]["disturbed"])
            ctx_stats[held]["moved"] += bool(ctx["accelerometer"] and ctx["accelerometer"]["moved"])
            rec = dict(block=held, trial=r["trial"], end_ns=r["end_ns"], label=r["label"], pred={}, check={})
            for n in NAMES:
                spec = CONDITIONS[n]
                rec["pred"][n] = A.CLASSES.index(engine.decide(mask_evidence(ev, spec["available"], spec["context"]),
                                                               "adaptive")["label"])
                lat[n].append(decision_latency(engine, feats, spec["available"], "adaptive"))
            full = mask_evidence(ev, CONDITIONS["csi_dual_radar"]["available"], False)
            for s in STRATEGY_ROWS:
                rec["pred"][f"csi_dual_radar@{s}"] = A.CLASSES.index(engine.decide(full, s)["label"])
                lat[f"csi_dual_radar@{s}"].append(decision_latency(
                    engine, feats, CONDITIONS["csi_dual_radar"]["available"], s,
                    infos={sid: ev["experts"][sid]["info"] for sid in A.EXPERTS}))
            rec["check"] = dict(wifi=list(map(float, ev["experts"]["csi1"]["p"])),
                                radar=list(map(float, A.fuse(full, "any_radar", engine.cfg)[0])),
                                combined_legacy=list(map(float, A.fuse(full, "adaptive", engine.cfg)[0])))
            records.append(rec)
        print("held", held, "done", flush=True)
    y = np.array([r["label"] for r in records])
    clusters = np.array([r["trial"] for r in records])
    unknown = {n: sum(r["pred"][n] == -1 for r in records) for n in all_names}
    if any(unknown.values()):
        raise RuntimeError(f"UNKNOWN decisions on test windows: {unknown}")
    preds = {n: np.array([r["pred"][n] for r in records]) for n in all_names}
    boot = cluster_bootstrap(y, clusters, preds, reps, SEED)
    fold_f1 = {n: {b: fast_macro_f1(y[[r["block"] == b for r in records]], preds[n][[r["block"] == b for r in records]])
                   for b in blocks} for n in all_names}

    report = dict(
        schema="phantom-wifi-ablation-v1", status="EXPLORATORY_WITHIN_SESSION",
        caveat=("Single session/room/person/placement. Radar experts and the CSI expert were trained on this same "
                "session's other blocks (deployed holdout-B0x engines), so results are optimistic relative to a new "
                "room, person or visit. Perfect scores are on 54 windows from 9 trials (3 per class)."),
        cross_room=dict(status="NOT_MEASURED", reason="Bedroom recordings are unlabeled"),
        seed=SEED, bootstrap_reps=reps,
        bootstrap="Stratified cluster bootstrap: resample whole test trials with replacement within each class",
        python=platform.python_version(), code_sha256=sha(Path(__file__)),
        splits=splits, excluded_trials=excluded,
        conditions={n: dict(available=list(s["available"]), context=s["context"], strategy="adaptive")
                    for n, s in CONDITIONS.items()},
        strategy_rows={n: "same experts/context as csi_dual_radar, alternative A.STRATEGIES fusion" for n in STRATEGY_NAMES},
        context_note=("Context (accelerometer/light) never votes on occupancy. In the adaptive rule it can only zero "
                      "the CSI activity weight when the accelerometer reports vibration; tilt only reduces the "
                      "reliability label. full_context = csi_dual_radar plus real context."),
        latency_scope="Expert predict_proba on precomputed features plus A.fuse; excludes feature extraction",
        conditions_results={}, paired={}, context_stats=ctx_stats)
    for n in all_names:
        m = summarize(y, preds[n])
        m.update(macro_f1_ci95=ci(boot[n]), fold_macro_f1={f"B{b:02d}": v for b, v in fold_f1[n].items()},
                 decision_median_ms=float(np.median(lat[n])), decision_p95_ms=float(np.quantile(lat[n], .95)))
        report["conditions_results"][n] = m
    for n in all_names:
        if n in ("csi_only", "dual_radar"):
            continue
        report["paired"][n] = {}
        for base in ("csi_only", "dual_radar"):
            d = boot[n]-boot[base]
            report["paired"][n][f"vs_{base}"] = dict(
                macro_f1_gain=float(fast_macro_f1(y, preds[n])-fast_macro_f1(y, preds[base])), gain_ci95=ci(d),
                fold_gain={f"B{b:02d}": fold_f1[n][b]-fold_f1[base][b] for b in blocks})

    report["reproduction"] = reproduction(records)
    report["transitions"] = transitions(deployment, trials)
    report["runtime_s"] = time.time()-started
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    plots(report, out)
    (out/"REPORT.md").write_text(render(report))
    print("runtime", round(report["runtime_s"], 1), "s", flush=True)
    return report


def reproduction(records):
    """Window probabilities vs run-02's stored wifi/any_radar/adaptive fusion outputs."""
    path = Path(__file__).resolve().parent/"experiments/wifi-research/20261129-run-02/predictions.jsonl"
    if not path.exists():
        return dict(status="run-02 predictions not found")
    stored = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        stored[(r["trial"], r["end_ns"])] = r["probabilities"]
    out = {}
    for key in ("wifi", "radar", "combined_legacy"):
        diffs = [np.abs(np.array(stored[(r["trial"], r["end_ns"])][key])-r["check"][key]).max()
                 for r in records if (r["trial"], r["end_ns"]) in stored]
        out[key] = dict(matched_windows=len(diffs), of=len(records),
                        max_abs_probability_difference=float(max(diffs)) if diffs else None)
    return out


def transitions(deployment, trials):
    import bisect
    out = []
    for t in [t for t in trials if t["activity"] == "ENTRY_EXIT"]:
        engine, _ = A.load_engine(deployment, f"holdout-B{t['block']:02d}")
        times, dec = [], {n: [] for n in NAMES}
        ctx_ev = dict(windows=0, flagged=0, disturbed=0)
        for end in range(t["start_ns"]+A.WINDOW_NS, t["end_ns"]+1, EVENT_HOP_NS):
            ev, _ = window_evidence(engine, t["points"], end)
            ctx = ev["context"]
            ctx_ev["windows"] += 1
            ctx_ev["flagged"] += bool(ctx["flags"])
            ctx_ev["disturbed"] += bool(ctx["accelerometer"] and ctx["accelerometer"]["disturbed"])
            times.append((end-t["start_ns"])/1e9)
            for n in NAMES:
                spec = CONDITIONS[n]
                dec[n].append(engine.decide(mask_evidence(ev, spec["available"], spec["context"]), "adaptive")["label"])
        cues = []
        for cue_t, target, kind in CUES:
            row = dict(cue_s=cue_t, target=target, basis=kind, latency_s={}, matched_at_cue={})
            at = bisect.bisect_right(times, cue_t+1e-9)-1
            for n in NAMES:
                matches = [(A.occupancy(l) == target) if kind == "occupancy" else (l == target) for l in dec[n]]
                det = first_sustained(times, matches, cue_t)
                row["latency_s"][n] = None if det is None else det-cue_t
                row["matched_at_cue"][n] = bool(at >= 0 and matches[at])
            cues.append(row)
        out.append(dict(recording_id=t["recording_id"], block=t["block"], windows=len(times),
                        decision_times_s=times, labels=dec, cues=cues, context=ctx_ev,
                        context_changed_output=dec["full_context"] != dec["csi_dual_radar"],
                        basis=("Planned cue times (enter 10 s, stand still 20 s, exit 30 s), not measured crossings. "
                               "Latency is window-end decision time minus cue time; causal 4 s windows at 0.4 s hop; "
                               "the matching state must persist for all decisions in the next 2 s.")))
    return out


# ------------------------------------------------------------------------- plots

def plots(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cvr = report["conditions_results"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    xs = np.arange(len(NAMES))
    f1 = [cvr[n]["macro_f1"] for n in NAMES]
    err = np.array([[v-cvr[n]["macro_f1_ci95"][0], cvr[n]["macro_f1_ci95"][1]-v] for n, v in zip(NAMES, f1)]).T
    ax.bar(xs, f1, .6, yerr=err, capsize=3, color="#3276b5")
    ax.plot(xs, [cvr[n]["occupancy_accuracy"] for n in NAMES], "D", color="#c47a2c", ms=5, label="occupancy accuracy")
    ax.plot(xs, [cvr[n]["stationary_recall"] for n in NAMES], "o", color="#37875d", ms=5, label="STATIONARY recall")
    ax.set_xticks(xs, NAMES, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(fontsize=8)
    ax.set_title("Sensor ablation · identical 54 test windows · whole-block holdouts · one session")
    fig.tight_layout()
    fig.savefig(out/"ablation-comparison.png", dpi=160)
    plt.close(fig)
    others = [n for n in NAMES if n not in ("csi_only", "dual_radar")]
    fig, axes = plt.subplots(1, 2, figsize=(12, .35*len(others)+2), sharey=True)
    for ax, base in zip(axes, ("csi_only", "dual_radar")):
        for i, n in enumerate(others):
            d = report["paired"][n][f"vs_{base}"]
            ax.plot(d["gain_ci95"], [i, i], color="#3276b5")
            ax.plot(d["macro_f1_gain"], i, "o", color="#3276b5")
            ax.plot(list(d["fold_gain"].values()), [i]*3, "x", color="#c0392b", ms=4)
        ax.axvline(0, color="k", lw=.8)
        ax.set_yticks(range(len(others)), others, fontsize=8)
        ax.set_xlabel(f"Macro F1 minus {base} (dot pooled, bar 95% paired CI, x per fold)")
    fig.tight_layout()
    fig.savefig(out/"paired-differences.png", dpi=160)
    plt.close(fig)
    colors = dict(EMPTY="#e8e8e8", STATIONARY="#3276b5", WALKING="#c47a2c", UNKNOWN="#000000")
    tr = report["transitions"]
    fig, axes = plt.subplots(len(tr), 1, figsize=(11, 2.4*len(tr)), squeeze=False)
    for ax, item in zip(axes[:, 0], tr):
        times = item["decision_times_s"]
        for j, n in enumerate(NAMES):
            ax.scatter(times, [len(NAMES)-1-j]*len(times), s=12, marker="s",
                       c=[colors[l] for l in item["labels"][n]], edgecolors="none")
        for c in (10, 20, 30):
            ax.axvline(c, color="red", lw=.8, ls="--")
        ax.set_yticks(range(len(NAMES)), list(reversed(NAMES)), fontsize=7)
        ax.set_xlim(0, times[-1]+1)
        ax.set_xlabel("seconds after trial start (decision = window end)")
        ax.set_title(f"{item['recording_id']} decisions per condition; dashed red = planned cues "
                     "(grey EMPTY, blue STATIONARY, orange WALKING)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"transitions.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------ report

def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    lat = lambda v: "not detected" if v is None else f"{v:.1f} s"
    cvr = r["conditions_results"]
    lines = ["# Phase 8 sensor ablation, run ablation-01", "",
             f"Status: {r['status']}. {r['caveat']}", "",
             "Same 54 test windows (4 s, eval hop 4 s) and same 3 whole-block folds as run-02/run-03; deployed "
             "holdout-B0x engines; no held-out trial was seen by its fold's engine (guarded in code). "
             f"{r['context_note']}", "",
             "## Reproduction of run-02 (per-window probabilities)", ""]
    for k, v in r["reproduction"].items():
        lines.append(f"- {k}: {v['matched_windows']}/{v['of']} windows matched, max |diff| {v['max_abs_probability_difference']}")
    lines.append("(wifi = CSI expert alone, radar = any_radar fusion on all experts, combined_legacy = adaptive fusion without context)")
    lines += ["", "## Main results", "",
              "Occupancy = fused label is not EMPTY (engine decide path). FPR = EMPTY called occupied; FNR = occupied "
              f"called vacant. Latency: {r['latency_scope']}.", "",
              "| condition | macro F1 [95% CI] | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | decision ms (median/p95) |",
              "|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        m = cvr[n]
        lines.append(f"| {n} | {f(m['macro_f1'])} [{f(m['macro_f1_ci95'][0])}, {f(m['macro_f1_ci95'][1])}] | {f(m['accuracy'])} | "
                     f"{f(m['occupancy_accuracy'])} | {f(m['occupancy_fpr'])} | {f(m['occupancy_fnr'])} | "
                     f"{f(m['stationary_recall'])} | {m['decision_median_ms']:.2f} / {m['decision_p95_ms']:.2f} |")
    perfect = [n for n in NAMES if cvr[n]["macro_f1"] == 1.]
    if perfect:
        lines += ["", f"Perfect scores ({', '.join(perfect)}) are on 54 windows from 9 trials (3 per class); "
                      "their CIs reflect trial resampling only and cannot show better-than-observed performance (ceiling)."]
    lines += ["", "### Alternative fusion strategies on the csi_dual_radar expert set (secondary)", "",
              "| row | macro F1 [95% CI] | acc | occ acc | occ FPR | occ FNR | STATIONARY recall |", "|---|---|---|---|---|---|---|"]
    for n in STRATEGY_NAMES:
        m = cvr[n]
        note = " (occupancy-only rule: never predicts WALKING)" if n.endswith("firmware_or") else ""
        lines.append(f"| {n}{note} | {f(m['macro_f1'])} [{f(m['macro_f1_ci95'][0])}, {f(m['macro_f1_ci95'][1])}] | {f(m['accuracy'])} | "
                     f"{f(m['occupancy_accuracy'])} | {f(m['occupancy_fpr'])} | {f(m['occupancy_fnr'])} | {f(m['stationary_recall'])} |")
    lines += ["", "## Paired differences (cluster bootstrap, per-fold gains in order B01 B02 B03)", "",
              "| condition | vs csi_only gain [95% CI] | folds | vs dual_radar gain [95% CI] | folds |", "|---|---|---|---|---|"]
    for n, d in r["paired"].items():
        a, b = d["vs_csi_only"], d["vs_dual_radar"]
        lines.append(f"| {n} | {a['macro_f1_gain']:+.3f} [{a['gain_ci95'][0]:+.3f}, {a['gain_ci95'][1]:+.3f}] | "
                     f"{' '.join(f'{v:+.2f}' for v in a['fold_gain'].values())} | "
                     f"{b['macro_f1_gain']:+.3f} [{b['gain_ci95'][0]:+.3f}, {b['gain_ci95'][1]:+.3f}] | "
                     f"{' '.join(f'{v:+.2f}' for v in b['fold_gain'].values())} |")
    cs = r["context_stats"]
    tot = dict(windows=sum(v["windows"] for v in cs.values()), flagged=sum(v["flagged"] for v in cs.values()),
               disturbed=sum(v["disturbed"] for v in cs.values()), moved=sum(v["moved"] for v in cs.values()))
    lines += ["", "## Context (condition full_context)", "",
              f"Of {tot['windows']} test windows, context flags fired on {tot['flagged']} "
              f"(accelerometer vibration 'disturbed' on {tot['disturbed']}, tilt 'moved' on {tot['moved']}). "
              "Only 'disturbed' changes the adaptive fusion output (it zeros the CSI activity weight); "
              f"{'no window was disturbed, so full_context is identical by design to csi_dual_radar on these windows.' if not tot['disturbed'] else 'disturbed windows exist; full_context can differ from csi_dual_radar there.'}",
              ""]
    lines += ["## Transition behaviour on ENTRY_EXIT trials (planned cues, not measured crossings; n=2)", "",
              "* = the condition was already in the cued state at the cue time, so a 0.0 s latency is a pre-existing "
              "state, not a reaction to the cue.", ""]
    for item in r["transitions"]:
        ce = item["context"]
        lines += [f"### {item['recording_id']} ({item['windows']} decisions, 0.4 s hop)", "",
                  "| condition | enter@10 s → OCCUPIED | still@20 s → STATIONARY | exit@30 s → VACANT |", "|---|---|---|---|"]
        for n in NAMES:
            cells = []
            for k in range(3):
                cue = item["cues"][k]
                cells.append(lat(cue["latency_s"][n])+(" *" if cue["matched_at_cue"][n] else ""))
            lines.append(f"| {n} | {cells[0]} | {cells[1]} | {cells[2]} |")
        lines += ["", f"Basis: {item['basis']}",
                  f"Context on this timeline: flags on {ce['flagged']}/{ce['windows']} windows, accelerometer 'disturbed' "
                  f"on {ce['disturbed']}; full_context output {'differs from' if item['context_changed_output'] else 'is identical to'} "
                  "csi_dual_radar on every window.", ""]
    lines += ["## Cross-room", "", f"{r['cross_room']['status']} ({r['cross_room']['reason']}).", "",
              "## Limitations", "",
              "- Within-session: all experts were trained on other blocks of this same visit/room/person/placement; "
              "these are ablation mechanics, not deployed cross-room accuracy.",
              "- 9 test trials (3 per class); cluster-bootstrap CIs cannot represent between-session variance.",
              "- The adaptive rule makes dual radar and any radar+CSI combination identical for occupancy whenever a "
              "radar is present (occupancy = any radar), so CSI adds only activity discrimination on top of radar.",
              "- Entry/exit latencies use planned cue times and causal 4 s windows, so ~0-4 s of pre-cue data is in "
              "every post-cue window; latencies near 0 mean the state was already detected at the cue.",
              "- Decision latency excludes feature extraction and is measured on this host (median over 54 windows).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reps", type=int, default=BOOT_REPS)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output, a.reps)
