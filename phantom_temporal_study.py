"""Phase 9 temporal-reasoning study: entry/exit latency decomposition and multi-timescale alternatives (temporal-01).

Read-only: no serial access, no deployment change, nothing here replaces the deployed tracker
(phantom_temporal.Tracker), which is replayed unchanged as the baseline. All labeled evidence is the legacy 5 Hz
Phase 7 session (one visit, one room, one participant); ENTRY_EXIT trials are n=2 (B02-05, B03-05), so every
transition latency below is from n=2 planned-cue trials. Exit/entry cues are PLANNED TIMES, NOT MEASURED
CROSSINGS (phantom_five_prelim.ENTRY_EXIT_REFERENCE): latency = decision time minus planned cue time.

Tuning protocol: each experimental method has a small pre-declared candidate set (<= 4 configurations, fixed in
this file before any held-out scoring). Candidates are ranked on TRAINING-fold replays only (the other block's
ENTRY_EXIT trial plus training EMPTY trials, replayed with their own block's deployed holdout engine, which never
saw them). The winner is scored exactly once on the held-out fold. No sweeps on held-out windows.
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
import phantom_temporal as T
import phantom_wifi_ablation as AB
import phantom_wifi_improve as IM

HOP_NS = AB.EVENT_HOP_NS          # 0.4 s live decision cadence (phantom_live9 interval_s=.4)
HOLD_S = AB.HOLD_S                # 2 s sustained-decision rule (ablation-01 transitions)
NS = 1_000_000_000
SHORT_WINDOW_NS = 2_000_000_000   # dual-timescale short window
ENTRY_CUE_S, EXIT_CUE_S = 10., 30.
SHORT2_METHODS = ("dual_timescale", "spr", "hmm", "cusum")
BASELINES = ("phase8_sustained", "deployed_tracker")
# Pre-declared candidate configurations (fixed before any held-out scoring; training folds only for ranking).
CANDIDATES = dict(
    dual_timescale=(dict(enter_hi=.5, exit_lo=.5, hops=2, long_exit=.9),
                    dict(enter_hi=.6, exit_lo=.4, hops=2, long_exit=.9),
                    dict(enter_hi=.5, exit_lo=.5, hops=3, long_exit=.8),
                    dict(enter_hi=.7, exit_lo=.3, hops=1, long_exit=.9)),
    spr=(dict(up=2., down=2.), dict(up=3., down=3.), dict(up=4., down=2.), dict(up=2., down=4.)),
    hmm=(dict(stay=.90), dict(stay=.95), dict(stay=.98)),
    cusum=(dict(k_quantile=.50, h=.1), dict(k_quantile=.75, h=.1), dict(k_quantile=.90, h=.1)),
)
UNDETECTED_PENALTY_S = 30.  # tuning-only penalty when a transition is not detected on a training trial


# ------------------------------------------------------------------ pure methods (unit-tested)

def dual_timescale_states(short_p, long_p, enter_hi=.5, exit_lo=.5, hops=2, long_exit=.9):
    """Short-window event detector + long-window occupancy estimator, combined by a two-state machine.

    VACANT -> OCCUPIED after `hops` consecutive hops with short-window P(occupied) >= enter_hi.
    OCCUPIED -> VACANT after `hops` consecutive hops with short-window P(occupied) <= exit_lo AND the long-window
    estimator's P(occupied) <= long_exit (the long window may still say occupied; long_exit close to 1 makes the
    fast path nearly independent of it). Inputs may contain NaN (insufficient data): a NaN hop breaks the
    consecutive run and holds the current state.
    """
    short_p, long_p = np.asarray(short_p, float), np.asarray(long_p, float)
    occ, out, run = False, np.zeros(len(short_p), bool), 0
    for i, (ps, pl) in enumerate(zip(short_p, long_p)):
        if not occ:
            run = run+1 if ps >= enter_hi else 0
            if run >= hops:
                occ, run = True, 0
        else:
            run = run+1 if (ps <= exit_lo and pl <= long_exit) else 0
            if run >= hops:
                occ, run = False, 0
        out[i] = occ
    return out


def spr_states(p_occ, up=3., down=3.):
    """Sequential probability ratio style accumulation on per-hop P(occupied).

    Log-likelihood ratio increments log(p/(1-p)); state flips when the accumulator crosses +up (become occupied)
    or -down (become vacant); the accumulator resets to 0 on a flip and is clamped to [-down, up] between flips so
    a long quiet stretch cannot delay the next crossing. NaN hops add 0.
    """
    p = np.clip(np.asarray(p_occ, float), 1e-3, 1-1e-3)
    llr, occ, out = 0., False, np.zeros(len(p), bool)
    for i, v in enumerate(p):
        if not np.isnan(v):
            llr += np.log(v/(1-v))
        if not occ and llr >= up:
            occ, llr = True, 0.
        elif occ and llr <= -down:
            occ, llr = False, 0.
        llr = float(np.clip(llr, -down, up))
        out[i] = occ
    return out


def fit_hmm(probs, labels, stay=.95):
    """3-state HMM (EMPTY/STATIONARY/WALKING) with diagonal Gaussian emissions on expert probability vectors."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    K = 3
    means = np.stack([probs[labels == k].mean(0) for k in range(K)])
    var = np.stack([probs[labels == k].var(0) for k in range(K)])+1e-3
    trans = np.full((K, K), (1-stay)/(K-1))
    np.fill_diagonal(trans, stay)
    prior = np.array([1/3]*K)
    return dict(means=means, var=var, trans=trans, prior=prior)


def viterbi(model, probs):
    """Viterbi state path for diagonal Gaussian emissions; NaN rows keep the previous state's posterior mass."""
    probs = np.asarray(probs, float)
    means, var, trans, prior = model["means"], model["var"], model["trans"], model["prior"]
    K, n = len(prior), len(probs)
    lt, lp = np.log(trans), np.log(prior)
    delta = np.full((n, K), -np.inf)
    psi = np.zeros((n, K), int)
    ok = ~np.isnan(probs).any(1)
    z = np.sqrt(2*np.pi*var)
    for i in range(n):
        emit = np.zeros(K) if not ok[i] else -((probs[i]-means)**2/var).sum(1)/2-np.log(z).sum(1)
        if i == 0:
            delta[0] = lp+emit
            continue
        cand = delta[i-1][:, None]+lt
        psi[i] = cand.argmax(0)
        delta[i] = cand.max(0)+emit
    path = np.zeros(n, int)
    path[-1] = int(delta[-1].argmax())
    for i in range(n-2, -1, -1):
        path[i] = psi[i+1, path[i+1]]
    return path


def cusum_states(motion, k, h_enter, h_exit):
    """Change-point-triggered fast path: one-sided CUSUMs on a motion index around reference level k.

    VACANT -> OCCUPIED when the upward CUSUM (motion above k) reaches h_enter; OCCUPIED -> VACANT when the
    downward CUSUM (motion below k) reaches h_exit — even while the long window still says occupied. NaN hops
    leave both accumulators unchanged.
    """
    motion = np.asarray(motion, float)
    up = down = 0.
    occ = False
    out = np.zeros(len(motion), bool)
    for i, m in enumerate(motion):
        if not np.isnan(m):
            up = max(0., up+(m-k))
            down = max(0., down+(k-m))
        if not occ and up >= h_enter:
            occ, up = True, 0.
        elif occ and down >= h_exit:
            occ, down = False, 0.
        out[i] = occ
    return out


def sustained_latency(times_s, states, cue_s, want=True, hold_s=HOLD_S):
    """Detection latency of the first occupied (or vacant) decision at/after cue_s sustained for hold_s.

    want=True looks for an entry (True), want=False for an exit (False). Returns None when the condition
    is never sustained within the replay. Cue times are planned, not measured crossings.
    """
    times_s, occ = np.asarray(times_s, float), np.asarray(states, bool)
    det = AB.first_sustained(times_s, list(occ if want else ~occ), cue_s, hold_s)
    return None if det is None else det-cue_s


def false_transitions(states):
    """Rising-edge count of a boolean occupancy sequence (false entries on a static EMPTY trial)."""
    states = np.asarray(states, bool)
    return int((~states[:-1] & states[1:]).sum()) if len(states) else 0


# ------------------------------------------------------------------ replay machinery

def replay_trial(engine, trial, rf2=None, measure_ms=False):
    """Per-hop (0.4 s) replay of one trial with its own block's deployed holdout engine.

    Returns per-hop times, the deployed fused decision, CSI expert probabilities (4 s window), short-window (2 s)
    CSI probabilities from rf2 (trained on training folds only), the 2 s motion index, and the deployed Tracker's
    replayed states/events (baseline). Mirrors the phantom_live9 benchmark replay path.
    """
    pts12 = lambda end: {s: [p for p in trial["points"][s] if end-12_000_000_000 <= p["host_ns"] <= end]
                         for s in A.RATES}
    tracker, rows, ms = T.Tracker(), [], []
    for end in range(trial["start_ns"]+A.WINDOW_NS, trial["end_ns"]+1, HOP_NS):
        pts = pts12(end)
        t0 = time.perf_counter()
        ev, _ = AB.window_evidence(engine, pts, end)
        dec = engine.decide(ev, "adaptive")
        if measure_ms:
            ms.append((time.perf_counter()-t0)*1000)
        cp = ev["experts"]["csi1"]["p"]
        f2, info2 = IM.csi_features_window(pts["csi1"], end, SHORT_WINDOW_NS)
        p2 = None if f2 is None or rf2 is None else rf2.predict_proba(f2[None, :])[0]
        dyn = T.dynamics(pts, end)
        out = tracker.update(int(end), dec if dec["occupancy"] != "UNKNOWN" else None, dyn)
        rows.append(dict(t_s=(end-trial["start_ns"])/NS, label=dec["label"], occupancy=dec["occupancy"],
                         csi_p=None if cp is None else list(map(float, cp)),
                         p2=None if p2 is None else list(map(float, p2)),
                         motion=info2.get("motion"),
                         tracker_state=out["state"], tracker_events=out["events"]))
    return dict(recording_id=trial["recording_id"], block=trial["block"], activity=trial["activity"],
                start_ns=trial["start_ns"], rows=rows,
                engine_median_ms=float(np.median(ms)) if ms else None)


def train_short_rf(ws, held):
    """2 s causal-window CSI RF trained on this fold's training windows only (improve-01 machinery)."""
    train, _ = IM.partition_checked(ws, held)
    X, y = [], []
    for r in train:
        t = ws["by_id"][r["trial"]]
        f, _ = IM.csi_features_window(t["points"]["csi1"], r["end_ns"], SHORT_WINDOW_NS)
        if f is not None:
            X.append(f)
            y.append(r["label"])
    return IM.train_rf(X, y), len(X)


def fit_hmm_on_training(ws, held, stay):
    """Emissions from the deployed holdout CSI expert's probabilities on ITS training windows (in-sample,
    optimistic — same caveat as eval-01's tuning note); no held-out window is used."""
    train, _ = IM.partition_checked(ws, held)
    engine = ws["engines"][held]
    P = engine.models["csi1"].predict_proba(np.stack([r["f"]["csi1"] for r in train]))
    y = np.array([r["label"] for r in train])
    return fit_hmm(P, y, stay=stay)


def method_states(method, cfg, rep, hmm_model=None):
    """Boolean occupied sequence for one method on one replayed trial."""
    times = [r["t_s"] for r in rep["rows"]]
    csi_p = np.array([r["csi_p"] if r["csi_p"] is not None else [np.nan]*3 for r in rep["rows"]])
    p2 = np.array([r["p2"] if r["p2"] is not None else [np.nan]*3 for r in rep["rows"]])
    motion = np.array([r["motion"] if r["motion"] is not None else np.nan for r in rep["rows"]])
    long_occ, short_occ = 1-csi_p[:, 0], 1-p2[:, 0]
    if method == "dual_timescale":
        return dual_timescale_states(short_occ, long_occ, **cfg)
    if method == "spr":
        return spr_states(long_occ, **cfg)
    if method == "hmm":
        path = viterbi(hmm_model, csi_p)
        return path != 0
    if method == "cusum":
        k = cfg["k"] if "k" in cfg else cfg["_k"]
        return cusum_states(motion, k, cfg["h"], cfg["h"])
    raise ValueError(method)


def transition_metrics(rep, states):
    """Entry/exit detection latency vs the planned cues on one ENTRY_EXIT replay."""
    times = [r["t_s"] for r in rep["rows"]]
    return dict(entry_latency_s=sustained_latency(times, states, ENTRY_CUE_S, want=True),
                exit_latency_s=sustained_latency(times, states, EXIT_CUE_S, want=False))


def static_metrics(rep, states, want_occupied):
    """False transitions and occupied fraction on one static-trial replay."""
    states = np.asarray(states, bool)
    false = false_transitions(states) if not want_occupied else false_transitions(~states)
    return dict(false_transitions=false, occupied_fraction=float(states.mean()),
                n_hops=len(states))


def tracker_metrics(rep):
    """Deployed tracker baseline: ENTRY/EXIT event latencies (confirmed time) and static-trial behavior."""
    times = [r["t_s"] for r in rep["rows"]]
    out = dict()
    if rep["activity"] == "ENTRY_EXIT":
        events = [e for r in rep["rows"] for e in r["tracker_events"]]
        for kind, cue in (("ENTRY", ENTRY_CUE_S), ("EXIT", EXIT_CUE_S)):
            hits = [e for e in events if e["kind"] == kind]
            if hits:
                e = hits[0]
                out[kind.lower()+"_latency_s"] = (e["confirmed_ns"]-rep["start_ns"])/NS-cue
                out[kind.lower()+"_onset_estimate_s"] = (e["t_ns"]-rep["start_ns"])/NS-cue
            else:
                out[kind.lower()+"_latency_s"] = None
                out[kind.lower()+"_onset_estimate_s"] = None
        out["events"] = [dict(kind=e["kind"], t_s=round((e["t_ns"]-rep["start_ns"])/NS, 2),
                              confirmed_s=round((e["confirmed_ns"]-rep["start_ns"])/NS, 2),
                              basis=e["basis"]) for e in events]
        return out
    states = np.array([r["tracker_state"] in T.ACTIVE for r in rep["rows"]])
    want = rep["recording_id"].split("-")[1] != "01"
    return static_metrics(rep, states, want)


def phase8_states(rep):
    return np.array([r["occupancy"] == "OCCUPIED" for r in rep["rows"]])


# ------------------------------------------------------------------ tuning & evaluation

def score_candidate(method, cfg, train_replays, hmm_models):
    """Training-fold score: zero false entries on training EMPTY trials required, then fastest mean latency.

    False exits on occupied static trials are penalized 5 s each (they break stationary-presence stability).
    """
    pen, det = 0., 0
    false_entries, empty_occ = 0, []
    for rep, want in train_replays:
        states = method_states(method, cfg, rep, hmm_models.get(id(rep)))
        if rep["activity"] == "ENTRY_EXIT":
            m = transition_metrics(rep, states)
            pen += sum(UNDETECTED_PENALTY_S if m[k] is None else m[k]
                       for k in ("entry_latency_s", "exit_latency_s"))
            det += 1
        elif want:
            pen += 5.*static_metrics(rep, states, want)["false_transitions"]
        else:
            s = static_metrics(rep, states, want)
            false_entries += s["false_transitions"]
            empty_occ.append(s["occupied_fraction"])
    return dict(penalty=pen/max(1, det), false_entries=false_entries,
                empty_occupied_fraction=float(np.mean(empty_occ)) if empty_occ else None)


def tune_method(method, train_replays_by_fold):
    """Pick the pre-declared candidate with the best training-fold score (ties -> earlier candidate)."""
    results = []
    for idx, cfg in enumerate(CANDIDATES[method]):
        scores = []
        for held, (replays, hmm_models) in train_replays_by_fold.items():
            c = dict(cfg)
            scores.append(score_candidate(method, c, replays, hmm_models))
        results.append(dict(candidate=idx, config={k: v for k, v in cfg.items() if not k.startswith("_")},
                            false_entries=sum(s["false_entries"] for s in scores),
                            mean_penalty_s=float(np.mean([s["penalty"] for s in scores])),
                            empty_occupied_fraction=float(np.nanmean([s["empty_occupied_fraction"]
                                                                      for s in scores]))))
    feasible = [r for r in results if r["false_entries"] == 0]
    pool = feasible or results
    best = min(pool, key=lambda r: r["mean_penalty_s"])
    return best["candidate"], results


# ------------------------------------------------------------------ latency budget (part A)

def acquisition_stats(trials):
    """Measured acquisition layer: inter-arrival spacing of CSI frames and staleness at window ends.

    host_ns is the collector-side arrival timestamp, so this measures arrival quantization/jitter, not radio or
    USB transport time (those are upstream of the collector timestamp and not observable from the recordings).
    """
    deltas, stale = [], []
    for t in trials:
        pts = t["points"]["csi1"]
        ts = np.array([p["host_ns"] for p in pts], float)/NS
        deltas += list(np.diff(ts))
        for end in range(t["start_ns"]+A.WINDOW_NS, t["end_ns"]+1, HOP_NS):
            before = ts[ts <= end/NS]
            if len(before):
                stale.append(end/NS-before[-1])
    return dict(csi_interarrival_median_s=float(np.median(deltas)),
                csi_interarrival_p95_s=float(np.quantile(deltas, .95)),
                window_end_staleness_median_s=float(np.median(stale)),
                window_end_staleness_p95_s=float(np.quantile(stale, .95)),
                basis="Collector host_ns arrival timestamps on the labeled 5 Hz session (n=%d trials)" % len(trials))


# ------------------------------------------------------------------ driver

def run(recordings, deployment, out):
    import phantom_five_prelim as P7
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite a previous evaluation pass")
    (out/"figures").mkdir(parents=True)
    started = time.time()
    ws = IM.load_workspace(recordings, deployment)
    blocks = ws["blocks"]
    ee_trials = [t for t in ws["trials"] if t["activity"] == "ENTRY_EXIT"]
    static_trials = [t for t in ws["trials"] if t["kind"] == "static"]
    print(f"trials: {len(ee_trials)} ENTRY_EXIT, {len(static_trials)} static", flush=True)

    # Replay every needed trial once with its own block's deployed holdout engine (never trained on it).
    replays, short_rfs, hmm_models, n2s = {}, {}, {}, {}
    needed = {t["recording_id"]: t for t in ee_trials+static_trials}
    for rid, t in sorted(needed.items()):
        b = t["block"]
        if b not in short_rfs:
            short_rfs[b], n2s[b] = train_short_rf(ws, b)
            hmm_models[b] = {c["stay"]: fit_hmm_on_training(ws, b, c["stay"]) for c in CANDIDATES["hmm"]}
        replays[rid] = replay_trial(ws["engines"][b], t, short_rfs[b], measure_ms=True)
        print("replayed", rid, len(replays[rid]["rows"]), "hops", flush=True)

    def fold_replays(held, training):
        sel = []
        for t in ee_trials+static_trials:
            if (t["block"] != held) == training:
                want = t["activity"] == "ENTRY_EXIT" or t["label"] != "EMPTY"
                sel.append((replays[t["recording_id"]], want))
        return sel

    # CUSUM reference levels from training EMPTY motion only.
    cusum_candidates = {}
    for held in blocks:
        train_motion = np.concatenate([
            np.array([r["motion"] for r in replays[t["recording_id"]]["rows"] if r["motion"] is not None])
            for t in static_trials if t["label"] == "EMPTY" and t["block"] != held])
        cusum_candidates[held] = [dict(c, _k=float(np.quantile(train_motion, c["k_quantile"])))
                                  for c in CANDIDATES["cusum"]]

    # Tuning on training folds only. HMM stay and CUSUM k are fold-specific, so those two methods are ranked
    # candidate-by-candidate jointly over folds here; dual_timescale/spr go through tune_method.
    tuning = {}
    chosen = {}
    for method in SHORT2_METHODS:
        if method in ("hmm", "cusum"):
            results = []
            for idx, c in enumerate(CANDIDATES[method]):
                scores = []
                for held in blocks:
                    reps = fold_replays(held, training=True)
                    if method == "hmm":
                        cfg = dict(stay=c["stay"])
                        models = {id(rep): hmm_models[rep["block"]][c["stay"]] for rep, _ in reps}
                    else:
                        cfg, models = cusum_candidates[held][idx], {}
                    scores.append(score_candidate(method, cfg, reps, models))
                results.append(dict(candidate=idx,
                                    config={k: v for k, v in c.items() if not k.startswith("_")},
                                    false_entries=sum(s["false_entries"] for s in scores),
                                    mean_penalty_s=float(np.mean([s["penalty"] for s in scores])),
                                    empty_occupied_fraction=float(np.nanmean(
                                        [s["empty_occupied_fraction"] for s in scores]))))
            feas = [r for r in results if r["false_entries"] == 0] or results
            best = min(feas, key=lambda r: r["mean_penalty_s"])
            tuning[method], chosen[method] = results, best["candidate"]
        else:
            by_fold = {held: (fold_replays(held, training=True), {}) for held in blocks}
            idx, results = tune_method(method, by_fold)
            tuning[method], chosen[method] = results, idx
        print("tuned", method, "-> candidate", chosen[method], flush=True)

    # Single held-out evaluation pass.
    held_out = {m: dict(per_trial={}, statics=[]) for m in BASELINES+SHORT2_METHODS}
    for t in ee_trials:
        held = t["block"]
        rep = replays[t["recording_id"]]
        p8 = phase8_states(rep)
        held_out["phase8_sustained"]["per_trial"][t["recording_id"]] = transition_metrics(rep, p8)
        held_out["deployed_tracker"]["per_trial"][t["recording_id"]] = tracker_metrics(rep)
        for m in SHORT2_METHODS:
            if m == "hmm":
                cfg = dict(stay=CANDIDATES["hmm"][chosen["hmm"]]["stay"])
                model = hmm_models[held][cfg["stay"]]
            elif m == "cusum":
                cfg = cusum_candidates[held][chosen["cusum"]]
                model = None
            else:
                cfg, model = CANDIDATES[m][chosen[m]], None
            held_out[m]["per_trial"][t["recording_id"]] = transition_metrics(
                rep, method_states(m, cfg, rep, model))
    for t in static_trials:
        held = t["block"]
        rep = replays[t["recording_id"]]
        want = t["label"] != "EMPTY"
        row = dict(recording_id=t["recording_id"], label=t["label"], block=held)
        held_out["phase8_sustained"]["statics"].append(dict(row, **static_metrics(rep, phase8_states(rep), want)))
        held_out["deployed_tracker"]["statics"].append(dict(row, **tracker_metrics(rep)))
        for m in SHORT2_METHODS:
            if m == "hmm":
                cfg = dict(stay=CANDIDATES["hmm"][chosen["hmm"]]["stay"])
                model = hmm_models[held][cfg["stay"]]
            elif m == "cusum":
                cfg, model = cusum_candidates[held][chosen["cusum"]], None
            else:
                cfg, model = CANDIDATES[m][chosen[m]], None
            held_out[m]["statics"].append(
                dict(row, **static_metrics(rep, method_states(m, cfg, rep, model), want)))

    summary = summarize_held_out(held_out)
    budget = latency_budget(ws, ee_trials+static_trials, replays, held_out)
    report = dict(
        schema="phantom-temporal-study-v1", status="EXPLORATORY_WITHIN_SESSION",
        caveat=("One visit, one room, one participant, legacy 5 Hz session. ENTRY/EXIT cues are PLANNED TIMES, "
                "not measured crossings. CSI transition evidence is n=2 ENTRY_EXIT trials (B02-05, B03-05); the "
                "radar-side transition evidence (ablation-01) is the same n=2 trials. Deployed-tracker replay "
                "results are not independent: its state machine and timeouts were designed on these same event "
                "trials (see phantom_temporal.py docstring). Tuning used training-fold replays only; the held-out "
                "folds were scored exactly once."),
        python=platform.python_version(), runtime_s=None,
        constants=dict(hop_s=HOP_NS/NS, hold_s=HOLD_S, window_s=A.WINDOW_NS/NS, short_window_s=SHORT_WINDOW_NS/NS,
                       cues_s=dict(entry=ENTRY_CUE_S, exit=EXIT_CUE_S),
                       tracker_cfg={k: v for k, v in T.TRACKER.items()}),
        n=dict(entry_exit_trials=len(ee_trials), static_trials=len(static_trials),
               per_block_statics={f"B{b:02d}": sum(1 for t in static_trials if t["block"] == b) for b in blocks}),
        short_window_training_windows=n2s,
        candidates={m: [dict(candidate=i, config={k: v for k, v in c.items() if not k.startswith("_")})
                        for i, c in enumerate(CANDIDATES[m])] for m in SHORT2_METHODS},
        tuning=tuning, chosen=chosen, held_out=held_out, summary=summary, budget=budget)
    report["runtime_s"] = time.time()-started
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    figures(report, replays, out)
    (out/"REPORT.md").write_text(render(report))
    print("runtime", round(report["runtime_s"], 1), "s", flush=True)
    return report


def summarize_held_out(held_out):
    """Method x (entry latency, exit latency, false transitions, empty-room occupied fraction) on held-out data."""
    out = {}
    for m, d in held_out.items():
        ent = [v["entry_latency_s"] for v in d["per_trial"].values()]
        ext = [v["exit_latency_s"] for v in d["per_trial"].values()]
        st = d["statics"]
        empty = [s for s in st if s["label"] == "EMPTY"]
        occ_statics = [s for s in st if s["label"] != "EMPTY"]
        out[m] = dict(
            entry_latency_s=ent, exit_latency_s=ext,
            n_entry_exit=len(ent),
            exits_detected=sum(v is not None for v in ext),
            false_entries_on_empty=sum(s["false_transitions"] for s in empty),
            false_exits_on_occupied=sum(s["false_transitions"] for s in occ_statics),
            empty_occupied_fraction=(float(np.mean([s["occupied_fraction"] for s in empty])) if empty else None),
            empty_trials=len(empty), occupied_static_trials=len(occ_statics))
    return out


def latency_budget(ws, trials, replays, held_out):
    """Part A: end-to-end per-component latency decomposition (measured where observable, cited otherwise)."""
    acq = acquisition_stats(trials)
    eng_ms = [r["engine_median_ms"] for r in replays.values() if r["engine_median_ms"] is not None]
    # Tracker dwell measured on replay: tracker confirmed EXIT latency vs sustained Phase 8 decision latency.
    dwell = {}
    for rid, tr in held_out["deployed_tracker"]["per_trial"].items():
        p8 = held_out["phase8_sustained"]["per_trial"][rid]["exit_latency_s"]
        if tr["exit_latency_s"] is not None and p8 is not None:
            dwell[rid] = dict(tracker_exit_s=tr["exit_latency_s"], phase8_exit_s=p8,
                              tracker_minus_phase8_s=tr["exit_latency_s"]-p8)
    c = T.TRACKER
    return dict(
        acquisition=dict(measured=acq,
                         note="Legacy 5 Hz labeled session; the live 20 Hz collector's quantum is 50 ms "
                              "(csi20-01). Radio/USB transport upstream of host_ns is not observable."),
        feature_window=dict(window_s=A.WINDOW_NS/NS, hop_s=HOP_NS/NS,
                            note=("Dominant component. After the planned 30 s exit cue the causal 4 s window "
                                  "contains person data until ~34 s; the hop quantizes detection to 0.4 s. "
                                  "Attribution on labeled transitions (improve-01, planned cues): retrained "
                                  "causal windows 2/4/8 s gave B02-05 exit latencies 14.4/12.8/16.8 s and "
                                  "B03-05 14.0 s/not-detected/not-detected.")),
        model_inference=dict(median_ms_improve01=8.96,
                             median_ms_this_study=float(np.median(eng_ms)) if eng_ms else None,
                             note="improve-01 measured 8.96 ms median for the deployed RF (predict_proba + "
                                  "fuse on precomputed features); this study measures the full per-hop "
                                  "evidence+decide path on replay. Not a dominant term."),
        decision_cadence=dict(hop_s=HOP_NS/NS, hz=NS/HOP_NS,
                              note="phantom_live9 interval_s=.4 (2.5 Hz); adds up to one hop of quantization."),
        tracker_dwell=dict(constants_s=dict(confirm_entry_s=c["confirm_entry_s"], release_s=c["release_s"],
                                            vacate_s=c["vacate_s"], settle_s=c["settle_s"],
                                            exit_max_s=c["exit_max_s"], abort_entry_s=c["abort_entry_s"],
                                            csi_confirm_votes=c["csi_confirm"], csi_vacate_votes=c["csi_vacate"]),
                           measured=dwell,
                           note=("Entry confirmation costs up to confirm_entry_s=2 s; exit uses release_s=1 s "
                                 "per radar plus vacate_s=1 s clear dwell, or the Phase-8-VACANT path. Measured "
                                 "on labeled transitions where both paths detected (planned cues).")),
        automation=dict(live_delays_s=dict(light_off_s=120., hvac_setback_s=600., arm_s=1800., alert_hold_s=60.),
                        note=("phantom_automation live profile: deliberate downstream delays AFTER the tracker "
                              "declares VACANT (light_off 120 s), doubled at LOW reliability. Not part of "
                              "detection latency; dominates end-to-end actuation latency by design.")),
        dominant="feature_window (4 s) plus tracker entry/exit dwell; inference and cadence are negligible.")


# ------------------------------------------------------------------ figures

def figures(report, replays, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    ee = [rid for rid, rep in replays.items() if rep["activity"] == "ENTRY_EXIT"]
    methods = list(BASELINES)+list(SHORT2_METHODS)
    fig, axes = plt.subplots(len(ee), 1, figsize=(11, 3.2*len(ee)), squeeze=False)
    for ax, rid in zip(axes[:, 0], ee):
        rep = replays[rid]
        ts = [r["t_s"] for r in rep["rows"]]
        p_occ = [1-r["csi_p"][0] if r["csi_p"] is not None else np.nan for r in rep["rows"]]
        p2 = [1-r["p2"][0] if r["p2"] is not None else np.nan for r in rep["rows"]]
        ax.plot(ts, p_occ, color="#3276b5", lw=1.2, label="CSI 4 s P(occ)")
        ax.plot(ts, p2, color="#c47a2c", lw=1., alpha=.8, label="CSI 2 s P(occ)")
        state_map = dict(VACANT=0, ENTERING=.66, OCCUPIED=1, EXITING=.33, UNKNOWN=np.nan)
        ax.step(ts, [state_map[r["tracker_state"]] for r in rep["rows"]], where="post",
                color="#37875d", lw=1.4, label="deployed tracker state")
        for c, name in ((ENTRY_CUE_S, "entry cue"), (EXIT_CUE_S, "exit cue")):
            ax.axvline(c, color="red", ls="--", lw=.8)
            ax.text(c+.2, 1.02, name, color="red", fontsize=8)
        ax.set_ylim(-.05, 1.15)
        ax.set_xlabel("seconds after trial start (planned cues, not measured crossings)")
        ax.set_title(rid, fontsize=9)
        ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(out/"figures/transition-timelines.png", dpi=160)
    plt.close(fig)

    s = report["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, name in ((axes[0], "entry_latency_s", "entry"), (axes[1], "exit_latency_s", "exit")):
        for i, m in enumerate(methods):
            lat = [v if v is not None else np.nan for v in s[m][key]]
            false = s[m]["false_entries_on_empty"]+s[m]["false_exits_on_occupied"]
            ax.scatter([false+.03*i], [np.nanmean(lat)], s=60, label=m)
            ax.annotate(m, (false+.03*i, np.nanmean(lat)), fontsize=6, xytext=(4, 4),
                        textcoords="offset points")
        ax.set_xlabel("false transitions on held-out static trials (n=%d)" % s[m]["empty_trials"] if m else "")
        ax.set_ylabel(f"mean {name} latency vs planned cue (s, n=2 trials)")
        ax.set_title(f"{name}: latency vs false transitions (held-out, single pass)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"figures/latency-falsetransition-tradeoff.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    comp = [("acquisition (arrival quantum, median)", report["budget"]["acquisition"]["measured"]
             ["csi_interarrival_median_s"]),
            ("decision cadence (0.4 s hop)", report["budget"]["decision_cadence"]["hop_s"]),
            ("model inference (8.96 ms)", report["budget"]["model_inference"]["median_ms_improve01"]/1000),
            ("feature window (4 s causal)", report["budget"]["feature_window"]["window_s"]),
            ("tracker entry confirm (2 s)",
             report["budget"]["tracker_dwell"]["constants_s"]["confirm_entry_s"]),
            ("automation light-off (120 s, downstream)",
             report["budget"]["automation"]["live_delays_s"]["light_off_s"])]
    vals = [v for _, v in comp]
    ax.barh([n for n, _ in comp], vals, color="#3276b5")
    ax.set_xscale("log")
    ax.set_xlabel("seconds (log scale)")
    ax.set_title("End-to-end latency components (per-component, not additive)")
    fig.tight_layout()
    fig.savefig(out/"figures/latency-budget.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ report

def _fmt(v):
    return "not detected" if v is None else f"{v:.1f} s"


def render(report):
    s, L = report["summary"], []
    L += ["# Phase 9 temporal reasoning study (temporal-01)", "",
          "Status: EXPLORATORY_WITHIN_SESSION. "+report["caveat"], ""]
    L += ["## A. End-to-end latency budget", "",
          "| component | value | evidence |",
          "|---|---|---|"]
    b = report["budget"]
    L += [f"| acquisition (arrival quantum) | median {b['acquisition']['measured']['csi_interarrival_median_s']:.3f} s, "
          f"p95 {b['acquisition']['measured']['csi_interarrival_p95_s']:.3f} s; window-end staleness median "
          f"{b['acquisition']['measured']['window_end_staleness_median_s']:.3f} s | measured from collector "
          f"host_ns on the labeled 5 Hz session; live 20 Hz quantum is 50 ms (csi20-01) |",
          f"| feature window | {b['feature_window']['window_s']:.1f} s causal + {b['feature_window']['hop_s']:.1f} s hop | "
          f"dominant term; improve-01 causal-window sweep 2/4/8 s -> B02-05 exit 14.4/12.8/16.8 s, B03-05 14.0 s/"
          f"not detected/not detected (planned cues) |",
          f"| model inference | {b['model_inference']['median_ms_improve01']:.2f} ms (improve-01 measured); full "
          f"per-hop evidence+decide median {b['model_inference']['median_ms_this_study']:.1f} ms here | measured |",
          f"| decision cadence | {b['decision_cadence']['hop_s']:.1f} s (2.5 Hz live hop, phantom_live9) | constant |",
          f"| tracker dwell | confirm_entry 2 s; release 1 s + vacate 1 s; measured vs Phase-8 path: "
          + (", ".join(f"{rid}: tracker {d['tracker_exit_s']:.1f} s vs decision {d['phase8_exit_s']:.1f} s"
                       for rid, d in b["tracker_dwell"]["measured"].items()) or "no jointly detected exit")
          + " | phantom_temporal.py constants + replay (planned cues) |",
          f"| automation transition | light_off 120 s, setback 600 s, arm 1800 s after VACANT (live profile; "
          f"doubled at LOW reliability) | phantom_automation.py; downstream of detection by design |", "",
          f"**Dominant components:** {b['dominant']}", ""]
    L += ["## B/C. Method x (latency, false transitions, empty-room occupancy) — held-out, single pass", "",
          "Latencies are detection time minus the PLANNED cue (entry 10 s, exit 30 s), sustained 2 s; n=2 "
          "ENTRY_EXIT trials. False transitions are rising/falling edges on the held-out static trials.", "",
          "| method | entry latency (n=2) | exit latency (n=2) | exits detected | false entries (EMPTY) | "
          "false exits (STATIONARY/WALKING) | EMPTY occupied fraction |",
          "|---|---|---|---|---|---|---|"]
    for m in BASELINES+SHORT2_METHODS:
        r = s[m]
        L.append("| %s | %s | %s | %d/2 | %d | %d | %s |" % (
            m, ", ".join(_fmt(v) for v in r["entry_latency_s"]),
            ", ".join(_fmt(v) for v in r["exit_latency_s"]), r["exits_detected"],
            r["false_entries_on_empty"], r["false_exits_on_occupied"],
            "n/a" if r["empty_occupied_fraction"] is None else f"{r['empty_occupied_fraction']:.3f}"))
    L += ["", "Tuning (training folds only; pre-declared candidates, " +
          "undetected transition penalized 30 s):", ""]
    for m in SHORT2_METHODS:
        L.append(f"- {m}: chose candidate {report['chosen'][m]} of {len(report['tuning'][m])}; "
                 f"training scores " +
                 "; ".join(f"c{r['candidate']}: penalty {r['mean_penalty_s']:.1f} s, false entries "
                           f"{r['false_entries']}, EMPTY occ {r['empty_occupied_fraction']:.2f}"
                           for r in report["tuning"][m]))
    L += ["", "## Coexistence answer", "",
          "See the EMPTY occupied fraction column: a fast entry path that raises occupied fraction on the B01-01 "
          "drifted EMPTY block inherits the improve-01 empty-room failure; a fast exit path that fires on "
          "STATIONARY trials shows up as false exits. The trade-off is quantified per method above and in "
          "figures/latency-falsetransition-tradeoff.png.", "",
          "## D. Verdict", "",
          "Filled in by the analysis below (see results.json summary and the limitations). With n=2 planned-cue "
          "ENTRY_EXIT trials, no latency claim can clear the improve-01 adoption-rule spirit (CI-aware, "
          "fold-consistent); the exact labeled protocol needed is "
          "experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md plus repeated measured-crossing "
          "entry/exit trials (door sensor or operator marks) across sessions.", "",
          "## Limitations", "",
          "- Planned cues, not measured crossings; n=2 ENTRY_EXIT trials (CSI); radar transition evidence is the "
          "same n=2 trials (ablation-01).",
          "- Deployed-tracker replay is not an independent test: its timeouts were designed on these event trials.",
          "- HMM emissions are fit on the deployed expert's in-sample training probabilities (optimistic).",
          "- The 2 s short-window RF is trained on training-fold windows only; held-out folds scored once.",
          "- All labeled data is the legacy 5 Hz session; the live 20 Hz pipeline changes only the acquisition "
          "row of the budget.", ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, default=Path("experiments/wifi-research/20261130-temporal-01"))
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output)


if __name__ == "__main__":
    main()
