"""Physical validation of the live PHANTOM rig: timed trial protocols and scoring.

Ground truth comes from spoken cues at planned times, not measured crossings. Every stage therefore
starts with an unscored settle period (the 4 s decision window plus movement time), transitional
stages are never scored for occupancy, and occupancy changes are characterised by cue-relative
latency instead. Decisions arrive every 0.4 s from overlapping 4 s windows, so decision counts
overstate the number of independent observations by roughly 10x.
"""
import copy
import math

WINDOW_S = 4.0
CONFIRM = 3
GATE_M = 0.75
CLASSES = ("EMPTY", "STATIONARY", "WALKING")
OCCUPANCY = ("OCCUPIED", "VACANT")
TRACKER_ACTIVE = ("ENTERING", "OCCUPIED", "EXITING")
# Counterfactual failures replayed on the same physical windows; SIMULATED, labelled as such in records.
VARIANTS = {
    "sim_radar1_missing": dict(missing=["radar1"], csi_drop=0.0, blind=None),
    "sim_radar2_missing": dict(missing=["radar2"], csi_drop=0.0, blind=None),
    "sim_csi_drop_50": dict(missing=[], csi_drop=0.5, blind=None),
    "sim_tx_board_lost": dict(missing=["radar1", "csi1"], csi_drop=0.0, blind=None),
    "sim_csi_only": dict(missing=["radar1", "radar2"], csi_drop=0.0, blind=None),
}


def stage(start, end, occupancy, activity, instruction, say=None, settle=0., ranges=None):
    return dict(start_s=start, end_s=end, occupancy=occupancy, activity=activity, instruction=instruction,
                say=say or instruction, settle_s=settle, ranges=ranges or {})


def range_stages(markers):
    a, b, c = markers
    hold = "Stand still on marker {0}, {1:g} m straight out from radar 1, facing it."
    move = "Walk to marker {0} at {1:g} m and stand still."
    return [
        stage(0, 20, "OCCUPIED", "STATIONARY", hold.format("A", a), settle=2, ranges={"radar1": a}),
        stage(20, 25, "OCCUPIED", None, move.format("B", b), say=f"Move to marker B, {b:g} metres."),
        stage(25, 45, "OCCUPIED", "STATIONARY", hold.format("B", b), say="Hold still.", settle=3, ranges={"radar1": b}),
        stage(45, 50, "OCCUPIED", None, move.format("C", c), say=f"Move to marker C, {c:g} metres."),
        stage(50, 70, "OCCUPIED", "STATIONARY", hold.format("C", c), say="Hold still.", settle=3, ranges={"radar1": c}),
    ]


TRIALS = {
    "T01_EMPTY_BASELINE": dict(
        title="Empty room baseline", people=0, prep_s=30,
        prep_say="Trial starts in 30 seconds. Leave the room now and stay outside until you hear trial complete.",
        objective="False-occupied rate with nobody present; exposes static clutter a radar reports as a person.",
        stages=[stage(0, 60, "VACANT", "EMPTY", "Nobody in the sensing area. Stay outside until 'trial complete'.",
                      say="Recording. Stay outside.")]),
    "T02_STATIONARY_DESK": dict(
        title="Seated still at the desk (extended)", people=1, prep_s=15,
        prep_say="Trial starts in 15 seconds. Sit at the desk, hands off the keyboard, and stay still.",
        objective="Occupancy retention for a still, seated person over 90 s; false-vacant rate.",
        stages=[stage(0, 90, "OCCUPIED", "STATIONARY", "Sit still at the desk, normal breathing, no typing.",
                      say="Recording. Stay still.")]),
    "T03_WALKING": dict(
        title="Walking back and forth", people=1, prep_s=15,
        prep_say="Trial starts in 15 seconds. Go to the start of your walking path.",
        objective="Occupancy and WALKING classification during continuous motion in front of both radars.",
        stages=[stage(0, 60, "OCCUPIED", "WALKING", "Walk back and forth at normal pace along the path in front of both radars.",
                      say="Recording. Start walking.")]),
    "T04_ENTRY_EXIT": dict(
        title="Entry and exit", people=1, prep_s=30,
        prep_say="Trial starts in 30 seconds. Leave the room now and wait just outside the door.",
        objective="Cue-to-detection latency for entry and exit, and absence of premature or missed transitions.",
        stages=[
            stage(0, 15, "VACANT", "EMPTY", "Wait outside the room.", say="Recording. Wait outside."),
            stage(15, 22, None, None, "Enter, walk to the centre of the room and stand still.",
                  say="Enter now. Walk to the centre and stand still."),
            stage(22, 42, "OCCUPIED", "STATIONARY", "Stand still at the centre.", say="Hold still.", settle=2),
            stage(42, 48, None, None, "Leave the room and stay outside.", say="Exit now. Leave the room."),
            stage(48, 75, "VACANT", "EMPTY", "Stay outside until 'trial complete'.", say="Stay outside.", settle=5),
        ],
        transitions=[dict(cue_s=15, to="OCCUPIED"), dict(cue_s=42, to="VACANT")]),
    "T05_TWO_PEOPLE": dict(
        title="Two people present", people=2, prep_s=15,
        prep_say="Trial starts in 15 seconds. Person one sits still at the desk. Person two waits outside.",
        objective="Occupancy must hold with two people; activity and range are expected to be ambiguous "
                  "because each LD2410C reports a single target.",
        stages=[
            stage(0, 25, "OCCUPIED", "STATIONARY", "Person 1 sits still at the desk; person 2 waits outside.",
                  say="Recording. Person one stay still."),
            stage(25, 30, "OCCUPIED", None, "Person 2 enters.", say="Person two, enter now."),
            stage(30, 60, "OCCUPIED", None, "Person 2 walks slowly back and forth; person 1 stays seated.",
                  say="Person two, walk slowly back and forth.", settle=2),
        ]),
    "T06_RANGE_RADAR1": dict(
        title="Radar 1 range accuracy at taped markers", people=1, prep_s=15,
        prep_say="Trial starts in 15 seconds. Stand on marker A facing radar one.",
        objective="Reported radar 1 range against tape-measured distance (bias, MAE, fraction within one 0.75 m gate).",
        stages=None),
    "T07_TX_UNPLUG": dict(
        title="Physical TX board disconnect and reconnect", people=1, prep_s=15,
        prep_say="Trial starts in 15 seconds. Sit at the desk within reach of the radar one USB cable.",
        objective="Real link loss of radar 1 and the CSI transmitter: detection delay, behaviour while degraded, "
                  "and recovery time after replugging.",
        stages=[
            stage(0, 20, "OCCUPIED", "STATIONARY", "Sit still at the desk.", say="Recording. Sit still."),
            stage(20, 50, "OCCUPIED", "STATIONARY", "Unplug the radar 1 (TX board) USB cable at the computer end, then sit still.",
                  say="Unplug the radar one USB cable now, then sit still.", settle=3),
            stage(50, 85, "OCCUPIED", "STATIONARY", "Plug the radar 1 cable back into the same port, then sit still.",
                  say="Plug radar one back into the same port now, then sit still.", settle=3),
        ],
        link_watch="radar1"),
}


def build_trial(trial_id, markers=(1.0, 2.0, 3.0)):
    if trial_id not in TRIALS:
        raise ValueError(f"Unknown trial {trial_id}; choose from {', '.join(TRIALS)}")
    spec = copy.deepcopy(TRIALS[trial_id])
    spec["id"] = trial_id
    if trial_id == "T06_RANGE_RADAR1":
        markers = tuple(float(m) for m in markers)
        if len(markers) != 3 or not all(0.3 <= m <= 6.0 for m in markers) or not markers[0] < markers[1] < markers[2]:
            raise ValueError("Markers must be three increasing distances between 0.3 and 6 m")
        spec["stages"] = range_stages(markers)
        spec["markers_m"] = list(markers)
    spec.setdefault("transitions", [])
    spec["duration_s"] = spec["stages"][-1]["end_s"]
    return spec


def stage_at(spec, t):
    for i, s in enumerate(spec["stages"]):
        if s["start_s"] <= t < s["end_s"]:
            return i, s
    return None, None


def scored_stage(spec, t):
    """Stage whose truth applies to a decision ending at t, or None inside settle/transition periods."""
    _, s = stage_at(spec, t)
    if s is None or t < s["start_s"]+s["settle_s"]:
        return None
    return s


def tracker_occupancy(state):
    return "OCCUPIED" if state in TRACKER_ACTIVE else state


def predicted(sample, source):
    if source == "tracker":
        return tracker_occupancy((sample.get("tracker") or {}).get("state")), (sample.get("tracker") or {}).get("activity")
    d = sample.get("phase8") if source in ("phase8", "studio") else (sample.get("variants") or {}).get(source)
    d = d or {}
    return d.get("occupancy"), d.get("label")


def ratio(a, b):
    return None if b == 0 else a/b


def occupancy_counts(samples, spec, source):
    c = dict(n=0, abstain=0, tp=0, fp=0, tn=0, fn=0, brier_sum=0.0, brier_n=0)
    for x in samples:
        s = scored_stage(spec, x["t_s"])
        if s is None or s["occupancy"] is None:
            continue
        truth, (pred, _) = s["occupancy"], predicted(x, source)
        c["n"] += 1
        if pred not in OCCUPANCY:
            c["abstain"] += 1
        elif truth == "OCCUPIED":
            c["tp" if pred == "OCCUPIED" else "fn"] += 1
        else:
            c["fp" if pred == "OCCUPIED" else "tn"] += 1
        p = (x.get("phase8") or {}).get("p_occupied") if source in ("phase8", "studio") else None
        if p is not None:
            c["brier_sum"] += (p-(truth == "OCCUPIED"))**2
            c["brier_n"] += 1
    return c


def occupancy_metrics(c):
    """Abstentions (UNKNOWN or no decision) count against strict accuracy but not against decided-only rates.
    Rates whose denominator class is absent are None rather than a flattering 0 or 1."""
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    decided = tp+fp+tn+fn
    f1 = {}
    for name, (hit, false_pos, miss) in dict(OCCUPIED=(tp, fp, fn), VACANT=(tn, fn, fp)).items():
        support = hit+miss
        f1[name] = None if support == 0 else 2*hit/(2*hit+false_pos+miss)
    present = [v for v in f1.values() if v is not None]
    return dict(scored_decisions=c["n"], abstained=c["abstain"], coverage=ratio(decided, c["n"]),
                confusion=dict(tp=tp, fp=fp, tn=tn, fn=fn),
                accuracy=ratio(tp+tn, decided), strict_accuracy=ratio(tp+tn, c["n"]),
                false_vacant_rate=ratio(fn, tp+fn), false_occupied_rate=ratio(fp, fp+tn),
                precision_occupied=ratio(tp, tp+fp), recall_occupied=ratio(tp, tp+fn),
                f1_per_class=f1, macro_f1=sum(present)/2 if len(present) == 2 else None,
                brier=ratio(c["brier_sum"], c["brier_n"]),
                approx_independent_windows=round(c["n"]*0.4/WINDOW_S, 1))


def activity_metrics(samples, spec, source):
    confusion, n, hit = {}, 0, 0
    for x in samples:
        s = scored_stage(spec, x["t_s"])
        if s is None or s["activity"] not in CLASSES:
            continue
        _, label = predicted(x, source)
        n += 1
        hit += label == s["activity"]
        key = f"{s['activity']}->{label}"
        confusion[key] = confusion.get(key, 0)+1
    return dict(scored_decisions=n, accuracy=ratio(hit, n), confusion=confusion)


def transition_latency(samples, spec, source):
    """Cue-to-detection in data time: first decision after the cue that starts CONFIRM consecutive decisions in the
    new state. Includes human reaction and walking time; add up to 0.4 s decision interval for wall-clock."""
    out = []
    cues = spec.get("transitions", [])
    for i, tr in enumerate(cues):
        limit = cues[i+1]["cue_s"] if i+1 < len(cues) else spec["duration_s"]
        window = [x for x in samples if tr["cue_s"] <= x["t_s"] < limit]
        before = [x for x in samples if x["t_s"] < tr["cue_s"]]
        latency = None
        for j in range(len(window)-CONFIRM+1):
            if all(predicted(x, source)[0] == tr["to"] for x in window[j:j+CONFIRM]):
                latency = round(window[j]["t_s"]-tr["cue_s"], 2)
                break
        out.append(dict(cue_s=tr["cue_s"], to=tr["to"], latency_s=latency, reached=latency is not None,
                        state_at_cue=predicted(before[-1], source)[0] if before else None))
    return out


def range_metrics(samples, spec):
    per_marker = []
    for s in spec["stages"]:
        for radar, target in s["ranges"].items():
            rows = [x for x in samples if scored_stage(spec, x["t_s"]) is s]
            result = dict(radar=radar, target_m=target, decisions=len(rows))
            for field in ("tracked_m", "detection_m"):
                vals = [((x.get("ranges") or {}).get(radar) or {}).get(field) for x in rows]
                errs = [v-target for v in vals if v is not None]
                result[field] = None if not errs else dict(
                    n=len(errs), median_reported_m=round(sorted(v for v in vals if v is not None)[len(errs)//2], 3),
                    bias_m=round(sum(errs)/len(errs), 3), mae_m=round(sum(abs(e) for e in errs)/len(errs), 3),
                    rmse_m=round(math.sqrt(sum(e*e for e in errs)/len(errs)), 3),
                    within_gate=round(sum(abs(e) <= GATE_M/2 for e in errs)/len(errs), 3))
            per_marker.append(result)
    return per_marker


def link_metrics(samples, link_events, spec, board):
    """Outage timing from the collector's own connection events (host monotonic ns, same clock as decisions)."""
    down = next((e for e in link_events if e["board"] == board and e["state"] == "disconnected"), None)
    up = next((e for e in link_events if down and e["board"] == board and e["state"] == "connected"
               and e["state_ns"] > down["state_ns"]), None)
    res = dict(board=board, disconnect_ns=down and down["state_ns"], reconnect_ns=up and up["state_ns"],
               outage_s=round((up["state_ns"]-down["state_ns"])/1e9, 2) if up else None,
               detect_s=None, recover_s=None)
    if not down:
        return res
    missing = lambda x: board in ((x.get("phase8") or {}).get("missing") or [])
    first = next((x for x in samples if x["window_end_ns"] >= down["state_ns"] and missing(x)), None)
    if first:
        res["detect_s"] = round((first["window_end_ns"]-down["state_ns"])/1e9, 2)
    if up:
        after = [x for x in samples if x["window_end_ns"] >= up["state_ns"]]
        for j in range(len(after)-CONFIRM+1):
            if all(not missing(x) and (x.get("phase8") or {}).get("mode") == "FULL" for x in after[j:j+CONFIRM]):
                res["recover_s"] = round((after[j]["window_end_ns"]-up["state_ns"])/1e9, 2)
                break
    end_ns = up["state_ns"] if up else float("inf")
    degraded = [x for x in samples if down["state_ns"] <= x["window_end_ns"] < end_ns]
    res["during_outage"] = dict(
        decisions=len(degraded),
        occupancy={k: sum(predicted(x, "phase8")[0] == k for x in degraded) for k in ("OCCUPIED", "VACANT", "UNKNOWN")},
        tracker={k: sum(predicted(x, "tracker")[0] == k for x in degraded) for k in ("OCCUPIED", "VACANT", "UNKNOWN")},
        csi_missing_fraction=ratio(sum("csi1" in ((x.get("phase8") or {}).get("missing") or []) for x in degraded),
                                   len(degraded)))
    return res


def sources_in(samples):
    names = ["phase8", "tracker"]
    for x in samples:
        names += [k for k in (x.get("variants") or {}) if k not in names]
    return names


def trial_metrics(spec, samples, studio_samples=(), link_events=()):
    out = dict(trial_id=spec["id"], decisions=len(samples),
               expected_decisions=round(spec["duration_s"]/0.4),
               occupancy={}, activity={}, latency={})
    for src in sources_in(samples):
        out["occupancy"][src] = occupancy_metrics(occupancy_counts(samples, spec, src))
        if src != "tracker":
            out["activity"][src] = activity_metrics(samples, spec, src)
        if spec.get("transitions"):
            out["latency"][src] = transition_latency(samples, spec, src)
    if studio_samples:
        out["occupancy"]["studio_8776"] = occupancy_metrics(occupancy_counts(studio_samples, spec, "studio"))
    if any(s["ranges"] for s in spec["stages"]):
        out["range"] = range_metrics(samples, spec)
    if spec.get("link_watch"):
        out["link"] = link_metrics(samples, list(link_events), spec, spec["link_watch"])
    modes = {}
    for x in samples:
        m = (x.get("phase8") or {}).get("mode")
        modes[m] = modes.get(m, 0)+1
    out["modes"] = modes
    return out


def pooled(records, source="phase8"):
    """Pools decision-level counts across completed trials; macro F1 is only defined once both classes appear."""
    total = dict(n=0, abstain=0, tp=0, fp=0, tn=0, fn=0, brier_sum=0.0, brier_n=0)
    for r in records:
        samples = r["studio_samples"] if source == "studio" else r["samples"]
        c = occupancy_counts(samples, r["spec"], source)
        for k in total:
            total[k] += c[k]
    return occupancy_metrics(total)
