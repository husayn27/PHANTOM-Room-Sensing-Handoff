"""P2: end-to-end sim-live validation of the activity engine through the app.

Streams recorded bedroom trials through the LIVE intake path (SimulatedLiveFeed)
with the packaged activity-v1 bundle ticking inside decide_once, exactly as in
production. Asserts pipeline behavior: statuses flow, CSI dropout degrades to
UNAVAILABLE, recovery follows, actions respond, and no engine errors surface.

NOTE: bedroom trials are a different room from the classroom-trained bundle,
so POSSIBLE_NOVEL/ENV_SHIFT statuses are legitimate outputs here, not failures.
Physical validation of the bundle remains PENDING (hardware offline).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)

import phantom_app as APP  # noqa: E402

OUT = os.path.join(HERE, "simlive-validation.json")


def sample(app, seconds, tag):
    rows = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        st = app.state()
        act = st.get("activity") or {}
        last = act.get("last") or {}
        rows.append(dict(t=round(time.time(), 2), tag=tag,
                         status=act.get("status"),
                         occ=last.get("occ"), cls3=last.get("cls3"),
                         movement=last.get("movement"),
                         novelty=(last.get("novelty") or {}).get("score"),
                         latency_ms=last.get("latency_ms"),
                         error=act.get("error") or app.activity_error))
        time.sleep(0.5)
    return rows


def main():
    checks = []
    app = APP.create_app(
        deployment=os.path.join(REPO, "experiments", "phase8-adaptive-20261128", "run-01"),
        recordings=os.path.join(REPO, "recordings", "phase7", "P7-S01"),
        run=os.path.join(REPO, "experiments", "phase9-intelligence-20261129", "run-01"),
        history=os.path.join(REPO, "experiments", "phase9-intelligence-20261129", "run-01",
                             "history", "acquisition-01-history.json"),
        baseline=os.path.join(REPO, "experiments", "phase7-prelim-20261128", "run-02"),
        source=None, mode="REPLAY",
        session_dir=os.path.join(REPO, "experiments", "live-sessions"),
    )
    checks.append(("engine_loaded", app.activity is not None, str(app.activity_error)))

    rid = sorted(app.trials)[0]
    trial = app.trials[rid]
    dur_s = (trial["end_ns"] - trial["start_ns"]) / 1e9
    print(f"sim-live source: {rid} ({dur_s:.0f}s) at 8x", flush=True)

    app.launch()
    time.sleep(0.5)

    # --- run 1: clean stream -----------------------------------------------
    app.start_sim_live(rid, 8.0)
    rows = sample(app, 25, "clean")
    app.stop_sim_live(to_replay=False)
    statuses = {r["status"] for r in rows if r["status"]}
    checks.append(("clean_statuses_present", bool(statuses), str(sorted(statuses))))
    checks.append(("clean_no_engine_error", all(not r["error"] for r in rows),
                   str([r["error"] for r in rows if r["error"]][:2])))
    preds = [r for r in rows if r["occ"]]
    checks.append(("clean_predictions_flow", len(preds) >= 10,
                   f"{len(preds)}/{len(rows)} samples had fused predictions"))

    # --- run 2: scripted CSI dropout -> UNAVAILABLE -> recovery -------------
    # Drops are relative to trial start and recur each loop; with a 30 s trial
    # at 8x a full cycle is 3.75 s wall, so 14 s covers several drop/recoveries.
    drop_start, drop_end = min(8.0, dur_s * 0.3), min(16.0, dur_s * 0.55)
    app.start_sim_live(rid, 8.0, drop_windows=[(drop_start, drop_end, "radar2")])
    rows2 = sample(app, 14, "drop")
    app.stop_sim_live(to_replay=False)
    statseq = [r["status"] for r in rows2]
    first_unav = next((i for i, s in enumerate(statseq) if s == "UNAVAILABLE"), None)
    checks.append(("dropout_degrades_UNAVAILABLE", first_unav is not None,
                   str(statseq[:12])))
    # At 8x speed the 4 s data window is only 0.5 wall-s, but loop restarts and
    # buffer resets stretch recovery; 10 samples (10 s wall) is the honest bound.
    recovered = (first_unav is not None
                 and any(s and s != "UNAVAILABLE"
                         for s in statseq[first_unav:first_unav + 10]))
    checks.append(("recovery_after_reconnect", bool(recovered),
                   str(statseq[first_unav:first_unav + 10]) if first_unav is not None else ""))
    checks.append(("legacy_csi_format_counted",
                   (app.activity.state().get("legacy_rows") or 0) > 0,
                   f"legacy_rows={app.activity.state().get('legacy_rows')} "
                   "(bedroom recordings predate CSI_B64; no CRC, counted separately)"))

    # --- actions --------------------------------------------------------------
    try:
        ev = app.action("activity_events", {})
        checks.append(("action_activity_events", isinstance(ev.get("events"), list),
                       f"{len(ev.get('events', []))} events"))
    except Exception as exc:
        checks.append(("action_activity_events", False, str(exc)))
    try:
        r = app.action("free_movement", {"enabled": True})
        ok1 = bool((r or {}).get("free_movement") or (app.activity.state().get("free_movement")))
        app.action("free_movement", {"enabled": False})
        checks.append(("action_free_movement", ok1, ""))
    except Exception as exc:
        checks.append(("action_free_movement", False, str(exc)))
    try:
        app.action("activity_label", {"event_id": "no-such-event", "label": "x"})
        checks.append(("action_label_unknown_id_clean_error", False, "no error raised"))
    except Exception as exc:
        checks.append(("action_label_unknown_id_clean_error", "unknown" in str(exc).lower()
                       or "no-such-event" in str(exc), str(exc)[:80]))

    app.close()
    passed = sum(1 for _n, ok, _d in checks if ok)
    report = dict(schema="phantom-simlive-validation-v1",
                  generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  recording=rid, checks=[dict(name=n, ok=bool(ok), detail=d)
                                         for n, ok, d in checks],
                  passed=passed, total=len(checks),
                  clean_timeline=rows[::4], drop_timeline=rows2[::2])
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report["checks"], indent=1))
    print(f"{passed}/{len(checks)} checks passed -> {OUT}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
