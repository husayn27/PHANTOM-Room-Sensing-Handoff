"""P4: Free Movement end-to-end validation.

Drives the complete loop headlessly through the app actions: enable free
movement on a (novel, out-of-room) sim-live stream, confirm a sustained-novelty
event opens, disable (abort+save), verify the event persisted with context
arrays, label it, group it, and verify the recorder survives an engine restart.

Labels are user-assigned; predictions are never used as ground truth.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)

import phantom_app as APP  # noqa: E402

OUT = os.path.join(HERE, "free-movement-validation.json")


def wait_for(fn, timeout_s, poll=0.5):
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        v = fn()
        if v:
            return v
        time.sleep(poll)
    return None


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
    rid = "B01-03-WALKING-A01" if "B01-03-WALKING-A01" in app.trials else sorted(app.trials)[0]
    app.launch()
    time.sleep(0.5)
    app.start_sim_live(rid, 8.0)
    try:
        app.action("free_movement", {"enabled": True})
        st = wait_for(lambda: app.activity.state() if app.activity.state().get("free_movement") else None, 5)
        checks.append(("free_movement_enabled", st is not None, ""))

        # bedroom replay is persistently novel vs the classroom bundle -> event opens
        opened = wait_for(lambda: app.activity.state().get("open_event"), 30)
        checks.append(("event_opens_on_sustained_novelty", bool(opened), str(opened)))

        # let it accumulate rows, then disable -> abort + save
        time.sleep(6)
        app.action("free_movement", {"enabled": False})
        saved = wait_for(lambda: app.action("activity_events", {}).get("events"), 10)
        checks.append(("event_saved_after_disable", bool(saved),
                       f"{len(saved or [])} events"))
        ev = (saved or [{}])[0]
        checks.append(("event_has_context_windows", ev.get("n_windows", 0) >= 2,
                       f"n_windows={ev.get('n_windows')}, pre={ev.get('pre_windows')}"))
        npz = os.path.join(app.activity.recorder.folder, ev.get("event_id", "") + ".npz")
        import numpy as np
        arrs = np.load(npz)
        checks.append(("event_arrays_persisted",
                       arrs["z"].ndim == 3 and arrs["z"].shape[2] == 56
                       and arrs["z"].shape[0] >= 2 and len(arrs["ts"]) >= 2,
                       f"z{arrs['z'].shape} pre_z{arrs['pre_z'].shape} "
                       "(per-window 4 s grids x 56 carriers)"))

        eid = ev["event_id"]
        meta = app.action("activity_label", {"event_id": eid, "label": "bedroom-walking-demo"})
        checks.append(("label_applied", meta.get("status") == "labeled"
                       and meta.get("label") == "bedroom-walking-demo", str(meta.get("status"))))
        meta2 = app.action("activity_group", {"event_id": eid, "group": "bedroom-drill"})
        checks.append(("group_applied", meta2.get("group") == "bedroom-drill", ""))

        # recorder survives an engine restart (fresh ActivityEngine, same folder)
        import phantom_activity_live as PAL
        import phantom_activity_model as PAM
        fresh = PAL.ActivityEngine(PAM.load(os.path.join(REPO, "models", "activity-v1")),
                                   events_dir=app.activity.recorder.folder)
        listed = fresh.recorder.list()
        found = [m for m in listed if m.get("event_id") == eid]
        checks.append(("survives_restart", bool(found)
                       and found[0].get("label") == "bedroom-walking-demo"
                       and found[0].get("group") == "bedroom-drill",
                       f"{len(listed)} events after restart"))

        # cleanup: remove the drill event so the demo folder stays clean
        for suffix in (".json", ".npz"):
            try:
                os.remove(os.path.join(app.activity.recorder.folder, eid + suffix))
            except OSError:
                pass
    finally:
        try:
            app.stop_sim_live(to_replay=False)
        except Exception:
            pass
        app.close()

    passed = sum(1 for _n, ok, _d in checks if ok)
    report = dict(schema="phantom-free-movement-validation-v1",
                  generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  recording=rid,
                  checks=[dict(name=n, ok=bool(ok), detail=str(d)[:200]) for n, ok, d in checks],
                  passed=passed, total=len(checks),
                  note=("Free Movement records sustained-novelty windows with pre/post "
                        "context; labels/groups are user-assigned; predictions never "
                        "become ground truth. Evidence here is sim-live replay."))
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report["checks"], indent=1))
    print(f"{passed}/{len(checks)} checks passed -> {OUT}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
