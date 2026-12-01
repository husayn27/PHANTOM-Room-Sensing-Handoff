"""P5: interactive learning workflow validation.

Sim-live stream -> free movement records a novel event -> user labels it ->
candidate training (grouped CV, train split + events only, frozen test
untouched) -> non-regression gate vs archived checkpoint -> approve/reject.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)

import phantom_app as APP  # noqa: E402

OUT = os.path.join(HERE, "learning-validation.json")
NEW_CLASS = "bedroom-demo-activity"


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
    created_cid = None
    eid = None
    try:
        app.action("free_movement", {"enabled": True})
        opened = wait_for(lambda: app.activity.state().get("open_event"), 30)
        checks.append(("event_opened", bool(opened), str(opened)))
        time.sleep(8)  # accumulate >= MIN_EVENT_WINDOWS windows
        app.action("free_movement", {"enabled": False})
        events = wait_for(lambda: app.action("activity_events", {}).get("events"), 10)
        ev = (events or [{}])[0]
        eid = ev.get("event_id")
        checks.append(("event_recorded", bool(eid) and ev.get("n_windows", 0) >= 8,
                       f"windows={ev.get('n_windows')}"))

        meta = app.action("activity_label", {"event_id": eid, "label": NEW_CLASS})
        checks.append(("event_labeled_new_class", meta.get("status") == "labeled", ""))

        t0 = time.time()
        rep = app.action("activity_candidate_train", {"note": "P5 validation drill"})
        checks.append(("candidate_train_returns", rep.get("status") in ("candidate", "rejected"),
                       f"{rep.get('status')}: {rep.get('reason', '')} ({time.time()-t0:.0f}s)"))
        created_cid = rep.get("candidate_id")
        if rep.get("status") == "candidate":
            nr = rep.get("nonregression") or {}
            checks.append(("nonregression_gate_pass", bool(nr.get("passed")),
                           json.dumps(nr.get("detail"))[:150]))
            checks.append(("frozen_test_untouched",
                           "test" not in json.dumps(rep.get("cv", {})).lower(),
                           "candidate CV uses train split + events only"))
            checks.append(("artifact_written", bool(created_cid) and os.path.exists(
                os.path.join(REPO, "models", "activity-candidates", created_cid, "candidate.joblib")),
                str(created_cid)))
            dec = app.action("activity_candidate_decide",
                             {"candidate_id": created_cid, "decision": "approve"})
            checks.append(("approve_works", dec.get("status") == "approved", str(dec.get("status"))))
            reg = app.action("activity_candidates", {}).get("candidates", [])
            checks.append(("registry_lists_decision",
                           any(c.get("candidate_id") == created_cid
                               and c.get("status") == "approved" for c in reg), ""))
        else:
            checks.append(("nonregression_gate_pass", False, "no candidate produced"))
            checks.append(("frozen_test_untouched", True, "n/a"))
            checks.append(("artifact_written", False, "no artifact"))
            checks.append(("approve_works", False, "no candidate"))
            checks.append(("registry_lists_decision", False, "no candidate"))
        try:
            app.action("activity_candidate_decide",
                       {"candidate_id": "no-such-candidate", "decision": "approve"})
            checks.append(("reject_unknown_id_errors", False, "no error raised"))
        except Exception as exc:
            checks.append(("reject_unknown_id_errors", "unknown" in str(exc).lower(), ""))
    finally:
        try:
            app.stop_sim_live(to_replay=False)
        except Exception:
            pass
        app.close()
        # cleanup drill artifacts: event + candidate + registry entry
        if eid:
            for suffix in (".json", ".npz"):
                try:
                    os.remove(os.path.join(REPO, "experiments", "unknown-events", eid + suffix))
                except OSError:
                    pass
        if created_cid:
            import shutil
            shutil.rmtree(os.path.join(REPO, "models", "activity-candidates", created_cid),
                          ignore_errors=True)
            reg_path = os.path.join(REPO, "models", "activity-candidates", "registry.json")
            if os.path.exists(reg_path):
                reg = [r for r in json.load(open(reg_path))
                       if r.get("candidate_id") != created_cid]
                with open(reg_path, "w") as fh:
                    json.dump(reg, fh, indent=1)

    passed = sum(1 for _n, ok, _d in checks if ok)
    report = dict(schema="phantom-learning-validation-v1",
                  generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  checks=[dict(name=n, ok=bool(ok), detail=str(d)[:250]) for n, ok, d in checks],
                  passed=passed, total=len(checks),
                  note=("Candidates are CSI-view only (events carry no radar/aux), use "
                        "user labels only, never touch the frozen test split, and never "
                        "auto-deploy. Evidence is sim-live replay."))
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report["checks"], indent=1))
    print(f"{passed}/{len(checks)} checks passed -> {OUT}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
