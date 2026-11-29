"""Synthetic fixtures only: no hardware, no serial ports, and nothing written into real recordings."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

import phantom_adaptive as A
import phantom_anomaly as N
import phantom_automation as M
import phantom_calibration as C
import phantom_history as H
import phantom_live9 as L
import phantom_spatial as S
import phantom_supervisor as V
import phantom_temporal as T
from phantom_five import RATES
from phantom_recording import ZERO, append_entry, encode
from phantom_studio import handler

NS = 1_000_000_000
STEP = 400_000_000
START = 1_000_000_000_000
# Mounted board orientation from the real Phase 8 reference: gravity lies mostly along x, so a turn about z is visible.
GRAVITY = [8.605, 3.595, .727]
RUN = Path(__file__).with_name("experiments")/"phase9-intelligence-20261129"/"run-01"


def radar_values(state):
    on, walk = state != "empty", state == "walk"
    return dict(reported_presence=on, moving_target=walk, stationary_target=on, moving_distance_cm=200 if walk else 0,
                stationary_distance_cm=150 if on else 0, detection_distance_cm=(200 if walk else 150) if on else 0,
                moving_energy=60 if walk else 0, stationary_energy=(60 if walk else 100) if on else 3)


def entry_exit(s):
    state = "empty" if s < 10 or s >= 33 else "walk" if s < 14 or s >= 30 else "still"
    return state, state


def trial(rid, activity, block, kind, label, count, scene, duration=30, start=START):
    rng = np.random.default_rng(len(rid))
    pts = {s: [] for s in RATES}
    for i in range(duration*10):
        t = start+i*100_000_000
        r1, r2 = scene(i/10)
        for sid, st in (("radar1", r1), ("radar2", r2)):
            pts[sid].append(dict(host_ns=t, sequence=i, epoch=1, values=radar_values(st)))
        xyz = (np.array(GRAVITY)+rng.normal(0, .01, 3)).tolist()
        pts["accelerometer1"].append(dict(host_ns=t+1, sequence=i, epoch=1, values=dict(xyz_m_s2=xyz)))
        pts["light1"].append(dict(host_ns=t+2, sequence=i, epoch=1, values=dict(adc_raw=80)))
        if i % 2 == 0:
            pts["csi1"].append(dict(host_ns=t+3, sequence=i//2, epoch=1,
                                    values=dict(spectrum=(10+rng.random(64)).tolist(), rssi=-60+rng.normal(0, .5))))
    return dict(recording_id=rid, activity=activity, block=block, kind=kind, label=label, count=count, notes="",
                start_ns=start, end_ns=start+duration*NS, duration_s=float(duration), points=pts)


def trials():
    return [trial("B01-01-EMPTY-A01", "EMPTY", 1, "static", "EMPTY", 0, lambda s: ("empty", "empty"), start=START-100*NS),
            trial("B01-02-STATIONARY-A01", "STATIONARY", 1, "static", "STATIONARY", 1, lambda s: ("still", "still"),
                  start=START-60*NS),
            trial("B01-05-ENTRY_EXIT-A01", "ENTRY_EXIT", 1, "event", None, None, entry_exit, duration=50)]


class Presence:
    """Stub expert: radar feature 0 is mean firmware presence; CSI always undecided."""
    def __init__(self, radar):
        self.radar = radar

    def predict_proba(self, x):
        if not self.radar:
            return np.array([[.5, .5, 0.]])
        return np.array([[0., 1., 0.]]) if x[0][0] >= .5 else np.array([[1., 0., 0.]])


REFERENCE = dict(light_adc=80., gravity_m_s2=GRAVITY)
DEPLOYMENT = dict(csi_variant="dynamic", config=A.FUSION, replay_rule="fixture", versions=A.versions(),
                  reference=REFERENCE, model_sets=["final", "holdout-B01"])


def engine(name):
    models = dict(radar1=Presence(True), radar2=Presence(True), csi1=Presence(False))
    return A.Engine(models, REFERENCE, "dynamic", A.FUSION, dict(model_set=name, csi_variant="dynamic", training_trials=[]))


def app(trial_id="B01-05-ENTRY_EXIT-A01", **kw):
    clock = [START]
    kw.setdefault("mode", None if kw.get("source") else "REPLAY")
    a = L.Live9({"final": engine("final"), "holdout-B01": engine("holdout-B01")}, DEPLOYMENT, trials(),
                clock=lambda: clock[0], trial=None if kw.get("source") else trial_id, **kw)
    return a, clock


def run(a, clock, seconds):
    for _ in range(int(round(seconds*NS/STEP))):
        clock[0] += STEP
        a.decide_once()


def tracker_events(a):
    return [e for e in a.log.recent if e["source"] == "tracker"]


def source_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    (root/"session.json").write_text(json.dumps(dict(schema="phantom-radar-pair-v1",
                                                    peripherals_wiring_operator_confirmed=True)))
    for b in A.RADARS:
        (root/b).mkdir(exist_ok=True)
    return root


def board_entries(t, i, r1, r2, rng):
    """Collector journal entries for one 0.1 s sample: (board, kind, payload)."""
    out = [("radar1", "packet", dict(host_ns=t, host_frame_sequence=i, bridge_receipt_us=i*100_000, epoch=1,
                                     values=radar_values(r1))),
           ("radar2", "packet", dict(host_ns=t, host_frame_sequence=i, bridge_receipt_us=i*100_000, epoch=1,
                                     values=radar_values(r2))),
           ("radar2", "peripheral_packet", dict(host_ns=t+1, sequence=i, device_us=i*100_000, epoch=1, timing="fixture",
                                                errors=dict(accelerometer1=None, light1=None),
                                                values=dict(accelerometer1=dict(xyz_m_s2=(np.array(GRAVITY)+rng.normal(0, .01, 3)).tolist()),
                                                            light1=dict(adc_raw=80))))]
    if i % 2 == 0:
        out.append(("radar2", "csi_packet", dict(host_ns=t+2, sequence=i//2, device_us=i*100_000, epoch=1,
                                                 values=dict(spectrum=(10+rng.random(64)).tolist(), rssi=-60.))))
    return out


def write_journals(root, seconds=50, radar1_until=40, scene=entry_exit):
    """Hash-chained collector journals following the synthetic entry/exit trial; radar 1 disconnects early."""
    rng = np.random.default_rng(3)
    files = {b: (root/b/"events.jsonl").open("w") for b in A.RADARS}
    chain = {b: [0, ZERO] for b in A.RADARS}

    def put(board, kind, payload):
        n, prev = chain[board]
        chain[board] = [n+1, append_entry(files[board], n, prev, kind, payload)]
    for b in A.RADARS:
        put(b, "connection", dict(state="connected", epoch=1, host_ns=START))
    for i in range(seconds*10):
        t = START+i*100_000_000
        if i == radar1_until*10:
            put("radar1", "connection", dict(state="disconnected", epoch=1, host_ns=t))
        for board, kind, payload in board_entries(t, i, *scene(i/10), rng):
            if board == "radar1" and i >= radar1_until*10:
                continue
            put(board, kind, payload)
    for f in files.values():
        f.close()


def history_for(root):
    source = source_dir(root)
    write_journals(source)

    def create(deployment, recordings, source=None, data=None, interval_s=.4):
        return L.Live9({"final": engine("final"), "holdout-B01": engine("holdout-B01")}, DEPLOYMENT, trials(),
                       source=source, data=data, interval_s=interval_s)
    with mock.patch.object(H.L, "create", create):
        a, r = H.analyse("fixture-deployment", "fixture-recordings", source)
    return a, r, H.summarize(a, r, source, True)


def dec(occ, reliability="HIGH"):
    return dict(occupancy=occ, reliability=reliability, mode="FULL",
                label="EMPTY" if occ == "VACANT" else "STATIONARY")


def rd(engaged=False, motion=0., energy=3., distance=1.5, still=5., last_motion=None):
    return dict(motion=motion, energy=energy, slope=0., distance=distance, still_s=still, last_motion_ns=last_motion,
                presence=float(engaged), engaged=engaged, clear=not engaged and motion < 15 and energy < 30, samples=20)


class Feed:
    """Drives a bare Tracker at 0.4 s steps and collects its events."""
    def __init__(self, cfg=None, bands=None):
        self.tr, self.t, self.events = T.Tracker(cfg, bands), 0, []

    def __call__(self, occ, r1=None, r2=None, n=1, reliability="HIGH"):
        for _ in range(n):
            self.t += STEP
            out = self.tr.update(self.t, dec(occ, reliability) if occ else None,
                                 dict(radar1=r1 if not callable(r1) else r1(self.t),
                                      radar2=r2 if not callable(r2) else r2(self.t)))
            self.events += [dict(e, at=self.t) for e in out["events"]]
        return out

    def kinds(self):
        return [e["kind"] for e in self.events]


CLEAR = rd()
STILL = rd(engaged=True, energy=100., still=5.)


def walking(t):
    return rd(engaged=True, motion=60., energy=60., still=0., last_motion=t)


class TrackerTests(unittest.TestCase):
    def test_waits_for_a_steady_phase8_decision_before_tracking(self):
        f = Feed()
        f("VACANT", CLEAR, CLEAR, n=3)
        f("OCCUPIED", CLEAR, STILL, n=3)
        out = f("VACANT", CLEAR, CLEAR, n=4)
        self.assertEqual(out["state"], "UNKNOWN")
        self.assertIn("Settling", out["basis"])
        out = f("VACANT", CLEAR, CLEAR, n=2)
        self.assertEqual(out["state"], "VACANT")
        self.assertEqual(f.kinds(), ["TRACKING_STARTED"])
        g = Feed()
        for k in range(30):
            out = g("VACANT" if k % 2 else "OCCUPIED", CLEAR, CLEAR)
            if out["state"] != "UNKNOWN":
                break
        self.assertAlmostEqual(g.t/NS, T.TRACKER["settle_max_s"]+.4, delta=.41)

    def test_entry_partial_exit_cancel_exit_and_data_gap(self):
        f = Feed()
        f("VACANT", CLEAR, CLEAR, n=6)
        out = f("VACANT", walking, CLEAR)
        self.assertEqual(out["state"], "ENTERING")
        onset = f.t
        out = f("OCCUPIED", walking, walking)
        self.assertEqual(out["state"], "OCCUPIED")
        entry = f.events[-1]
        self.assertEqual((entry["kind"], entry["t_ns"]), ("ENTRY", onset))
        f("OCCUPIED", STILL, STILL, n=5)
        f("OCCUPIED", walking, STILL, n=2)
        last_motion = f.t
        out = f("OCCUPIED", CLEAR, STILL, n=4)
        self.assertEqual(out["state"], "EXITING")
        self.assertTrue(out["partial_exit"])
        self.assertTrue(out["radars"]["radar1"]["released"] if out["radars"]["radar1"] else True)
        out = f("OCCUPIED", CLEAR, STILL, n=21)
        self.assertEqual(out["state"], "OCCUPIED")
        self.assertIn("EXIT_CANCELLED", f.kinds())
        f("OCCUPIED", walking, walking, n=2)
        last_motion = f.t
        out = f("OCCUPIED", CLEAR, CLEAR)
        self.assertEqual(out["state"], "EXITING")
        out = f("VACANT", CLEAR, CLEAR)
        self.assertEqual(out["state"], "VACANT")
        exit_ = f.events[-1]
        self.assertEqual(exit_["kind"], "EXIT")
        self.assertEqual(exit_["t_ns"], last_motion)
        self.assertGreater(exit_["latency_s"], 0)
        f("OCCUPIED", walking, walking, n=2)
        out = f(None)
        self.assertEqual(out["state"], "UNKNOWN")
        self.assertEqual(f.kinds()[-1], "DATA_GAP")
        out = f("OCCUPIED", STILL, STILL, n=6)
        self.assertEqual(out["state"], "OCCUPIED")
        self.assertEqual(f.kinds()[-1], "RESUMED")
        self.assertIn("not observed", out["basis"])

    def test_motionless_return_needs_phase8_and_recover_time_and_boundary_rule_discounts_it(self):
        far = rd(engaged=True, energy=100., distance=3., still=10.)
        f = Feed()
        f("VACANT", CLEAR, CLEAR, n=6)
        out = f("VACANT", CLEAR, far, n=20)
        self.assertEqual(out["state"], "VACANT")
        g = Feed()
        g("VACANT", CLEAR, CLEAR, n=6)
        out = g("OCCUPIED", CLEAR, far, n=10)
        self.assertEqual(out["state"], "VACANT")
        out = g("OCCUPIED", CLEAR, far)
        self.assertEqual(out["state"], "ENTERING")
        self.assertIn("held a return for 4 s", out["basis"])
        b = Feed(dict(boundary_rule=True), dict(radar2=[(2.8, 3.1)]))
        b("VACANT", CLEAR, CLEAR, n=6)
        out = b("OCCUPIED", CLEAR, far, n=20)
        self.assertEqual(out["state"], "VACANT")
        self.assertTrue(out["radars"]["radar2"]["boundary"])
        self.assertTrue(out["boundary_rule"])

    def test_csi_only_needs_repeated_votes_and_is_low_trust(self):
        f = Feed()
        f("VACANT", n=6)
        out = f("OCCUPIED")
        self.assertEqual(out["state"], "ENTERING")
        self.assertTrue(out["csi_only"])
        self.assertEqual(out["reliability"], "LOW")
        f("OCCUPIED", n=3)
        self.assertEqual(f.kinds()[-1], "ENTRY")
        self.assertTrue(f.events[-1]["csi_only"])
        out = f("VACANT", n=6)
        self.assertEqual(out["state"], "VACANT")
        self.assertIn("CSI only", f.events[-1]["basis"])


class LogAndAnalyticsTests(unittest.TestCase):
    def test_event_log_is_hash_chained_and_only_persists_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"events.jsonl"
            log = T.EventLog(path)
            log.append(dict(kind="ENTRY", t_ns=1))
            log.append(dict(kind="DEMO", t_ns=2), persist=False)
            log.append(dict(kind="EXIT", t_ns=3))
            self.assertEqual(len(path.read_text().splitlines()), 2)
            self.assertEqual([e["persisted"] for e in log.recent], [True, False, True])
            again = T.EventLog(path)
            self.assertEqual(again.index, 2)
            self.assertEqual([e["kind"] for e in again.recent], ["ENTRY", "EXIT"])
            lines = path.read_text().splitlines()
            path.write_text(lines[0].replace('"ENTRY"', '"EXIT"')+"\n"+lines[1]+"\n")
            with self.assertRaises(ValueError):
                T.EventLog(path)
        self.assertIsNone(T.EventLog(None).path)

    def test_analytics_sessions_and_utilization(self):
        a = T.Analytics()
        steps = [("UNKNOWN", [])]*5+[("VACANT", ["TRACKING_STARTED"])]+[("VACANT", [])]*9+[("OCCUPIED", ["ENTRY"])] + \
            [("OCCUPIED", [])]*24+[("VACANT", ["EXIT"])]+[("VACANT", [])]*10
        for k, (state, kinds) in enumerate(steps):
            t = (k+1)*NS
            a.add(dict(t_ns=t, state=state, activity="STATIONARY" if state == "OCCUPIED" else None,
                       events=[dict(kind=x, t_ns=t) for x in kinds]))
        s = a.summary(len(steps)*NS)
        self.assertEqual((s["sessions"], s["complete_sessions"], s["entries"], s["exits"]), (1, 1, 1, 1))
        self.assertEqual(s["median_session_s"], 25.)
        self.assertEqual(s["seconds"]["UNKNOWN"], 5.)
        self.assertAlmostEqual(s["utilization"], 25/45, places=3)
        self.assertEqual(s["activity_seconds"]["STATIONARY"], 25.)
        self.assertIn("not person counts", s["basis"])


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.trials = {t["recording_id"]: t for t in trials()}
        self.training = C.training_baseline(DEPLOYMENT, [t for t in self.trials.values() if t["kind"] == "static"])

    def drive(self, rid, seconds=20, tamper=None, at_s=8., links=None, cut=None):
        t0, mon, eng = self.trials[rid]["start_ns"], N.Monitor(self.training), engine("final")
        raised = []
        for k in range(1, int(seconds/.4)+1):
            t = t0+k*STEP
            pts = {s: [p for p in v if t-L.LOOKBACK_NS <= p["host_ns"] <= t and not (cut and s in cut and p["host_ns"] > t0+cut[s]*NS)]
                   for s, v in self.trials[rid]["points"].items()}
            fake = ()
            if tamper and t >= t0+at_s*NS:
                pts, fake = N.tamper(pts, tamper, t0+int(at_s*NS)), (N.TAMPERS[tamper][0],)
            out = eng.decide(eng.evidence(pts, t), "adaptive")
            res = mon.update(t, pts, out, None, links, (), fake)
            raised += [dict(e, at_s=round(k*.4, 1)) for e in res["events"] if e["kind"] == "RAISED"]
        return res, raised

    def test_clean_recording_raises_nothing_and_warms_up(self):
        res, raised = self.drive("B01-02-STATIONARY-A01")
        self.assertEqual([e for e in raised if e["severity"] != "info"], [])
        self.assertFalse(res["warming_up"])

    def test_simulated_tampers_are_detected_and_labeled(self):
        for kind, code, severity in (("jolt", "BOARD_HANDLED", "critical"), ("vibration", "VIBRATION", "warning"),
                                     ("tilt", "PLACEMENT_DIFFERS_FROM_TRAINING", "warning"),
                                     ("csi_shift", "CSI_SHIFT", "critical"), ("csi_frozen", "CSI_FROZEN", "warning")):
            res, raised = self.drive("B01-02-STATIONARY-A01", 25, kind)
            hit = [e for e in raised if e["code"] == code]
            self.assertTrue(hit, kind)
            self.assertGreaterEqual(hit[0]["at_s"], 8., kind)
            self.assertTrue(hit[0]["simulated"], kind)
            active = {a["code"]: a for a in res["active"]}
            self.assertEqual(active[code]["severity"], severity, kind)
        with self.assertRaises(ValueError):
            N.tamper({}, "unplug", 0)

    def test_stale_streams_links_and_no_radar(self):
        res, raised = self.drive("B01-02-STATIONARY-A01", 20, cut=dict(radar1=10.))
        self.assertIn("STREAM_STALE:radar1", {a["code"] for a in res["active"]})
        res, _ = self.drive("B01-02-STATIONARY-A01", 20, cut=dict(radar1=10., radar2=10., csi1=10.))
        codes = {a["code"]: a for a in res["active"]}
        self.assertEqual(codes["NO_RADAR"]["message"], "No radar data, and Wi-Fi CSI is unavailable too")
        self.assertIn("NO_DECISION", codes)
        t0 = self.trials["B01-02-STATIONARY-A01"]["start_ns"]
        links = dict(radar1=dict(state="disconnected", board="TX board", onset_ns=t0-3600*NS, state_ns=t0+15*NS))
        res, _ = self.drive("B01-02-STATIONARY-A01", 20, links=links)
        link = {a["code"]: a for a in res["active"]}["LINK:radar1"]
        self.assertEqual(link["severity"], "critical")
        self.assertGreater(link["age_s"], 3600)


class SupervisorAndAutomationTests(unittest.TestCase):
    def decision(self, mode="FULL"):
        return dict(occupancy="OCCUPIED", reliability="HIGH", mode=mode, available=["radar1", "radar2", "csi1"],
                    missing=[], explanation=["fixture"], context=dict(flags=[]), disagreement=dict(radars=False))

    def anomaly(self, code, severity, simulated=False):
        return dict(active=[dict(code=code, severity=severity, message=code, recommendation="fix", simulated=simulated,
                                 age_s=1.)])

    def test_csi_exclusion_has_hysteresis_and_simulated_conditions_are_named(self):
        sup, track = V.Supervisor(), dict(state="OCCUPIED", reliability="HIGH", basis="fixture", radars={})
        cal = dict(active=dict(version=0))
        s = sup.assess(1, self.decision(), track, self.anomaly("CSI_SHIFT", "critical", True), cal, "REPLAY")
        self.assertEqual(s["new_actions"][0]["action"], "EXCLUDE_CSI_FROM_ACTIVITY")
        self.assertEqual(s["status"], "ATTENTION")
        self.assertIn("SIMULATED", s["headline"])
        self.assertEqual(s["fallback"]["occupancy_sensors"], ["radar1", "radar2"])
        s = sup.assess(2, self.decision(), track, self.anomaly("CSI_SHIFT", "warning"), cal, "REPLAY")
        self.assertEqual(s["new_actions"], [])
        self.assertIn("csi1", sup.mask())
        s = sup.assess(3, self.decision(), track, dict(active=[]), cal, "REPLAY")
        self.assertEqual(s["new_actions"][0]["action"], "RESTORE_CSI")
        self.assertEqual(s["status"], "NOMINAL")
        s = sup.assess(4, None, None, dict(active=[]), cal, "LIVE")
        self.assertEqual(s["status"], "FAULT")
        s = sup.assess(5, self.decision(), track, self.anomaly("PLACEMENT_DIFFERS_FROM_TRAINING", "warning"), cal, "LIVE")
        self.assertEqual(s["reliability"], "MEDIUM")
        self.assertTrue(any("calibration" in r for r in s["recommendations"]))
        sup.auto_fallback = False
        s = sup.assess(6, self.decision(), track, self.anomaly("CSI_SHIFT", "critical"), cal, "LIVE")
        self.assertEqual(s["fallback"]["excluded"], [])

    def test_automation_is_simulated_conservative_and_alerts_when_armed(self):
        sim = M.Simulator("demo")
        step = lambda t, state, rel="HIGH", kinds=(): sim.update(int(t*NS), dict(
            state=state, reliability=rel, events=[dict(kind=k) for k in kinds]), None, None, dict(reliability=rel))
        for t in range(0, 60):
            out = step(t, "UNKNOWN")
        self.assertEqual(out["devices"]["lighting"]["state"], "ON")
        self.assertEqual(out["commands"], [])
        sim.reset()
        states = [step(t, "VACANT")["devices"]["lighting"]["state"] for t in range(0, 7)]
        self.assertEqual(states[:3], ["ON", "ON", "ON"])
        self.assertIn("DIM", states)
        self.assertEqual(states[-1], "OFF")
        sim.reset()
        states = [step(t, "VACANT", "LOW")["devices"]["lighting"]["state"] for t in range(0, 7)]
        self.assertNotEqual(states[-1], "OFF")
        sim.reset()
        for t in range(0, 25):
            out = step(t, "VACANT")
        self.assertEqual(out["devices"]["security"]["state"], "ARMED_AWAY")
        out = step(25, "OCCUPIED", kinds=("ENTRY",))
        self.assertEqual(out["devices"]["security"]["state"], "ALERT")
        self.assertEqual(out["alerts"], 1)
        self.assertTrue(all(c["simulated"] for c in out["commands"]))
        self.assertEqual(out["status"], "SIMULATED")
        self.assertGreater(out["energy"]["saved_fraction"], 0)
        with self.assertRaises(ValueError):
            sim.set_timescale("fast")


class SpatialTests(unittest.TestCase):
    def test_coverage_and_estimate_are_labeled_estimates(self):
        room = S.Room()
        cov = room.coverage()
        f = cov["fractions"]
        self.assertAlmostEqual(f["both"]+f["one"]+f["blind"], 1., delta=.01)
        self.assertEqual((cov["status"], cov["room"]["status"]), ("ESTIMATED", "ILLUSTRATIVE"))
        self.assertIs(room.coverage(), cov)
        est = room.estimate(dict(radar1=dict(engaged=True, distance_m=1.5), radar2=None))
        self.assertEqual(est["status"], "ESTIMATED")
        self.assertIn("not a person count", est["caveat"])
        self.assertAlmostEqual(sum(est["probabilities"].values()), 1., delta=.05)
        self.assertIsNone(room.estimate(dict(radar1=dict(engaged=False, distance_m=1.))))
        apart = room.estimate(dict(radar1=dict(engaged=True, distance_m=.9), radar2=dict(engaged=True, distance_m=5.5)))
        self.assertFalse(apart["consistent"])
        custom = dict(S.DEFAULT_ROOM, status="CONFIGURED", width_m=5.)
        room.set(custom)
        self.assertEqual(room.room["status"], "CONFIGURED")
        self.assertNotEqual(room.coverage()["revision"], cov["revision"])
        for bad in (dict(width_m=0.5), dict(door=dict(wall="up", center_m=1, width_m=1)),
                    dict(sensors=dict(S.DEFAULT_ROOM["sensors"], radar1=dict(x_m=9., y_m=1., heading_deg=0.)))):
            with self.assertRaises(ValueError):
                S.validate(dict(S.DEFAULT_ROOM, **bad))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.trials = {t["recording_id"]: t for t in trials()}
        self.training = C.training_baseline(DEPLOYMENT, [t for t in self.trials.values() if t["kind"] == "static"])

    def capture(self, guide, rid):
        tr = self.trials[rid]
        guide.begin(tr["start_ns"], dict(room_empty=True, placement_final=True), "REPLAY", True, rid)
        fetch = lambda a, b: {s: [p for p in v if a <= p["host_ns"] <= b] for s, v in tr["points"].items()}
        for k in range(1, 60):
            guide.tick(tr["start_ns"]+k*STEP, dict(occupancy="VACANT"), fetch, self.training)
        return guide.state

    def test_training_baseline_digest_and_boundary_bands(self):
        self.assertEqual(C.digest(self.training), self.training["sha256"])
        bands, frac = C.boundary_bands([dict(values=dict(detection_distance_cm=300, moving_energy=0, stationary_energy=100))]*5
                                       + [dict(values=radar_values("empty"))]*95)
        self.assertEqual(bands, [[2.9, 3.1]])
        self.assertAlmostEqual(frac, .05)

    def test_guided_capture_accepts_only_a_passing_empty_room_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"calibration"
            store = C.Store(self.training, folder)
            guide = C.Guide(store)
            with self.assertRaises(ValueError):
                guide.begin(0, dict(room_empty=True), "LIVE", True, "x")
            self.assertEqual(self.capture(guide, "B01-02-STATIONARY-A01"), "FAILED")
            failed = {c["name"] for c in guide.results if not c["passed"]}
            self.assertIn("No sustained radar1 target", failed)
            with self.assertRaises(ValueError):
                guide.accept()
            guide.cancel()
            self.assertEqual(self.capture(guide, "B01-01-EMPTY-A01"), "REVIEW")
            b = guide.accept()
            self.assertEqual((b["id"], store.active_id, guide.state), ("cal-0001", "cal-0001", "IDLE"))
            self.assertTrue((folder/"baseline-0001.json").is_file())
            again = C.Store(self.training, folder)
            self.assertEqual(again.active_id, "cal-0001")
            again.activate("cal-0000")
            self.assertEqual(C.Store(self.training, folder).active_id, "cal-0000")
            with self.assertRaises(ValueError):
                again.activate("cal-9999")
            text = (folder/"baseline-0001.json").read_text()
            (folder/"baseline-0001.json").write_text(text.replace('"version":1', '"version":7'))
            with self.assertRaises(ValueError):
                C.Store(self.training, folder)


class Live9Tests(unittest.TestCase):
    def test_replay_entry_exit_events_automation_and_analytics(self):
        a, clock = app()
        run(a, clock, 48)
        ev = tracker_events(a)
        kinds = [e["kind"] for e in ev]
        self.assertEqual(kinds, ["TRACKING_STARTED", "ENTRY", "EXIT"])
        start = a.replay["trial"]["start_ns"]
        entry, exit_ = ev[1], ev[2]
        self.assertTrue(10 <= (entry["t_ns"]-start)/NS <= 11)
        self.assertTrue(32.5 <= (exit_["t_ns"]-start)/NS <= 34)
        self.assertLess((exit_["confirmed_ns"]-start)/NS, 36)
        self.assertFalse(any(e["persisted"] for e in a.log.recent))
        s = a.state()
        self.assertEqual(s["track"]["state"], "VACANT")
        self.assertEqual(s["automation"]["devices"]["lighting"]["state"], "OFF")
        self.assertTrue(all(c["simulated"] for c in s["automation"]["commands"]))
        self.assertEqual(s["analytics"]["complete_sessions"], 1)
        self.assertGreater(s["tally9"]["instants"], 80)
        wrong = [h for h in a.history9 if h["reference"] and L.occupied_like(h["state"]) != h["reference"]]
        self.assertEqual({h["state"] for h in wrong}, {"UNKNOWN"})
        self.assertLessEqual(len(wrong), 4)
        self.assertIsNone(s["event_log"]["path"])
        self.assertTrue(encode(s))

    def test_tamper_calibration_room_and_tracker_actions_in_replay(self):
        with tempfile.TemporaryDirectory() as d:
            room_path = Path(d)/"room.json"
            a, clock = app("B01-02-STATIONARY-A01", room_path=room_path)
            run(a, clock, 8)
            s = a.action("tamper", dict(kind="jolt"))
            self.assertTrue(s["simulation"]["active"])
            run(a, clock, 2)
            s = a.state()
            self.assertEqual(s["supervisor"]["status"], "ATTENTION")
            self.assertIn("SIMULATED", s["supervisor"]["headline"])
            handled = [x for x in s["anomalies"]["active"] if x["code"] == "BOARD_HANDLED"]
            self.assertTrue(handled and handled[0]["simulated"])
            self.assertEqual(s["track"]["state"], "OCCUPIED")
            with self.assertRaises(ValueError):
                a.action("calibrate", dict(room_empty=True, placement_final=True))
            with self.assertRaises(ValueError):
                a.action("tamper", dict(kind="unplug"))
            a.action("tamper", dict(kind=None))
            a.action("mode", dict(mode="REPLAY", trial="B01-01-EMPTY-A01", speed=1))
            with self.assertRaises(ValueError):
                a.action("calibrate", dict(room_empty=True))
            a.action("calibrate", dict(room_empty=True, placement_final=True))
            with self.assertRaises(ValueError):
                a.action("tamper", dict(kind="tilt"))
            run(a, clock, 21)
            self.assertEqual(a.state()["calibration"]["guide"]["state"], "REVIEW")
            run(a, clock, 12)
            s = a.action("calibration", dict(decision="accept"))
            self.assertEqual(s["calibration"]["active"], "cal-0001")
            self.assertFalse(s["calibration"]["persisted"])
            s = a.action("room", dict(room=dict(S.DEFAULT_ROOM, width_m=5.)))
            self.assertEqual(json.loads(room_path.read_text())["status"], "CONFIGURED")
            with self.assertRaises(ValueError):
                a.action("room", dict(room=dict(S.DEFAULT_ROOM, width_m=50.)))
            self.assertEqual(json.loads(room_path.read_text())["width_m"], 5.)
            a.action("room", dict(default=True))
            self.assertEqual(json.loads(room_path.read_text())["status"], "ILLUSTRATIVE")
            s = a.action("tracker", dict(boundary_rule=True))
            self.assertTrue(s["tracker_config"]["boundary_rule"])
            for name, bad in (("tracker", dict(boundary_rule="yes")), ("fallback", dict(auto=1)),
                              ("analytics", dict()), ("automation", dict(timescale="fast")),
                              ("calibration", dict(decision="maybe"))):
                with self.assertRaises(ValueError):
                    a.action(name, bad)

    def test_live_mode_persists_only_real_events_and_keeps_link_onset(self):
        with tempfile.TemporaryDirectory() as d:
            root = source_dir(Path(d)/"source")
            for b in A.RADARS:
                (root/b/"events.jsonl").write_text("")
            a, clock = app(source=root, data=Path(d)/"data")
            self.assertEqual(a.mode, "LIVE")
            rng, index = np.random.default_rng(5), [0]

            def feed(seconds, offset=0, radar1=True):
                for i in range(offset*10, (offset+seconds)*10):
                    clock[0] = START+i*100_000_000
                    for board, kind, payload in board_entries(clock[0], i, "still", "still", rng):
                        if board == "radar1" and not radar1:
                            continue
                        index[0] += 1
                        a.accept(board, dict(kind=kind, index=index[0], sha256="a"*64, payload=payload))
                    if i % 4 == 3:
                        a.decide_once()
            feed(12)
            path = Path(d)/"data"/"events.jsonl"
            saved = path.read_text().splitlines()
            self.assertEqual([json.loads(x)["kind"] for x in saved], ["TRACKING_STARTED"])
            a.action("tamper", dict(kind="jolt"))
            feed(4, 12)
            self.assertEqual(len(path.read_text().splitlines()), len(saved))
            raised = [e for e in a.log.recent if e.get("code") == "BOARD_HANDLED"]
            self.assertTrue(raised and raised[0]["simulated"] and not raised[0]["persisted"])
            a.action("tamper", dict(kind=None))
            t1 = clock[0]
            a.accept("radar1", dict(kind="connection", index=0, sha256="b"*64, payload=dict(state="disconnected", host_ns=t1)))
            feed(5, 16, radar1=False)
            a.accept("radar1", dict(kind="connection", index=0, sha256="c"*64, payload=dict(state="disconnected", host_ns=clock[0])))
            self.assertEqual(a.links["radar1"]["onset_ns"], t1)
            self.assertGreater(a.links["radar1"]["state_ns"], t1)
            feed(1, 21, radar1=False)
            link = {x["code"]: x for x in a.state()["anomalies"]["active"]}["LINK:radar1"]
            self.assertGreaterEqual(link["age_s"], 5)
            self.assertEqual(T.EventLog(path).index, len(path.read_text().splitlines()))
            self.assertTrue(any(json.loads(x)["source"] == "anomaly" for x in path.read_text().splitlines()))
            with self.assertRaises(ValueError):
                a.action("simulate", dict(blind="radar1"))

    def test_http_state_token_and_actions(self):
        a, clock = app()
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(a, "tok", Path(L.__file__).with_suffix(".html")))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        try:
            def call(method, path, body=None, token=None):
                c = HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
                if token:
                    headers["X-Studio-Token"] = token
                c.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
                r = c.getresponse()
                data = r.read().decode()
                c.close()
                return r.status, data
            status, html = call("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn('nonce="tok"', html)
            status, data = call("GET", "/api/state")
            self.assertEqual((status, json.loads(data)["phase"]), (200, 9))
            self.assertEqual(call("POST", "/api/tamper", dict(kind="jolt"))[0], 403)
            status, data = call("POST", "/api/tamper", dict(kind="jolt"), "tok")
            self.assertEqual((status, json.loads(data)["tamper"]["kind"]), (200, "jolt"))
            self.assertEqual(call("POST", "/api/tamper", dict(kind="bogus"), "tok")[0], 409)
            self.assertEqual(call("POST", "/api/calibrate", dict(room_empty=True), "tok")[0], 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_benchmark_writes_a_new_file_only(self):
        a, _ = app()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"bench.json"
            r = L.benchmark(a, out)
            self.assertEqual(len(r["trials"]), 3)
            self.assertGreater(r["decisions"], 200)
            self.assertIn("Timing only", r["scope"])
            self.assertGreater(r["spatial10_median_ms"], 0)
            self.assertTrue(all(t["spatial10_ms"]["n"] == t["decisions"] for t in r["trials"]))
            with self.assertRaises(FileExistsError):
                L.benchmark(a, out)


class HistoryTests(unittest.TestCase):
    def test_history_on_a_synthetic_acquisition(self):
        with tempfile.TemporaryDirectory() as d:
            _, r, h = history_for(Path(d)/"source")
        self.assertEqual(h["source"]["entries"]["radar1"], 402)
        self.assertTrue(h["source"]["hash_chain_verified"])
        self.assertTrue(h["links"]["radar1"]["disconnected_at_end"])
        self.assertAlmostEqual(h["links"]["radar1"]["final_outage_s"], 9.9, delta=.2)
        self.assertFalse(h["links"]["radar2"]["disconnected_at_end"])
        self.assertTrue(any("TX board" in n for n in h["notes"]))
        self.assertIn("LINK:radar1", h["anomalies"])
        self.assertEqual(h["analytics"]["entries"], 1)
        row = h["trials"][0]
        self.assertEqual(row["recording_id"], "B01-05-ENTRY_EXIT-A01")
        self.assertGreater(row["unknown"], 0)
        self.assertEqual(row["tracker"]+row["unknown"], row["instants"])
        self.assertEqual({s for _, _, s in h["timeline"]}, {"UNKNOWN", "VACANT", "ENTERING", "OCCUPIED", "EXITING"})
        self.assertIsNotNone(L.summarize_history(h)["links"])

    def test_history_refuses_a_broken_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = source_dir(Path(d))
            write_journals(root, seconds=6, radar1_until=6)
            path = root/"radar1"/"events.jsonl"
            lines = path.read_text().splitlines()
            self.assertIn('"host_frame_sequence":2', lines[3])
            lines[3] = lines[3].replace('"host_frame_sequence":2', '"host_frame_sequence":9')
            path.write_text("\n".join(lines)+"\n")
            with self.assertRaises(ValueError):
                list(H.journal(path, "radar1"))
            self.assertEqual(len(list(H.journal(path, "radar1", verify=False))), len(lines))


@unittest.skipUnless((RUN/"evaluation.json").is_file(), "phase 9 run not present")
class RealRunTests(unittest.TestCase):
    def test_evaluation_file_is_labeled_and_baseline_digest_matches(self):
        e = json.loads((RUN/"evaluation.json").read_text())
        self.assertEqual(e["status"], "EXPLORATORY_WITHIN_SESSION")
        self.assertIn("SIMULATED", e["caveat"])
        self.assertEqual(e["scenarios"]["recorded"]["steady_trials_spurious_events"], 0)
        self.assertTrue(all(v["labeled_simulated"] and v["occupancy_changed_instants"] == 0 for v in e["tamper"].values()))
        b = json.loads((RUN/"training-baseline.json").read_text())
        self.assertEqual(C.digest(b), b["sha256"])
        self.assertEqual(b["sha256"], e["training_baseline"]["sha256"])


def dom_fixtures():
    """States from the real Live9 service on synthetic data, for test_phantom_live9.cjs."""
    out = {}
    a, clock = app()
    run(a, clock, 20)
    out["occupied"] = a.state()
    run(a, clock, 26)
    out["after_exit"] = a.state()
    a, clock = app("B01-02-STATIONARY-A01")
    run(a, clock, 8)
    a.action("tamper", dict(kind="jolt"))
    run(a, clock, 2)
    out["tamper"] = a.state()
    a, clock = app("B01-01-EMPTY-A01")
    a.action("calibrate", dict(room_empty=True, placement_final=True))
    run(a, clock, 21)
    out["review"] = a.state()
    with tempfile.TemporaryDirectory() as d:
        root = source_dir(Path(d)/"source")
        for b in A.RADARS:
            (root/b/"events.jsonl").write_text("")
        a, clock = app(source=root)
        for b, t in (("radar1", START-3600*NS), ("radar2", START-3500*NS)):
            a.accept(b, dict(kind="connection", index=0, sha256="d"*64, payload=dict(state="disconnected", host_ns=t)))
            a.accept(b, dict(kind="fault", index=1, sha256="e"*64, payload=dict(reason="could not open port", host_ns=t)))
        run(a, clock, 6)
        out["live_down"] = a.state()
        _, _, h = history_for(Path(d)/"history")
        out["history"] = L.summarize_history(h)
    return json.loads(encode(out))


if __name__ == "__main__":
    unittest.main()
