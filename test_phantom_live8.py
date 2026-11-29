"""Synthetic fixtures only: no hardware, no serial ports, and nothing written into real recordings."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

import phantom_adaptive as A
import phantom_live8 as L
from phantom_five import RATES
from phantom_recording import ZERO, append_entry, encode
from phantom_studio import handler

RUN = Path(__file__).with_name("experiments")/"phase8-adaptive-20261128"/"run-01"


def radar(on):
    return dict(reported_presence=on, moving_target=False, stationary_target=on, moving_distance_cm=0,
                stationary_distance_cm=120 if on else 0, detection_distance_cm=150 if on else 0,
                moving_energy=5, stationary_energy=90 if on else 3)


def trial(rid, activity, block, kind, label, count, start, duration=30, r1=True, r2=True):
    rng = np.random.default_rng(len(rid))
    pts = {s: [] for s in RATES}
    for i in range(duration*10):
        t = start+i*100_000_000
        for sid, on in (("radar1", r1), ("radar2", r2)):
            pts[sid].append(dict(host_ns=t, sequence=i, epoch=1, values=radar(on)))
        pts["accelerometer1"].append(dict(host_ns=t+1, sequence=i, epoch=1, values=dict(xyz_m_s2=[0., 0., 9.8])))
        pts["light1"].append(dict(host_ns=t+2, sequence=i, epoch=1, values=dict(adc_raw=80)))
        if i % 2 == 0:
            pts["csi1"].append(dict(host_ns=t+3, sequence=i//2, epoch=1,
                                    values=dict(spectrum=(10+rng.random(64)).tolist(), rssi=-60)))
    return dict(recording_id=rid, activity=activity, block=block, kind=kind, label=label, count=count, notes="",
                start_ns=start, end_ns=start+duration*1_000_000_000, duration_s=float(duration), points=pts)


class Presence:
    """Stub expert: radar feature 0 is mean firmware presence; CSI always undecided."""
    def __init__(self, radar):
        self.radar = radar

    def predict_proba(self, x):
        if not self.radar:
            return np.array([[.5, .5, 0.]])
        return np.array([[0., 1., 0.]]) if x[0][0] >= .5 else np.array([[1., 0., 0.]])


class Baseline:
    info = dict(training_trials=["B01-02-STATIONARY-A01"], model="fake-p7", status="FAKE")

    def __init__(self):
        self.calls = []

    def predict(self, points, tick):
        self.calls.append({s: len(v) for s, v in points.items()})
        occ = bool(points["radar1"]) and bool(points["radar2"]) and points["radar1"][-1]["values"]["reported_presence"]
        return dict(label="STATIONARY" if occ else "EMPTY", occupancy="OCCUPIED" if occ else "VACANT", confidence=.9,
                    probabilities=None, low_confidence=False, reason=None, radar_agreement=None, model="fake-p7",
                    status="FAKE")


def engine(name):
    models = dict(radar1=Presence(True), radar2=Presence(True), csi1=Presence(False))
    return A.Engine(models, dict(light_adc=80., gravity_m_s2=[0., 0., 9.8]), "dynamic", A.FUSION,
                    dict(model_set=name, csi_variant="dynamic", training_trials=[]))


DEPLOYMENT = dict(csi_variant="dynamic", config=A.FUSION, replay_rule="fixture", versions=A.versions())
START = 1_000_000_000_000


def app(**kw):
    clock = [START]
    trials = [trial("B01-01-EMPTY-A01", "EMPTY", 1, "static", "EMPTY", 0, START, r1=False, r2=False),
              trial("B01-02-STATIONARY-A01", "STATIONARY", 1, "static", "STATIONARY", 1, START),
              trial("B01-06-ENVIRONMENT-A01", "ENVIRONMENT", 1, "event", "STATIONARY", 1, START, r1=False)]
    a = L.Live8(dict(final=engine("final"), **{"holdout-B01": engine("holdout-B01")}), DEPLOYMENT, trials,
                Baseline(), clock=lambda: clock[0], **kw)
    return a, clock


def run(a, clock, seconds, step=100_000_000):
    for _ in range(int(seconds*1e9/step)):
        clock[0] += step
        a.decide_once()


class Live8Tests(unittest.TestCase):
    def test_replay_uses_experts_that_never_saw_the_trial(self):
        a, clock = app()
        self.assertEqual(a.mode, "REPLAY")
        self.assertEqual(a.replay["trial"]["recording_id"], "B01-06-ENVIRONMENT-A01")
        self.assertEqual(a.replay["model_set"], "final")
        a.action("mode", dict(mode="REPLAY", trial="B01-02-STATIONARY-A01", speed=1))
        self.assertEqual(a.replay["model_set"], "holdout-B01")
        self.assertIs(a.engine, a.engines["holdout-B01"])
        run(a, clock, 12)
        s = a.state()
        self.assertEqual(s["decision"]["occupancy"], "OCCUPIED")
        self.assertEqual(s["decision"]["mode"], "FULL")
        self.assertTrue(s["baseline"]["in_sample"])
        self.assertTrue(s["replay"]["in_sample_baseline"])
        self.assertEqual(s["reference"]["label"], "STATIONARY")
        self.assertGreater(s["replay"]["tally"]["windows"], 0)
        self.assertEqual(s["replay"]["tally"]["adaptive"], s["replay"]["tally"]["windows"])
        self.assertIn("SIMULATED", "".join(L.sim_descriptions(dict(missing=["radar1"], csi_drop=0, blind=None))))
        self.assertTrue(encode(s))
        with self.assertRaises(ValueError):
            a.action("mode", dict(mode="REPLAY", trial="missing", speed=1))
        with self.assertRaises(ValueError):
            a.action("mode", dict(mode="REPLAY", trial="B01-02-STATIONARY-A01", speed=3))
        with self.assertRaises(ValueError):
            a.action("mode", dict(mode="LIVE"))

    def test_disturbance_trial_single_radar_detection_is_occupied_but_original_is_vacant(self):
        a, clock = app()
        run(a, clock, 12)
        s = a.state()
        self.assertEqual(s["decision"]["occupancy"], "OCCUPIED")
        self.assertTrue(s["decision"]["disagreement"]["radars"])
        self.assertEqual(s["decision"]["reliability"], "MEDIUM")
        self.assertEqual(s["baseline"]["occupancy"], "VACANT")
        self.assertFalse(s["baseline"]["in_sample"])
        self.assertEqual(s["strategies"]["any_radar"]["occupancy"], "OCCUPIED")
        self.assertEqual(s["replay"]["tally"]["baseline"], 0)
        self.assertTrue(any("disagree" in line for line in s["decision"]["explanation"]))

    def test_simulated_missing_and_blind_sensors(self):
        a, clock = app()
        a.action("mode", dict(mode="REPLAY", trial="B01-02-STATIONARY-A01", speed=2))
        s = a.action("simulate", dict(missing=["radar2", "light1"], csi_drop=.5, blind=None))
        self.assertTrue(s["simulation"]["active"])
        self.assertEqual(len(s["simulation"]["descriptions"]), 3)
        run(a, clock, 6)
        s = a.state()
        d = s["decision"]
        self.assertEqual(d["mode"], "DEGRADED")
        self.assertIn("radar2", d["missing"])
        self.assertIn("light1", d["missing"])
        self.assertEqual(d["experts"]["radar2"]["reason"], "Simulated unavailable")
        self.assertEqual(a.baseline.calls[-1]["radar2"], 0)
        self.assertEqual(s["series"]["radar2"]["t"], [])
        self.assertLess(len(s["series"]["csi1"]["t"]), 75)
        s = a.action("simulate", dict(missing=[], csi_drop=0, blind="radar1"))
        self.assertTrue(all(p["values"]["reported_presence"] is False for p in a.replay["points"]["radar1"]))
        self.assertEqual(len(a.replay["points"]["radar1"]), len(a.trials["B01-01-EMPTY-A01"]["points"]["radar1"]))
        run(a, clock, 6)
        s = a.state()
        self.assertEqual(s["decision"]["occupancy"], "OCCUPIED")
        self.assertTrue(s["decision"]["disagreement"]["radars"])
        self.assertIn("radar 1", s["simulation"]["descriptions"][0].lower())
        self.assertEqual(a.trials["B01-02-STATIONARY-A01"]["points"]["radar1"][0]["values"]["reported_presence"], True)
        for bad in (dict(missing=["radar9"]), dict(missing=["radar1", "radar1"]), dict(csi_drop=.4),
                    dict(csi_drop=True), dict(blind="csi1")):
            with self.assertRaises(ValueError):
                a.action("simulate", bad)

    def test_csi_drop_is_deterministic(self):
        pts = [dict(host_ns=i, sequence=i) for i in range(2000)]
        first = [L.dropped(p, .3) for p in pts]
        self.assertEqual(first, [L.dropped(p, .3) for p in pts])
        self.assertAlmostEqual(sum(first)/len(first), .3, delta=.05)
        self.assertFalse(any(L.dropped(p, 0.) for p in pts))

    def test_reference_windows(self):
        t = dict(activity="ENTRY_EXIT", kind="event", start_ns=0, duration_s=50.)
        ref = lambda end_s: L.reference(t, int(end_s*1e9))
        self.assertIsNone(ref(5))
        self.assertEqual(ref(9)["occupancy"], "VACANT")
        self.assertIsNone(ref(12))
        self.assertEqual(ref(20)["occupancy"], "OCCUPIED")
        self.assertEqual(ref(45)["occupancy"], "VACANT")
        self.assertIn("Planned", ref(45)["basis"])
        s = dict(activity="WALKING", kind="static", label="WALKING", start_ns=0, duration_s=30.)
        self.assertIsNone(L.reference(s, 5_000_000_000))
        self.assertEqual(L.reference(s, 10_000_000_000)["label"], "WALKING")
        self.assertIsNone(L.reference(s, 29_000_000_000))

    def test_replay_pause_and_wrap_keep_previous_tally(self):
        a, clock = app()
        run(a, clock, 10)
        a.action("pause", dict(paused=True))
        before = a.state()["replay"]["position_s"]
        clock[0] += 5_000_000_000
        self.assertAlmostEqual(a.state()["replay"]["position_s"], before)
        a.action("pause", dict(paused=False))
        run(a, clock, 25)
        s = a.state()
        self.assertEqual(s["replay"]["cycle"], 1)
        self.assertGreater(s["replay"]["previous_tally"]["windows"], 0)
        self.assertTrue(all(h["t"] <= 0 for h in s["history"]))

    def test_live_accept_tracks_links_and_clears_on_segment(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"session.json").write_text(json.dumps(dict(schema="phantom-radar-pair-v1",
                                                            peripherals_wiring_operator_confirmed=True)))
            for b in A.RADARS:
                (root/b).mkdir()
                (root/b/"events.jsonl").write_text("")
            a, clock = app(source=root)
            self.assertEqual(a.mode, "LIVE")
            e = lambda kind, payload: dict(kind=kind, index=1, sha256="b"*64, payload=dict(payload, host_ns=clock[0]-1))
            a.accept("radar1", e("packet", dict(host_frame_sequence=1, bridge_receipt_us=1, values=radar(True), epoch=1)))
            self.assertEqual(len(a.buffers["radar1"]), 1)
            a.accept("radar1", e("connection", dict(state="disconnected", epoch=1)))
            a.accept("radar1", e("fault", dict(reason="could not open port", epoch=1)))
            s = a.state()
            self.assertEqual(s["source"]["links"]["radar1"]["state"], "disconnected")
            self.assertIn("could not open", s["source"]["links"]["radar1"]["last_fault"])
            a.accept("radar1", e("segment", dict(reason="reconnect", epoch=2)))
            self.assertEqual(len(a.buffers["radar1"]), 0)
            a.accept("radar1", dict(kind="packet", index=2, sha256="c"*64,
                                    payload=dict(host_ns=clock[0]+5_000_000_000, host_frame_sequence=2,
                                                 bridge_receipt_us=2, values=radar(True), epoch=2)))
            self.assertIn("clock", a.source_errors["radar1"])
            with self.assertRaises(ValueError):
                a.action("simulate", dict(blind="radar1"))
            a.action("mode", dict(mode="REPLAY", trial="B01-02-STATIONARY-A01", speed=1))
            a.action("simulate", dict(blind="radar1"))
            s = a.action("mode", dict(mode="LIVE"))
            self.assertIsNone(s["simulation"]["blind"])

    def test_journal_tail_verifies_forward_from_attach_point(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"events.jsonl"
            got, done = [], threading.Event()
            with path.open("w") as f:
                prev = ZERO
                for i in range(50):
                    prev = append_entry(f, i, prev, "health", dict(host_ns=i))
                tail = L.JournalTail(path, "radar1", lambda b, e: got.append(e["index"]), done, backfill=600)
                t = threading.Thread(target=tail.run, daemon=True)
                t.start()
                for _ in range(200):
                    if tail.caught_up:
                        break
                    time.sleep(.01)
                self.assertTrue(tail.caught_up)
                self.assertGreater(tail.verified_from, 0)
                self.assertEqual(got, list(range(tail.verified_from, 50)))
                prev = append_entry(f, 50, prev, "health", dict(host_ns=50))
                f.write(encode(dict(index=52, previous=prev, kind="health", payload={}, sha256="0"*64))+"\n")
                f.flush()
                t.join(2)
            self.assertFalse(t.is_alive())
            self.assertEqual(got[-1], 50)
            self.assertIn("digest", tail.error)
            done.set()

    def test_http_state_token_and_actions(self):
        a, clock = app()
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(a, "tok", Path(L.__file__).with_suffix(".html")))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        try:
            def call(method, path, body=None, headers=None):
                c = HTTPConnection("127.0.0.1", port, timeout=5)
                c.request(method, path, body=None if body is None else json.dumps(body),
                          headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
                r = c.getresponse()
                data = r.read().decode()
                c.close()
                return r.status, data
            status, html = call("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn('nonce="tok"', html)
            self.assertNotIn("__TOKEN__", html)
            status, data = call("GET", "/api/state")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(data)["mode"], "REPLAY")
            status, _ = call("POST", "/api/simulate", dict(missing=["csi1"]), {"Content-Type": "application/json"})
            self.assertEqual(status, 403)
            status, data = call("POST", "/api/simulate", dict(missing=["csi1"]),
                                {"Content-Type": "application/json", "X-Studio-Token": "tok"})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(data)["simulation"]["missing"], ["csi1"])
            status, data = call("POST", "/api/simulate", dict(blind="light1"),
                                {"Content-Type": "application/json", "X-Studio-Token": "tok"})
            self.assertEqual(status, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_follow_source_fires_only_when_current_symlink_moves(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/"a").mkdir()
            (d/"b").mkdir()
            link = d/"current"
            link.symlink_to(d/"a")

            class App:
                done = threading.Event()
                source = (d/"a").resolve()
            fired = []
            t = threading.Thread(target=L.follow_source, args=(link, App, lambda: fired.append(1), .01))
            t.start()
            time.sleep(.05)
            self.assertEqual(fired, [])
            link.unlink()
            link.symlink_to(d/"b")
            t.join(2)
            self.assertEqual(fired, [1])
            App.done.set()

    @unittest.skipUnless((RUN/"results.json").is_file(), "phase 8 run not present")
    def test_evaluation_summary_reads_the_real_run_without_recomputing(self):
        e = L.evaluation_summary(RUN/"results.json")
        self.assertEqual(e["static"][0]["scenario"], "recorded")
        self.assertFalse(e["static"][0]["simulated"])
        self.assertTrue(all(r["simulated"] for r in e["static"][1:]))
        self.assertTrue(all(r["description"].startswith("SIMULATED") for r in e["static"][1:]))
        self.assertTrue(any(v["recording_id"].startswith("B02-06") for v in e["events"]))
        self.assertIsNone(L.evaluation_summary(RUN/"absent.json"))


if __name__ == "__main__":
    unittest.main()
