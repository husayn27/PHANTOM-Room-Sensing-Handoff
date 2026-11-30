"""Synthetic fixtures only; never real evidence and never used for reported metrics."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import phantom_adaptive as A
import phantom_adaptive_eval as E
from phantom_recording import write_new

BASE = 1_000_000_000_000
REF = dict(light_adc=80., gravity_m_s2=[0., 0., 9.8])


def radar_values(present, moving=False):
    return dict(reported_presence=present, moving_target=moving, stationary_target=present,
                moving_distance_cm=150 if moving else 0, stationary_distance_cm=120 if present else 0,
                detection_distance_cm=150 if present else 0, moving_energy=70 if moving else 2,
                stationary_energy=90 if present else 3)


def stream(n, period_ns, make, start=BASE):
    return [dict(host_ns=start+i*period_ns, sequence=i, epoch=1, values=make(i)) for i in range(n)]


def csi(n, rng, gain=1., offset=0., start=BASE):
    base = 10+rng.random((n, 64))
    return stream(n, 200_000_000, lambda i: dict(spectrum=(gain*base[i]).tolist(), rssi=-60+offset+float(rng.normal())),
                  start)


def ev(p1=None, p2=None, pc=None, presence=(0., 0.), ctx=None):
    def expert(p, presence=0.):
        return dict(p=None if p is None else np.array(p, dtype=float), reason=None if p is not None else "Insufficient data",
                    info=dict(presence=presence, moving_energy=1., stationary_energy=1., packets=20, expected=20,
                              motion=.01, steps=20))
    return dict(experts=dict(radar1=expert(p1, presence[0]), radar2=expert(p2, presence[1]), csi1=expert(pc)),
                context=ctx or dict(light=None, accelerometer=None, flags=[]))


class AdaptiveTests(unittest.TestCase):
    def test_csi_features_ignore_absolute_gain_and_rssi_level_and_tolerate_drops(self):
        end = BASE+3_800_000_000
        a, _ = A.csi_features(csi(20, np.random.default_rng(1)), end)
        b, _ = A.csi_features(csi(20, np.random.default_rng(1), gain=2.5, offset=7.), end)
        self.assertTrue(np.allclose(a, b))
        pts = csi(20, np.random.default_rng(2))
        f, info = A.csi_features(pts[::3], end)
        self.assertIsNone(f)
        self.assertEqual(info["packets"], 7)
        f, info = A.csi_features(pts[::2], end)
        self.assertEqual(len(f), len(a))
        self.assertEqual(info["packets"], 10)
        shape, _ = A.csi_features(pts, end, "shape")
        self.assertEqual(len(shape), len(a)+A.CSI_BANDS)
        with self.assertRaises(ValueError):
            A.csi_features(pts, end, "absolute")

    def test_faster_csi_is_decimated_to_training_rate(self):
        rng = np.random.default_rng(3)
        base = 10+rng.random((80, 64))
        fast = [dict(host_ns=BASE+i*50_000_000, sequence=1000+i, device_us=7_000_000+i*50_000, epoch=1,
                     values=dict(spectrum=base[i].tolist(), rssi=-60.)) for i in range(80)]
        end = BASE+79*50_000_000
        f_fast, info = A.csi_features(fast, end)
        f_slow, _ = A.csi_features([p for p in fast if p["sequence"] % 4 == 0], end)
        self.assertTrue(np.allclose(f_fast, f_slow))
        self.assertEqual((info["received"], info["packets"]), (80, 20))
        five = [p for p in fast if p["sequence"] % 4 == 0][:-1]
        self.assertEqual(A.at_training_rate(five), five)
        lossy = [p for p in fast if p["sequence"] % 7]
        self.assertEqual(A.at_training_rate(lossy), [p for p in lossy if p["sequence"] % 4 == 0])

    def test_radar_features_need_fifteen_fresh_steps(self):
        pts = stream(40, 100_000_000, lambda i: radar_values(True))
        end = BASE+39*100_000_000
        f, info = A.radar_features(pts, end)
        self.assertEqual(info["steps"], 20)
        self.assertAlmostEqual(info["presence"], 1.)
        gap = [p for p in pts if not BASE+1_000_000_000 < p["host_ns"] < BASE+2_500_000_000]
        f, info = A.radar_features(gap, end)
        self.assertIsNone(f)
        self.assertLess(info["steps"], A.MIN_RADAR_STEPS)

    def test_context_flags_from_simulated_light_and_motion(self):
        end = BASE+4_000_000_000
        light = lambda f: stream(40, 100_000_000, lambda i: dict(adc_raw=f(i)))
        accel = lambda f: stream(40, 100_000_000, lambda i: dict(xyz_m_s2=f(i)))
        still = accel(lambda i: [0., 0., 9.8])
        c = A.context_features(still, light(lambda i: 80), end, REF)
        self.assertEqual((c["light"]["state"], c["flags"]), ("STABLE", []))
        self.assertEqual(A.context_features(still, light(lambda i: 5), end, REF)["light"]["state"], "DARK")
        c = A.context_features(still, light(lambda i: 5 if i % 3 == 0 else 80), end, REF)
        self.assertEqual(c["flags"], ["LIGHTING_CHANGING"])
        c = A.context_features(accel(lambda i: [0., 0., 9.8+(.3 if i % 2 else -.3)]), light(lambda i: 80), end, REF)
        self.assertEqual(c["flags"], ["VIBRATION"])
        tilt = np.radians(5)
        c = A.context_features(accel(lambda i: [0., 9.8*np.sin(tilt), 9.8*np.cos(tilt)]), [], end, REF)
        self.assertEqual(c["flags"], ["PLACEMENT_CHANGED"])
        self.assertIsNone(c["light"])
        self.assertAlmostEqual(c["accelerometer"]["tilt_deg"], 5, places=3)
        c = A.context_features(still[:10], light(lambda i: 80)[:10], end, REF)
        self.assertEqual((c["light"], c["accelerometer"]), (None, None))

    def test_one_radar_detecting_a_person_is_occupied_under_conservative_rules(self):
        e = ev([.98, .02, 0], [.05, .9, .05], [.4, .5, .1], presence=(0., 1.))
        for s in ("adaptive", "any_radar", "firmware_or"):
            p, _ = A.fuse(e, s)
            self.assertGreater(1-p[0], .5, s)
        p, _ = A.fuse(e, "mean")
        self.assertAlmostEqual(p[0], (.98+.05+.4)/3)
        eng = A.Engine(dict(radar1=None, radar2=None, csi1=None), REF)
        d = eng.decide(e)
        self.assertEqual((d["occupancy"], d["label"], d["reliability"], d["mode"]), ("OCCUPIED", "STATIONARY", "MEDIUM", "DEGRADED"))
        self.assertTrue(d["disagreement"]["radars"])
        self.assertTrue(any("Radars disagree" in x for x in d["explanation"]))
        self.assertEqual(eng.decide(e, "firmware_or")["occupancy"], "OCCUPIED")

    def test_vibration_removes_csi_from_activity(self):
        moving_csi = [.0, .0, 1.]
        calm = ev([.1, .9, 0], [.1, .9, 0], moving_csi)
        shaky = ev([.1, .9, 0], [.1, .9, 0], moving_csi,
                   ctx=dict(light=None, flags=["VIBRATION"], accelerometer=dict(disturbed=True, moved=False, tilt_deg=0, vibration_std=.2)))
        self.assertGreater(A.fuse(calm, "adaptive")[0][2], 0)
        self.assertAlmostEqual(A.fuse(shaky, "adaptive")[0][2], 0)

    def test_graceful_degradation_modes(self):
        eng = A.Engine(dict(radar1=None, radar2=None, csi1=None), REF)
        full_ctx = dict(light=dict(state="STABLE", level_adc=80.), accelerometer=dict(disturbed=False, moved=False, tilt_deg=0.,
                                                                                      vibration_std=0.), flags=[])
        d = eng.decide(ev([.9, .1, 0], [.95, .05, 0], [.8, .2, 0], ctx=full_ctx))
        self.assertEqual((d["label"], d["reliability"], d["mode"]), ("EMPTY", "HIGH", "FULL"))
        d = eng.decide(ev(None, [.95, .05, 0], [.8, .2, 0], ctx=full_ctx))
        self.assertEqual((d["label"], d["reliability"], d["mode"], d["missing"]), ("EMPTY", "MEDIUM", "DEGRADED", ["radar1"]))
        self.assertTrue(any("not counted as evidence of an empty room" in x for x in d["explanation"]))
        d = eng.decide(ev(None, None, [.1, .2, .7], ctx=full_ctx))
        self.assertEqual((d["label"], d["reliability"], d["mode"]), ("WALKING", "LOW", "CSI_ONLY"))
        self.assertIn("CSI fallback", d["basis"])
        self.assertEqual(eng.decide(ev(None, None, [.1, .2, .7]), "any_radar")["label"], "UNKNOWN")
        d = eng.decide(ev(None, None, None))
        self.assertEqual((d["label"], d["occupancy"], d["reliability"], d["mode"], d["confidence"]),
                         ("UNKNOWN", "UNKNOWN", "NONE", "UNAVAILABLE", None))
        moved = dict(full_ctx, flags=["PLACEMENT_CHANGED"], accelerometer=dict(disturbed=False, moved=True, tilt_deg=4., vibration_std=0.))
        d = eng.decide(ev([.9, .1, 0], [.95, .05, 0], [.8, .2, 0], ctx=moved))
        self.assertEqual(d["reliability"], "MEDIUM")
        self.assertTrue(any("tilted" in x for x in d["explanation"]))

    def test_missing_sensor_evidence_never_interpreted_as_empty_room(self):
        """Regression test: missing radar must not cause false vacant when CSI detects occupancy."""
        eng = A.Engine(dict(radar1=None, radar2=None, csi1=None), REF)
        full_ctx = dict(light=dict(state="STABLE", level_adc=80.),
                        accelerometer=dict(disturbed=False, moved=False, tilt_deg=0., vibration_std=0.), flags=[])
        # Radar 1 is missing, Radar 2 sees empty (person is outside Radar 2 FOV), CSI detects presence
        d = eng.decide(ev(None, [.93, .07, 0.], [.33, .62, .05], ctx=full_ctx))
        self.assertEqual(d["occupancy"], "OCCUPIED")
        self.assertEqual(d["label"], "STATIONARY")
        self.assertEqual(d["mode"], "DEGRADED")
        self.assertIn("CSI blindspot compensation", d["basis"])

        # Radar 2 is missing, Radar 1 sees empty, CSI detects walking
        d2 = eng.decide(ev([.90, .10, 0.], None, [.20, .10, .70], ctx=full_ctx))
        self.assertEqual(d2["occupancy"], "OCCUPIED")
        self.assertEqual(d2["label"], "WALKING")
        self.assertEqual(d2["mode"], "DEGRADED")

        # When all occupancy sensors are missing, MUST escalate to UNKNOWN
        d_unknown = eng.decide(ev(None, None, None, ctx=full_ctx))
        self.assertEqual(d_unknown["occupancy"], "UNKNOWN")
        self.assertEqual(d_unknown["label"], "UNKNOWN")
        self.assertEqual(d_unknown["mode"], "UNAVAILABLE")
        self.assertEqual(d_unknown["reliability"], "NONE")

    def test_engine_step_masks_sensors_as_simulated(self):
        rng = np.random.default_rng(3)

        class Stub:
            def predict_proba(self, x):
                return np.array([[.1, .8, .1]])
        eng = A.Engine(dict(radar1=Stub(), radar2=Stub(), csi1=Stub()), REF)
        pts = dict(radar1=stream(50, 100_000_000, lambda i: radar_values(True)),
                   radar2=stream(50, 100_000_000, lambda i: radar_values(True)), csi1=csi(25, rng),
                   accelerometer1=stream(50, 100_000_000, lambda i: dict(xyz_m_s2=[0., 0., 9.8])),
                   light1=stream(50, 100_000_000, lambda i: dict(adc_raw=80)))
        end = BASE+49*100_000_000
        d = eng.step(pts, end)
        self.assertEqual((d["mode"], d["status"]), ("FULL", A.STATUS))
        d = eng.step(pts, end, mask={"radar1", "light1"})
        self.assertEqual(d["experts"]["radar1"]["reason"], "Simulated unavailable")
        self.assertEqual(d["simulated_mask"], ["light1", "radar1"])
        self.assertIn("light1", d["missing"])
        self.assertEqual(d["mode"], "DEGRADED")

    def test_load_engine_checks_hash_and_library_version(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(30, 4))+np.repeat(np.arange(3), 10)[:, None]
        y = [A.CLASSES[i//10] for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            experts = A.save_models(root/"models"/"final", {s: A.train_expert(x, y) for s in A.EXPERTS})
            dep = dict(status=A.STATUS, classes=list(A.CLASSES), csi_variant="dynamic", config=A.FUSION, reference=REF,
                       versions=A.versions(), model_sets=dict(final=dict(experts=experts, training_trials=["T"])))
            write_new(root/"deployment.json", dep)
            eng, _ = A.load_engine(root)
            self.assertEqual(eng.info["model_set"], "final")
            (root/"deployment.json").unlink()
            write_new(root/"deployment.json", dict(dep, versions=dict(dep["versions"], sklearn="0.1.0")))
            with self.assertRaises(ValueError):
                A.load_engine(root)
            A.load_engine(root, allow_version_mismatch=True)
            (root/"models"/"final"/"csi1.joblib").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                A.load_engine(root, allow_version_mismatch=True)
            with self.assertRaises(ValueError):
                A.train_expert(x[:20], y[:20])

    def test_simulated_scenarios_never_modify_the_source_trial(self):
        rng = np.random.default_rng(5)
        t = dict(recording_id="T", block=1, start_ns=BASE, end_ns=BASE+5_000_000_000,
                 points=dict(radar1=stream(50, 100_000_000, lambda i: radar_values(True)),
                             radar2=stream(50, 100_000_000, lambda i: radar_values(True)), csi1=csi(25, rng),
                             accelerometer1=[], light1=[]))
        empty = dict(start_ns=BASE*2, end_ns=BASE*2+5_000_000_000,
                     points=dict(radar1=stream(50, 100_000_000, lambda i: radar_values(False), start=BASE*2)))
        out = E.apply(t, "sim_radar1_blind", {1: empty})
        self.assertEqual(len(out["radar1"]), 50)
        self.assertTrue(all(not p["values"]["reported_presence"] for p in out["radar1"]))
        self.assertTrue(all(t["start_ns"] <= p["host_ns"] < t["end_ns"] for p in out["radar1"]))
        self.assertTrue(t["points"]["radar1"][0]["values"]["reported_presence"])
        a, b = E.apply(t, "sim_csi_drop_50", {}), E.apply(t, "sim_csi_drop_50", {})
        self.assertEqual(a["csi1"], b["csi1"])
        self.assertLess(len(a["csi1"]), 25)
        self.assertEqual(len(t["points"]["csi1"]), 25)
        self.assertEqual(E.apply(t, "sim_radars_missing", {})["radar2"], [])
        self.assertEqual(len(t["points"]["radar2"]), 50)
        self.assertTrue(all(E.SCENARIOS[s]["description"].startswith("SIMULATED") for s in E.SCENARIOS if s != "recorded"))

    def test_score_reports_false_empty_and_unknown(self):
        truth = ["EMPTY", "STATIONARY", "WALKING", "WALKING"]
        s = E.score(truth, ["EMPTY", "EMPTY", "UNKNOWN", "WALKING"])
        self.assertEqual((s["false_empty_rate"], s["missed_occupied_rate"], s["unknown_rate"]), (1/3, 2/3, .25))
        s = E.score(truth, ["OCCUPIED", "OCCUPIED", "OCCUPIED", "VACANT"], occupancy_only=True)
        self.assertEqual((s["false_occupied_rate"], s["false_empty_rate"], s["macro_f1"]), (1., 1/3, None))


if __name__ == "__main__":
    unittest.main()
