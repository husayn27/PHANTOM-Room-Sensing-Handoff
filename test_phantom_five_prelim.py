"""Synthetic fixtures only; never real evidence and never used for reported metrics."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import phantom_five_prelim as P
from phantom_five import RATES
from phantom_recording import sha, write_new

FAST = dict(trees=20, leaf=1, epochs=30, lr=.01)
BASE = 1_000_000_000_000


def values(sid, label, rng):
    present, moving = label != "EMPTY", label == "WALKING"
    if sid.startswith("radar"):
        return dict(reported_presence=present, moving_target=moving, stationary_target=present,
                    moving_distance_cm=150 if moving else 0, stationary_distance_cm=120 if present else 0,
                    detection_distance_cm=150 if present else 500,
                    moving_energy=float(70*moving+rng.normal(0, 3)), stationary_energy=float(90*present+rng.normal(0, 3)))
    if sid == "csi1":
        return dict(spectrum=(rng.normal(10+2*present, 1+3*moving, 56)).tolist(), rssi=float(-50+rng.normal()))
    if sid == "accelerometer1":
        return dict(xyz_m_s2=rng.normal([0, 0, 9.8], .02).tolist())
    return dict(adc_raw=float(80+rng.normal()))


def trial(label, block, seconds=30, drop=None, seed=0):
    """drop=(sensor, from_s, to_s) omits that sensor's samples to create stale windows."""
    rng = np.random.default_rng(seed)
    start = BASE+block*10**12+P.CLASSES.index(label)*10**11
    points = {}
    for sid, rate in RATES.items():
        period = int(1e9/rate)
        out = []
        for i in range(int(seconds*rate)):
            t = start+i*period+int(rng.integers(0, 10_000_000))
            if drop and drop[0] == sid and drop[1] <= (t-start)/1e9 < drop[2]:
                continue
            out.append(dict(host_ns=t, sequence=i, epoch=1, values=values(sid, label, rng)))
        points[sid] = out
    return dict(recording_id=f"B{block:02}-{label}", session_id="SYN", block=block, label=label,
                activity=label, start_ns=start, end_ns=start+seconds*10**9, points=points)


def static_set(drop=None):
    trials = [trial(c, b, seed=b*10+i) for b in (1, 2, 3) for i, c in enumerate(P.CLASSES)]
    if drop:
        trials[0] = trial(P.CLASSES[0], 1, drop=drop, seed=10)
    return trials


class Rules(unittest.TestCase):
    def test_occupancy_and_disagreement(self):
        self.assertEqual([P.occupancy(x) for x in ("EMPTY", "STATIONARY", "WALKING", "UNKNOWN", "TWO_PEOPLE")],
                         ["VACANT", "OCCUPIED", "OCCUPIED", "UNKNOWN", "UNKNOWN"])
        self.assertTrue(P.radar_disagreement("EMPTY", "STATIONARY"))
        self.assertFalse(P.radar_disagreement("STATIONARY", "WALKING"))
        self.assertFalse(P.radar_disagreement("EMPTY", "UNKNOWN"))


class Windows(unittest.TestCase):
    def test_shapes_and_stale_stream(self):
        t = trial("WALKING", 1, drop=("csi1", 10, 11.2))
        ok = P.window(t["points"], t["start_ns"]+3*10**9)
        self.assertEqual({s: v.shape for s, v in ok.items()},
                         dict(radar1=(8, 20), radar2=(8, 20), csi1=(57, 20), accelerometer1=(3, 20), light1=(1, 20)))
        stale = P.window(t["points"], t["start_ns"]+8*10**9)
        self.assertIsNone(stale["csi1"])
        self.assertIsNotNone(stale["radar1"])

    def test_guards_and_evaluation_hop(self):
        rows = P.trial_windows(trial("EMPTY", 1))
        self.assertEqual(len(rows), 23)
        self.assertEqual((rows[0]["offset_s"], rows[-1]["offset_s"]), (2.0, 24.0))
        self.assertEqual([r["offset_s"] for r in rows if r["eval"]], [2.0, 6.0, 10.0, 14.0, 18.0, 22.0])

    def test_normalization_only_from_training_rows(self):
        rows = P.trial_windows(trial("STATIONARY", 1))
        train, mean, scale = P.prepare(rows[:10], ["radar1"])
        shifted = [dict(r, streams=dict(r["streams"], radar1=r["streams"]["radar1"]+1000)) for r in rows[10:]]
        test, m2, s2 = P.prepare(shifted, ["radar1"], mean, scale)
        self.assertTrue(np.array_equal(m2, mean) and np.array_equal(s2, scale))
        self.assertLessEqual(max(np.abs(r["tensor"]).max() for r in test), P.CLIP)
        self.assertEqual(train[0]["features"].shape, (32,))


class CrossValidation(unittest.TestCase):
    def test_trials_split_before_windowing_and_unknown_counted(self):
        trials = static_set(drop=("csi1", 5, 6.2))
        rows = [r for t in trials for r in P.trial_windows(t)]
        reports = P.cross_validate(rows, FAST, families=("rf",), repetitions=20)
        evaluation = sum(r["eval"] for r in rows)
        by = {r["name"]: r for r in reports}
        for rep in reports:
            self.assertEqual(rep["window_metrics"]["n"], evaluation)
            for fold in rep["folds"]:
                self.assertFalse(set(fold["train_trials"]) & set(fold["test_trials"]))
                self.assertTrue(all(x.startswith(f"B{fold['held_out_block']:02}") for x in fold["test_trials"]))
        self.assertGreater(by["csi_only-rf"]["window_metrics"]["unknown_rate"], 0)
        self.assertEqual(by["full-rf"]["window_metrics"]["unknown_rate"], by["csi_only-rf"]["window_metrics"]["unknown_rate"])
        self.assertEqual(by["dual_radar-rf"]["window_metrics"]["unknown_rate"], 0)
        self.assertGreater(by["dual_radar-rf"]["window_metrics"]["macro_f1"], .9)
        self.assertFalse(by["context_only-rf"]["selectable"])
        self.assertEqual(len(by["radar1_only-rf"]["window_predictions"]), evaluation)

    def test_every_block_needs_every_class(self):
        trials = static_set()[:-1]
        with self.assertRaises(ValueError):
            P.cross_validate([r for t in trials for r in P.trial_windows(t)], FAST, families=("rf",), repetitions=5)


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)/"deploy"
        cls.trials = static_set()
        rows = [r for t in cls.trials for r in P.trial_windows(t)]
        names = {"dual_radar-cnn": (P.MODALITIES["dual_radar"], "cnn")}
        names.update({f"{m}-rf": (P.MODALITIES[m], "rf") for m in P.EVIDENCE})
        for name, (ids, family) in names.items():
            P.train_final(rows, name.rsplit("-", 1)[0], ids, family, cls.folder/"models"/name, FAST, {})
        write_new(cls.folder/"deployment.json", dict(
            status=P.STATUS, caveat=P.CAVEAT, selected="dual_radar-cnn", selection_rule="fixture",
            disagreement_rule="fixture rule", evidence={m: f"{m}-rf" for m in P.EVIDENCE},
            display_confidence_threshold=P.CONFIDENCE_DISPLAY, classes=list(P.CLASSES), deferred=list(P.FUTURE),
            ablation=[], checkpoints={n: sha(cls.folder/"models"/n/"checkpoint.json") for n in names}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_live_matches_offline_window(self):
        predictor = P.LivePredictor(self.folder)
        t = self.trials[4]
        for tick in range(t["start_ns"]+6*10**9, t["end_ns"]-2*10**9, 3*10**9):
            out = predictor.predict(t["points"], tick)
            p, _ = predictor.selected.score(P.window(t["points"], tick-(P.STEPS-1)*P.STEP_NS))
            self.assertEqual([out["probabilities"][c] for c in P.CLASSES], [float(v) for v in p])
        self.assertEqual(out["status"], P.STATUS)
        self.assertIsNone(out["sensor_contributions"])
        self.assertEqual(set(out["sensor_evidence"]), set(P.EVIDENCE))
        self.assertEqual(set(out["radar_agreement"]), {"radar1", "radar2", "disagree", "rule"})
        self.assertIn(out["occupancy"], ("VACANT", "OCCUPIED"))

    def test_stale_window_is_unknown(self):
        t = self.trials[0]
        out = P.LivePredictor(self.folder).predict(t["points"], t["end_ns"]+10**9)
        self.assertEqual((out["label"], out["occupancy"], out["confidence"]), ("UNKNOWN", "UNKNOWN", None))
        self.assertIn("radar1", out["reason"])
        self.assertFalse(out["radar_agreement"]["disagree"])

    def test_guided_studio_loads_deployment(self):
        from phantom_guided_five import GuidedFive
        from test_phantom_five import fake_source
        root = Path(self.tmp.name)/"studio"
        root.mkdir()
        app = GuidedFive(root/"run", fake_source(root/"source"), model=self.folder)
        try:
            state = app.state()
            self.assertEqual(state["decision"]["status"], P.STATUS)
            self.assertEqual(state["decision"]["label"], "UNKNOWN")
            self.assertEqual(state["training"]["preliminary"]["model"], "dual_radar-cnn")
        finally:
            app.close()

    def test_changed_or_incomplete_deployment_refused(self):
        doc = json.loads((self.folder/"deployment.json").read_text())
        for change in (dict(checkpoints={**doc["checkpoints"], "dual_radar-cnn": "0"*64}),
                       dict(disagreement_rule=None), dict(status="VALIDATED")):
            other = Path(self.tmp.name)/("bad-"+next(iter(change)))
            other.mkdir()
            (other/"models").symlink_to(self.folder/"models")
            fixed = {k: v for k, v in {**doc, **change}.items() if v is not None}
            (other/"deployment.json").write_text(json.dumps(fixed))
            with self.assertRaises(ValueError):
                P.LivePredictor(other)


if __name__ == "__main__":
    unittest.main()
