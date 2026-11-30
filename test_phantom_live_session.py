import json
import tempfile
import unittest

from phantom_live_session import LiveSession, SETTLE_NS


def rec(t_ns, occ, tracker="OCCUPIED", cnn="OCCUPIED"):
    return dict(t_ns=t_ns, utc="00:00:00",
                phase8=dict(occupancy=occ, label="STATIONARY", p_occupied=0.9, mode="FULL", basis="x"),
                tracker=dict(state=tracker), cnn=dict(occupancy=cnn))


class LiveSessionTests(unittest.TestCase):
    def test_marks_score_only_after_settle_and_everything_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            s = LiveSession(d, dict(source="test"))
            s.log(rec(0, "OCCUPIED"), False)
            s.mark("VACANT", "", 1_000)
            s.log(rec(1_000 + SETTLE_NS - 1, "OCCUPIED"), False)
            s.log(rec(1_000 + SETTLE_NS, "OCCUPIED", tracker="EXITING", cnn="VACANT"), False)
            s.log(rec(1_000 + SETTLE_NS + 1, "VACANT", tracker="VACANT", cnn="UNKNOWN"), False)
            s.log(rec(1_000 + SETTLE_NS + 2, "OCCUPIED"), True)
            sc = s.summary(1_000 + 2 * SETTLE_NS)["scores"]
            self.assertEqual(sc["phase8"]["n"], 2)
            self.assertEqual(sc["phase8"]["fp"], 1)
            self.assertEqual(sc["phase8"]["false_occupied_rate"], 0.5)
            self.assertIsNone(sc["phase8"]["false_vacant_rate"])
            self.assertEqual(sc["tracker"]["fp"], 1)
            self.assertEqual(sc["cnn"]["unknown"], 1)
            self.assertEqual(len(s.summary(0)["mistakes"]), 1)
            s.mark(None, "", 2 * SETTLE_NS)
            s.close()
            lines = [json.loads(x) for x in open(s.path)]
            self.assertEqual([x["kind"] for x in lines],
                             ["header", "decision", "truth", "decision", "decision", "decision", "decision", "truth"])
            self.assertEqual([x["scored"] for x in lines if x["kind"] == "decision"], [False, False, True, True, False])

    def test_invalid_mark_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            s = LiveSession(d, {})
            with self.assertRaises(ValueError):
                s.mark("MAYBE", "", 0)
            with self.assertRaises(ValueError):
                s.mark(None, "", 0, activity="SITTING")
            s.close()

    def test_activity_marks_derive_occupancy_and_score_labels(self):
        with tempfile.TemporaryDirectory() as d:
            s = LiveSession(d, dict(source="test"))
            s.mark(None, "", 1_000, activity="WALKING")
            self.assertEqual(s.truth["occupancy"], "OCCUPIED")
            self.assertEqual(s.truth["activity"], "WALKING")
            comparison = dict(predictions=dict(
                wifi=dict(occupancy="OCCUPIED", label="WALKING"),
                radar=dict(occupancy="OCCUPIED", label="STATIONARY"),
                combined=dict(occupancy="OCCUPIED", label="WALKING")))
            r = rec(1_000 + SETTLE_NS, "OCCUPIED")
            r["comparison"] = comparison
            s.log(r, False)
            sm = s.summary(1_000 + 2 * SETTLE_NS)
            self.assertEqual(sm["scores"]["wifi"]["tp"], 1)
            act = sm["activity_scores"]
            self.assertEqual(act["wifi"]["correct"], 1)
            self.assertEqual(act["wifi"]["accuracy"], 1.0)
            self.assertEqual(act["radar"]["correct"], 0)  # said STATIONARY, truth WALKING
            self.assertEqual(act["radar"]["accuracy"], 0.0)
            self.assertEqual(act["tracker"]["n"], 0)  # tracker has no activity label, not scored
            s.mark(None, "", 2_000, activity="EMPTY")
            self.assertEqual(s.truth["occupancy"], "VACANT")
            s.close()
            lines = [json.loads(x) for x in open(s.path)]
            truth_recs = [x for x in lines if x["kind"] == "truth"]
            self.assertEqual(truth_recs[0]["activity"], "WALKING")
            self.assertEqual(truth_recs[1]["activity"], "EMPTY")
            self.assertEqual(truth_recs[1]["occupancy"], "VACANT")


if __name__ == "__main__":
    unittest.main()
