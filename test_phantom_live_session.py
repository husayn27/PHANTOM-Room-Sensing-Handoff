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
            s.close()


if __name__ == "__main__":
    unittest.main()
