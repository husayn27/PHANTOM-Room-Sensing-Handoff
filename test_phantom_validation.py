import unittest

import phantom_validation as V


def samples(spec, occ_at, step=0.4, t0=1_000_000_000_000, **extra):
    out = []
    for i in range(int(round(spec["duration_s"]/step))):
        t = i*step
        occ = occ_at(t)
        x = dict(t_s=round(t, 2), window_end_ns=t0+int(t*1e9),
                 phase8=dict(occupancy=occ, label="EMPTY" if occ == "VACANT" else "STATIONARY", mode="FULL",
                             missing=[], p_occupied=1.0 if occ == "OCCUPIED" else 0.0),
                 tracker=dict(state=occ))
        for k, f in extra.items():
            x[k] = f(t)
        out.append(x)
    return out


class ValidationScoringTests(unittest.TestCase):
    def test_single_class_trial_leaves_undefined_rates_none(self):
        spec = V.build_trial("T01_EMPTY_BASELINE")
        m = V.trial_metrics(spec, samples(spec, lambda t: "OCCUPIED" if t < 6 else "VACANT"))
        o = m["occupancy"]["phase8"]
        self.assertIsNone(o["false_vacant_rate"])
        self.assertIsNone(o["macro_f1"])
        self.assertAlmostEqual(o["false_occupied_rate"], 15/150)

    def test_unknown_is_abstention_not_correct(self):
        spec = V.build_trial("T02_STATIONARY_DESK")
        m = V.trial_metrics(spec, samples(spec, lambda t: "UNKNOWN" if t < 9 else "OCCUPIED"))
        o = m["occupancy"]["phase8"]
        self.assertEqual(o["abstained"], 23)
        self.assertEqual(o["accuracy"], 1.0)
        self.assertAlmostEqual(o["strict_accuracy"], 202/225)
        self.assertAlmostEqual(o["coverage"], 202/225)

    def test_transitions_and_settle_are_unscored_and_latency_needs_confirmation(self):
        spec = V.build_trial("T04_ENTRY_EXIT")
        def occ(t):
            if abs(t-16.0) < .01:
                return "OCCUPIED"
            if 18.3 <= t < 45.9:
                return "OCCUPIED"
            return "VACANT"
        m = V.trial_metrics(spec, samples(spec, occ))
        o = m["occupancy"]["phase8"]
        self.assertEqual(o["confusion"]["fp"], 0)
        self.assertEqual(o["confusion"]["fn"], 0)
        self.assertIsNotNone(o["macro_f1"])
        entry, exit_ = m["latency"]["phase8"]
        self.assertAlmostEqual(entry["latency_s"], 3.4, places=2)
        self.assertEqual(entry["state_at_cue"], "VACANT")
        self.assertAlmostEqual(exit_["latency_s"], 4.0, places=2)

    def test_missed_exit_reports_not_reached(self):
        spec = V.build_trial("T04_ENTRY_EXIT")
        m = V.trial_metrics(spec, samples(spec, lambda t: "VACANT" if t < 17 else "OCCUPIED"))
        self.assertFalse(m["latency"]["phase8"][1]["reached"])
        self.assertGreater(m["occupancy"]["phase8"]["confusion"]["fp"], 0)

    def test_range_metrics_against_markers(self):
        spec = V.build_trial("T06_RANGE_RADAR1", (1.0, 2.0, 3.0))

        def ranges(t):
            target = 1.0 if t < 20 else 2.0 if t < 45 else 3.0
            return dict(radar1=dict(tracked_m=target+0.3, detection_m=target+0.5))
        m = V.trial_metrics(spec, samples(spec, lambda t: "OCCUPIED", ranges=ranges))
        r = m["range"]
        self.assertEqual([x["target_m"] for x in r], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(r[0]["tracked_m"]["bias_m"], 0.3, places=3)
        self.assertEqual(r[0]["tracked_m"]["within_gate"], 1.0)
        self.assertEqual(r[0]["detection_m"]["within_gate"], 0.0)

    def test_markers_validated(self):
        with self.assertRaises(ValueError):
            V.build_trial("T06_RANGE_RADAR1", (2.0, 1.0, 3.0))

    def test_link_outage_detection_and_recovery(self):
        spec = V.build_trial("T07_TX_UNPLUG")
        t0 = 1_000_000_000_000
        down, up = t0+21_000_000_000, t0+52_000_000_000
        xs = samples(spec, lambda t: "OCCUPIED" if not 22 <= t < 54 else "VACANT", t0=t0)
        for x in xs:
            if 21.0 <= x["t_s"] < 55.0:
                x["phase8"].update(missing=["radar1", "csi1"], mode="DEGRADED")
        events = [dict(board="radar1", state="disconnected", state_ns=down),
                  dict(board="radar1", state="disconnected", state_ns=down+500_000_000),
                  dict(board="radar1", state="connected", state_ns=up)]
        link = V.trial_metrics(spec, xs, link_events=events)["link"]
        self.assertAlmostEqual(link["detect_s"], 0.2, places=2)
        self.assertAlmostEqual(link["recover_s"], 3.2, places=2)
        self.assertEqual(link["outage_s"], 31.0)
        self.assertEqual(link["during_outage"]["csi_missing_fraction"], 1.0)
        self.assertGreater(link["during_outage"]["occupancy"]["VACANT"], 0)

    def test_pooled_macro_f1_needs_both_classes(self):
        empty = V.build_trial("T01_EMPTY_BASELINE")
        desk = V.build_trial("T02_STATIONARY_DESK")
        recs = [dict(spec=empty, samples=samples(empty, lambda t: "VACANT")),
                dict(spec=desk, samples=samples(desk, lambda t: "OCCUPIED"))]
        self.assertEqual(V.pooled(recs[:1])["macro_f1"], None)
        self.assertEqual(V.pooled(recs)["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
