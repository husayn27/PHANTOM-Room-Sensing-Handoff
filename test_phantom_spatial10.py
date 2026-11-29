"""Phase 10 stabilized spatial estimate. Synthetic radar frames only: no hardware and no recordings."""
import json
import math
from pathlib import Path
import unittest

import phantom_eval10 as E
import phantom_spatial as S
import phantom_spatial10 as SP
import test_phantom_live9 as F

NS = 1_000_000_000
FRAME = 100_000_000
RUN = Path(__file__).with_name("experiments")/"phase10-spatial-20261129"/"run-01"
# Two spots on the illustrative layout: A is about 1.6 m from radar 1 and 1.2 m from radar 2 (south of the room,
# where the two range circles meet twice); B is in the north-east, where they meet once inside both fields of view.
A_RANGES, B_RANGES = (1.62, 1.20), (3.32, 2.56)


def values(stat=None, mov=None, se=100, me=60):
    bits = (1 if mov is not None else 0) | (2 if stat is not None else 0)
    return dict(reported_target_state=bits, reported_presence=bool(bits),
                moving_target=mov is not None, stationary_target=stat is not None,
                stationary_distance_cm=0 if stat is None else round(stat*100),
                moving_distance_cm=0 if mov is None else round(mov*100),
                stationary_energy=se if stat is not None else 0, moving_energy=me if mov is not None else 0,
                detection_distance_cm=round((stat if stat is not None else mov or 0)*100))


def feed(tracker, seq, mode, me=60):
    """seq: list of (stationary_m, moving_m) per 0.1 s frame. Returns the track range after each frame."""
    out = []
    for k, (st, mv) in enumerate(seq):
        t = k*FRAME
        tracker.update(t, values(st, mv, me=me), mode)
        out.append((t, None if tracker.track is None else tracker.track.mu, tracker.output(t, SP.MODES[mode])))
    return out


class MeasurementTests(unittest.TestCase):
    def test_gate_multiples_near_field_bands_and_weak_returns_are_discounted(self):
        m = SP.MODES["STILL"]
        self.assertEqual(SP.measurements(values(1.54), mode=m), [(1.54, 1., .15, "stationary", None)])
        (r, w, s, kind, flag), = SP.measurements(values(1.5), mode=m)
        self.assertEqual((r, flag), (1.5, "gate"))
        self.assertAlmostEqual(w, SP.MEASURE["gate_value_weight"])
        self.assertEqual(s, SP.MEASURE["gate_value_sigma_m"])
        self.assertEqual(SP.measurements(values(.4), mode=m)[0][4], "near")
        self.assertEqual(SP.measurements(values(1.54, se=10), mode=m), [])
        self.assertEqual(SP.measurements(values(1.54), bands=[(1.4, 1.6)], mode=m)[0][4], "band")

    def test_conflicting_channels_follow_the_activity(self):
        both = values(4.1, 1.8)
        still = {x[3]: x for x in SP.measurements(both, mode=SP.MODES["STILL"])}
        walk = {x[3]: x for x in SP.measurements(both, mode=SP.MODES["MOVING"])}
        self.assertEqual(still["moving"][4], "conflict")
        self.assertIsNone(still["stationary"][4])
        self.assertEqual(walk["stationary"][4], "conflict")
        self.assertGreater(walk["moving"][1], 3*walk["stationary"][1])

    def test_target_bits_fall_back_to_the_flags(self):
        v = values(1.54, 2.)
        self.assertEqual(SP.target_bits(v), 3)
        del v["reported_target_state"]
        self.assertEqual(SP.target_bits(v), 3)
        self.assertEqual(SP.target_bits(dict(stationary_target=True)), 2)


class RangeTrackerTests(unittest.TestCase):
    def test_a_held_competing_reflection_is_drawn_as_ambiguity_while_still_but_followed_while_walking(self):
        # 10 s on the person, then the stationary channel holds a reflector 2.2 m further for 4 s (the longest hop in
        # the recorded still trials was 4.5 s), then returns.
        seq = [(1.54, None)]*100+[(3.76, None)]*40+[(1.54, None)]*30
        still = feed(SP.RangeTracker(), seq, "STILL")
        self.assertTrue(all(abs(mu-1.54) < .1 for _, mu, _ in still[10:]))
        during = [o for _, _, o in still[100:140]]
        self.assertIn("AMBIGUOUS", {o["status"] for o in during})
        lobes = [o for o in during if o["status"] == "AMBIGUOUS"][-1]["components"]
        self.assertEqual(len(lobes), 2)
        self.assertTrue(any(abs(c["range_m"]-3.76) < .1 for c in lobes))
        self.assertEqual(still[-1][2]["status"], "TRACKING")
        # While walking the person's range is in the moving-target channel. A walk at 1 m/s is followed closely; an
        # instantaneous jump (the worst case) is adopted once the old range has lost support.
        ramp = [1.54+.1*k for k in range(1, 23)]
        walk = feed(SP.RangeTracker(), [(None, 1.54)]*100+[(None, x) for x in ramp]+[(None, 3.74)]*20, "MOVING")
        self.assertTrue(all(abs(mu-x) <= .2 for (_, mu, _), x in zip(walk[102:122], ramp[2:])))
        tr = SP.RangeTracker()
        jump = feed(tr, [(None, st) for st, _ in seq], "MOVING", me=80)
        moved = next(k for k, (_, mu, _) in enumerate(jump) if k >= 100 and mu is not None and abs(mu-3.76) < .1)
        self.assertLessEqual((moved-100)/10, 2.)
        self.assertGreaterEqual(tr.switches, 1)

    def test_a_persistent_gate_reading_confirms_while_still_but_not_while_walking(self):
        still = feed(SP.RangeTracker(), [(1.5, None)]*40, "STILL")
        self.assertNotEqual(still[14][2]["status"], "TRACKING")
        self.assertEqual(still[-1][2]["status"], "TRACKING")
        self.assertAlmostEqual(still[-1][1], 1.5, delta=.02)
        walk = feed(SP.RangeTracker(), [(1.5, None)]*40, "MOVING")
        self.assertIsNone(walk[-1][1])

    def test_a_first_reading_shows_as_a_widened_candidate_before_confirmation(self):
        out = feed(SP.RangeTracker(), [(2.0, None)]*3, "SETTLING")[-1][2]
        self.assertEqual(out["status"], "ACQUIRING")
        self.assertGreaterEqual(out["sigma_m"], SP.TRACK["acquire_sigma_m"])


def scene(hops=True):
    """Frames for 30 s still at A (radar 1's stationary channel hops 1.4 m further for 1.5 s every 5 s), a 2 s walk
    from A to B, then 10 s still at B."""
    pts = {r: [] for r in SP.RADARS}
    for k in range(420):
        s, t = k/10, k*FRAME
        for i, r in enumerate(SP.RADARS):
            if s < 30:
                st, mv = A_RANGES[i], None
                if hops and i == 0 and s >= 4 and (s-4) % 5 < 1.5:
                    st = A_RANGES[i]+1.4
            elif s < 32:
                f = (s-30)/2
                st, mv = A_RANGES[i], A_RANGES[i]+f*(B_RANGES[i]-A_RANGES[i])
            else:
                st, mv = B_RANGES[i], None
            pts[r].append(dict(host_ns=t, values=values(st, mv)))
    return pts


def label_for(s):
    return "WALKING" if 30 <= s < 32 else "STATIONARY"


class SpatialTrackerTests(unittest.TestCase):
    def setUp(self):
        self.room = S.Room()
        self.pts = scene()
        tr = SP.SpatialTracker(self.room)
        roles = {r: dict(engaged=True, clear=False) for r in SP.RADARS}
        self.rows = []
        for k in range(3, 105):
            end = k*400_000_000
            e = tr.update(end, self.pts, label_for(end/NS), "OCCUPIED", (), roles, True)
            reading = {r: [p for p in self.pts[r] if p["host_ns"] <= end][-1]["values"] for r in SP.RADARS}
            e9 = self.room.estimate({r: dict(engaged=True, distance_m=v["stationary_distance_cm"]/100 if v["stationary_target"]
                                             else v["moving_distance_cm"]/100) for r, v in reading.items()})
            self.rows.append(dict(t=end, s=end/NS, mode=tr.mode, stable=None if e is None else tuple(e["zone"]), e=e,
                                  raw=SP.raw_label(e9)))

    def test_hops_while_still_do_not_move_the_zone_but_a_walk_does(self):
        still = [r for r in self.rows if 4 <= r["s"] < 30]
        self.assertEqual(SP.count_changes(still, "stable")[0], 0)
        self.assertGreaterEqual(SP.count_changes(still, "raw")[0], 4)
        self.assertEqual({r["mode"] for r in still}, {"STILL"})
        before, after = still[-1]["stable"], self.rows[-1]["stable"]
        self.assertEqual(after, ("North-east",))
        self.assertNotEqual(before, after)
        first = next(r["s"] for r in self.rows if r["s"] >= 30 and r["stable"] == after)
        self.assertLessEqual(first, 34.)
        self.assertEqual(SP.count_changes([r for r in self.rows if r["s"] >= first], "stable")[0], 0)

    def test_estimate_is_labeled_with_uncertainty_and_the_shown_zone_is_plausible(self):
        e = self.rows[-1]["e"]
        self.assertEqual(e["status"], "ESTIMATED")
        self.assertIn("not a person count", e["caveat"])
        self.assertAlmostEqual(sum(e["probabilities"].values())+e["outside_fraction"], 1., delta=.05)
        self.assertGreater(e["credible_area_m2"], 0)
        self.assertTrue(all(len(c) == 4 and 0 <= c[2] <= 1 for c in e["cells"]))
        self.assertGreaterEqual(e["probabilities"]["North-east"], SP.SPACE["keep_zone"])
        self.assertEqual({o["status"] for o in e["radars"].values()}, {"TRACKING"})
        a = [r["e"] for r in self.rows if 20 <= r["s"] < 30]
        self.assertTrue(all(len(x["zone"]) <= 2 for x in a))

    def test_clear_and_unused_radars_and_inactive_tracker(self):
        tr = SP.SpatialTracker(self.room)
        end = 3*NS
        roles = dict(radar1=dict(engaged=True, clear=False), radar2=dict(engaged=False, clear=True))
        e = tr.update(end, self.pts, "STATIONARY", "OCCUPIED", (), roles, True)
        self.assertEqual(e["radars"]["radar2"]["status"], "CLEAR")
        e = tr.update(end+400_000_000, self.pts, "STATIONARY", "OCCUPIED", (), dict(radar1=roles["radar1"], radar2=None), True)
        self.assertEqual(e["radars"]["radar2"]["status"], "UNUSED")
        self.assertIsNone(tr.update(end+800_000_000, self.pts, "STATIONARY", "VACANT", (), roles, False))
        self.assertIsNone(tr.shown)
        e = tr.update(end+1_200_000_000, self.pts, "STATIONARY", "OCCUPIED", ("radar1",), roles, True)
        self.assertIsNone(e)

    def test_debug_series_lines_up_raw_and_filtered_ranges(self):
        tr = SP.SpatialTracker(self.room)
        tr.update(30*NS, self.pts, "STATIONARY", "OCCUPIED")
        d = tr.debug_series(30*NS)
        for r in SP.RADARS:
            n = len(d[r]["t"])
            self.assertEqual(n, 301)
            self.assertTrue(all(len(d[r][k]) == n for k in ("stationary", "moving", "detection", "filtered", "sigma", "rival")))
            self.assertTrue(-30 <= d[r]["t"][0] <= d[r]["t"][-1] <= 0)
        self.assertAlmostEqual(d["radar2"]["filtered"][-1], A_RANGES[1], delta=.05)


class CounterTests(unittest.TestCase):
    def test_gaps_are_not_changes_and_still_only_needs_still_on_both_sides(self):
        rows = [dict(t=k*400_000_000, raw=z, stable=("A",), mode=m) for k, (z, m) in enumerate(
            [(("A",), "STILL"), (("B",), "STILL"), (None, "STILL"), (("A",), "STILL"), (("B",), "MOVING"), (("A",), "STILL")])]
        changes, span = SP.count_changes(rows, "raw")
        self.assertEqual(changes, 3)
        self.assertAlmostEqual(span, 1.2)
        self.assertEqual(SP.count_changes(rows, "raw", True)[0], 1)
        self.assertEqual(SP.per_minute(3, 1.6), 112.5)
        self.assertIsNone(SP.per_minute(1, .5))
        log = SP.ZoneLog(1.)
        for r in rows:
            log.add(r["t"], r["raw"], r["stable"], r["mode"])
        self.assertEqual(len(log.rows), 3)
        self.assertEqual(log.summary()["stable"]["changes"], 0)

    def test_raw_label_and_labels(self):
        self.assertIsNone(SP.raw_label(None))
        self.assertEqual(SP.raw_label(dict(zone="North-east")), ("North-east",))
        self.assertEqual(SP.raw_label(dict(zone=None, probabilities=dict(a=.2, b=.5, c=.3))), ("b", "c"))
        self.assertEqual(SP.raw_label(dict(zone=None, probabilities={})), ("OUTSIDE",))
        self.assertEqual(SP.label_text(("a", "b")), "Between a and b")
        self.assertEqual(SP.zone_label(dict(a=.3, b=.3, c=.4), 0.), ("BROAD",))
        self.assertEqual(SP.zone_label(dict(a=.5, b=.4), 0., shown=("a",)), ("a",))
        self.assertEqual(SP.zone_label(dict(a=.1), .7), ("OUTSIDE",))


class Live9Tests(unittest.TestCase):
    def test_service_shows_raw_and_stabilized_side_by_side(self):
        a, clock = F.app()
        F.run(a, clock, 20)
        s = a.state()
        sp = s["spatial"]
        self.assertEqual(sp["estimate"], a.room.estimate(a.p9["track"]["radars"]))
        st = sp["stabilized"]
        self.assertEqual((st["status"], st["mode"]), ("ESTIMATED", sp["mode"]))
        self.assertIn("not a person count", st["caveat"])
        self.assertEqual(set(sp["zone_changes"]), {"window_s", "raw", "stable"})
        self.assertEqual(sp["config10"], SP.config())
        self.assertIn("filtered", sp["range_debug_basis"])
        self.assertEqual(len(sp["range_debug"]["radar1"]["t"]), len(sp["range_debug"]["radar1"]["filtered"]))
        self.assertGreater(s["performance9"]["spatial10_ms"]["n"], 0)
        self.assertEqual(a.stable.bands, {r: [tuple(b) for b in v] for r, v in a.bands().items()})
        F.run(a, clock, 26)
        self.assertIsNone(a.state()["spatial"]["stabilized"])
        self.assertTrue(F.encode(a.state()))


class EvaluationTests(unittest.TestCase):
    def test_spliced_relocation_follows_the_new_spot(self):
        def spot(ranges, start):
            t = F.trial("X", "STATIONARY", 1, "static", "STATIONARY", 1, lambda s: ("still", "still"), start=start)
            for i, r in enumerate(SP.RADARS):
                for p in t["points"][r]:
                    p["values"] = values(ranges[i])
            return t
        a, b = spot(A_RANGES, 0), spot(B_RANGES, 100*NS)
        room = S.Room()
        cued = E.relocation(a, b, room, True, a_s=20, b_s=20)
        blind = E.relocation(a, b, room, False, a_s=20, b_s=20)
        for x in (cued, blind):
            self.assertTrue(x["zone_changed"]["stable"])
            self.assertEqual(x["final"]["stable"], ["North-east"])
            self.assertEqual(x["range_settle"]["radars"]["radar1"]["to_m"], B_RANGES[0])
        self.assertEqual(blind["motion_cue"], "missing")
        self.assertLessEqual(cued["settle_s"]["stable"], blind["settle_s"]["stable"])
        self.assertLessEqual(blind["settle_s"]["stable"], 12)

    def test_label_and_centroid_statistics(self):
        rows = [dict(t=k*400_000_000, raw=("A",) if k % 2 else ("B",), raw_c=(k % 2, 0.)) for k in range(11)]
        st = E.label_stats(rows, "raw")
        self.assertEqual((st["changes"], st["distinct"], st["missing_fraction"]), (10, 2, 0.))
        self.assertEqual(st["per_min"], 150.)
        c = E.centroid_stats(rows, "raw_c")
        self.assertAlmostEqual(c["step_max_m"], 1.)
        self.assertAlmostEqual(c["rms_radius_m"], math.sqrt(30/121), places=3)


@unittest.skipUnless((RUN/"evaluation.json").is_file(), "phase 10 run not present")
class RealRunTests(unittest.TestCase):
    def test_evaluation_is_labeled_and_still_trials_are_steadier(self):
        e = json.loads((RUN/"evaluation.json").read_text())
        self.assertEqual(e["status"], "EXPLORATORY_WITHIN_SESSION")
        self.assertIn("no position ground truth", e["caveat"])
        self.assertIn("SIMULATED", e["caveat"])
        still = e["pooled"]["still"]
        self.assertLess(still["stable"]["per_min"], still["raw"]["per_min"])
        self.assertEqual(e["config"], SP.config())


if __name__ == "__main__":
    unittest.main()
