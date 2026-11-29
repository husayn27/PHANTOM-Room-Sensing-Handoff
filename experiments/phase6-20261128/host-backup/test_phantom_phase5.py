import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from phantom_capture import GuidedCapture
from phantom_fixture import metadata, packets
from phantom_fusion import create_profile, load_profile
from phantom_hardware import CSIParser, CSI_HEADER, HardwareTransport, template, validate_hardware
from phantom_health import HealthMonitor
from phantom_ld2450 import HEADER, TAIL, LD2450Parser, decode_frame, signed_coordinate
from phantom_recording import Recorder, example_config, inspect_recording, sha, validate_metadata, write_new
from phantom_research import freeze, propose_split, run, validate_split, ResearchPredictor, build_index
from phantom_protocol import first_day


# Manufacturer reporting example, not bytes captured from the user's sensor.
EXAMPLE = bytes.fromhex("AA FF 03 00 0E 03 B1 86 10 00 40 01")+bytes(16)+TAIL


def commissioned_config():
    config = template()
    config["clock_domain"] = "test-host-boot"
    config["hardware"]["mapping_approved"] = True
    for i, s in enumerate(config["sensors"]):
        s.update(port=f"/dev/test{i}", mapping_evidence="test-fixture-only",
                 identity=f"00:00:00:00:00:{i+1:02x}" if s["kind"] == "csi" else f"radar{i}",
                 identity_method="operator-port-map", timing_uncertainty_s=.05, timing_verified=True)
    return config


def csi_line(sequence=1, device=1000):
    row = dict.fromkeys(CSI_HEADER, "0")
    row.update(type="CSI_DATA", id=str(sequence), mac="1a:00:00:00:00:00", rssi="-40",
               sig_mode="1", len="256", channel="11", local_timestamp=str(device),
               data=json.dumps([10]*256))
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerow([row[k] for k in CSI_HEADER])
    return stream.getvalue().encode()


class ProtocolTests(unittest.TestCase):
    def test_vendor_example_signed_units(self):
        v = decode_frame(EXAMPLE)
        self.assertEqual(len(EXAMPLE), 30)
        self.assertEqual(v["reported_targets"], 1)
        self.assertEqual(v["targets"][0]["x_mm"], -782)
        self.assertEqual(v["targets"][0]["y_mm"], 1713)
        self.assertEqual(v["targets"][0]["speed_cm_s"], -16)
        self.assertEqual(v["targets"][0]["resolution_mm"], 320)
        self.assertAlmostEqual(v["motion"], .16)
        self.assertIsNone(v["physical_count"])
        self.assertEqual(signed_coordinate(0x8001), 1)
        self.assertEqual(signed_coordinate(1), -1)

    def test_fragmentation_concatenation_garbage_and_bad_tail(self):
        parser = LD2450Parser()
        found = []
        payload = b"noise"+EXAMPLE+HEADER+bytes(24)+b"xx"+EXAMPLE+EXAMPLE
        for byte in payload:
            found.extend(parser.feed(bytes([byte])))
        self.assertEqual(len(found), 3)
        self.assertGreater(parser.discarded_bytes, 0)
        self.assertGreater(parser.bad_frames, 0)
        self.assertLess(len(parser.buffer), 30)
        self.assertEqual(len(LD2450Parser().feed(EXAMPLE*3)), 3)

    def test_empty_and_stationary_reports_are_distinct(self):
        self.assertFalse(decode_frame(HEADER+bytes(24)+TAIL)["presence"])
        stationary = bytearray(EXAMPLE)
        stationary[8:10] = bytes(2)
        v = decode_frame(stationary)
        self.assertTrue(v["presence"])
        self.assertEqual(v["motion"], 0)
        with self.assertRaises(ValueError):
            decode_frame(EXAMPLE[:-1])

    def test_template_blocked_and_port_identity_checks(self):
        with self.assertRaises(ValueError):
            validate_hardware(template())
        config = commissioned_config()
        validate_hardware(config)
        config["sensors"][1]["port"] = config["sensors"][0]["port"]
        with self.assertRaises(ValueError):
            validate_hardware(config)

    def test_csi_identity_gate_wrap_and_reset(self):
        sensor = commissioned_config()["sensors"][0]
        sensor["identity_method"] = "boot-banner"
        parser = CSIParser(sensor)
        self.assertEqual(parser.feed(csi_line()), [])
        parser.feed(f"wifi:mode : sta ({sensor['identity']})\n".encode())
        p = parser.feed(csi_line(10, 2**32-20))[0][1]
        self.assertEqual(p["device_us"], 2**32-20)
        p = parser.feed(csi_line(11, 20))[0][1]
        self.assertEqual(p["device_us"], 2**32+20)
        with self.assertRaises(OSError):
            parser.feed(csi_line(12, 10))

    def test_wrong_boot_identity_and_header_refused(self):
        parser = CSIParser(commissioned_config()["sensors"][0])
        with self.assertRaises(OSError):
            parser.feed(b"wifi:mode : sta (11:22:33:44:55:66)\n")
        with self.assertRaises(OSError):
            parser.feed(b"type,id,wrong\n")

    def test_transport_never_opens_without_explicit_flag(self):
        calls = []
        transport = HardwareTransport(commissioned_config(), lambda p: None, lambda *x: None,
                                      lambda *x: None, serial_factory=lambda **kw: calls.append(kw))
        with self.assertRaises(ValueError):
            transport.start()
        self.assertEqual(calls, [])

    def test_fake_six_port_transport_no_writes_or_control_pulses(self):
        emitted, faults, raw, opened = [], [], [], []
        config = commissioned_config()
        class Fake:
            def __init__(self, **kwargs):
                self.dtr, self.rts, self.port = True, True, None
                self.data = None
            def open(self):
                self_outer.assertFalse(self.dtr)
                self_outer.assertFalse(self.rts)
                opened.append(self.port)
                i = int(self.port[-1])
                self.data = bytearray(csi_line() if i < 3 else EXAMPLE)
            def read(self, size):
                if self.data:
                    value = bytes(self.data[:size])
                    del self.data[:size]
                    return value
                transport.done.wait(.01)
                return b""
            def close(self):
                pass
            def write(self, _):
                raise AssertionError("Must never send device commands")
        self_outer = self
        complete = threading.Event()
        def receive(p):
            emitted.append(p)
            if len(emitted) == 6:
                complete.set()
        transport = HardwareTransport(config, receive, lambda *x: faults.append(x),
                                      lambda *x: raw.append(x), serial_factory=Fake)
        transport.start(True)
        self.assertTrue(complete.wait(3))
        transport.stop()
        self.assertEqual(len(opened), 6)
        self.assertEqual(len(emitted), 6)
        self.assertEqual(faults, [])
        self.assertTrue(all(p["device_us"] is None for p in emitted if p["sensor"].startswith("mmwave")))


class GuidedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.clock = [100_000_000_000]
        self.config = example_config()
        self.guide = GuidedCapture(self.root/"run", self.config, "SIMULATION", lambda:self.clock[0])
        self.sequence = 0
        self.advance(5)

    def tearDown(self):
        self.guide.close()
        self.temp.cleanup()

    def advance(self, seconds, receive=True):
        for _ in range(round(seconds*5)):
            now = self.clock[0]/1e9
            if receive:
                for p in packets(self.config, now-.03, .2, "EMPTY"):
                    p["sequence"], p["device_us"] = self.sequence, (self.sequence+1)*200000
                    self.guide.receive(p)
                self.sequence += 1
            self.guide.tick()
            self.clock[0] += 200_000_000

    def meta(self, **extra):
        return dict(metadata("D1-S01", "ROOM1", "R001"), participants=[], scenario="EMPTY_CONTROL",
                    duration_s=8., prep_s=1., guard_s=2., **extra)

    def test_timed_capture_and_sealed_boundaries(self):
        self.guide.start(self.meta())
        self.assertEqual(self.guide.phase, "PREPARING")
        self.advance(10)
        self.assertEqual(self.guide.phase, "COMPLETE")
        data = inspect_recording(self.guide.root/"R001")
        self.assertEqual(data["capture_bounds"]["end_ns"]-data["capture_bounds"]["start_ns"], 8e9)
        self.assertTrue(all(data["capture_bounds"]["start_ns"] <= p["host_ns"] < data["capture_bounds"]["end_ns"] for p in data["packets"]))
        self.assertTrue((self.guide.root/"R001/capture.json").exists())

    def test_cancel_or_stale_leaves_incomplete(self):
        self.guide.start(self.meta())
        self.advance(2)
        self.advance(2, receive=False)
        self.assertEqual(self.guide.phase, "ABORTED")
        with self.assertRaises(ValueError):
            inspect_recording(self.guide.root/"R001")

    def test_bad_labels_and_participants_refused(self):
        for changes in [dict(activity="STANDING", count=1, participants=[]),
                        dict(activity="MOVING_FURNITURE", count=None),
                        dict(activity="MULTIPLE_PEOPLE", count=1, participants=["P1"]),
                        dict(duration_s=5), dict(participants=["P1","P1"], count=2)]:
            m = self.meta()
            m.update(changes)
            with self.assertRaises(ValueError):
                self.guide.start(m)

    def test_furniture_keeps_human_mover_labels(self):
        m = self.meta()
        m.update(activity="MOVING_FURNITURE", count=1, participants=["P1"], scenario="PERSON_PUSHING_CHAIR")
        self.guide.start(m)
        self.advance(10)
        meta = inspect_recording(self.guide.root/"R001")["document"]["metadata"]
        self.assertEqual(meta["participants"], ["P1"])
        self.assertEqual(meta["count"], 1)

    def test_counter_loss_and_clock_drift_detection(self):
        monitor = HealthMonitor(self.config)
        points = list(packets(self.config, 100, 6, "EMPTY"))
        for p in points:
            p["device_us"] = round(p["device_us"]*.9)
            monitor.add(p)
        state = monitor.state(106_000_000_000)
        self.assertFalse(state["csi1"]["valid"])
        self.assertGreater(abs(state["csi1"]["device_host_drift_ppm"]), 5000)
        self.assertIsNone(state["mmwave1"]["counter_gaps"])

    def test_mutated_reference_raw_invalidates_profile(self):
        folder = self.root/"reference"
        w = Recorder(folder, self.config, metadata("REF", "ROOM1", "REF", reference=True))
        for p in packets(self.config, 100, 11, "EMPTY"):
            w.ingest(p)
        w.close()
        profile = self.root/"profile.json"
        create_profile(folder, profile, "OP")
        with (folder/"events.jsonl").open("a") as f:
            f.write("{}\n")
        with self.assertRaises(ValueError):
            load_profile(profile)

    def test_protocol_retry_is_new_attempt_and_keeps_plan_position(self):
        self.guide.protocol = first_day(duration_s=8, prep_s=0)
        self.guide.action("next", {})
        self.guide.action("cancel", {"reason": "software cancellation test"})
        self.assertEqual(self.guide.protocol_index, 0)
        self.guide.action("next", {})
        self.assertEqual(self.guide.pending["recording"], "R001-A02")
        self.assertFalse((self.guide.root/"R001/manifest.json").exists())
        self.advance(35)
        self.assertEqual(self.guide.protocol_index, 1)
        with self.assertRaises(ValueError):
            self.guide.action("next", {})
        self.guide.action("reference", dict(name="test-reference", operator="OP01"))
        self.guide.action("next", {})
        self.assertIn("reference_profile_sha256", self.guide.pending)

    def test_first_day_has_explicit_controls_and_furniture_last(self):
        plan = first_day()
        self.assertEqual(len(plan["trials"]), 18)
        for offset in (0, 6, 12):
            block = plan["trials"][offset:offset+6]
            self.assertTrue(block[0]["empty_reference"])
            self.assertEqual({r["activity"] for r in block[1:5]}, {"EMPTY","STANDING","WALKING","TWO_PEOPLE"})
            self.assertEqual(block[-1]["activity"], "MOVING_FURNITURE")
            self.assertEqual(block[-1]["participants"], ["P01"])

    def test_index_explicit_incomplete_exclusion_keeps_partial_files(self):
        self.guide.protocol = first_day(duration_s=8, prep_s=0)
        self.guide.action("next", {})
        self.advance(35)
        self.guide.action("reference", dict(name="reference", operator="OP01"))
        self.guide.action("next", {})
        self.advance(9)
        self.guide.action("next", {})
        self.guide.action("cancel", {})
        mapping = self.root/"mapping.json"
        write_new(mapping, {})
        with self.assertRaises(ValueError):
            build_index(self.guide.root, mapping, self.root/"refused-index.json")
        build_index(self.guide.root, mapping, self.root/"index.json", exclude_incomplete=True)
        index = json.loads((self.root/"index.json").read_text())
        self.assertEqual(len(index["recordings"]), 1)
        self.assertEqual(len(index["excluded_incomplete"]), 1)
        self.assertTrue(Path(index["excluded_incomplete"][0]["path"]).exists())


def research_fixture(root):
    """Five sessions, four disjoint rooms/participant components, five classes."""
    config = example_config()
    index, clock = [], 100.
    for group, sessions in enumerate((2, 1, 1, 1)):
        room = f"room{group}"
        reference = root/f"{room}-reference"
        writer = Recorder(reference, config, metadata(f"{room}-REF", room, "REF", reference=True))
        for p in packets(config, clock, 11, "EMPTY", seed=group):
            writer.ingest(p)
        writer.close()
        profile = root/f"{room}-profile.json"
        create_profile(reference, profile, "OP")
        clock += 20
        for session in range(sessions):
            for label, count, generated in [("EMPTY",0,"EMPTY"),("STANDING",1,"STANDING"),
                    ("WALKING",1,"WALKING"),("TWO_PEOPLE",2,"TWO_PEOPLE"),("MOVING_FURNITURE",1,"WALKING")]:
                sid = f"G{group}-S{session}"
                folder = root/f"{sid}-{label}"
                meta = metadata(sid, room, label, generated)
                meta.update(activity=label, count=count, participants=[f"G{group}-P{i}" for i in range(count)],
                            scenario="SOFTWARE_ONLY")
                writer = Recorder(folder, config, meta)
                for p in packets(config, clock, 6, generated, seed=group*10+session):
                    writer.ingest(p)
                writer.close()
                index.append(dict(path=str(folder), profile=str(profile)))
                clock += 8
    path = root/"index.json"
    write_new(path, dict(recordings=index))
    return path


class ResearchTests(unittest.TestCase):
    def test_joint_group_leakage_and_multi_person_links(self):
        rows = [dict(session_id=f"S{i}", room=f"R{i}", participants=[f"P{i}"], source=f"/test/{i}",
                     recording_id="R", start_t=0., end_t=1.) for i in range(5)]
        plan = dict(schema="phantom-grouped-split-v1",group_by=["session","participant","room"],
                    train=["S0","S1"], validation=["S2"], calibration=["S3"], test=["S4"])
        validate_split(rows, plan)
        rows[-1]["participants"].append("P0")
        with self.assertRaisesRegex(ValueError, "Participant"):
            validate_split(rows, plan)
        rows[-1]["participants"] = ["P4"]
        rows[-1]["room"] = "R0"
        with self.assertRaisesRegex(ValueError, "Room"):
            validate_split(rows, plan)
        plan["group_by"] = ["session"]
        validate_split(rows, plan)  # Explicit same-room/person pilot, not generalization evidence.
        plan["group_by"] = ["room"]
        with self.assertRaises(ValueError):
            validate_split(rows, plan)

    def test_research_five_families_and_exposure_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = research_fixture(root)
            split, frozen = root/"split.json", root/"freeze.json"
            propose_split(index, split)
            freeze(index, split, frozen, trees=3, epochs=2)
            with self.assertRaises(ValueError):
                run(index, split, frozen, root/"blocked", trees=3, epochs=2)
            result = run(index, split, frozen, root/"research", True, trees=3, epochs=2)
            self.assertEqual(len(result["reports"]), 5)
            self.assertFalse(result["physical_accuracy_claim"])
            self.assertTrue(result["software_fixture_only"])
            self.assertTrue(all(r["reload_max_abs_difference"] == 0 for r in result["reports"]))
            with self.assertRaises(FileExistsError):
                run(index, split, frozen, root/"second-exposure", True, trees=3, epochs=2)
            predictor = ResearchPredictor(root/"research/late_rf", trusted=True)
            outcome = predictor.infer(example_config(), {"mode":"LIVE"}, {}, {}, 1, {})
            self.assertEqual(outcome["label"], "UNKNOWN")
            item = json.loads(index.read_text())["recordings"][-1]
            data = inspect_recording(item["path"])
            points = data["packets"]
            now = max(p["host_ns"] for p in points)+100_000_000
            buffers = {s["id"]: [p for p in points if p["sensor"] == s["id"]] for s in example_config()["sensors"]}
            outcome = predictor.infer(example_config(), data["document"]["metadata"], load_profile(item["profile"]),
                                      buffers, now, {sid: {"valid": True} for sid in buffers})
            self.assertIsNotNone(outcome["probabilities"])
            self.assertEqual(len(outcome["sensor_contributions"]), 6)
            self.assertTrue(all(not c["calibrated"] for c in outcome["sensor_contributions"].values()))
            self.assertEqual(predictor.infer(example_config(), data["document"]["metadata"], load_profile(item["profile"]),
                                      buffers, now, {sid: {"valid": False} for sid in buffers})["label"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
