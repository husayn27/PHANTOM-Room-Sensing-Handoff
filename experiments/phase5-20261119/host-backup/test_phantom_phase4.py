import copy
import http.client
import json
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch
from types import SimpleNamespace
import unittest
from http.server import ThreadingHTTPServer

import numpy as np

from phantom_fixture import create, metadata, packets
from phantom_adapters import QueuedIntake, canonical_csi, canonical_json
from phantom_fusion import Aligner, create_profile, decision_fusion, load_profile
from phantom_recording import (Recorder, ZERO, correct_label, example_config, export_recording,
    inspect_recording, read_chain, review_entries, sha, validate_config, write_new)
from phantom_studio import Studio, handler
from phantom_train import dataset, load_checkpoint, matrix, partitions, run


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = example_config()

    def tearDown(self):
        self.temp.cleanup()

    def record(self, name="recording", activity="EMPTY", reference=False, start=100, duration=11, drop=None):
        folder = self.root/name
        writer = Recorder(folder, self.config, metadata("DEV01", "room1", name, activity, reference))
        for p in packets(self.config, start, duration, activity, drop=drop):
            self.assertTrue(writer.ingest(p))
        writer.close()
        return folder

    def profile(self):
        ref = self.record("reference", reference=True)
        path = self.root/"profile.json"
        create_profile(ref, path, "operator")
        return load_profile(path)

    def test_roundtrip_and_no_overwrite(self):
        folder = self.record()
        data = inspect_recording(folder)
        self.assertEqual(len(data["packets"]), 330)
        self.assertEqual(set(data["accepted"].values()), {55})
        with self.assertRaises(FileExistsError):
            Recorder(folder, self.config, metadata("DEV01", "room1", "recording"))

    def test_rejections_are_audited_and_accepted_stream_unchanged(self):
        writer = Recorder(self.root/"bad", self.config, metadata("DEV01", "room1", "bad"))
        p = next(packets(self.config, 100, 1, "EMPTY"))
        self.assertTrue(writer.ingest(p))
        for bad in [None, {}, "broken", dict(p, sequence=-1), dict(p, identity="wrong"),
                    dict(p, clock_domain="another-host"), dict(p, host_ns=True),
                    dict(p, values=dict(p["values"], spectrum=[float("nan")]*56)), p]:
            self.assertFalse(writer.ingest(bad))
        writer.close()
        data = inspect_recording(writer.folder)
        self.assertEqual(len(data["packets"]), 1)
        self.assertEqual(sum(data["rejected"].values()), 9)

    def test_gap_counts_and_missing_sensors(self):
        folder = self.record(drop=lambda sensor, step: sensor == "mmwave3" or step == 3)
        data = inspect_recording(folder)
        self.assertEqual(data["gaps"]["csi1"], 1)
        self.assertEqual(json.loads((folder/"manifest.json").read_text())["missing_sensors"], ["mmwave3"])

    def test_device_reset_rejected(self):
        writer = Recorder(self.root/"reset", self.config, metadata("DEV01", "room1", "reset"))
        p = next(packets(self.config, 100, 1, "EMPTY"))
        writer.ingest(p)
        self.assertFalse(writer.ingest(dict(p, sequence=1, host_ns=p["host_ns"]+1, device_us=0)))
        self.assertFalse(writer.ingest(dict(p, sequence=2, host_ns=p["host_ns"]+2, device_us=2_000_000)))
        writer.close()

    def test_canonical_adapters_and_receiver_not_transmitter(self):
        p = next(packets(self.config, 100, 1, "EMPTY"))
        self.assertEqual(canonical_json(json.dumps(p), self.config), p)
        decoded = dict(t=100., id=0, device_unwrapped_us=100, rssi=-40, channel=11,
                       spectrum=[10.]*56, receiver_id=p["identity"], host_monotonic_ns=p["host_ns"])
        self.assertEqual(canonical_csi(decoded, self.config, "csi1")["identity"], p["identity"])
        decoded["receiver_id"] = "1a:00:00:00:00:00"
        with self.assertRaises(ValueError):
            canonical_csi(decoded, self.config, "csi1")
        for line in ["broken", "x"*16385, "null"]:
            with self.assertRaises(ValueError):
                canonical_json(line, self.config)

    def test_bounded_intake_drains_and_audits_overflow(self):
        writer = Recorder(self.root/"queued", self.config, metadata("DEV01", "room1", "queued"))
        intake = QueuedIntake(writer, capacity=1)
        p = next(packets(self.config, 100, 1, "EMPTY"))
        from queue import Full
        with patch.object(intake.queue, "put_nowait", side_effect=Full):
            self.assertFalse(intake.offer(p))
        self.assertTrue(intake.offer(p))
        intake.close()
        data = inspect_recording(writer.folder)
        self.assertEqual(len(data["packets"]), 1)
        self.assertEqual(data["rejected"]["Intake queue overflow; packet not accepted"], 1)
        with self.assertRaises(ValueError):
            intake.offer(p)

    def test_intake_io_failure_never_seals(self):
        writer = Recorder(self.root/"io-failure", self.config, metadata("DEV01", "room1", "io-failure"))
        intake = QueuedIntake(writer)
        with patch.object(writer, "ingest", side_effect=OSError("simulated disk full")):
            intake.offer(next(packets(self.config, 100, 1, "EMPTY")))
            intake.queue.join()
        with self.assertRaises(RuntimeError):
            intake.close()
        self.assertFalse((writer.folder/"manifest.json").exists())

    def test_incomplete_review_not_training_export(self):
        writer = Recorder(self.root/"partial", self.config, metadata("DEV01", "room1", "partial"))
        writer.ingest(next(packets(self.config, 100, 1, "EMPTY")))
        writer.file.close()
        self.assertFalse(inspect_recording(writer.folder, require_complete=False)["complete"])
        with self.assertRaises(ValueError):
            export_recording(writer.folder, self.root/"export")

    def test_corrupt_journal_rejected(self):
        folder = self.record()
        path = folder/"events.jsonl"
        path.write_text(path.read_text().replace('"sequence":0', '"sequence":9', 1))
        with self.assertRaises(ValueError):
            inspect_recording(folder)

    def test_partial_line_rejected(self):
        folder = self.record()
        path = folder/"events.jsonl"
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            inspect_recording(folder)

    def test_non_object_journal_rejected(self):
        path = self.root/"bad.jsonl"
        path.write_text("null\n")
        with self.assertRaises(ValueError):
            read_chain(path)

    def test_changed_manifest_rejected(self):
        folder = self.record()
        path = folder/"manifest.json"
        value = json.loads(path.read_text())
        value["accepted"]["csi1"] = 123
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            inspect_recording(folder)

    def test_changed_metadata_rejected(self):
        folder = self.record()
        path = folder/"session.json"
        value = json.loads(path.read_text())
        value["metadata"]["room"] = "different"
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            inspect_recording(folder)

    def test_label_audit_concurrency_and_export(self):
        folder = self.record()
        before = sha(folder/"session.json")
        head = correct_label(folder, "STANDING", 1, "operator", "Explicit correction")
        with self.assertRaises(ValueError):
            correct_label(folder, "EMPTY", 0, "operator", "stale edit", ZERO)
        correct_label(folder, "EMPTY", 0, "operator", "second review", head)
        target = export_recording(folder, self.root/"export")
        self.assertEqual(sha(folder/"session.json"), before)
        self.assertEqual(len(review_entries(folder)), 2)
        self.assertEqual(json.loads((target/"export.json").read_text())["effective_metadata"]["activity"], "EMPTY")
        inspect_recording(target)
        with self.assertRaises(FileExistsError):
            export_recording(folder, target)

    def test_invalid_count_and_duplicate_identity(self):
        meta = metadata("DEV01", "room1", "bad")
        meta["count"] = 1
        with self.assertRaises(ValueError):
            Recorder(self.root/"bad", self.config, meta)
        self.config["sensors"][1]["identity"] = self.config["sensors"][0]["identity"]
        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_reference_explicit_and_no_overwrite(self):
        folder = self.record()
        with self.assertRaises(ValueError):
            create_profile(folder, self.root/"not-reference.json", "operator")
        profile = self.profile()
        self.assertFalse(profile["automatic_adaptation"])
        with self.assertRaises(FileExistsError):
            create_profile(self.root/"reference", self.root/"profile.json", "operator")

    def test_short_or_partial_reference_refused(self):
        folder = self.record(reference=True, duration=5)
        with self.assertRaises(ValueError):
            create_profile(folder, self.root/"short.json", "operator")
        folder = self.record("missing", reference=True, drop=lambda s, i: s == "mmwave1")
        with self.assertRaises(ValueError):
            create_profile(folder, self.root/"missing.json", "operator")

    def test_new_reference_version_keeps_parent(self):
        self.profile()
        before = sha(self.root/"profile.json")
        folder = self.record("reference2", reference=True, start=120)
        adapted = create_profile(folder, self.root/"profile2.json", "operator", self.root/"profile.json")
        self.assertEqual(adapted["parent_sha256"], before)
        self.assertEqual(sha(self.root/"profile.json"), before)

    def test_reference_label_correction_invalidates_approval(self):
        self.profile()
        correct_label(self.root/"reference", "STANDING", 1, "operator", "Reference was occupied")
        with self.assertRaises(ValueError):
            load_profile(self.root/"profile.json")
        with self.assertRaises(ValueError):
            create_profile(self.root/"reference", self.root/"invalid-profile.json", "operator")

    def test_causal_alignment_no_future_packets(self):
        profile = self.profile()
        aligner = Aligner(self.config, metadata("DEV01", "room1", "data"), profile)
        stream = list(packets(self.config, 120, 8, "EMPTY"))
        for p in stream:
            if p["host_ns"] < 124_000_000_000:
                aligner.add(p)
        before = aligner.snapshot(124_000_000_000)
        for p in stream:
            if p["host_ns"] >= 124_000_000_000:
                aligner.add(p)
        after = aligner.snapshot(124_000_000_000)
        np.testing.assert_array_equal(before["features"], after["features"])
        self.assertTrue(after["valid"])
        self.assertEqual(after["tensor"].shape, (183, 20))
        self.assertFalse(after["physical_sync_verified"])

    def test_missing_reference_and_missing_sensor_are_invalid(self):
        aligner = Aligner(self.config, metadata("DEV01", "room1", "data"))
        for p in packets(self.config, 120, 4, "EMPTY"):
            aligner.add(p)
        self.assertFalse(aligner.snapshot(124_000_000_000)["valid"])
        aligner = Aligner(self.config, metadata("DEV01", "room1", "data"), self.profile())
        for p in packets(self.config, 120, 4, "EMPTY", drop=lambda s, i: s == "csi2"):
            aligner.add(p)
        state = aligner.snapshot(124_000_000_000)
        self.assertFalse(state["valid"])
        self.assertEqual(state["health"]["csi2"]["coverage"], 0.)

    def test_reference_future_and_wrong_room_refused(self):
        profile = self.profile()
        with self.assertRaises(ValueError):
            Aligner(self.config, metadata("DEV01", "other-room", "data"), profile)
        aligner = Aligner(self.config, metadata("DEV01", "room1", "data"), profile)
        for p in packets(self.config, 104, 4, "EMPTY"):
            aligner.add(p)
        state = aligner.snapshot(108_000_000_000)
        self.assertFalse(state["valid"])
        self.assertIn("reference overlaps/follows window", state["health"]["csi1"]["reasons"])

    def test_disconnect_is_causal_and_requires_reconnect(self):
        aligner = Aligner(self.config, metadata("DEV01", "room1", "data"), self.profile())
        for p in packets(self.config, 120, 6, "EMPTY"):
            aligner.add(p)
        aligner.connection(dict(sensor="csi1", host_ns=125_000_000_000, state="disconnected"))
        self.assertTrue(aligner.snapshot(124_000_000_000)["valid"])
        self.assertFalse(aligner.snapshot(126_000_000_000)["valid"])

    def test_timing_uncertainty_invalidates(self):
        self.config["sensors"][0]["timing_uncertainty_s"] = .2
        aligner = Aligner(self.config, metadata("DEV01", "room1", "data"), self.profile())
        for p in packets(self.config, 120, 4, "EMPTY"):
            aligner.add(p)
        state = aligner.snapshot(124_000_000_000)
        self.assertFalse(state["valid"])
        self.assertIn("timing uncertainty exceeds alignment tolerance", state["health"]["csi1"]["reasons"])


class FusionTests(unittest.TestCase):
    def test_legacy_training_entrypoints_reserve_s04_before_packet_reads(self):
        import presence_ml
        import presence_compare
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp)/"new", dataset=Path(tmp), root=Path(tmp),
                                   task="three-class", architecture="flat", window_s=4., baseline_s=10.)
            sessions = {s: {} for s in ("S01", "S03", "S04", "S05", "S06")}
            for module, function, read in [(presence_ml, presence_ml.cmd_train, "task_windows"),
                                           (presence_compare, presence_compare.train, "paired_windows")]:
                with patch.object(module, "load_split", return_value={"test_sessions": ["S05", "S06"]}), \
                     patch.object(module, "load_sessions", return_value=sessions), \
                     patch.object(module, read, side_effect=RuntimeError("stop before raw read")) as mocked:
                    with self.assertRaisesRegex(RuntimeError, "stop before raw read"):
                        function(args)
                    self.assertEqual(mocked.call_args.args[1], ["S01", "S03"])

    def test_decision_required_quorum_disagreement(self):
        classes = ["EMPTY", "STANDING"]
        good = dict(classes=classes, probabilities=[.9, .1], t=10., quality_valid=True)
        ds = {"a": good, "b": good}
        self.assertEqual(decision_fusion(ds, ["a", "b"], classes, 10.)["label"], "EMPTY")
        self.assertEqual(decision_fusion({"a": good}, ["a", "b"], classes, 10.)["label"], "UNKNOWN")
        result = decision_fusion({"a": good}, ["a", "b"], classes, 10., required=["a"], minimum=1)
        self.assertEqual(result["label"], "EMPTY")
        self.assertEqual(result["coverage"], .5)
        ds["b"] = dict(good, probabilities=[.1, .9])
        self.assertEqual(decision_fusion(ds, ["a", "b"], classes, 10.)["label"], "UNKNOWN")

    def test_future_stale_nan_probability_refused(self):
        for d in [dict(t=11., probabilities=[1., 0.]), dict(t=8., probabilities=[1., 0.]),
                  dict(t=10., probabilities=[float("nan"), 0.])]:
            d.update(classes=["EMPTY", "STANDING"], quality_valid=True)
            self.assertEqual(decision_fusion({"a": d}, ["a"], d["classes"], 10.)["label"], "UNKNOWN")

    def test_temporal_history_resets_and_is_causal(self):
        rows = [dict(session_id="S01", recording_id="R1", source="/fixture", valid=True,
                     end_t=t, features=np.array([float(t)])) for t in (4, 5, 6)]
        before = matrix(rows, "temporal_rf")
        rows[2]["features"] = np.array([999.])
        np.testing.assert_array_equal(before[:2], matrix(rows, "temporal_rf")[:2])
        rows[1]["valid"] = False
        self.assertEqual(matrix(rows, "temporal_rf")[2, -1], 1)
        rows[1]["valid"] = True
        rows[2]["recording_id"] = "R2"
        self.assertEqual(matrix(rows, "temporal_rf")[2, -1], 1)

    def test_reserved_sessions_partition_guards(self):
        rows = [dict(session_id=s, room=f"room{i//2}", recording_id=f"R{j}", source=f"/{s}/{j}",
                     label=c, valid=True, start_t=0., end_t=4.)
                for i, s in enumerate(["S01", "S02", "S03", "S04", "DEV01", "DEV02", "DEV03"])
                for j, c in enumerate(("EMPTY", "STANDING", "WALKING"))]
        for _, parts in partitions(rows, "session_id"):
            self.assertEqual({r["session_id"] for r in parts["calibration"]}, {"S04"})
            for part in ("fit", "tune", "assessment"):
                self.assertNotIn("S04", {r["session_id"] for r in parts[part]})
        rows[0]["source"] = rows[-1]["source"]
        with self.assertRaises(ValueError):
            list(partitions(rows, "session_id"))


class PipelineTests(unittest.TestCase):
    def test_full_fixture_rf_checkpoint_and_frozen_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = create(root/"fixture", rooms=3, sessions_per_room=2, repeats=1, duration_s=5)
            result = run(index, root/"run", epochs=1, trees=3, families=("rf",))
            self.assertTrue(result["software_fixture_only"])
            self.assertEqual(result["folds"], 9)
            self.assertEqual(result["invalid_windows"], 0)
            for report in result["reports"]:
                self.assertEqual(report["reload_max_abs_difference"], 0.)
            checkpoint = Path(result["reports"][0]["checkpoint"])
            with self.assertRaises(ValueError):
                load_checkpoint(checkpoint)
            weight = checkpoint/"forest.joblib"
            weight.write_bytes(weight.read_bytes()+b"corrupt")
            with self.assertRaises(ValueError):
                load_checkpoint(checkpoint, trusted=True)
            document = json.loads(index.read_text())
            folder = Path(document["recordings"][0]["path"])
            session = json.loads((folder/"session.json").read_text())
            session["metadata"]["session"] = "S05"
            (folder/"session.json").write_text(json.dumps(session))
            with self.assertRaisesRegex(ValueError, "Frozen"):
                dataset(index)


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.studio = Studio(self.root, example_config())

    def tearDown(self):
        if self.studio.recorder:
            self.studio.recorder.file.close()
        self.temp.cleanup()

    def test_simulation_review_export_flow(self):
        self.studio.action("start", dict(name="session", metadata=metadata("DEV01", "room1", "session")))
        for _ in range(5):
            self.studio.action("simulate", {})
        state = self.studio.state()
        self.assertEqual(state["mode"], "SIMULATION")
        self.assertEqual(len(state["sensors"]), 6)
        self.assertEqual(state["label"], "UNKNOWN")
        self.studio.action("stop", {})
        self.assertEqual(self.studio.state()["mode"], "REPLAY")
        self.studio.action("correct", dict(activity="STANDING", count=1, operator="reviewer",
            reason="Software correction test", expected_head=ZERO))
        state = self.studio.action("export", dict(name="export"))
        self.assertEqual(state["corrections"], 1)
        inspect_recording(self.root/"export")

    def test_path_escape_live_simulation_and_active_review_refused(self):
        with self.assertRaises(ValueError):
            self.studio.folder("../escape")
        meta = dict(metadata("DEV01", "room1", "live"), mode="LIVE")
        self.studio.action("start", dict(name="live", metadata=meta))
        with self.assertRaises(ValueError):
            self.studio.action("simulate", {})
        with self.assertRaises(ValueError):
            self.studio.action("select", {"name": "live"})

    def test_live_staleness_uses_current_host_not_last_packet(self):
        meta = dict(metadata("DEV01", "room1", "live"), mode="LIVE")
        self.studio.action("start", dict(name="live", metadata=meta))
        self.studio.action("ingest", dict(packets=list(packets(example_config(), 100, 1, "EMPTY"))))
        state = self.studio.state()
        self.assertGreater(state["end_ns"], 101_000_000_000)
        self.assertTrue(all(not sensor["valid"] for sensor in state["sensors"]))

    def test_http_origin_token_host_and_body_guards(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(self.studio, "test-token"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
            conn.request("GET", "/api/state")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            for headers in [{}, {"X-Studio-Token": "test-token", "Origin": "http://evil.example"},
                            {"X-Studio-Token": "test-token", "Host": "evil.example"}]:
                conn.request("POST", "/api/stop", "{}", dict({"Content-Type": "application/json"}, **headers))
                response = conn.getresponse()
                self.assertEqual(response.status, 403)
                response.read()
            headers = {"X-Studio-Token": "test-token", "Content-Type": "application/json"}
            conn.request("POST", "/api/start", json.dumps(dict(name="http", metadata=metadata("DEV01", "room1", "http"))), headers)
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            conn.request("POST", "/api/stop", "{}", headers)
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
