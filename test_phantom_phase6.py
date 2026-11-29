import unittest
import json
from pathlib import Path
import tempfile

from phantom_commission import BridgeDecoder, Commission, inspect_run

from phantom_ld2410 import LD2410Parser, decode_frame

VENDOR = bytes.fromhex("f4f3f2f1 0d00 02aa 02 5100 00 0000 3b 0000 5500 f8f7f6f5")


class LD2410Tests(unittest.TestCase):
    def test_documented_example(self):
        data = decode_frame(VENDOR)
        self.assertEqual(data["reported_state"], "STATIONARY")
        self.assertFalse(data["moving_target"])
        self.assertEqual(data["moving_distance_cm"], 81)
        self.assertEqual(data["stationary_energy"], 59)
        self.assertIsNone(data["physical_count"])
        self.assertNotIn("motion", data)

    def test_fragmentation_and_multiple_reports(self):
        p = LD2410Parser()
        got = []
        for value in VENDOR:
            got.extend(p.feed(bytes([value])))
        self.assertEqual(len(got), 1)
        self.assertEqual(len(p.feed(VENDOR*3)), 3)

    def test_bad_frames_resynchronize(self):
        p = LD2410Parser()
        broken = VENDOR[:-1]+b"\x00"
        got = p.feed(b"garbage"+broken+VENDOR)
        self.assertEqual(len(got), 1)
        self.assertGreater(p.bad_frames, 0)
        self.assertGreater(p.discarded_bytes, 0)

    def test_all_states_are_reports_not_truth(self):
        for state in range(4):
            frame = bytearray(VENDOR)
            frame[8] = state
            data = decode_frame(frame)
            self.assertEqual(data["reported_presence"], state != 0)
            self.assertEqual(data["moving_target"], bool(state & 1))
            self.assertEqual(data["stationary_target"], bool(state & 2))

    def test_invalid_values_and_other_protocol_refused(self):
        for position, value in ((8, 4), (11, 101), (14, 101), (7, 0), (18, 1)):
            frame = bytearray(VENDOR)
            frame[position] = value
            with self.assertRaises(ValueError):
                decode_frame(frame)
        with self.assertRaises(ValueError):
            decode_frame(bytes.fromhex("aaff0300")+bytes(24)+bytes.fromhex("55cc"))

    def test_bounded_buffer_and_unsupported_engineering(self):
        p = LD2410Parser()
        p.feed(b"x"*4096)
        self.assertLessEqual(len(p.buffer), 3)
        with self.assertRaises(ValueError):
            p.feed(bytes(4097))
        other = bytearray(VENDOR)
        other[6] = 1
        self.assertEqual(p.feed(other), [])
        self.assertEqual(p.unsupported_frames, 1)
        self.assertEqual(len(p.feed(VENDOR)), 1)


class CommissionTests(unittest.TestCase):
    def test_bridge_reset_identity_and_clock_are_checked(self):
        p = BridgeDecoder()
        line = b"PHANTOM_UART_V1,1,1000,"+VENDOR.hex().encode()+b"\n"
        self.assertEqual(len(p.feed(line)), 1)
        with self.assertRaises(OSError):
            p.feed(line)
        with self.assertRaises(OSError):
            BridgeDecoder().feed(b"PHANTOM_BRIDGE_V1,00:00:00:00:00:00,read_only=1\n")
        with self.assertRaises(OSError):
            BridgeDecoder().feed(b"PHANTOM_UART_FAULT,1000,2\n")

    def test_bridge_gap_does_not_join_partial_frame(self):
        p = BridgeDecoder()
        self.assertEqual(p.feed(b"PHANTOM_UART_V1,0,1000,"+VENDOR[:10].hex().encode()+b"\n"), [])
        self.assertEqual(p.feed(b"PHANTOM_UART_V1,2,2000,"+VENDOR[10:].hex().encode()+b"\n"), [])
        self.assertEqual(p.chunk_gaps, 1)
        self.assertEqual(len(p.feed(b"PHANTOM_UART_V1,3,3000,"+VENDOR.hex().encode()+b"\n")), 1)

    def test_states_do_not_fabricate_unavailable_values(self):
        with tempfile.TemporaryDirectory() as d:
            now = [10_000_000_000]
            app = Commission(Path(d)/"run", "/dev/fake", clock=lambda: now[0])
            try:
                self.assertEqual(app.state()["status"], "DISCONNECTED")
                app.connected = True
                self.assertEqual(app.state()["status"], "WAITING")
                app.last = dict(host_ns=now[0], values=decode_frame(VENDOR))
                self.assertEqual(app.state()["status"], "AVAILABLE")
                now[0] += 2_000_000_000
                state = app.state()
                self.assertEqual(state["status"], "STALE")
                self.assertIsNone(state["values"])
                self.assertEqual(state["prediction"], "UNKNOWN")
                self.assertIsNone(state["exact_radar_packet_loss"])
                self.assertEqual(len(state["unavailable"]), 4)
            finally:
                app.close()

    def test_annotations_integrity_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"
            app = Commission(root, "/dev/fake")
            with self.assertRaises(FileExistsError):
                Commission(root, "/dev/fake")
            with self.assertRaises(ValueError):
                app.action("annotate", dict(activity="EMPTY", count=1, participants=["P01"], room="ROOM01"))
            app.action("annotate", dict(activity="STANDING", count=1, participants=["P01"], room="ROOM01"))
            state = app.action("stop", {})
            self.assertTrue(state["sealed"])
            with self.assertRaises(ValueError):
                app.action("reconnect", {})
            self.assertTrue(inspect_run(root)["verified"])
            manifest = json.loads((root/"manifest.json").read_text())
            self.assertFalse(manifest["training_ready"])
            with (root/"serial.bin").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaises(ValueError):
                inspect_run(root)

    def test_fake_disconnect_requires_explicit_new_segment_and_never_writes(self):
        ports = []
        class Port:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.port = None
                self.dtr = self.rts = True
                self.payload = b"PHANTOM_UART_V1,0,1000,"+VENDOR.hex().encode()+b"\n"
                self.closed = False
                ports.append(self)
            def open(self):
                assert not self.dtr and not self.rts
                assert self.kwargs["exclusive"]
            @property
            def in_waiting(self):
                return len(self.payload)
            def read(self, size):
                if not self.payload:
                    raise OSError("Injected USB disconnect")
                result, self.payload = self.payload[:size], self.payload[size:]
                return result
            def close(self):
                self.closed = True
            def write(self, *_):
                raise AssertionError("Passive reader must not write")
        with tempfile.TemporaryDirectory() as d:
            app = Commission(Path(d)/"run", "/dev/fake", serial_factory=Port)
            try:
                app.connect()
                app.worker.join(2)
                self.assertFalse(app.worker.is_alive())
                self.assertEqual(app.frames, 1)
                self.assertEqual(app.state()["status"], "DISCONNECTED")
                self.assertIsNone(app.state()["values"])
                self.assertEqual(len(ports), 1)
                app.connect()
                app.worker.join(2)
                self.assertEqual(app.epoch, 2)
                self.assertEqual(app.frames, 2)
                self.assertTrue(all(p.closed for p in ports))
            finally:
                app.close()
            self.assertEqual(inspect_run(app.root)["frames"], 2)


if __name__ == "__main__":
    unittest.main()
