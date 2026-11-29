from pathlib import Path
import csv
import io
import json
import tempfile
import unittest

from phantom_commission import BridgeDecoder, Commission
from phantom_pair import Pair, RX_MAC, TX_MAC, inspect_pair
from phantom_hardware import CSI_HEADER
from test_phantom_phase6 import VENDOR


class PairTests(unittest.TestCase):
    def test_explicit_receiver_identity_not_transmitter_default(self):
        p = BridgeDecoder(RX_MAC)
        self.assertEqual(p.feed(f"PHANTOM_BRIDGE_V1,{RX_MAC},read_only=1\n".encode()), [])
        with self.assertRaises(OSError):
            p.feed(f"PHANTOM_BRIDGE_V1,{TX_MAC},read_only=1\n".encode())
        with self.assertRaises(ValueError):
            BridgeDecoder("guessed")

    def test_independent_state_and_no_missing_values_fabricated(self):
        with tempfile.TemporaryDirectory() as d:
            pair = Pair(Path(d)/"run", "/dev/first", "/dev/second")
            try:
                first, second = pair.streams.values()
                first.connected = True
                first.last = dict(host_ns=first.clock(), values={"reported_state": "STATIONARY"})
                s = pair.state()
                self.assertEqual(s["radars"]["radar1"]["status"], "AVAILABLE")
                self.assertEqual(s["radars"]["radar2"]["status"], "DISCONNECTED")
                self.assertIsNone(s["radars"]["radar2"]["values"])
                self.assertEqual(s["csi"]["status"], "DISCONNECTED")
                self.assertEqual(s["prediction"], "UNKNOWN")
                with self.assertRaises(ValueError):
                    pair.action("reconnect", {"sensor": "guessed"})
            finally:
                pair.close()
            self.assertTrue(inspect_pair(pair.root)["verified"])

    def test_duplicate_ports_fail_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run"
            with self.assertRaises(ValueError):
                Pair(root, "/dev/same", "/dev/same")
            self.assertFalse(root.exists())

    def test_csi_and_radar_share_reader_but_have_independent_packets(self):
        # Software-only parser fixture; not physical acquisition/accuracy evidence.
        row = dict.fromkeys(CSI_HEADER, 0)
        row.update(type="CSI_DATA", id=1, mac="1a:00:00:00:00:00", rssi=-60,
                   channel=11, sig_mode=1, len=256, local_timestamp=1000,
                   data=json.dumps([1, 2]*128))
        text = io.StringIO()
        csv.writer(text).writerow([row[k] for k in CSI_HEADER])
        line = text.getvalue().encode()
        class Port:
            def __init__(self, **kwargs):
                self.port = None
                self.payload = (f"PHANTOM_BRIDGE_V1,{RX_MAC},read_only=1\n".encode()
                                + line + b"PHANTOM_UART_V1,0,1000,"+VENDOR.hex().encode()+b"\n")
            def open(self):
                assert self.dtr is False and self.rts is False
            @property
            def in_waiting(self):
                return len(self.payload)
            def read(self, size):
                if not self.payload:
                    raise OSError("Test disconnect")
                data, self.payload = self.payload[:size], self.payload[size:]
                return data
            def close(self):
                pass
            def write(self, *_):
                raise AssertionError("No device writes")
        with tempfile.TemporaryDirectory() as d:
            c = Commission(Path(d)/"run", "/dev/fake", Port, expected_mac=RX_MAC,
                           sensor_id="radar2", csi_enabled=True)
            c.connect()
            c.worker.join(3)
            self.assertEqual(c.frames, 1)
            self.assertEqual(c.csi_frames, 1)
            c.close()
            from phantom_commission import inspect_run
            checked = inspect_run(c.root)
            self.assertEqual(checked["frames"], 1)
            self.assertEqual(checked["csi_frames"], 1)


if __name__ == "__main__":
    unittest.main()
