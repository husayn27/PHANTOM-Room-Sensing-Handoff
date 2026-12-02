import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phantom_crossing_session import CrossingSession, STEPS
from phantom_usb_zones import Hub, RX_MAC

class UsbReplayTests(unittest.TestCase):
    def test_capture_finishes_and_discards_late_data(self):
        with TemporaryDirectory() as tmp:
            s=CrossingSession(tmp)
            s.start(0)
            s.accept('A','CSI_B64,test',1)
            with self.assertRaises(ValueError):
                s.start(2)
            s.accept('A','late',sum(t for _,t in STEPS))
            self.assertIsNone(s.stream)
            self.assertEqual(json.loads((s.folder/'frames.jsonl').read_text()),[1,'A','CSI_B64,test'])

    def test_quiet_is_unknown_and_stale_is_unreliable(self):
        with TemporaryDirectory() as tmp:
            h=Hub(tmp)
            h.motion_predictions[RX_MAC]=(10,'Quiet')
            h.detectors[RX_MAC].last_window=10
            self.assertEqual(h.state(10)['occupancy'],'Occupancy unknown')
            h.last_motion=9
            self.assertIn('Possibly occupied',h.state(10)['occupancy'])
            self.assertEqual(h.state(13)['occupancy'],'Sensor unreliable')

    def test_corrupt_packet_cannot_create_evidence(self):
        with TemporaryDirectory() as tmp:
            h=Hub(tmp)
            h.accept(RX_MAC,'CSI_B64,broken',1)
            self.assertEqual(h.rejected[RX_MAC],1)
            self.assertEqual(h.state(1)['occupancy'],'Sensor unreliable')
