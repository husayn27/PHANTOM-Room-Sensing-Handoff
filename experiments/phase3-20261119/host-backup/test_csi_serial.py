"""USB safety tests use fake ports only; no board is opened or reset."""
import unittest
from unittest.mock import Mock

from csi_serial import RX1_MAC, open_no_reset, receiver_mac


class SerialTests(unittest.TestCase):
    def test_identity_is_rx_boot_banner_not_tx_packet(self):
        self.assertEqual(receiver_mac('I (665) wifi:mode : sta (e0:8c:fe:e6:79:d0)', RX1_MAC), RX1_MAC)
        self.assertIsNone(receiver_mac('CSI_DATA,1,1a:00:00:00:00:00,-55', RX1_MAC))
        with self.assertRaisesRegex(OSError, 'mismatch'):
            receiver_mac('wifi:mode : sta (30:76:f5:94:40:f8)', RX1_MAC)

    def test_open_sets_inactive_lines_before_open_and_never_writes(self):
        port = Mock()
        def opened():
            self.assertIs(port.dtr, False)
            self.assertIs(port.rts, False)
            self.assertEqual(port.port, 'fake-port')
        port.open.side_effect = opened
        factory = Mock(return_value=port)
        done = Mock()
        done.is_set.return_value = False
        self.assertIs(open_no_reset(factory, 'fake-port', done, Mock()), port)
        factory.assert_called_once_with(port=None, baudrate=115200, timeout=.25)
        port.write.assert_not_called()
        port.open.assert_called_once()

    def test_bounded_startup_retries_and_close_failed_handle(self):
        port = Mock()
        port.open.side_effect = OSError('unplugged')
        done = Mock()
        done.is_set.return_value = done.wait.return_value = False
        attempt = Mock()
        with self.assertRaisesRegex(OSError, 'unplugged'):
            open_no_reset(Mock(return_value=port), 'fake', done, attempt)
        self.assertEqual(port.open.call_count, 3)
        self.assertEqual(port.close.call_count, 3)
        self.assertEqual(done.wait.call_count, 2)
        self.assertEqual(attempt.call_count, 3)

    def test_cancelled_start_does_not_open(self):
        factory, done = Mock(), Mock()
        done.is_set.return_value = True
        with self.assertRaises(OSError):
            open_no_reset(factory, 'fake', done, Mock())
        factory.assert_not_called()


if __name__ == '__main__':
    unittest.main()
