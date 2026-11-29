"""Software-only tests of the Pi helpers: no udev, no serial ports, no hardware."""
from pathlib import Path
import tempfile
import unittest

import phantom_pi as P

TX = dict(ID_PATH="platform-xhci-hcd.0-usb-0:1:1.0", ID_VENDOR_ID="10c4", ID_MODEL_ID="ea60", ID_SERIAL_SHORT="0001")
RX = dict(ID_PATH="platform-xhci-hcd.1-usb-0:1:1.0", ID_VENDOR_ID="10c4", ID_MODEL_ID="ea60", ID_SERIAL_SHORT="0001")


class Clock:
    def __init__(self):
        self.t = 0.

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class PiTests(unittest.TestCase):
    def test_rules_key_on_physical_port_not_shared_serial(self):
        text = P.render_rules(TX, RX, "now")
        lines = [l for l in text.splitlines() if not l.startswith("#")]
        self.assertEqual(lines[0], 'SUBSYSTEM=="tty", ENV{ID_PATH}=="platform-xhci-hcd.0-usb-0:1:1.0", '
                                   'ENV{ID_VENDOR_ID}=="10c4", ENV{ID_MODEL_ID}=="ea60", SYMLINK+="phantom-tx"')
        self.assertIn('SYMLINK+="phantom-rx"', lines[1])
        self.assertNotIn("ID_SERIAL", "".join(lines))
        with self.assertRaises(ValueError):
            P.render_rules(TX, dict(TX), "now")

    def test_rule_rejects_missing_path_and_injection(self):
        with self.assertRaises(ValueError):
            P.rule(dict(ID_VENDOR_ID="10c4"), "phantom-tx")
        with self.assertRaises(ValueError):
            P.rule(dict(ID_PATH='x", RUN+="/bin/sh'), "phantom-tx")

    def test_wait_for_new_waits_for_udev_path_and_ignores_existing(self):
        clock = Clock()
        frames = iter([{"/dev/ttyUSB0": RX},
                       {"/dev/ttyUSB0": RX},
                       {"/dev/ttyUSB0": RX, "/dev/ttyUSB1": {}},
                       {"/dev/ttyUSB0": RX, "/dev/ttyUSB1": TX}])
        device, props = P.wait_for_new(lambda: next(frames), 10, 1, clock.sleep, clock)
        self.assertEqual((device, props), ("/dev/ttyUSB1", TX))

    def test_wait_for_new_detects_replug_and_refuses_two_at_once(self):
        clock = Clock()
        frames = iter([{"/dev/ttyUSB0": TX}, {}, {"/dev/ttyUSB0": TX}])
        self.assertEqual(P.wait_for_new(lambda: next(frames), 10, 1, clock.sleep, clock)[0], "/dev/ttyUSB0")
        frames = iter([{}, {"/dev/ttyUSB0": TX, "/dev/ttyUSB1": RX}])
        with self.assertRaises(RuntimeError):
            P.wait_for_new(lambda: next(frames), 10, 1, clock.sleep, clock)
        with self.assertRaises(TimeoutError):
            P.wait_for_new(lambda: {}, 3, 1, clock.sleep, clock)

    def test_pins_and_check_report_missing_devices_without_failing(self):
        pins = P.pins(P.HERE/"deploy"/"pi5"/"requirements-pi5.txt")
        self.assertEqual(pins["scikit-learn"], "1.8.0")
        self.assertNotIn("torch", pins)
        with tempfile.TemporaryDirectory() as d:
            rows = list(P.checks(model=Path(d)/"absent", data_dir=d,
                                 devices=(f"{d}/phantom-tx", f"{d}/phantom-rx")))
        levels = {item: level for level, item, _ in rows}
        self.assertEqual(levels[f"{d}/phantom-tx"], "WARN")
        self.assertEqual(levels["model"], "FAIL")
        self.assertIn(levels["data disk"], ("OK", "WARN"))

    def test_check_flags_both_names_on_one_device(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"ttyUSB0"
            target.touch()
            for name in ("phantom-tx", "phantom-rx"):
                (Path(d)/name).symlink_to(target)
            rows = list(P.checks(model=Path(d), devices=(f"{d}/phantom-tx", f"{d}/phantom-rx")))
        self.assertIn(("FAIL", "serial names"), [(l, i) for l, i, _ in rows])


if __name__ == "__main__":
    unittest.main()
