"""Software fixtures only, not physical response or accuracy evidence."""
from pathlib import Path
import random
import sys
import tempfile
import unittest

from phantom_commission import Commission, inspect_run
from phantom_pair import Pair, RX_MAC
from phantom_peripherals import PeripheralDecoder, Peripherals, _neumaier_sum
from test_phantom_phase6 import VENDOR

GOOD = b"PHANTOM_AUX_V1,10,1000000,0,0,-256,0,0,1234\n"


class PeripheralTests(unittest.TestCase):
    def test_esp_idf_crlf_and_lf_decode_identically(self):
        self.assertEqual(PeripheralDecoder().feed(GOOD),
                         PeripheralDecoder().feed(GOOD.replace(b"\n", b"\r\n")))
        with self.assertRaises(ValueError):
            PeripheralDecoder().feed(GOOD.replace(b"\n", b"\r\r\n"))

    def test_nominal_units_and_no_lux_or_voltage_invented(self):
        p = PeripheralDecoder().feed(GOOD)
        a, l = p["values"].values()
        self.assertEqual(a["raw_xyz"], [0, -256, 0])
        self.assertAlmostEqual(a["xyz_m_s2"][1], -256*.0039*9.80665)
        self.assertTrue(a["includes_gravity"])
        self.assertFalse(a["calibrated"])
        self.assertEqual(l["adc_raw"], 1234)
        self.assertIsNone(l["lux"])
        self.assertIsNone(l["voltage_v"])

    def test_magnitude_is_bit_identical_across_python_versions(self):
        # Raw triple and stored value from a real P7-S01 packet recorded under Python 3.14.
        p = PeripheralDecoder().feed(b"PHANTOM_AUX_V1,10,1000000,0,227,92,19,0,1234\n")
        self.assertEqual(repr(p["values"]["accelerometer1"]["magnitude_m_s2"]), "9.395898397068695")

    @unittest.skipUnless(sys.version_info >= (3, 12), "built-in sum is compensated only on 3.12+")
    def test_fallback_sum_matches_builtin_compensated_sum(self):
        rng = random.Random(7)
        for _ in range(20000):
            values = [rng.uniform(-1e3, 1e3)**rng.choice((1, 2)) for _ in range(rng.randint(1, 50))]
            self.assertEqual(_neumaier_sum(values), sum(values))

    def test_independent_sensor_errors_and_rails(self):
        p = PeripheralDecoder().feed(b"PHANTOM_AUX_V1,0,1,263,0,0,0,0,4095\n")
        self.assertIsNone(p["values"]["accelerometer1"])
        self.assertTrue(p["values"]["light1"]["at_adc_rail"])
        p = PeripheralDecoder().feed(b"PHANTOM_AUX_V1,0,1,0,-512,511,0,-1,0\n")
        self.assertTrue(p["values"]["accelerometer1"]["at_range_limit"])
        self.assertIsNone(p["values"]["light1"])

    def test_bounded_strict_decoder(self):
        for line in (GOOD[:-1], GOOD.replace(b"1234", b"4096"),
                     GOOD.replace(b"-256", b"-32769"), GOOD.replace(b"10,", b"-1,", 1),
                     GOOD.replace(b"1234", b"nan"), GOOD.replace(b"1234", b"1,2"),
                     GOOD.replace(b"1000000", b"1"*100), GOOD.replace(b"1234", b" 1")):
            with self.subTest(line=line), self.assertRaises(ValueError):
                PeripheralDecoder().feed(line)
        self.assertIsNone(PeripheralDecoder().feed(b"CSI_DATA,something\n"))

    def test_sequence_gaps_and_reset_are_explicit(self):
        d = PeripheralDecoder()
        d.feed(GOOD)
        d.feed(GOOD.replace(b"10,1000000", b"12,1200000"))
        self.assertEqual(d.gaps, 1)
        with self.assertRaises(OSError):
            d.feed(GOOD)
        with self.assertRaises(OSError):
            d.feed(GOOD.replace(b"10,1000000", b"13,1200000"))

    def test_disabled_waiting_fault_stale_disconnect_and_new_epoch(self):
        p = Peripherals(False)
        self.assertIsNone(p.feed(GOOD, 0, 1))
        self.assertEqual(p.state(True, 0)["light1"]["status"], "UNAVAILABLE")
        p = Peripherals(True)
        self.assertEqual(p.state(True, 0)["light1"]["status"], "WAITING")
        p.feed(GOOD, 1_000_000_000, 1)
        self.assertEqual(p.state(True, 1_500_000_000)["light1"]["status"], "AVAILABLE")
        for connected, now, expected in [(True, 2_000_000_001, "STALE"),
                                          (False, 1_000_000_000, "DISCONNECTED")]:
            s = p.state(connected, now)["light1"]
            self.assertEqual(s["status"], expected)
            self.assertIsNone(s["values"])
        p.feed(b"PHANTOM_AUX_FAULT,task_allocation\n", 1_500_000_000, 1)
        self.assertEqual(p.state(True, 1_500_000_000)["light1"]["status"], "FAULT")
        self.assertIsNone(p.state(True, 1_500_000_000)["light1"]["values"])
        p.reset()
        p.feed(GOOD, 3_000_000_000, 2)
        self.assertEqual(p.samples, 2)
        self.assertEqual(p.state(True, 3_000_000_000)["accelerometer1"]["frames"], 2)

    def test_accelerometer_failure_does_not_hide_light(self):
        p = Peripherals(True)
        p.feed(GOOD.replace(b",0,0,-256", b",263,0,-256"), 0, 1)
        s = p.state(True, 0)
        self.assertEqual(s["accelerometer1"]["status"], "FAULT")
        self.assertIsNone(s["accelerometer1"]["values"])
        self.assertEqual(s["light1"]["status"], "AVAILABLE")

    def test_pair_requires_explicit_wiring_confirmation(self):
        with tempfile.TemporaryDirectory() as d:
            old = Pair(Path(d)/"old", "/dev/one", "/dev/two")
            enabled = Pair(Path(d)/"new", "/dev/one", "/dev/two", peripherals_wired=True)
            try:
                self.assertEqual(old.state()["peripherals"]["light1"]["status"], "UNAVAILABLE")
                self.assertEqual(enabled.state()["peripherals"]["light1"]["status"], "DISCONNECTED")
                self.assertEqual(enabled.state()["unavailable"], {})
                self.assertFalse(enabled.streams["radar1"].peripherals.enabled)
                self.assertEqual(enabled.state()["prediction"], "UNKNOWN")
            finally:
                old.close()
                enabled.close()

    def test_mixed_serial_reader_raw_parity_and_independent_fault(self):
        class Port:
            def __init__(self, **kwargs):
                self.payload = (f"PHANTOM_BRIDGE_V1,{RX_MAC},read_only=1\n".encode()
                                +GOOD+b"PHANTOM_UART_V1,0,1000,"+VENDOR.hex().encode()+b"\n"
                                +b"PHANTOM_AUX_FAULT,task_allocation\n")
            def open(self):
                assert self.dtr is False and self.rts is False
            @property
            def in_waiting(self):
                return len(self.payload)
            def read(self, size):
                if not self.payload:
                    raise OSError("Fixture disconnect")
                data, self.payload = self.payload[:size], self.payload[size:]
                return data
            def close(self):
                pass
            def write(self, *_):
                raise AssertionError("No serial writes")
        with tempfile.TemporaryDirectory() as d:
            c = Commission(Path(d)/"run", "/dev/fake", Port, expected_mac=RX_MAC,
                           peripherals_enabled=True)
            c.connect()
            c.worker.join(3)
            self.assertEqual(c.frames, 1)
            self.assertEqual(c.peripherals.samples, 1)
            self.assertIn("task_allocation", c.peripherals.fault)
            c.close()
            self.assertEqual(inspect_run(c.root)["peripheral_samples"], 1)
            with (c.root/"serial.bin").open("ab") as f:
                f.write(b"tamper")
            with self.assertRaises(ValueError):
                inspect_run(c.root)


if __name__ == "__main__":
    unittest.main()
