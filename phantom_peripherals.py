"""ADXL345/TEMT6000 commissioning telemetry, not classifier input or calibrated lux."""
from collections import deque
import math
import re
import sys

SENSORS = ("accelerometer1", "light1")


def _neumaier_sum(values):
    hi = lo = 0.
    for x in values:
        t = hi+x
        lo += (hi-t)+x if abs(hi) >= abs(x) else (x-t)+hi
        hi = t
    return hi+lo if lo and math.isfinite(lo) else hi


# Python 3.12 made sum() of floats Neumaier-compensated. Stored values are re-decoded and compared
# exactly, so 3.11 (Raspberry Pi OS Bookworm) must reproduce the 3.12+ result bit for bit.
float_sum = sum if sys.version_info >= (3, 12) else _neumaier_sum
PROFILE = dict(
    accelerometer1=dict(model="ADXL345", address=0x53, sda_gpio=21, scl_gpio=22,
                        full_resolution=True, range_g=2, odr_hz=25,
                        nominal_g_per_count=.0039, includes_gravity=True,
                        calibration="Nominal datasheet scale; no physical calibration"),
    light1=dict(model="TEMT6000", gpio=34, adc_unit=1, adc_channel=6,
                bits=12, attenuation_db=12, supply="3V3",
                calibration=None, lux_available=False,
                connection_detection="Not possible from ADC alone; operator-confirmed wiring"))


class PeripheralDecoder:
    def __init__(self):
        self.previous = None
        self.gaps = 0

    def feed(self, line):
        if not line.startswith(b"PHANTOM_AUX_V1,"):
            return None
        if len(line) > 192 or not line.endswith(b"\n"):
            raise ValueError("Invalid peripheral line length/termination")
        # ESP-IDF's UART console translates LF to CRLF on this board.
        body = line[:-2] if line.endswith(b"\r\n") else line[:-1]
        parts = body.split(b",")
        if len(parts) != 9 or any(not re.fullmatch(rb"-?[0-9]{1,20}", p) for p in parts[1:]):
            raise ValueError("Invalid peripheral fields")
        seq, us, ae, x, y, z, le, raw = map(int, parts[1:])
        if (not 0 <= seq < 2**63 or not 0 <= us < 2**63
                or any(not -1 <= e <= 65535 for e in (ae, le))
                or any(not -32768 <= v <= 32767 for v in (x, y, z))
                or not 0 <= raw <= 4095):
            raise ValueError("Peripheral field out of range")
        if self.previous is not None:
            if seq <= self.previous[0] or us <= self.previous[1]:
                raise OSError("Peripheral sequence/clock reset; explicit new segment required")
            self.gaps += seq-self.previous[0]-1
        self.previous = (seq, us)
        axes = [v*.0039*9.80665 for v in (x, y, z)]
        return dict(sequence=seq, device_us=us,
                    errors=dict(zip(SENSORS, (ae, le))),
                    values=dict(
                        accelerometer1=None if ae else dict(
                            raw_xyz=[x, y, z], xyz_m_s2=axes,
                            magnitude_m_s2=math.sqrt(float_sum(v*v for v in axes)),
                            includes_gravity=True, calibrated=False,
                            at_range_limit=any(v <= -512 or v >= 511 for v in (x, y, z))),
                        light1=None if le else dict(
                            adc_raw=raw, adc_max=4095, at_adc_rail=raw in (0, 4095),
                            voltage_v=None, lux=None, calibrated=False)))


class Peripherals:
    def __init__(self, enabled):
        self.enabled = enabled
        self.samples = self.gaps = 0
        self.frames = dict.fromkeys(SENSORS, 0)
        self.reset()

    def reset(self):
        self.decoder = PeripheralDecoder()
        self.last = None
        self.fault = None
        self.recent = deque(maxlen=600)

    def feed(self, line, host_ns, epoch):
        if not self.enabled:
            return None
        if line.startswith(b"PHANTOM_AUX_FAULT,"):
            self.fault = line.decode("ascii").strip()
            return None
        previous_gaps = self.decoder.gaps
        decoded = self.decoder.feed(line)
        if decoded is None:
            return None
        self.gaps += self.decoder.gaps-previous_gaps
        self.last = dict(decoded, host_ns=host_ns, epoch=epoch, raw_hex=line.hex(),
                         timing="Firmware acquisition-start and host receipt, not physical synchronization")
        self.samples += 1
        self.fault = None
        self.recent.append(host_ns)
        for sensor in SENSORS:
            if decoded["values"][sensor] is not None:
                self.frames[sensor] += 1
        return self.last

    def state(self, connected, now):
        age = (now-self.last["host_ns"])/1e9 if self.last else None
        recent = [t for t in self.recent if now-5_000_000_000 <= t <= now]
        rate = ((len(recent)-1)/((recent[-1]-recent[0])/1e9)
                if len(recent) > 1 and recent[-1] > recent[0] else None)
        result = {}
        for sensor in SENSORS:
            error = self.last["errors"][sensor] if self.last else None
            status = ("UNAVAILABLE" if not self.enabled else "DISCONNECTED" if not connected
                      else "FAULT" if self.fault else "WAITING" if age is None
                      else "STALE" if age > 1 else "FAULT" if error else "AVAILABLE")
            result[sensor] = dict(
                status=status, age_s=age, frames=self.frames[sensor],
                samples=self.samples, sequence_gaps=self.gaps, report_hz=rate,
                error=self.fault or (f"ESP error {error}" if error else None),
                values=self.last["values"][sensor] if status == "AVAILABLE" else None)
        return result
