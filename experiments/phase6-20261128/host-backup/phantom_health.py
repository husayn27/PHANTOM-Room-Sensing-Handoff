"""Acquisition health independent of presence classification or calibration."""
from collections import deque
import statistics

from phantom_recording import validate_packet


class HealthMonitor:
    def __init__(self, config):
        self.config = config
        self.buffers = {s["id"]: deque(maxlen=600) for s in config["sensors"]}
        self.failures = {}
        self.rejected = {s["id"]: 0 for s in config["sensors"]}

    def add(self, packet):
        validate_packet(packet, self.config)
        data = self.buffers[packet["sensor"]]
        if data and (packet["host_ns"] <= data[-1]["host_ns"] or packet["sequence"] <= data[-1]["sequence"]
                     or (packet.get("device_us") is not None and data[-1].get("device_us") is not None
                         and packet["device_us"] <= data[-1]["device_us"])):
            self.failures[packet["sensor"]] = "nonmonotonic clock/counter"
            return False
        data.append(packet)
        return True

    def fault(self, sensor, reason, fatal):
        self.rejected[sensor] += 1
        if fatal:
            self.failures[sensor] = reason

    def state(self, now_ns):
        result = {}
        for s in self.config["sensors"]:
            past = [p for p in self.buffers[s["id"]] if p["host_ns"] <= now_ns]
            recent = [p for p in past if p["host_ns"] >= now_ns-5_000_000_000]
            age = (now_ns-past[-1]["host_ns"])/1e9 if past else None
            reasons, warnings = [], []
            if s["id"] in self.failures:
                reasons.append(self.failures[s["id"]])
            if age is None or age > 1:
                reasons.append("stale or missing measurements")
            expected = 5*s["rate_hz"]
            coverage = min(1., len(recent)/expected)
            if coverage < .75:
                reasons.append("arrival coverage below 75% over 5 s")
            gaps = sum(max(0, b["sequence"]-a["sequence"]-1) for a, b in zip(recent, recent[1:]))
            if gaps:
                warnings.append("sequence gaps")
            drift_ppm, jitter = None, None
            clocks = [p for p in past if p.get("device_us") is not None]
            if len(clocks) >= 20 and clocks[-1]["host_ns"]-clocks[0]["host_ns"] >= 4e9:
                x = [(p["device_us"]-clocks[0]["device_us"])/1e6 for p in clocks]
                y = [(p["host_ns"]-clocks[0]["host_ns"])/1e9 for p in clocks]
                mx, my = statistics.mean(x), statistics.mean(y)
                denominator = sum((v-mx)**2 for v in x)
                if denominator:
                    slope = sum((a-mx)*(b-my) for a, b in zip(x, y))/denominator
                    drift_ppm = (slope-1)*1e6
                    jitter = max(abs(b-(my+slope*(a-mx))) for a, b in zip(x, y))
                    if abs(drift_ppm) > 5000:
                        reasons.append("device/host clock slope differs by over 5000 ppm")
                    if jitter > .15:
                        reasons.append("device/host timing residual exceeds 150 ms")
            if s["kind"] == "mmwave":
                warnings.append("LD2450 has no sequence/device clock: true packet loss and device drift unobservable")
            if s.get("timing_verified") is False:
                warnings.append("transport/processing timing uncertainty is not physically verified")
            result[s["id"]] = dict(valid=not reasons, reasons=reasons, warnings=warnings,
                age_s=age, arrival_coverage=coverage, expected_frames=expected, frames=len(recent),
                counter_gaps=gaps if s["kind"] == "csi" else None,
                estimated_missing_frames=max(0., expected-len(recent)),
                device_host_drift_ppm=drift_ppm, timing_residual_s=jitter,
                rejected=self.rejected[s["id"]], connected=age is not None and age <= 1 and s["id"] not in self.failures)
        return result
