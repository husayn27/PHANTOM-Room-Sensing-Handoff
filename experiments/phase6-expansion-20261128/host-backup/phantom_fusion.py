"""Causal receipt-time fusion and explicit, immutable room references.

Receipt timestamps align software streams, not RF/radar measurement instants.
Configured uncertainty must include transport and sensor processing latency.
"""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from phantom_recording import (encode, identifier, inspect_recording, number, sha,
                               review_entries, validate_config, validate_packet, write_new)

NORMALIZATION = "explicit-room-median-mad-v1"


def values(packet, kind):
    v = packet["values"]
    if kind == "csi":
        return 20 * np.log10(np.maximum(1., np.asarray(v["spectrum"], dtype=float)))
    return np.array([float(v["presence"]), v["motion"], v["distance_m"]])


def config_hash(config):
    return hashlib.sha256(encode(config).encode()).hexdigest()


def create_profile(recording, output, operator, parent=None):
    """Few-shot reference adaptation is a NEW explicit version, never a weight update."""
    identifier(operator)
    data = inspect_recording(recording)
    meta, config = dict(data["document"]["metadata"]), data["document"]["config"]
    reviews = review_entries(recording)
    if reviews:
        meta.update(reviews[-1]["payload"]["after"])
    if meta["activity"] != "EMPTY" or meta["count"] != 0 or not meta["empty_reference"]:
        raise ValueError("Requires an operator-declared EMPTY reference recording")
    if data["rejected"]:
        raise ValueError("Reference contains rejected telemetry")
    if any(e["kind"] == "connection" and e["payload"]["state"] == "disconnected" for e in data["entries"]):
        raise ValueError("Reference contains a disconnect")
    if parent is not None:
        old = load_profile(parent)
        if any(old[k] != meta[k] for k in ("room", "cohort", "mode")) or old["config_sha256"] != config_hash(config):
            raise ValueError("Cannot adapt a different room/cohort/mode/sensor configuration")
    sensors = {}
    for sensor in config["sensors"]:
        packets = [p for p in data["packets"] if p["sensor"] == sensor["id"]]
        if not packets or packets[-1]["host_ns"] - packets[0]["host_ns"] < 10e9:
            raise ValueError("Each reference stream needs at least 10 seconds")
        times = np.array([p["host_ns"] / 1e9 for p in packets])
        if len(packets) < .8 * (times[-1] - times[0]) * sensor["rate_hz"] or np.max(np.diff(times)) > 1:
            raise ValueError("Reference has excessive missing telemetry")
        if sensor["kind"] == "csi" and len({p["values"]["channel"] for p in packets}) != 1:
            raise ValueError("Reference channel changed")
        if any(b["sequence"] != a["sequence"] + 1 for a, b in zip(packets, packets[1:])):
            raise ValueError("Reference counter gaps")
        matrix = np.stack([values(p, sensor["kind"]) for p in packets])
        center = np.median(matrix, axis=0)
        floor = .05 if sensor["kind"] == "csi" else .1
        scale = np.maximum(floor, 1.4826 * np.median(np.abs(matrix - center), axis=0))
        sensors[sensor["id"]] = dict(center=center.tolist(), scale=scale.tolist(),
            start_ns=packets[0]["host_ns"], end_ns=packets[-1]["host_ns"],
            channel=packets[0]["values"].get("channel"))
    profile = dict(schema=NORMALIZATION, room=meta["room"], cohort=meta["cohort"], mode=meta["mode"],
                   operator=operator, source=str(Path(recording).resolve()),
                   source_sha256=sha(Path(recording) / "manifest.json"), config_sha256=config_hash(config),
                   source_review_head=reviews[-1]["sha256"] if reviews else None,
                   clock_domain=config["clock_domain"], sensors=sensors,
                   parent_sha256=sha(parent) if parent else None, automatic_adaptation=False)
    write_new(output, profile)
    return profile


def load_profile(path):
    profile = json.loads(Path(path).read_text())
    if profile.get("schema") != NORMALIZATION or profile.get("automatic_adaptation") is not False:
        raise ValueError("Unsupported room profile")
    source = Path(profile["source"])
    # A manifest hash alone does not verify that its referenced raw files remain intact.
    inspect_recording(source)
    if sha(source/"manifest.json") != profile["source_sha256"]:
        raise ValueError("Reference manifest changed")
    reviews = review_entries(source)
    if (reviews[-1]["sha256"] if reviews else None) != profile.get("source_review_head"):
        raise ValueError("Reference labels reviewed since profile approval; approve a new profile explicitly")
    for stat in profile["sensors"].values():
        center, scale = np.asarray(stat["center"]), np.asarray(stat["scale"])
        if (center.ndim != 1 or center.shape != scale.shape or len(center) not in (3, 56)
                or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any()
                or not 0 < stat["start_ns"] < stat["end_ns"]):
            raise ValueError("Invalid room reference statistics")
    return profile


class Aligner:
    def __init__(self, config, metadata, profile=None, window_s=4., rate_hz=5.,
                 tolerance_s=.15, min_coverage=.75, max_age_s=1., max_buffer=600):
        validate_config(config)
        if (window_s not in (2., 4., 8., 12.) or rate_hz != 5.
                or not 0 < number(tolerance_s) <= .2 or not 0 < number(min_coverage) <= 1
                or not 0 < number(max_age_s) <= 5 or type(max_buffer) is not int
                or max_buffer < window_s * max(s["rate_hz"] for s in config["sensors"]) + 2):
            raise ValueError("Invalid/buffer-insufficient alignment configuration")
        self.config, self.metadata, self.profile = config, metadata, profile
        if profile and (profile["room"] != metadata["room"] or profile["cohort"] != metadata["cohort"]
                        or profile["mode"] != metadata["mode"]
                        or profile["config_sha256"] != config_hash(config)
                        or profile["clock_domain"] != config["clock_domain"]
                        or set(profile["sensors"]) != {s["id"] for s in config["sensors"]}):
            raise ValueError("Room/cohort/mode/config/clock reference mismatch")
        self.window, self.rate, self.tolerance = window_s, rate_hz, tolerance_s
        self.min_coverage, self.max_age = min_coverage, max_age_s
        self.buffers = {s["id"]: deque(maxlen=max_buffer) for s in config["sensors"]}
        self.connections = {s["id"]: deque(maxlen=max_buffer) for s in config["sensors"]}
        self.last = {}

    def add(self, packet):
        validate_packet(packet, self.config)
        old = self.last.get(packet["sensor"])
        if old and (packet["host_ns"] <= old["host_ns"] or packet["sequence"] <= old["sequence"]
                    or (packet.get("device_us") is not None and old.get("device_us") is not None
                        and packet["device_us"] <= old["device_us"])):
            raise ValueError("Nonmonotonic stream; explicitly restart recording/alignment")
        p = json.loads(encode(packet))
        self.buffers[p["sensor"]].append(p)
        self.last[p["sensor"]] = p

    def connection(self, event):
        if event["sensor"] not in self.connections or event["state"] not in ("connected", "disconnected"):
            raise ValueError("Invalid connection event")
        number(event["host_ns"], 1)
        events = self.connections[event["sensor"]]
        if events and event["host_ns"] < events[-1]["host_ns"]:
            raise ValueError("Reversed connection event")
        events.append(dict(event))

    def snapshot(self, end_ns):
        number(end_ns, 1)
        end = end_ns / 1e9
        start = end - self.window
        grid = start + (np.arange(round(self.window * self.rate)) + .5) / self.rate
        sequence, features, health = [], [], {}
        for s in self.config["sensors"]:
            sid = s["id"]
            packets = [p for p in self.buffers[sid] if start <= p["host_ns"] / 1e9 < end]
            width = 56 if s["kind"] == "csi" else 3
            matrix, mask = np.zeros((len(grid), width)), np.zeros(len(grid), dtype=bool)
            used, reasons = set(), []
            ref = self.profile["sensors"][sid] if self.profile else None
            if not ref:
                reasons.append("missing explicit room reference")
            elif ref["end_ns"] / 1e9 >= start:
                reasons.append("reference overlaps/follows window")
            if s["timing_uncertainty_s"] > self.tolerance:
                reasons.append("timing uncertainty exceeds alignment tolerance")
            connection = [e for e in self.connections[sid] if e["host_ns"] <= end_ns]
            if connection and connection[-1]["state"] == "disconnected":
                reasons.append("disconnected")
            for i, target in enumerate(grid):
                # A full trailing-window decision may use either side of a grid
                # center, but never a packet at/after the decision timestamp.
                candidates = [(abs(target-p["host_ns"]/1e9), j, p) for j, p in enumerate(packets)
                              if j not in used and abs(target-p["host_ns"]/1e9) <= self.tolerance]
                if not candidates:
                    continue
                _, j, p = min(candidates, key=lambda x: x[0])
                used.add(j)
                if ref and s["kind"] == "csi" and p["values"]["channel"] != ref["channel"]:
                    reasons.append("channel differs from reference")
                    continue
                if ref and not any("reference" in reason for reason in reasons):
                    matrix[i] = (values(p, s["kind"]) - ref["center"]) / ref["scale"]
                    mask[i] = True
            coverage = float(mask.mean())
            age = end - packets[-1]["host_ns"] / 1e9 if packets else None
            if coverage < self.min_coverage:
                reasons.append("insufficient aligned coverage")
            if age is None or age > self.max_age:
                reasons.append("stale or absent")
            gaps = sum(max(0, b["sequence"] - a["sequence"] - 1) for a, b in zip(packets, packets[1:]))
            times = [start] + [p["host_ns"]/1e9 for p in packets] + [end]
            max_gap = max(b-a for a, b in zip(times, times[1:]))
            if max_gap > self.max_age:
                reasons.append("stream gap exceeds freshness limit")
            drift = float(np.median(np.abs(matrix[mask]))) if mask.any() else None
            warnings = []
            if drift is not None and drift > 6:
                warnings.append("baseline-relative change; occupancy versus drift unresolved")
            if ref and end - ref["end_ns"] / 1e9 > 300:
                warnings.append("reference older than 300 s")
            health[sid] = dict(valid=not reasons, reasons=sorted(set(reasons)), warnings=warnings,
                               coverage=coverage, packets=len(packets), age_s=age, counter_gaps=gaps,
                               max_gap_s=max_gap,
                               uncertainty_s=s["timing_uncertainty_s"], baseline_abs_z=drift,
                               reference_age_s=end-ref["end_ns"]/1e9 if ref else None)
            valid = matrix[mask]
            features.extend(np.mean(valid, axis=0) if len(valid) else np.zeros(width))
            features.extend(np.std(valid, axis=0) if len(valid) else np.zeros(width))
            features.extend(valid[-1]-valid[0] if len(valid) else np.zeros(width))
            features.append(coverage)
            sequence.extend(matrix.T)
            sequence.append(mask.astype(float))
        return dict(end_ns=end_ns, valid=all(h["valid"] for h in health.values()),
                    health=health, features=np.asarray(features), tensor=np.asarray(sequence, dtype=np.float32),
                    grid=grid.tolist(), normalization=NORMALIZATION, automatic_adaptation=False,
                    alignment="causal-common-host-receipt-time", physical_sync_verified=False)


def decision_fusion(decisions, sensors, classes, now, weights=None, threshold=.7,
                    max_age_s=1., required=None, minimum=1):
    """Explicit required/quorum policy, weighted averaging, never evidence multiplication."""
    if (not sensors or len(set(sensors)) != len(sensors) or len(classes) < 2
            or len(set(classes)) != len(classes) or not 0 < number(threshold) <= 1
            or not 0 < number(max_age_s) or type(minimum) is not int or not 1 <= minimum <= len(sensors)):
        raise ValueError("Invalid decision fusion policy")
    number(now)
    required = set(sensors if required is None else required)
    weights = weights or {s: 1. for s in sensors}
    if not required <= set(sensors) or set(weights) != set(sensors) or any(number(v) <= 0 for v in weights.values()):
        raise ValueError("Invalid required sensors/weights")
    valid, missing = {}, []
    for sid in sensors:
        d = decisions.get(sid, {})
        try:
            p = np.asarray(d["probabilities"], dtype=float)
            number(d["t"])
            if (d["classes"] != list(classes) or d["quality_valid"] is not True
                    or not 0 <= now-d["t"] <= max_age_s or p.shape != (len(classes),)
                    or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1)):
                raise ValueError("Invalid sensor decision")
            valid[sid] = p
        except (ValueError, TypeError, KeyError):
            missing.append(sid)
    reasons = []
    probabilities = None
    chosen = "UNKNOWN"
    if required.intersection(missing) or len(valid) < minimum:
        reasons.append("required sensor missing or quorum not met")
    else:
        p = np.average(list(valid.values()), axis=0, weights=[weights[s] for s in valid])
        probabilities = p.tolist()
        if len({int(x.argmax()) for x in valid.values()}) > 1:
            reasons.append("sensors disagree")
        elif p.max() < threshold:
            reasons.append("below confidence threshold")
        else:
            chosen = classes[int(p.argmax())]
    return dict(label=chosen, probabilities=probabilities, reasons=reasons, missing=missing,
                coverage=len(valid)/len(sensors), calibrated=False, deployable=False)
