"""Versioned, append-only six-stream recordings. No serial ports are opened here.

canonical-json-v1 is an integration boundary, NOT an identified radar protocol.
All streams must be timestamped by the same monotonic host clock at receipt.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import threading

SCHEMA = "phantom-six-stream-v1"
ACTIVITIES = ("EMPTY", "STANDING", "WALKING", "TWO_PEOPLE", "MULTIPLE_PEOPLE", "MOVING_FURNITURE", "UNLABELED")
ZERO = "0" * 64


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    with Path(path).open("x") as f:
        f.write(encode(value) + "\n")
        f.flush()
        import os
        os.fsync(f.fileno())


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("Invalid identifier")
    return value


def number(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError("Invalid finite numeric value")
    return value


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid integer value")
    return value


def label(activity, count):
    if activity not in ACTIVITIES or (count is not None and (type(count) is not int or not 0 <= count <= 20)):
        raise ValueError("Invalid activity/count")
    expected = {"EMPTY": 0, "STANDING": 1, "WALKING": 1}
    if activity in expected and count != expected[activity]:
        raise ValueError("Activity/count conflict")
    if activity == "TWO_PEOPLE" and count != 2:
        raise ValueError("TWO_PEOPLE requires count 2")
    if activity == "MULTIPLE_PEOPLE" and (count is None or count < 2):
        raise ValueError("MULTIPLE_PEOPLE requires an explicit count >=2")
    if activity == "MOVING_FURNITURE" and count is None:
        raise ValueError("Furniture control requires an explicit human count")


def validate_config(config):
    if not isinstance(config, dict) or config.get("schema") != SCHEMA:
        raise ValueError("Unsupported configuration")
    identifier(config["clock_domain"])
    sensors = config["sensors"]
    if len(sensors) != 6 or Counter(s["kind"] for s in sensors) != {"csi": 3, "mmwave": 3}:
        raise ValueError("Configure exactly three CSI and three mmWave slots")
    ids, identities = set(), set()
    for s in sensors:
        identifier(s["id"])
        if not isinstance(s["identity"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", s["identity"]):
            raise ValueError("Invalid stable sensor identity")
        if s["id"] in ids or s["identity"] in identities:
            raise ValueError("Duplicate sensor ID/identity")
        ids.add(s["id"])
        identities.add(s["identity"])
        if s["adapter"] != "canonical-json-v1" or not 0 < number(s["rate_hz"]) <= 1000:
            raise ValueError("Unsupported adapter/rate")
        if not 0 <= number(s["timing_uncertainty_s"]) <= 1:
            raise ValueError("Invalid receipt-time uncertainty")
    return config


def validate_metadata(meta):
    for field in ("session", "room", "recording", "cohort", "operator"):
        identifier(meta[field])
    label(meta["activity"], meta["count"])
    if meta["mode"] not in ("LIVE", "SIMULATION") or type(meta["empty_reference"]) is not bool:
        raise ValueError("Invalid acquisition mode/reference declaration")
    if meta["empty_reference"] and meta["activity"] != "EMPTY":
        raise ValueError("An explicit reference must be labeled EMPTY")
    if not isinstance(meta["notes"], str) or len(meta["notes"]) > 4096:
        raise ValueError("Invalid notes")
    guard = meta.get("guard_s", 2. if meta["mode"] == "LIVE" else 0.)
    if not 0 <= number(guard) <= 30:
        raise ValueError("Invalid label guard")
    if "participants" in meta:
        people = meta["participants"]
        if not isinstance(people, list) or len(people) != len(set(people)):
            raise ValueError("Unique participant IDs required")
        for person in people:
            identifier(person)
        if meta["count"] is not None and len(people) != meta["count"]:
            raise ValueError("Participant IDs must match human count, not radar targets")
    if "protocol" in meta:
        if meta["protocol"] != "phantom-guided-v1":
            raise ValueError("Unsupported guided protocol")
        if meta["activity"] == "UNLABELED" or "participants" not in meta:
            raise ValueError("Guided captures require explicit labels and participants")
        if not 4 <= number(meta["duration_s"]) <= 3600 or not 0 <= number(meta["prep_s"]) <= 300:
            raise ValueError("Invalid guided duration/preparation")
        if meta["duration_s"] < guard*2+4:
            raise ValueError("Duration must include guards and at least one 4 s window")
        identifier(meta["scenario"])
    return meta


def validate_packet(packet, config):
    if not isinstance(packet, dict):
        raise ValueError("Packet must be an object")
    sensors = {s["id"]: s for s in config["sensors"]}
    s = sensors.get(packet["sensor"])
    if s is None or packet["identity"] != s["identity"]:
        raise ValueError("Unknown sensor or identity mismatch")
    integer(packet["sequence"])
    integer(packet["host_ns"], 1)
    if packet["clock_domain"] != config["clock_domain"]:
        raise ValueError("Mixed monotonic clock domains")
    if packet.get("device_us") is not None:
        integer(packet["device_us"])
    v = packet["values"]
    if s["kind"] == "csi":
        if len(v["spectrum"]) != 56:
            raise ValueError("CSI requires 56 amplitudes")
        for x in v["spectrum"]:
            number(x)
        if not 1 <= integer(v["channel"], 1) <= 14:
            raise ValueError("Invalid channel")
        number(v["rssi"], -200)
    else:
        if type(v["presence"]) is not bool:
            raise ValueError("Radar presence must be a boolean, not ground truth")
        number(v["motion"])
        number(v["distance_m"])
    # Enforce JSON serializability and prohibit NaN even in extra fields.
    encode(packet)
    return s


def append_entry(f, index, previous, kind, payload):
    body = dict(index=index, previous=previous, kind=kind, payload=payload)
    digest = hashlib.sha256(encode(body).encode()).hexdigest()
    f.write(encode(dict(body, sha256=digest)) + "\n")
    f.flush()
    import os
    os.fsync(f.fileno())
    return digest


def read_chain(path):
    previous = ZERO
    entries = []
    with Path(path).open() as f:
        for index, line in enumerate(f):
            if not line.endswith("\n"):
                raise ValueError("Truncated journal; preserve it, do not silently repair")
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError("Journal entry is not an object")
                digest = entry.pop("sha256")
                if (entry["index"] != index or entry["previous"] != previous
                        or hashlib.sha256(encode(entry).encode()).hexdigest() != digest):
                    raise ValueError("Journal hash/index mismatch")
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError("Corrupt journal") from exc
            entries.append(dict(entry, sha256=digest))
            previous = digest
    return entries


class Recorder:
    """Single owner, thread-safe writer; rejects never mutate the accepted stream."""

    def __init__(self, folder, config, metadata):
        self.config = json.loads(encode(validate_config(config)))
        self.metadata = json.loads(encode(validate_metadata(metadata)))
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        write_new(self.folder / "session.json", dict(schema=SCHEMA, config=self.config, metadata=self.metadata))
        self.file = (self.folder / "events.jsonl").open("x")
        self.lock = threading.RLock()
        self.index, self.previous = 0, ZERO
        self.last, self.accepted, self.rejected, self.gaps = {}, Counter(), Counter(), Counter()
        self.failed = set()
        self.capture_bounds = None
        self.closed = False
        self._event("start", {"session_sha256": sha(self.folder / "session.json")})

    def _event(self, kind, payload):
        if self.closed:
            raise ValueError("Recording already closed")
        self.previous = append_entry(self.file, self.index, self.previous, kind, payload)
        self.index += 1

    def ingest(self, packet):
        with self.lock:
            if self.closed:
                raise ValueError("Recording already closed")
            try:
                validate_packet(packet, self.config)
                if self.metadata.get("protocol") and (self.capture_bounds is None or not
                        self.capture_bounds["start_ns"] <= packet["host_ns"] < self.capture_bounds["end_ns"]):
                    raise ValueError("Packet outside declared capture bounds")
                if packet["sensor"] in self.failed:
                    raise ValueError("Sensor reset latched: start an explicit new recording")
                prior = self.last.get(packet["sensor"])
                if prior and (packet["sequence"] < prior["sequence"] or
                        (packet.get("device_us") is not None and prior.get("device_us") is not None
                         and packet["device_us"] < prior["device_us"])):
                    self.failed.add(packet["sensor"])
                    raise ValueError("Sensor reset latched: start an explicit new recording")
                if prior and (packet["host_ns"] <= prior["host_ns"] or packet["sequence"] <= prior["sequence"]):
                    raise ValueError("Duplicate/reversed timestamp or sequence")
                if prior and packet.get("device_us") is not None and prior.get("device_us") is not None:
                    if packet["device_us"] <= prior["device_us"]:
                        raise ValueError("Device clock reset: start an explicit new recording")
                # Serialize/copy before accepting so caller mutation cannot change state.
                packet = json.loads(encode(packet))
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self.reject(str(exc), packet)
                return False
            sensor = packet["sensor"]
            if prior:
                self.gaps[sensor] += packet["sequence"] - prior["sequence"] - 1
            self._event("packet", packet)
            self.accepted[sensor] += 1
            self.last[sensor] = packet
            return True

    def reject(self, reason, packet):
        with self.lock:
            if self.closed:
                raise ValueError("Recording already closed")
            self._event("reject", {"reason": reason, "input": repr(packet)[:16384]})
            self.rejected[reason] += 1

    def begin_capture(self, start_ns, end_ns):
        with self.lock:
            integer(start_ns, 1)
            integer(end_ns, start_ns+1)
            if self.capture_bounds is not None or self.accepted:
                raise ValueError("Capture bounds cannot change after recording begins")
            if self.metadata.get("protocol") and end_ns-start_ns != round(self.metadata["duration_s"]*1e9):
                raise ValueError("Capture duration differs from schedule")
            self.capture_bounds = dict(start_ns=start_ns, end_ns=end_ns)
            self._event("capture_bounds", self.capture_bounds)

    def mark(self, sensor, state, host_ns, reason="operator"):
        with self.lock:
            if sensor not in {s["id"] for s in self.config["sensors"]} or state not in ("connected", "disconnected"):
                raise ValueError("Invalid connection event")
            integer(host_ns, 1)
            if not isinstance(reason, str) or len(reason) > 1024:
                raise ValueError("Invalid connection reason")
            self._event("connection", dict(sensor=sensor, state=state, host_ns=host_ns, reason=reason))

    def close(self):
        with self.lock:
            self._event("stop", {})
            self.file.close()
            self.closed = True
            manifest = dict(schema=SCHEMA, complete=True, accepted=dict(self.accepted),
                            rejected=dict(self.rejected), counter_gaps=dict(self.gaps),
                            missing_sensors=sorted({s["id"] for s in self.config["sensors"]} - set(self.accepted)),
                            events=self.index, chain_head=self.previous,
                            files={name: sha(self.folder / name) for name in ("session.json", "events.jsonl")})
            if self.capture_bounds is not None:
                manifest["capture_bounds"] = self.capture_bounds
            write_new(self.folder / "manifest.json", manifest)
            return manifest


def inspect_recording(folder, require_complete=True):
    """Recompute integrity and semantics, not just trust a manifest's counters."""
    folder = Path(folder)
    document = json.loads((folder / "session.json").read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError("Unsupported recording schema")
    config = validate_config(document["config"])
    validate_metadata(document["metadata"])
    entries = read_chain(folder / "events.jsonl")
    if not entries or entries[0]["kind"] != "start" or entries[0]["payload"]["session_sha256"] != sha(folder / "session.json"):
        raise ValueError("Missing start or changed metadata/configuration")
    packets, last, accepted, gaps, rejects = [], {}, Counter(), Counter(), Counter()
    bounds = None
    for i, entry in enumerate(entries[1:], 1):
        kind, p = entry["kind"], entry["payload"]
        if kind == "packet":
            validate_packet(p, config)
            if document["metadata"].get("protocol") and (bounds is None or not bounds["start_ns"] <= p["host_ns"] < bounds["end_ns"]):
                raise ValueError("Accepted packet outside capture bounds")
            prev = last.get(p["sensor"])
            if prev:
                if p["host_ns"] <= prev["host_ns"] or p["sequence"] <= prev["sequence"]:
                    raise ValueError("Nonmonotonic accepted stream")
                if p.get("device_us") is not None and prev.get("device_us") is not None and p["device_us"] <= prev["device_us"]:
                    raise ValueError("Accepted device clock reset")
                gaps[p["sensor"]] += p["sequence"] - prev["sequence"] - 1
            last[p["sensor"]] = p
            accepted[p["sensor"]] += 1
            packets.append(p)
        elif kind == "reject":
            rejects[p["reason"]] += 1
        elif kind == "capture_bounds":
            if bounds is not None or packets:
                raise ValueError("Capture bounds changed")
            integer(p["start_ns"], 1)
            integer(p["end_ns"], p["start_ns"]+1)
            if document["metadata"].get("protocol") and p["end_ns"]-p["start_ns"] != round(document["metadata"]["duration_s"]*1e9):
                raise ValueError("Capture duration mismatch")
            bounds = p
        elif kind == "stop":
            if i != len(entries) - 1:
                raise ValueError("Data after recording stop")
        elif kind == "connection":
            if p["sensor"] not in {s["id"] for s in config["sensors"]} or p["state"] not in ("connected", "disconnected"):
                raise ValueError("Invalid recorded connection event")
            integer(p["host_ns"], 1)
        else:
            raise ValueError("Unknown journal event")
    complete = entries[-1]["kind"] == "stop" and (folder / "manifest.json").exists()
    if require_complete and not complete:
        raise ValueError("Incomplete recording, review only; excluded from training/export")
    if (folder / "manifest.json").exists():
        manifest = json.loads((folder / "manifest.json").read_text())
        expected = dict(schema=SCHEMA, complete=True, accepted=dict(accepted), rejected=dict(rejects),
                        counter_gaps=dict(gaps), events=len(entries), chain_head=entries[-1]["sha256"],
                        missing_sensors=sorted({s["id"] for s in config["sensors"]} - set(accepted)),
                        files={name: sha(folder / name) for name in ("session.json", "events.jsonl")})
        if bounds is not None:
            expected["capture_bounds"] = bounds
        if document["metadata"].get("protocol") and bounds is None:
            raise ValueError("Guided capture never started")
        if not complete or manifest != expected:
            raise ValueError("Manifest content/integrity mismatch")
    return dict(document=document, entries=entries, packets=packets, complete=complete,
                accepted=dict(accepted), rejected=dict(rejects), gaps=dict(gaps), capture_bounds=bounds)


def review_entries(folder):
    path = Path(folder) / "review.jsonl"
    entries = read_chain(path) if path.exists() else []
    if entries:
        metadata = json.loads((Path(folder)/"session.json").read_text())["metadata"]
        before = {k: metadata[k] for k in ("activity", "count")}
        manifest_hash = sha(Path(folder)/"manifest.json")
        for entry in entries:
            p = entry["payload"]
            if (entry["kind"] != "label_correction" or p["before"] != before
                    or p["original_manifest_sha256"] != manifest_hash):
                raise ValueError("Review refers to different original data or label history")
            label(p["after"]["activity"], p["after"]["count"])
            identifier(p["operator"])
            if not isinstance(p["reason"], str) or not p["reason"].strip():
                raise ValueError("Missing review reason")
            before = p["after"]
    return entries


def correct_label(folder, activity, count, operator, reason, expected_head=ZERO):
    """Optimistic concurrency + file lock, immutable original labels."""
    label(activity, count)
    identifier(operator)
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1024:
        raise ValueError("A bounded correction reason is required")
    original = inspect_recording(folder)
    original_meta = original["document"]["metadata"]
    # Corrections must be able to invalidate an incorrectly declared EMPTY
    # reference. Its original declaration is preserved, not silently rewritten.
    if not original_meta["empty_reference"]:
        validate_metadata(dict(original_meta, activity=activity, count=count))
    with (Path(folder)/"session.json").open() as guard, (Path(folder) / "review.jsonl").open("a+") as f:
        fcntl.flock(guard, fcntl.LOCK_EX)
        fcntl.flock(f, fcntl.LOCK_EX)
        entries = review_entries(folder)
        head = entries[-1]["sha256"] if entries else ZERO
        if head != expected_head:
            raise ValueError("Review changed; reload before correcting")
        before = entries[-1]["payload"]["after"] if entries else {
            k: original["document"]["metadata"][k] for k in ("activity", "count")}
        return append_entry(f, len(entries), head, "label_correction", dict(
            before=before, after=dict(activity=activity, count=count), operator=operator, reason=reason,
            original_manifest_sha256=sha(Path(folder) / "manifest.json")))


def export_recording(folder, destination):
    import shutil
    source = Path(folder)
    data = inspect_recording(source)
    # Lock the review journal during a consistent derivative snapshot.
    with (source/"session.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = review_entries(source)
        target = Path(destination)
        target.mkdir(parents=True, exist_ok=False)
        names = ["session.json", "events.jsonl", "manifest.json"]
        if entries:
            names.append("review.jsonl")
        for name in names:
            shutil.copyfile(source / name, target / name)
        meta = dict(data["document"]["metadata"])
        if entries:
            meta.update(entries[-1]["payload"]["after"])
        write_new(target / "export.json", dict(schema=SCHEMA, original=str(source.resolve()),
                  effective_metadata=meta, review_head=entries[-1]["sha256"] if entries else ZERO,
                  files={n: sha(target / n) for n in names}, deployable=False))
        return target


def example_config():
    return dict(schema=SCHEMA, clock_domain="single-host-monotonic",
                sensors=[dict(id=f"{kind}{i}", kind=kind, identity=f"fixture-{kind}{i}",
                              adapter="canonical-json-v1", rate_hz=5, timing_uncertainty_s=.04)
                         for kind in ("csi", "mmwave") for i in range(1, 4)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("ingest")
    p.add_argument("config", type=Path)
    p.add_argument("metadata", type=Path)
    p.add_argument("input", type=Path, help="canonical JSONL, not vendor binary")
    p.add_argument("output", type=Path)
    p = sub.add_parser("export")
    p.add_argument("folder", type=Path)
    p.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        data = inspect_recording(args.folder)
        print(encode({k: data[k] for k in ("complete", "accepted", "rejected", "gaps")}))
    elif args.command == "export":
        print(export_recording(args.folder, args.destination))
    else:
        recorder = Recorder(args.output, json.loads(args.config.read_text()), json.loads(args.metadata.read_text()))
        try:
            with args.input.open() as f:
                for line in f:
                    try:
                        packet = json.loads(line)
                    except json.JSONDecodeError:
                        packet = line
                    recorder.ingest(packet)
            print(encode(recorder.close()))
        finally:
            if not recorder.closed:
                recorder.file.close()  # Preserve incomplete evidence on an interrupted import.


if __name__ == "__main__":
    main()
