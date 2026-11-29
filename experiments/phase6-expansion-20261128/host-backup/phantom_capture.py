"""Guided first-day acquisition. Hardware is opened only by explicit startup flags."""
import argparse
from collections import deque
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import threading
import time

from phantom_fusion import Aligner, create_profile, load_profile
from phantom_hardware import HardwareTransport, template, validate_hardware
from phantom_health import HealthMonitor
from phantom_recording import (Recorder, encode, example_config, identifier, sha,
                               validate_metadata, validate_config, write_new)
from phantom_studio import handler
from phantom_protocol import first_day


class GuidedCapture:
    def __init__(self, root, config, mode, clock=time.monotonic_ns, predictor=None, protocol=None):
        if mode not in ("LIVE", "SIMULATION"):
            raise ValueError("Explicit acquisition mode required")
        validate_config(config)
        if protocol:
            if protocol.get("schema") != "phantom-first-day-v1" or not protocol.get("trials"):
                raise ValueError("Invalid prospective protocol")
            for trial in protocol["trials"]:
                validate_metadata(dict(trial, mode=mode, protocol="phantom-guided-v1"))
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.config, self.mode, self.clock, self.predictor = config, mode, clock, predictor
        self.lock = threading.RLock()
        self.health = HealthMonitor(config)
        self.buffers = {s["id"]: deque(maxlen=600) for s in config["sensors"]}
        self.raw_files = {s["id"]: (self.root/(s["id"]+".bin")).open("xb") for s in config["sensors"]} if mode == "LIVE" else {}
        self.raw_locks = {sid: threading.Lock() for sid in self.raw_files}
        self.events = (self.root/"run-events.jsonl").open("x")
        self.writer, self.pending, self.profile = None, None, None
        self.profile_file = None
        self.protocol, self.protocol_index = protocol, 0
        if protocol:
            write_new(self.root/"protocol.json", protocol)
        self.phase, self.deadline, self.capture_start = "IDLE", None, None
        self.completed, self.last_fault, self.closed = [], None, False
        self.last_inference_ns, self.last_decision = None, None
        write_new(self.root/"run.json", dict(schema="phantom-guided-run-v1", mode=mode, config=config))

    def event(self, kind, **payload):
        self.events.write(encode(dict(kind=kind, host_ns=self.clock(), **payload))+"\n")
        self.events.flush()

    def raw(self, sensor, chunk, host_ns):
        # All transport bytes retained, including preparation and malformed frames.
        with self.raw_locks[sensor]:
            self.raw_files[sensor].write(chunk)

    def receive(self, packet):
        with self.lock:
            if self.closed:
                raise ValueError("Run already closed")
            if not self.health.add(packet):
                self.fault(packet["sensor"], "Nonmonotonic accepted input", packet["host_ns"], True)
                return
            self.buffers[packet["sensor"]].append(packet)
            if self.writer and self.phase == "RECORDING":
                # Scheduler delay must not extend a label into preparation/next activity.
                if self.capture_start <= packet["host_ns"] < self.deadline:
                    if not self.writer.ingest(packet):
                        self.fault(packet["sensor"], "Recorder rejected capture packet", packet["host_ns"], True)

    def fault(self, sensor, reason, host_ns, fatal):
        with self.lock:
            self.health.fault(sensor, reason, fatal)
            self.event("sensor_fault", sensor=sensor, reason=reason, fatal=fatal, received_ns=host_ns)
            if fatal:
                self.last_fault = reason
                if self.writer:
                    self.writer.mark(sensor, "disconnected", host_ns, reason)
                if self.phase in ("PREPARING", "RECORDING"):
                    self.abort(reason)
            elif self.writer:
                self.writer.reject(reason, {"sensor": sensor, "host_ns": host_ns})

    def abort(self, reason):
        if self.writer:
            self.writer.file.close()  # No stop/manifest: incomplete is unmistakable.
            self.writer = None
        self.event("capture_aborted", reason=reason, recording=self.pending["recording"] if self.pending else None)
        if self.pending and self.pending["activity"] == "MOVING_FURNITURE":
            self.profile, self.profile_file = None, None
            self.last_inference_ns, self.last_decision = None, None
        self.phase, self.deadline = "ABORTED", None

    def start(self, metadata):
        with self.lock:
            if self.phase in ("PREPARING", "RECORDING"):
                raise ValueError("Capture already active")
            meta = json.loads(encode(metadata))
            meta.update(mode=self.mode, protocol="phantom-guided-v1")
            validate_metadata(meta)
            if meta["session"] in ("S04", "S05", "S06"):
                raise ValueError("Use new six-stream development sessions, not protected calibration/final IDs")
            if meta["empty_reference"] and meta["duration_s"] < 30:
                raise ValueError("First-day references require at least 30 s")
            if self.last_fault or not all(s["valid"] for s in self.health.state(self.clock()).values()):
                raise ValueError("All six streams must be healthy; fatal faults require a new acquisition run")
            if (self.root/meta["recording"]).exists():
                raise FileExistsError("Recording name exists")
            if self.profile_file and not meta["empty_reference"]:
                meta.update(reference_profile=str(self.profile_file.resolve()),
                            reference_profile_sha256=sha(self.profile_file))
            # Construct exclusive directory at scheduling, preserving cancellations as incomplete.
            self.writer = Recorder(self.root/meta["recording"], self.config, meta)
            self.pending = meta
            self.last_inference_ns, self.last_decision = None, None
            self.phase, self.deadline = "PREPARING", self.clock()+round(meta["prep_s"]*1e9)
            self.event("preparation_started", metadata=meta, until_ns=self.deadline)

    def tick(self):
        with self.lock:
            now = self.clock()
            if self.phase in ("PREPARING", "RECORDING"):
                bad = [sid for sid, state in self.health.state(now).items() if not state["valid"]]
                if bad:
                    self.abort("Acquisition quality failed: "+", ".join(bad))
                    return
            if self.phase == "PREPARING" and now >= self.deadline:
                self.phase = "RECORDING"
                self.capture_start = now
                self.deadline = now+round(self.pending["duration_s"]*1e9)
                self.writer.begin_capture(now, self.deadline)
                self.event("capture_started", recording=self.pending["recording"],
                           start_ns=now, end_ns=self.deadline)
            elif self.phase == "RECORDING" and now >= self.deadline:
                self.finish()

    def finish(self):
        if not self.writer:
            raise ValueError("No active recorder")
        if self.clock() < self.deadline:
            raise ValueError("Duration not reached; cancel preserves incomplete data")
        manifest = self.writer.close()
        folder = self.writer.folder
        complete = dict(recording=self.pending["recording"], path=str(folder.resolve()),
                        start_ns=self.capture_start, end_ns=self.deadline,
                        duration_s=self.pending["duration_s"], manifest_sha256=sha(folder/"manifest.json"),
                        mode=self.mode, protocol="phantom-guided-v1")
        write_new(folder/"capture.json", complete)
        self.completed.append(complete)
        self.event("capture_completed", **complete)
        self.writer = None
        self.phase, self.deadline = "COMPLETE", None
        if self.pending.get("protocol_index") == self.protocol_index:
            self.protocol_index += 1
        if self.pending["activity"] == "MOVING_FURNITURE":
            self.profile, self.profile_file = None, None
            self.last_inference_ns, self.last_decision = None, None
            self.event("reference_invalidated", reason="Furniture movement may change room geometry; explicit new reference required")
        return manifest

    def state(self):
        with self.lock:
            now = self.clock()
            health = self.health.state(now)
            decision = dict(label="UNKNOWN", confidence=None, probabilities=None,
                            reason=("Approved room reference and recording metadata required"
                                    if self.predictor else "No approved model loaded"), sensor_contributions=None)
            if self.predictor and self.profile and self.pending and (
                    self.last_inference_ns is None or now-self.last_inference_ns >= 1e9):
                decision = self.predictor.infer(self.config, self.pending, self.profile, self.buffers, now, health)
                self.last_inference_ns, self.last_decision = now, decision
            elif self.predictor and self.last_decision and self.profile and self.pending:
                decision = self.last_decision
            if not all(h["valid"] for h in health.values()):
                decision = dict(label="UNKNOWN", confidence=None, probabilities=None,
                                reason="Acquisition health failed", sensor_contributions=None)
            return dict(mode=self.mode, phase=self.phase, recording=self.pending,
                next_trial=(self.protocol["trials"][self.protocol_index]
                            if self.protocol and self.protocol_index < len(self.protocol["trials"]) else None),
                remaining_s=max(0, (self.deadline-now)/1e9) if self.deadline else None,
                sensors=health, completed=self.completed, decision=decision, fatal_fault=self.last_fault,
                profile=self.profile["source"] if self.profile else None, physical_sync_verified=False,
                guidance={"IDLE": "Verify health, label and participants, then schedule.",
                          "PREPARING": "Move to the planned state; reference means everyone out.",
                          "RECORDING": "Maintain the declared activity until COMPLETE.",
                          "COMPLETE": "Capture sealed. Review before scheduling another.",
                          "ABORTED": "Incomplete preserved. Resolve faults; never resume into this directory."}[self.phase])

    def action(self, action, body):
        with self.lock:
            if action == "start":
                self.start(body["metadata"])
            elif action == "next":
                if not self.protocol or self.protocol_index >= len(self.protocol["trials"]):
                    raise ValueError("No next protocol trial")
                trial = dict(self.protocol["trials"][self.protocol_index], protocol_index=self.protocol_index)
                if not trial["empty_reference"] and self.profile is None:
                    raise ValueError("Explicitly approve the completed reference before continuing")
                base = trial["recording"]
                attempt = 1
                while (self.root/trial["recording"]).exists():
                    attempt += 1
                    trial["recording"] = f"{base}-A{attempt:02}"
                self.start(trial)
            elif action == "cancel":
                if self.phase not in ("PREPARING", "RECORDING"):
                    raise ValueError("No capture to cancel")
                self.abort(body.get("reason", "operator cancelled"))
            elif action == "reference":
                if self.phase != "COMPLETE" or not self.pending["empty_reference"]:
                    raise ValueError("Select the just-completed explicit EMPTY reference")
                name = identifier(body["name"])
                path = self.root/(name+"-profile.json")
                create_profile(self.root/self.pending["recording"], path, body["operator"])
                self.profile = load_profile(path)
                self.profile_file = path
                self.last_decision, self.last_inference_ns = None, None
                self.event("reference_approved", profile=str(path), sha256=sha(path))
            else:
                raise ValueError("Unknown guided action")
            return self.state()

    def close(self):
        with self.lock:
            if self.closed:
                return
            if self.phase in ("PREPARING", "RECORDING"):
                self.abort("Run stopped before capture completed")
            self.closed = True
            for f in self.raw_files.values():
                f.close()
            self.events.close()
            write_new(self.root/"run-manifest.json", dict(mode=self.mode,
                files={p.name: sha(p) for p in self.root.iterdir() if p.is_file()},
                captures=self.completed, fatal_fault=self.last_fault))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("template")
    t.add_argument("output", type=Path)
    schedule = sub.add_parser("protocol")
    schedule.add_argument("output", type=Path)
    schedule.add_argument("--session", default="D1-S01")
    schedule.add_argument("--room", default="ROOM01")
    schedule.add_argument("--participants", nargs="+", default=["P01", "P02"])
    schedule.add_argument("--operator", default="OP01")
    schedule.add_argument("--cohort", default="fixed-scale-shift0")
    schedule.add_argument("--duration", type=float, default=34)
    schedule.add_argument("--prep", type=float, default=15)
    v = sub.add_parser("preflight")
    v.add_argument("config", type=Path)
    r = sub.add_parser("serve")
    r.add_argument("output", type=Path)
    r.add_argument("--config", type=Path)
    r.add_argument("--simulate", action="store_true")
    r.add_argument("--allow-hardware-open", action="store_true")
    r.add_argument("--port", type=int, default=8772)
    r.add_argument("--research-checkpoint", type=Path)
    r.add_argument("--protocol", type=Path)
    args = p.parse_args()
    if args.command == "template":
        write_new(args.output, template())
        return
    if args.command == "protocol":
        plan = first_day(args.session, args.room, args.participants, args.operator, args.cohort, args.duration, args.prep)
        for trial in plan["trials"]:
            validate_metadata(dict(trial, mode="LIVE", protocol="phantom-guided-v1"))
        write_new(args.output, plan)
        return
    if args.command == "preflight":
        config = validate_hardware(json.loads(args.config.read_text()))
        print(encode(dict(config_valid=True, ports_opened=0,
              timing_unverified=[s["id"] for s in config["sensors"] if not s.get("timing_verified")])))
        return
    if args.simulate and args.allow_hardware_open:
        p.error("Simulation and hardware opening are mutually exclusive")
    if not args.simulate and (not args.config or not args.allow_hardware_open):
        p.error("LIVE requires --config and --allow-hardware-open; no ports opened")
    config = example_config() if args.simulate else validate_hardware(json.loads(args.config.read_text()))
    predictor = None
    if args.research_checkpoint:
        if not args.simulate:
            p.error("Research checkpoint use is SIMULATION only; live model deployment requires separate approval")
        from phantom_research import ResearchPredictor
        predictor = ResearchPredictor(args.research_checkpoint, trusted=True)
    protocol = json.loads(args.protocol.read_text()) if args.protocol else None
    guide = GuidedCapture(args.output, config, "SIMULATION" if args.simulate else "LIVE", predictor=predictor, protocol=protocol)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port),
                   handler(guide, secrets.token_hex(24), Path(__file__).with_name("phantom_capture.html")))
    except OSError:
        guide.close()
        raise
    done = threading.Event()
    transport = None
    def schedule():
        step, base = 0, time.monotonic()
        try:
            while not done.wait(.05):
                if args.simulate and time.monotonic() >= base+step/5:
                    from phantom_fixture import packets
                    activity = guide.pending["activity"] if guide.pending and guide.phase == "RECORDING" else "EMPTY"
                    # Fixture semantics only, not a physical model of furniture/multiple people.
                    activity = {"MULTIPLE_PEOPLE": "TWO_PEOPLE", "MOVING_FURNITURE": "WALKING"}.get(activity, activity)
                    for packet in packets(config, base+step/5, .2, activity, seed=1729+step):
                        packet["sequence"] = step
                        packet["device_us"] = (step+1)*200000
                        guide.receive(packet)
                    step += 1
                guide.tick()
        except Exception as exc:
            with guide.lock:
                guide.last_fault = str(exc)
                if guide.writer:
                    guide.abort(str(exc))
    worker = threading.Thread(target=schedule, daemon=True)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if not args.simulate:
            transport = HardwareTransport(config, guide.receive, guide.fault, guide.raw)
            transport.start(allow_hardware_open=True)
        worker.start()
        print(f"Guided {guide.mode} capture http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        done.set()
        if transport:
            transport.stop()
        if worker.is_alive():
            worker.join(timeout=3)
        server.server_close()
        guide.close()


if __name__ == "__main__":
    main()
