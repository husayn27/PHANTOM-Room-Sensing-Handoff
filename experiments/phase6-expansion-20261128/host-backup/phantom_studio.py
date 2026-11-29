"""Loopback-only recording studio. Canonical intake, simulation, replay, audited review.

No serial device is opened. LIVE denotes canonical external intake, not verified
vendor hardware support. All trained decisions remain UNKNOWN in this studio.
"""
import argparse
from collections import deque
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlparse

from phantom_fixture import packets
from phantom_fusion import Aligner, create_profile, load_profile
from phantom_recording import (Recorder, ZERO, correct_label, encode, export_recording,
    identifier, inspect_recording, review_entries, validate_config)


class Studio:
    def __init__(self, root, config):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = validate_config(config)
        self.lock = threading.RLock()
        self.recorder, self.selected, self.profile, self.position = None, None, None, None
        self.sim_step = 0
        self.sim_start = time.monotonic()
        self.active_packets = {s["id"]: deque(maxlen=600) for s in self.config["sensors"]}
        self.active_connections = {s["id"]: deque(maxlen=128) for s in self.config["sensors"]}
        self.first_ns = None
        self.cached_key, self.cached_data = None, None

    def accept(self, packet):
        if self.recorder.ingest(packet):
            self.active_packets[packet["sensor"]].append(json.loads(encode(packet)))
            if self.first_ns is None or packet["host_ns"] < self.first_ns:
                self.first_ns = packet["host_ns"]

    def selected_data(self):
        if self.recorder:
            return dict(document=dict(metadata=self.recorder.metadata, config=self.recorder.config),
                        packets=[p for buffer in self.active_packets.values() for p in buffer],
                        entries=[dict(kind="connection", payload=e)
                                 for buffer in self.active_connections.values() for e in buffer],
                        complete=False, accepted=dict(self.recorder.accepted),
                        rejected=dict(self.recorder.rejected), gaps=dict(self.recorder.gaps))
        paths = [self.selected/n for n in ("session.json", "events.jsonl", "manifest.json")]
        key = (str(self.selected), tuple((p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None for p in paths))
        if key != self.cached_key:
            self.cached_data = inspect_recording(self.selected, require_complete=False)
            self.cached_key = key
        return self.cached_data

    def folder(self, name):
        identifier(name)
        path = self.root/name
        if path.is_symlink() or path.resolve().parent != self.root:
            raise ValueError("Recording path outside studio")
        return path

    def recordings(self):
        return sorted(p.name for p in self.root.iterdir()
                      if p.is_dir() and not p.is_symlink() and (p/"session.json").is_file())

    def profiles(self):
        return sorted(p.name for p in self.root.glob("*-profile.json") if not p.is_symlink())

    def state(self):
        with self.lock:
            out = dict(mode="REPLAY", recording=None, recordings=self.recordings(), profiles=self.profiles(),
                       sensors=[], label="UNKNOWN", confidence=None, trained_model=None,
                       physical_sync_verified=False, automatic_adaptation=False, recording_active=bool(self.recorder),
                       limitation="Canonical intake only. Radar adapter/latency unverified. No deployed trained model.")
            if not self.selected:
                return out
            data = self.selected_data()
            meta, config = data["document"]["metadata"], data["document"]["config"]
            mode = meta["mode"] if self.recorder else "REPLAY"
            points = sorted(data["packets"], key=lambda p: p["host_ns"])
            end_ns = self.position if self.position is not None else (points[-1]["host_ns"]+100_000_000 if points else 1)
            if self.recorder and mode == "LIVE":
                end_ns = time.monotonic_ns()
            profile = load_profile(self.profile) if self.profile else None
            aligner = Aligner(config, meta, profile)
            for p in points:
                if p["host_ns"] < end_ns and p["host_ns"] >= end_ns-13_000_000_000:
                    aligner.add(p)
            for e in data["entries"]:
                if e["kind"] == "connection" and e["payload"]["host_ns"] <= end_ns:
                    aligner.connection(e["payload"])
            snapshot = aligner.snapshot(end_ns)
            reviews = review_entries(self.selected)
            effective = dict(meta)
            if reviews:
                effective.update(reviews[-1]["payload"]["after"])
            out.update(mode=mode, source_mode=meta["mode"], recording=self.selected.name,
                       metadata=meta, effective_metadata=effective,
                       review_head=reviews[-1]["sha256"] if reviews else ZERO, corrections=len(reviews),
                       complete=data["complete"], accepted=data["accepted"], rejected=data["rejected"],
                       counter_gaps=data["gaps"], end_ns=end_ns, quality_valid=snapshot["valid"],
                       first_ns=self.first_ns if self.recorder else (points[0]["host_ns"] if points else None),
                       last_ns=points[-1]["host_ns"] if points else None,
                       profile=self.profile.name if self.profile else None,
                       sensors=[dict(id=s["id"], kind=s["kind"], **snapshot["health"][s["id"]]) for s in config["sensors"]])
            return out

    def action(self, action, body):
        with self.lock:
            if action == "start":
                if self.recorder:
                    raise ValueError("Stop current recording first")
                folder = self.folder(body["name"])
                self.recorder = Recorder(folder, self.config, body["metadata"])
                self.selected, self.position, self.profile = folder, None, None
                self.sim_step, self.sim_start = 0, time.monotonic()
                self.first_ns = None
                for buffer in [*self.active_packets.values(), *self.active_connections.values()]:
                    buffer.clear()
            elif action == "stop":
                if not self.recorder:
                    raise ValueError("No active recording")
                self.recorder.close()
                self.recorder = None
            elif action == "ingest":
                if not self.recorder or self.recorder.metadata["mode"] != "LIVE":
                    raise ValueError("Canonical intake requires an explicitly started LIVE recording")
                if not isinstance(body["packets"], list) or len(body["packets"]) > 100:
                    raise ValueError("Bounded packet batch required")
                for p in body["packets"]:
                    self.accept(p)
            elif action == "connection":
                if not self.recorder:
                    raise ValueError("No active recording")
                self.recorder.mark(body["sensor"], body["state"], body["host_ns"], body.get("reason", "adapter"))
                self.active_connections[body["sensor"]].append(dict(
                    sensor=body["sensor"], state=body["state"], host_ns=body["host_ns"]))
            elif action == "simulate":
                if not self.recorder or self.recorder.metadata["mode"] != "SIMULATION":
                    raise ValueError("Fixture generation is restricted to SIMULATION")
                activity = self.recorder.metadata["activity"]
                for p in packets(self.config, self.sim_start+self.sim_step/5, 1, activity, seed=1729+self.sim_step):
                    p["sequence"] += self.sim_step
                    p["device_us"] += self.sim_step*200_000
                    self.accept(p)
                self.sim_step += 5
            elif action == "select":
                if self.recorder:
                    raise ValueError("Stop recording before reviewing")
                folder = self.folder(body["name"])
                inspect_recording(folder, require_complete=False)
                self.selected, self.position, self.profile = folder, None, None
            elif action == "seek":
                if self.recorder or not self.selected:
                    raise ValueError("Seek is replay-only")
                ns = body["host_ns"]
                if type(ns) is not int or ns <= 0:
                    raise ValueError("Invalid replay position")
                self.position = ns
            elif action == "profile":
                path = self.folder(body["name"])
                profile = load_profile(path)
                if self.selected:
                    data = inspect_recording(self.selected, require_complete=False)
                    Aligner(data["document"]["config"], data["document"]["metadata"], profile)
                self.profile = path
            elif action == "calibrate":
                if self.recorder or not self.selected:
                    raise ValueError("Complete an explicit EMPTY reference recording first")
                path = self.folder(body["name"]+"-profile.json")
                create_profile(self.selected, path, body["operator"], parent=self.profile)
                self.profile = path
            elif action == "correct":
                if self.recorder or not self.selected:
                    raise ValueError("Correction requires a completed selected recording")
                correct_label(self.selected, body["activity"], body["count"], body["operator"],
                              body["reason"], body["expected_head"])
            elif action == "export":
                if self.recorder or not self.selected:
                    raise ValueError("Export requires a completed selected recording")
                export_recording(self.selected, self.folder(body["name"]))
            else:
                raise ValueError("Unknown action")
            return self.state()


def handler(studio, token, html_path=None):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def log_message(self, *_):
            pass

        def send(self, code, data, content="application/json"):
            raw = data.encode() if isinstance(data, str) else encode(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", content+"; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'nonce-"+token+
                             "'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def allowed_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}",
                                               f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.allowed_host():
                return self.send(403, {"error": "Invalid Host"})
            try:
                if self.path == "/":
                    html = (Path(html_path) if html_path else Path(__file__).with_name("phantom_studio.html")).read_text()
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                if self.path == "/api/state":
                    return self.send(200, studio.state())
                return self.send(404, {"error": "Not found"})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return self.send(409, {"error": str(exc)})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (not self.allowed_host() or self.headers.get("X-Studio-Token") != token
                    or (origin is not None and origin != "http://"+self.headers.get("Host", ""))):
                return self.send(403, {"error": "Invalid origin/token"})
            try:
                if self.headers.get("Content-Type") != "application/json":
                    raise ValueError("JSON content type required")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 262144 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Invalid body size/encoding")
                if not self.path.startswith("/api/") or urlparse(self.path).query:
                    raise ValueError("Invalid action path")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("JSON object required")
                return self.send(200, studio.action(self.path[5:], body))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return self.send(409, {"error": str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    studio = Studio(args.root, json.loads(args.config.read_text()))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(studio, secrets.token_hex(24)))
    server.daemon_threads = True
    print(f"Offline studio http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if studio.recorder and not studio.recorder.closed:
            studio.recorder.file.close()  # Interruptions remain incomplete, never falsely finalized.


if __name__ == "__main__":
    main()
