"""Show the strongest of three fresh BLE measurements for one test advertiser."""
import json
import statistics
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import serial
from csi_serial import open_no_reset


class Anchors:
    def __init__(self):
        self.samples = [deque(maxlen=200) for _ in range(3)]
        self.seen = [float("-inf")] * 3
        self.lock = threading.Lock()

    def accept(self, index, line, now):
        if line == b"PHANTOM_BLE_READY":
            reading = None
        elif line.startswith(b"PHANTOM_BLE_RSSI,"):
            try:
                reading = int(line.split(b",")[1])
            except ValueError:
                return
            if not -127 <= reading < 0:
                return
        else:
            return
        with self.lock:
            self.seen[index] = now
            if reading is not None:
                self.samples[index].append((now, reading))

    def snapshot(self, now):
        with self.lock:
            samples = [[v for t, v in buf if now-t <= 3] for buf in self.samples]
            online = [now-t <= 4 for t in self.seen]
        levels = [statistics.median(v) if v else None for v in samples]
        zone = None
        if not all(online):
            status = "Waiting for three USB scanners"
        elif not any(samples):
            status = "Waiting for phone advertisement"
        elif min(map(len, samples)) < 2:
            status = "Waiting for fresh readings from all three boards"
        else:
            order = sorted(range(3), key=levels.__getitem__, reverse=True)
            if levels[order[0]] - levels[order[1]] >= 4:
                zone = order[0] + 1
                status = f"Strongest signal near board {zone}"
            else:
                status = "Between zones or uncertain"
        return dict(zone=zone, status=status, levels=levels, online=online)


def monitor(ports):
    state = Anchors()
    done = threading.Event()
    page = Path(__file__).with_name("phantom_ble_map.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                data, mime = page, "text/html; charset=utf-8"
            elif self.path == "/state":
                data = json.dumps(state.snapshot(time.monotonic())).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    def read(index, port):
        while not done.is_set():
            try:
                with open_no_reset(serial.Serial, port, done, lambda _: None) as stream:
                    while not done.is_set():
                        state.accept(index, stream.readline(128).strip(), time.monotonic())
            except OSError as exc:
                print(f"Board {index+1}: {exc}", flush=True)
                done.wait(2)

    with ThreadingHTTPServer(("127.0.0.1", 8784), Handler) as server:
        for i, port in enumerate(ports):
            threading.Thread(target=read, args=(i, port), daemon=True).start()
        url = "http://127.0.0.1:8784/"
        print("BLE dashboard:", url, flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            done.set()
