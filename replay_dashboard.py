"""Read-only localhost dashboard for saved replay predictions. No serial or write API."""
import argparse
import bisect
import json
import math
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from csi_collect import ALL_LABELS, POSITIONS, INSTRUCTIONS, TARGET_PER_CLASS
from csi_dataset import load_packets
from csi_metrics import CARRIERS, Calibration
from csi_packet import CARRIERS as PLOT_CARRIERS
from csi_trial import PlacementTrial
from csi_evaluation import digest

ROOT = Path(__file__).resolve().parent


class ReplayView:
    def __init__(self, folder, speed=1., start_t=None):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError('Replay speed must be positive and finite')
        folder = Path(folder)
        self.meta = json.loads((folder/'manifest.json').read_text())
        for name, checksum in self.meta['sha256'].items():
            if digest(Path(self.meta['source'])/name) != checksum:
                raise ValueError('Replay input changed since prediction: '+name)
        self.results = [json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
        if not self.results or self.meta['mode'] not in ('replay', 'simulation'):
            raise ValueError('Invalid replay mode/results')
        self.times = [r['t'] for r in self.results]
        if any(not math.isfinite(t) for t in self.times) or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError('Replay decisions must be monotonic')
        self.packets = load_packets(self.meta['source'])
        self.packet_times = [p['t'] for p in self.packets]
        self.speed, self.start = speed, time.monotonic()
        self.start_t = self.times[0] if start_t is None else start_t
        if not math.isfinite(self.start_t) or not self.times[0] <= self.start_t <= self.times[-1]:
            raise ValueError('Replay start must lie within saved decision times')
        self.folder = folder

    def state(self, elapsed=None):
        elapsed = time.monotonic()-self.start if elapsed is None else elapsed
        now = min(self.times[-1], self.start_t+elapsed*self.speed)
        index = max(0, bisect.bisect_right(self.times, now)-1)
        row = self.results[index]
        visible = self.results[max(0, index-119):index+1]
        last = bisect.bisect_left(self.packet_times, now)
        points = [dict(p, comparison=None) for p in self.packets[max(0, last-600):last]]
        # Input charts show original recorded packets; faults affect prediction stream only.
        model = self.meta.get('model_state')
        inference = {**model, 'latest': row['trained'],
                     'history': [{'t': r['t'], 'label': (r.get('trained') or {}).get('label') or 'UNKNOWN',
                                  'smoothed': (r.get('trained') or {}).get('smoothed')} for r in visible]} if model else None
        connected = row['health']['connected'] and now < self.times[-1]
        return {'mode': self.meta['mode'], 'read_only': True, 'server_t': now,
                'status': 'Receiving' if connected else 'Stopped', 'age_s': 0. if connected else None,
                'receiver_mac_verified': self.meta['receiver_id'], 'open_attempt': 0,
                'recording_state': 'replaying' if connected else 'replay complete/unavailable',
                'signal_health': row['health'], 'inference_latency_ms': row['latency_ms'],
                'points': points, 'carriers': PLOT_CARRIERS, 'all_carriers': CARRIERS,
                'count': last, 'rejected': 0, 'missing_ids': 0, 'resets': 0,
                'rate_hz': 5*row['health']['packets']/row['health']['expected_packets'] if connected else None,
                'error': None, 'output': str(self.folder), 'port': 'No serial port opened, recorded input only',
                'remaining_s': max(0., self.times[-1]-now), 'calibration': Calibration().state(),
                'trial': PlacementTrial().state(now), 'inference': inference,
                'model_status': 'LOADED' if model else 'MODEL NOT TRAINED',
                'motion': {'latest': row['provisional'], 'history': [r['provisional'] for r in visible]},
                'dataset': {'session': None, 'active': None, 'pending': [], 'reference': None,
                            'counts': {'target_per_class': TARGET_PER_CLASS, 'sessions': {},
                                       'total': {c: 0 for c in ALL_LABELS}}, 'positions': POSITIONS,
                            'instructions': INSTRUCTIONS},
                'ml_job': {'status': 'disabled', 'message': 'Replay/simulation is read-only. Charts show original packets.'},
                'available_models': []}


def handler_for(view):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == '/':
                data, kind = (ROOT/'live_csi.html').read_bytes(), 'text/html; charset=utf-8'
            elif self.path == '/state':
                data, kind = json.dumps(view.state(), allow_nan=False).encode(), 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            self.send_error(405, 'Replay/simulation is read-only')
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay-dir', type=Path, required=True)
    p.add_argument('--http-port', type=int, default=8767)
    p.add_argument('--speed', type=float, default=1.)
    p.add_argument('--start-t', type=float)
    args = p.parse_args()
    view = ReplayView(args.replay_dir, args.speed, args.start_t)
    server = ThreadingHTTPServer(('127.0.0.1', args.http_port), handler_for(view))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f'Read-only {view.meta["mode"]} dashboard http://127.0.0.1:{server.server_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
