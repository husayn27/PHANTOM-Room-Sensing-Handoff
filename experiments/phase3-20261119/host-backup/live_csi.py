"""Local CSI diagnostics. Raw observations and empirical channel-change measurements."""
import argparse
import csv
import json
import math
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import serial
from csi_collect import Collection, ID_PATTERN
from csi_signal import MotionIndicator
from csi_trial import PlacementTrial
from csi_metrics import CARRIERS as ALL_CARRIERS, Calibration, spectrum
from csi_serial import MAC, RX1_MAC, open_no_reset, receiver_mac
from csi_provenance import dataset_cohort

CARRIERS = (-20, -10, 10, 20)
TX = '1a:00:00:00:00:00'


def decode(row):
    if row['mac'].lower() != TX or any(int(row[k]) != v for k, v in [('sig_mode', 1), ('bandwidth', 0), ('secondary_channel', 0), ('stbc', 0), ('len', 256)]):
        raise ValueError('Unsupported source or CSI layout')
    payload = json.loads(row['data'])
    if len(payload) != 256 or any(type(v) is not int or not -128 <= v <= 127 for v in payload):
        raise ValueError('Invalid signed CSI bytes')
    return {'id': int(row['id']), 'device_us': int(row['local_timestamp']), 'rssi': int(row['rssi']),
            'channel': int(row['channel']), 'first_word_invalid': bool(int(row['first_word'])),
            'amplitudes': [math.hypot(payload[2*(64+k%64)], payload[2*(64+k%64)+1]) for k in CARRIERS],
            'spectrum': spectrum(payload)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/cu.usbserial-4')
    parser.add_argument('--receiver-mac', default=RX1_MAC, help='Expected RX station MAC, verified passively from boot banner')
    parser.add_argument('--http-port', type=int, default=8765)
    parser.add_argument('--minutes', type=float, default=30)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dataset-dir', type=Path, help='labeled presence sessions (default datasets/presence)')
    parser.add_argument('--model', type=Path, help='trained model directory for live inference (needs numpy/scikit-learn)')
    parser.add_argument('--resume-session', help='Resume existing collection metadata, always requiring a new empty-room reference')
    args = parser.parse_args()
    if not 0 < args.minutes <= 120:
        parser.error('minutes must be in (0,120]')
    args.receiver_mac = args.receiver_mac.lower()
    if not MAC.fullmatch(args.receiver_mac):
        parser.error('Invalid receiver MAC')
    root = Path(__file__).resolve().parent
    cohort = dataset_cohort(args.dataset_dir or root/'datasets'/'presence')
    classifier = None
    if args.model:
        from csi_live_model import LiveClassifier, load_bundle
        classifier = LiveClassifier(load_bundle(args.model, expected_cohort=cohort))
    output = args.output or root/'recordings'/datetime.now().strftime('live-%Y%m%d-%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    state = {'status': 'Connecting', 'port': args.port, 'count': 0, 'rejected': 0, 'missing_ids': 0,
             'resets': 0, 'last_host': None, 'points': deque(maxlen=600), 'error': None, 'reference_source': None,
             'cohort': cohort, 'receiver_mac_expected': args.receiver_mac, 'receiver_mac_verified': None,
             'open_attempt': 0, 'recording_state': 'connecting'}
    calibration = Calibration()
    motion = MotionIndicator()
    ml_job = {'status': 'idle'}
    trial = PlacementTrial()
    lock, model_lock, done = threading.Lock(), threading.Lock(), threading.Event()

    def event(kind, **values):
        with (output/'events.jsonl').open('a') as file:
            file.write(json.dumps({'t': time.monotonic()-start, 'event': kind, **values})+'\n')

    collection = Collection(args.dataset_dir or root/'datasets'/'presence', output, root,
                            on_event=lambda r: event('dataset_' + r['event'], **{k: v for k, v in r.items() if k != 'event'}))
    if args.resume_session:
        if not ID_PATTERN.fullmatch(args.resume_session):
            parser.error('Invalid session ID')
        meta = json.loads((collection.dataset_dir/args.resume_session/'session.json').read_text())
        collection.start_session({**meta, 'resume': True}, time.monotonic()-start)

    def reference_lost(reason, now):
        collection.reference_lost(reason, now)
        state['reference_source'] = None
        if classifier:
            with model_lock:
                classifier.clear_reference()

    def reference_ready(now):
        samples = calibration.samples
        info = {'start_t': samples[0][0], 'end_t': samples[-1][0], 'packets': len(samples),
                'noise_db': calibration.noise, 'threshold_db': calibration.limit,
                'duration_s': calibration.duration_s, 'baseline_quality': calibration.baseline_quality}
        active = collection.active
        if active and active['kind'] == 'reference' and active['phase'] == 'capture':
            collection.reference_completed(info, now)
            state['reference_source'] = 'empty_room_dataset'
        else:
            state['reference_source'] = 'manual'
        if classifier:
            packets = [p for p in state['points'] if info['start_t'] <= p['t'] <= info['end_t']]
            with model_lock:
                classifier.set_reference(packets, state['reference_source'])

    def tick(now):
        if (state['last_host'] is not None and now + start - state['last_host'] > 2
                and (calibration.last_t is not None or collection.active)):
            calibration.reset()
            reference_lost('No fresh CSI for over two seconds.', now)
            interruption = trial.interrupt('CSI stream stalled. Recalibrate.', now)
            if interruption:
                event('trial_interrupted', **interruption)
            for old in state['points']:
                old['comparison'] = None
        if collection.tick(now) == 'begin_reference':
            interruption = trial.interrupt('Empty-room reference started. Start a new placement test afterwards.', now)
            if interruption:
                event('trial_interrupted', **interruption)
            trial.reset('Reference changed. Start a new placement test after calibration.')
            calibration.begin(now, collection.active.get('duration_s', 10))
            collection.reference_started(now)
            for old in state['points']:
                old['comparison'] = None
            event('calibration_requested', source='empty_room_dataset')

    def reader():
        header = None
        last_id = previous_us = None
        epoch = 0
        row = 0
        def attempt(number):
            with lock:
                state.update(open_attempt=number, status='Connecting')
        try:
            with open_no_reset(serial.Serial, args.port, done, attempt) as port, (output/'serial.txt').open('w', buffering=1) as raw, (output/'packets.csv').open('w', newline='', buffering=1) as data, (output/'timing.jsonl').open('w', buffering=1) as timing:
                writer = csv.writer(data)
                opened = time.monotonic()
                with lock:
                    state['status'] = 'Verifying receiver MAC'
                while not done.is_set() and time.monotonic()-start < args.minutes*60:
                    line = port.readline().decode('utf-8', errors='replace').strip()
                    now = time.monotonic()
                    if now - opened > 10 and (state['receiver_mac_verified'] is None or header is None):
                        raise OSError('Startup identity/header unavailable. No reset was attempted; '
                                      'verify the RX boot banner with operator-approved physical action.')
                    with lock:
                        tick(now-start)
                    if not line:
                        continue
                    raw.write(line+'\n')
                    observed_mac = receiver_mac(line, args.receiver_mac)
                    if observed_mac:
                        with lock:
                            state['receiver_mac_verified'] = observed_mac
                            state['status'] = 'Waiting for CSI'
                        event('receiver_identity_verified', mac=observed_mac, port=args.port)
                    if line.startswith('type,id,mac,'):
                        header = next(csv.reader([line]))
                        writer.writerow(header)
                        continue
                    if not line.startswith('CSI_DATA,'):
                        continue
                    if state['receiver_mac_verified'] is None:
                        continue
                    try:
                        if header is None:
                            raise ValueError('No header')
                        values = next(csv.reader([line]))
                        if len(values) != len(header):
                            raise ValueError('Column mismatch')
                        point = decode(dict(zip(header, values)))
                        reset = False
                        if previous_us is not None and point['device_us'] < previous_us:
                            if previous_us-point['device_us'] > 2**31:
                                epoch += 2**32
                            else:
                                epoch = 0
                                reset = True
                        if last_id is not None and point['id'] < last_id:
                            reset = True
                        previous_us = point['device_us']
                        point.update(t=now-start, device_unwrapped_us=epoch+point['device_us'])
                        writer.writerow(values)
                        # Explicit join key: data row index in packets.csv, independent of header rows.
                        record = {'host_monotonic_ns': time.monotonic_ns(), 'row': row, **point}
                        row += 1
                        try:
                            process(point, reset, last_id, now)
                        finally:
                            record['comparison'] = point.get('comparison')
                            timing.write(json.dumps(record)+'\n')
                        last_id = point['id']
                    except (ValueError, KeyError, TypeError):
                        with lock:
                            state['rejected'] += 1
        except Exception as exc:
            with lock:
                state['error'] = str(exc)
                event('stream_failed', reason=str(exc), continuation='new recording and new reference required')
        finally:
            with lock:
                interruption = trial.interrupt('CSI stream ended before test completion.', time.monotonic()-start)
                if interruption:
                    event('trial_interrupted', **interruption)
                reference_lost('CSI stream ended.', time.monotonic()-start)
                state['status'] = 'Stopped'
                state['recording_state'] = 'partial' if state['error'] or done.is_set() else 'complete'
                summary = {k: v for k, v in state.items() if k != 'points'}
            (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')

    def process(point, reset, last_id, now):
        with lock:
            if reset:
                state['resets'] += 1
                calibration.reset()
                reference_lost('Device restarted.', point['t'])
                interruption = trial.interrupt("Device restarted. Recalibrate and start a new test.", point['t'])
                if interruption:
                    event('trial_interrupted', **interruption)
                for old in state['points']:
                    old['comparison'] = None
                event('device_counter_reset')
            elif last_id is not None:
                state['missing_ids'] += max(0, point['id']-last_id-1)
            was_ready = calibration.reference is not None
            was_collecting = calibration.started is not None and not was_ready
            point['comparison'] = calibration.add(point)
            if was_ready and calibration.reference is None:
                reference_lost('Reference invalidated by a stream gap or channel change.', point['t'])
                for old in state['points']:
                    old['comparison'] = None
            if was_collecting and calibration.started is None and calibration.reference is None:
                active = collection.active
                if active and active['kind'] == 'reference':
                    collection.reference_failed(calibration.quality or 'stream gap during reference', point['t'])
            trial_event = trial.add(point)
            if trial_event:
                event(trial_event.pop('event'), **trial_event)
            collection.add(point)
            state['count'] += 1
            state['last_host'] = now
            state['points'].append(point)
            state['status'] = 'Receiving'
            state['recording_state'] = 'recording'
            if not was_ready and calibration.reference is not None:
                event('reference_completed', **calibration.state())
                reference_ready(point['t'])

    def inference():
        while not done.wait(1.0):
            now = time.monotonic()-start
            with lock:
                points = [p for p in state['points'] if p['t'] >= now - 13]
                receiving = state['status'] == 'Receiving'
            try:
                with model_lock:
                    provisional = motion.update(points if receiving else [], now)
                    prediction = classifier.update(points if receiving else [], now) if classifier else None
                with (output/'predictions.jsonl').open('a') as file:
                    file.write(json.dumps({'t': now, 'provisional': provisional, 'trained': prediction})+'\n')
            except Exception as exc:
                with model_lock:
                    if classifier:
                        classifier.clear_reference()
                    motion.latest = {'t': now, 'label': 'ERROR', 'reasons': [str(exc)]}
                with lock:
                    state['error'] = f'Inference unavailable: {exc}'

    def run_ml(command, target, log_path, kind):
        nonlocal classifier
        try:
            with log_path.open('x') as logfile:
                result = subprocess.run(command, cwd=root, stdout=logfile, stderr=subprocess.STDOUT)
            message = log_path.read_text()[-6000:]
            candidate = None
            if result.returncode == 0 and kind == 'train':
                from csi_live_model import LiveClassifier, load_bundle
                candidate = LiveClassifier(load_bundle(target, expected_cohort=cohort))
            with lock:
                loaded = False
                if candidate and not collection.active:
                    with model_lock:
                        if calibration.reference is not None:
                            try:
                                candidate.set_reference(calibration.baseline_points, state['reference_source'])
                            except ValueError:
                                pass  # A new model may require a longer, explicitly empty baseline.
                        classifier = candidate
                        loaded = True
                ml_job.update(status='completed' if result.returncode == 0 else 'failed',
                              exit_code=result.returncode, message=message, loaded=loaded)
                if kind == 'evaluate' and result.returncode == 0 and classifier:
                    reports = sorted(target.glob('evaluation-*.json'))
                    if reports:
                        with model_lock:
                            classifier.bundle['latest_evaluation'] = json.loads(reports[-1].read_text())['summary']
                event('ml_job_finished', job_kind=kind, status=ml_job['status'], target=str(target))
        except Exception as exc:
            with lock:
                ml_job.update(status='failed', message=str(exc))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, content_type='application/json', status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A closed browser must not affect serial capture or flood logs.

        def do_GET(self):
            if self.path == '/':
                self.send((root/'live_csi.html').read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/state':
                with lock:
                    now = time.monotonic()
                    points = list(state['points'])
                    recent = [p for p in points if p['t'] >= now-start-10]
                    result = {k: v for k, v in state.items() if k not in ('points', 'last_host')}
                    result.update(age_s=None if state['last_host'] is None else now-state['last_host'], points=points,
                                  carriers=CARRIERS, all_carriers=ALL_CARRIERS, output=str(output), calibration=calibration.state(), trial=trial.state(now-start),
                                  remaining_s=max(0, args.minutes*60-(now-start)), dataset=collection.state(now-start), server_t=now-start,
                                  ml_job=dict(ml_job),
                                  rate_hz=(len(recent)-1)/(recent[-1]['t']-recent[0]['t']) if len(recent)>1 else None)
                with model_lock:
                    result['inference'] = classifier.state() if classifier else None
                    result['model_status'] = 'LOADED' if classifier else 'MODEL NOT TRAINED'
                    result['motion'] = motion.state()
                result['available_models'] = sorted(str(p.parent.relative_to(root/'models')) for p in (root/'models').glob('**/metadata.json'))
                self.send(json.dumps(result, allow_nan=False).encode())
            else:
                self.send_error(404)

        def body(self):
            length = int(self.headers.get('Content-Length') or 0)
            if not length:
                return {}
            if length < 0 or length > 4096 or not (self.headers.get('Content-Type') or '').startswith('application/json'):
                raise ValueError('Expected a small JSON body')
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError('Expected a JSON object')
            return value

        def do_POST(self):
            nonlocal classifier
            # Only same-origin browser requests or local tools may alter the measurement session.
            origin = self.headers.get('Origin')
            if origin and origin != f'http://127.0.0.1:{args.http_port}':
                self.send_error(403)
                return
            try:
                params = self.body()
            except ValueError as exc:
                self.send(json.dumps({'error': str(exc)}).encode(), status=400)
                return
            if self.path == '/model/load':
                try:
                    name = str(params.get('name', ''))
                    if not name or any(not ID_PATTERN.fullmatch(part) for part in name.split('/')):
                        raise ValueError('Choose a checkpoint name under models/')
                    from csi_live_model import LiveClassifier, load_bundle
                    candidate = LiveClassifier(load_bundle(root/'models'/name, expected_cohort=cohort))
                    with lock:
                        if collection.active or ml_job['status'] == 'running':
                            raise ValueError('Do not change the model during labeled collection or an ML job')
                        with model_lock:
                            if calibration.reference is not None:
                                try:
                                    candidate.set_reference(calibration.baseline_points, state['reference_source'])
                                except ValueError:
                                    pass
                            classifier = candidate
                        event('model_loaded', model=name)
                    self.send(b'{"ok":true}')
                except (ValueError, OSError, KeyError) as exc:
                    self.send(json.dumps({'error': str(exc)}).encode(), status=409)
                return
            if self.path in ('/model/train', '/model/evaluate'):
                try:
                    with lock:
                        if collection.active or ml_job['status'] == 'running':
                            raise ValueError('Finish the current recording or ML job first')
                        kind = self.path.rsplit('/', 1)[1]
                        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
                        if kind == 'train':
                            task = params.get('task', 'three-class')
                            architecture = params.get('architecture', 'flat')
                            window, baseline = params.get('window_s', 4), params.get('baseline_s', 10)
                            if task not in ('walk-vs-empty', 'three-class', 'four-class') or architecture not in ('flat', 'hierarchical'):
                                raise ValueError('Invalid model task or architecture')
                            if window not in (2, 4, 8, 12) or baseline not in (10, 30):
                                raise ValueError('Choose a supported window and baseline duration')
                            target = root/'models'/f'{task}-{stamp}'
                            command = [sys.executable, str(root/'presence_ml.py'), '--dataset', str(collection.dataset_dir),
                                       'train', '--task', task, '--architecture', architecture,
                                       '--window-s', str(window), '--baseline-s', str(baseline),
                                       '--feature-set', 'enhanced+reference', '--output', str(target)]
                        else:
                            if not params.get('confirm_test_exposure') or classifier is None:
                                raise ValueError('Load a checkpoint and explicitly confirm held-out test exposure')
                            target = Path(classifier.bundle['model_dir'])
                            command = [sys.executable, str(root/'presence_ml.py'), '--dataset', str(collection.dataset_dir),
                                       'evaluate', '--model', str(target)]
                        logs = root/'models'/'jobs'
                        logs.mkdir(parents=True, exist_ok=True)
                        log_path = logs/f'{kind}-{stamp}.log'
                        ml_job.clear()
                        ml_job.update(status='running', kind=kind, target=str(target), log=str(log_path), message='')
                        threading.Thread(target=run_ml, args=(command, target, log_path, kind), daemon=True).start()
                    self.send(b'{"ok":true}')
                except ValueError as exc:
                    self.send(json.dumps({'error': str(exc)}).encode(), status=409)
                return
            with lock:
                t = time.monotonic()-start
                if self.path in ('/dataset/abort', '/dataset/end'):
                    try:
                        if self.path == '/dataset/abort':
                            active = collection.active
                            collection.abort('Operator aborted', t)
                            if active and active['kind'] == 'reference' and active['phase'] == 'capture':
                                calibration.reset()
                        else:
                            collection.end_session(t)
                    except ValueError as exc:
                        self.send(json.dumps({'error': str(exc)}).encode(), status=409)
                        return
                    self.send(b'{"ok":true}')
                    return
                if state['status'] != 'Receiving' or state['last_host'] is None or time.monotonic()-state['last_host'] > 2:
                    self.send(b'{"error":"A live stream is required"}', status=409)
                    return
                if self.path.startswith('/dataset/'):
                    try:
                        if trial.state(t).get('active'):
                            raise ValueError('Finish the placement test first')
                        if self.path == '/dataset/session':
                            collection.start_session(params, t)
                        elif self.path == '/dataset/reference':
                            if collection.active:
                                raise ValueError('Finish or abort the active step first')
                            if calibration.started is not None and calibration.reference is None:
                                raise ValueError('A reference is already being recorded')
                            reference_lost('New empty-room reference requested.', t)
                            collection.request_reference(t, params.get('duration_s', 10))
                        elif self.path == '/dataset/record':
                            if state['reference_source'] != 'empty_room_dataset':
                                raise ValueError('Record an empty-room reference first')
                            collection.start_recording(params.get('position'), t)
                        elif self.path == '/dataset/discard':
                            collection.flag_last(params.get('reason'), t)
                        else:
                            self.send_error(404)
                            return
                    except ValueError as exc:
                        self.send(json.dumps({'error': str(exc)}).encode(), status=409)
                        return
                    self.send(b'{"ok":true}')
                    return
                if collection.active:
                    self.send(b'{"error":"A labeled recording step is active"}', status=409)
                    return
                if self.path == '/calibrate':
                    reason = "Reference changed. Start a new placement test after calibration."
                    interruption = trial.interrupt(reason, t)
                    if interruption:
                        event('trial_interrupted', **interruption)
                    trial.reset(reason)
                    reference_lost('A manual reference replaced the empty-room reference.', t)
                    duration = params.get('duration_s', 10)
                    if duration not in (10, 30):
                        self.send(b'{"error":"Baseline duration must be 10 or 30 seconds"}', status=400)
                        return
                    calibration.begin(t, duration)
                    for old in state['points']:
                        old['comparison'] = None
                    event('calibration_requested')
                elif self.path in ('/trial/new', '/trial/record'):
                    if calibration.reference is None:
                        self.send(b'{"error":"Record a reference first"}', status=409)
                        return
                    try:
                        if self.path == '/trial/new':
                            trial.reset()
                            event('trial_started')
                        else:
                            trial.begin(t)
                            event('trial_interval_started', label=trial.state(t)['next_label'])
                    except ValueError as exc:
                        self.send(json.dumps({'error':str(exc)}).encode(), status=409)
                        return
                elif self.path in ('/mark/clear', '/mark/hand', '/mark/phone'):
                    event('user_annotation', label=self.path.rsplit('/', 1)[1])
                else:
                    self.send_error(404)
                    return
            self.send(b'{"ok":true}')

    server = ThreadingHTTPServer(('127.0.0.1', args.http_port), Handler)
    worker = threading.Thread(target=reader)
    worker.start()
    threading.Thread(target=inference, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f'Live viewer http://127.0.0.1:{args.http_port}\nRecording {output}', flush=True)
    if classifier:
        print(f'Live model {args.model} ({classifier.bundle["task"]}); not a validated detector unless evaluated on held-out sessions', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        done.set()
        server.server_close()
        worker.join(timeout=3)


if __name__ == '__main__':
    main()
