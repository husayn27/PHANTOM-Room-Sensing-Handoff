"""Deterministic virtual-clock replay using the actual live inference step.

No serial port is opened, no dataset is written, and output directories never
overwrite. Models, when supplied, are trusted-local real bundles. Fault-injected
runs are visibly simulation, not observations of physical faults.
"""
import argparse
import json
import math
from collections import deque
from pathlib import Path

from csi_baseline import assess_baseline
from csi_collect import read_jsonl
from csi_dataset import load_packets, verify_raw
from csi_evaluation import digest
from csi_packet import packet_error
from csi_quality import approved_baseline
from csi_runtime import inference_step
from csi_serial import receiver_mac
from csi_signal import MotionIndicator


def read_recording(folder):
    folder = Path(folder)
    verified = verify_raw(folder)
    if not verified['ok']:
        raise ValueError('Replay raw verification failed: ' + str(verified))
    packets = load_packets(folder)
    identities = set()
    with (folder/'serial.txt').open(errors='replace') as f:
        for line in f:
            mac = receiver_mac(line)
            if mac:
                identities.add(mac)
    identities.update(p['receiver_id'] for p in packets if p.get('receiver_id'))
    if len(identities) != 1:
        raise ValueError('Recording lacks one verified receiver identity; never infer it from TX MAC')
    receiver = identities.pop()
    packets = [dict(p, receiver_id=receiver) for p in packets]
    provenance = {'receiver_id': receiver, 'source': str(folder.resolve()), 'verification': verified,
                  'sha256': {name: digest(folder/name) for name in
                             ('serial.txt', 'packets.csv', 'timing.jsonl', 'events.jsonl') if (folder/name).exists()},
                  'identity_origin': 'recorded receiver boot banner and/or receiver timing metadata'}
    return packets, read_jsonl(folder/'events.jsonl'), provenance


class Replay:
    def __init__(self, packets, events, receiver_id, classifier=None, faults=None):
        if any(not math.isfinite(e['t']) for e in events):
            raise ValueError('Non-finite event timestamp')
        self.packets, self.events = packets, sorted(events, key=lambda e: e['t'])
        if any(packet_error(p) for p in packets) or any(b['t'] <= a['t'] for a, b in zip(packets, packets[1:])):
            raise ValueError('Replay source must have finite monotonic decoded packets')
        self.receiver_id, self.classifier = receiver_id, classifier
        self.faults = dict(faults or {})
        if any(k not in ('drop_every', 'malformed_every', 'disconnect_at') for k in self.faults):
            raise ValueError('Unknown fault injection')
        for name in ('drop_every', 'malformed_every'):
            if name in self.faults and (type(self.faults[name]) is not int or self.faults[name] < 1):
                raise ValueError('Fault period must be a positive integer')
        if 'disconnect_at' in self.faults and not math.isfinite(self.faults['disconnect_at']):
            raise ValueError('Invalid disconnect time')
        self.mode = 'simulation' if self.faults else 'replay'
        self.motion, self.buffer = MotionIndicator(), deque(maxlen=600)
        self.baseline = None
        self.packet_index = self.event_index = 0
        self.last_now = -math.inf
        self.disconnected = False
        self.audit = []

    def invalidate(self, reason, now):
        self.baseline = None
        if self.classifier:
            self.classifier.clear_reference()
        self.audit.append({'t': now, 'reason': reason})

    def advance_packets(self, until, inclusive=False):
        disconnect = self.faults.get('disconnect_at', math.inf)
        while self.packet_index < len(self.packets):
            timestamp = self.packets[self.packet_index]['t']
            if timestamp > until or (timestamp == until and not inclusive):
                break
            i = self.packet_index
            point = self.packets[i]
            self.packet_index += 1
            if self.disconnected or point['t'] >= disconnect:
                continue
            if self.faults.get('drop_every') and (i+1) % self.faults['drop_every'] == 0:
                continue
            point = dict(point, receiver_id=self.receiver_id)
            if self.faults.get('malformed_every') and (i+1) % self.faults['malformed_every'] == 0:
                point['spectrum'] = [float('nan')]*56
            self.buffer.append(point)

    def step(self, now):
        if not math.isfinite(now) or now <= self.last_now:
            raise ValueError('Replay decisions must move strictly forward')
        self.last_now = now
        disconnect = self.faults.get('disconnect_at', math.inf)
        while self.event_index < len(self.events) and self.events[self.event_index]['t'] < now:
            event = self.events[self.event_index]
            self.event_index += 1
            # Process events at their own virtual time, not after filling the
            # finite buffer to a potentially much later decision timestamp.
            self.advance_packets(event['t'], inclusive=True)
            name = event.get('event', '')
            if self.disconnected or event['t'] >= disconnect:
                continue
            if name == 'dataset_reference_completed':
                info = event['reference']
                baseline_packets = [p for p in self.buffer if info['start_t'] <= p['t'] <= info['end_t']]
                try:
                    if info['end_t'] > event['t'] or any(packet_error(p) for p in baseline_packets):
                        raise ValueError('Invalid or future reference data')
                    quality = assess_baseline(baseline_packets, info.get('duration_s', 10))
                    if not quality['accepted']:
                        raise ValueError('Reference failed replay quality gates')
                    self.baseline = approved_baseline(baseline_packets, 'empty_room_dataset', quality)
                    if self.classifier:
                        self.classifier.set_reference(baseline_packets, 'empty_room_dataset')
                except ValueError as exc:
                    self.invalidate(str(exc), event['t'])
            elif name in ('dataset_reference_invalidated', 'calibration_requested',
                          'stream_failed', 'device_counter_reset'):
                self.invalidate(name, event['t'])
                if name == 'stream_failed':
                    self.disconnected = True
        self.advance_packets(now)
        if now >= disconnect and not self.disconnected:
            self.disconnected = True
            self.invalidate('injected terminal disconnect', now)
        fresh = bool(self.buffer and now-self.buffer[-1]['t'] <= 2)
        if not fresh and self.baseline is not None:
            self.invalidate('replay stream stale', now)
        return inference_step(list(self.buffer), now, self.motion, self.classifier, self.baseline,
                              connected=fresh and not self.disconnected,
                              receiver_id=self.receiver_id, mode=self.mode)

    def run(self, decisions=None):
        if not self.packets:
            return []
        decisions = decisions if decisions is not None else range(
            math.floor(self.packets[0]['t'])+1, math.ceil(self.packets[-1]['t'])+5)
        return [self.step(float(t)) for t in decisions]


def offline_parity(replay, decisions):
    """Check raw model probabilities against independent batch feature calls.

    Shared extraction is intentional. Smoothing is tested separately; it is not
    expected to equal raw predictions.
    """
    import numpy as np
    from csi_features import window_features, vector
    checks, maximum = 0, 0.
    for now in decisions:
        result = replay.step(float(now))
        prediction = result['trained']
        if not prediction or prediction['probabilities'] is None:
            continue
        b = replay.classifier.bundle
        _, features = window_features(list(replay.buffer), now-b['window_s'], now,
                                      replay.classifier.reference if b['uses_reference'] else None,
                                      enhanced=b.get('enhanced', False), spatial=b.get('spatial', False))
        expected = b['model'].predict_proba(np.array([vector(features, b['feature_names'])]))[0]
        maximum = max(maximum, float(np.max(np.abs(expected-prediction['probabilities']))))
        checks += 1
    return {'compared_decisions': checks, 'max_abs_probability_difference': maximum,
            'passed': checks > 0 and maximum < 1e-12}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path)
    p.add_argument('--cohort', help='Required logical cohort when replaying a model')
    p.add_argument('--drop-every', type=int)
    p.add_argument('--malformed-every', type=int)
    p.add_argument('--disconnect-at', type=float)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error('Replay outputs never overwrite; choose a new directory')
    packets, events, provenance = read_recording(args.recording)
    classifier = None
    if args.model:
        if not args.cohort:
            p.error('--cohort required with --model')
        from csi_live_model import LiveClassifier, load_bundle
        classifier = LiveClassifier(load_bundle(args.model, expected_cohort=args.cohort))
    faults = {name: getattr(args, name) for name in ('drop_every', 'malformed_every', 'disconnect_at')
              if getattr(args, name) is not None}
    runner = Replay(packets, events, provenance['receiver_id'], classifier, faults)
    results = runner.run()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'predictions.jsonl').open('x') as f:
        for row in results:
            f.write(json.dumps(row, allow_nan=False)+'\n')
    manifest = {**provenance, 'mode': runner.mode, 'faults': faults, 'decisions': len(results),
                'model_id': classifier.bundle['model_id'] if classifier else None,
                'model_state': {k: v for k, v in classifier.state().items() if k not in ('latest', 'history')}
                if classifier else None,
                'checkpoint_created': False, 'events': runner.audit,
                'note': 'Virtual-clock shared inference, not physical latency evidence. Only explicit dataset '
                        'empty references are restored. Legacy manual references are conservatively unavailable.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k: manifest[k] for k in ('mode', 'decisions', 'model_id', 'checkpoint_created')}, indent=2))


if __name__ == '__main__':
    main()
