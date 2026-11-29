"""Presence pipeline checks on simulated raw recordings. Synthetic accuracy here only proves plumbing."""
import csv
import copy
import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

import presence_ml
from csi_collect import GUARD_SECONDS, LABELS, POSITIONS, Collection, schedule
from csi_dataset import AlignmentError, PacketCache, interval_manifest, load_packets, load_sessions, validate_intervals, verify_raw, windows
from csi_features import WITHIN_FEATURES, build_reference, window_features, window_quality
from csi_live_model import LiveClassifier, smooth
from csi_metrics import CARRIERS

HEADER = ('type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,not_sounding,aggregation,stbc,fec_coding,sgi,'
          'noise_floor,ampdu_cnt,channel,secondary_channel,local_timestamp,ant,sig_len,rx_format,len,first_word,data').split(',')


def amplitudes(label, t, rng, gain):
    base = [30 + 6 * math.sin(i / 5) for i in range(56)]
    if label in ('PERSON_STANDING', 'transition'):
        base = [a * (0.7 if 20 <= i < 36 else 1.0) for i, a in enumerate(base)]
    if label in ('PERSON_WALKING', 'transition'):
        f = 1.3
        base = [a * (1 + 0.35 * math.sin(2 * math.pi * f * t + i / 3)) for i, a in enumerate(base)]
    sway = 0.6 if label == 'PERSON_STANDING' else 0.25
    return [max(2.0, gain * a + rng.gauss(0, sway)) for a in base]


def payload(amps):
    data = [0] * 256
    for k, a in zip(CARRIERS, amps):
        i = 2 * (64 + k % 64)
        data[i], data[i + 1] = int(round(min(127, a) * 0.8)), int(round(min(127, a) * 0.6))
    return data


class Stream:
    """Writes packets.csv / timing.jsonl exactly as live_csi does."""

    def __init__(self, folder, rng, gain, drop=0.0):
        folder.mkdir(parents=True)
        self.folder, self.rng, self.gain, self.drop = folder, rng, gain, drop
        self.csv = (folder/'packets.csv').open('w', newline='')
        self.writer = csv.writer(self.csv)
        self.writer.writerow(HEADER)
        self.timing = (folder/'timing.jsonl').open('w')
        self.serial = (folder/'serial.txt').open('w')
        self.t, self.id, self.row = 0.0, 1, 0
        self.points = []

    def step(self, label):
        self.t += 0.2
        self.id += 1
        if self.rng.random() < self.drop:
            return None
        device = int(self.t * 1e6)
        values = ['CSI_DATA', str(self.id), '1a:00:00:00:00:00', str(-55 + self.rng.randint(-1, 1)), '11', '1', '0', '0', '1', '1',
                  '0', '0', '0', '0', '-97', '0', '11', '0', str(device), '0', '47', '1', '256', '1',
                  json.dumps(payload(amplitudes(label, self.t, self.rng, self.gain)), separators=(',', ':'))]
        self.writer.writerow(values)
        line = ','.join(values[:-1]) + ',"' + values[-1] + '"'
        self.serial.write(line + '\n')
        record = {'host_monotonic_ns': int(self.t * 1e9), 'row': self.row, 'id': self.id, 'device_us': device, 'rssi': int(values[3]),
                  'channel': 11, 't': self.t, 'device_unwrapped_us': device}
        self.timing.write(json.dumps(record) + '\n')
        self.row += 1
        point = {'t': self.t, 'id': self.id, 'rssi': int(values[3]), 'device_unwrapped_us': device,
                 'spectrum': [math.hypot(i, q) for i, q in amplitudes_from(values[-1])]}
        self.points.append(point)
        return point

    def close(self):
        for f in (self.csv, self.timing, self.serial):
            f.close()


def amplitudes_from(data):
    raw = json.loads(data)
    return [(raw[2 * (64 + k % 64)], raw[2 * (64 + k % 64) + 1]) for k in CARRIERS]


def simulate_session(root, dataset, session_id, per_class=2, seed=0, drop=0.0):
    rng = random.Random(seed)
    stream = Stream(root/'recordings'/f'live-{session_id}', rng, gain=rng.uniform(0.9, 1.1), drop=drop)
    collection = Collection(dataset, stream.folder, root)
    collection.start_session({'session_id': session_id, 'person_id': 'P01', 'layout_id': 'sim', 'per_class': per_class}, stream.t)
    collection.request_reference(stream.t)
    while collection.tick(stream.t) != 'begin_reference':
        stream.step('transition')
    collection.reference_started(stream.t)
    begin = stream.t
    ref = [p for p in (stream.step('EMPTY') for _ in range(51)) if p]
    collection.reference_completed({'start_t': ref[0]['t'], 'end_t': ref[-1]['t'], 'packets': len(ref), 'noise_db': 0, 'threshold_db': 1}, stream.t)
    assert ref[0]['t'] > begin
    while collection.pending:
        collection.start_recording(None, stream.t)
        while collection.active:
            active = collection.active
            label = active['label'] if active['phase'] == 'capture' else 'transition'
            point = stream.step(label)
            if point:
                collection.add(point)
            collection.tick(stream.t)
        for _ in range(10):
            stream.step('transition')
    collection.end_session(stream.t)
    stream.close()
    return stream


def window_packets(n=20, drop=(), reset_at=None, rate=5.0, motion=0.0):
    out = []
    for i in range(n):
        if i in drop:
            continue
        ident = i + 1 if reset_at is None or i < reset_at else i - reset_at + 1
        t = i / rate + 0.1
        out.append({'t': t, 'id': ident, 'rssi': -55, 'device_unwrapped_us': int(t * 1e6) if reset_at is None or i < reset_at else int((t - 3) * 1e6),
                    'spectrum': [30 * (1 + motion * math.sin(2 * math.pi * 1.2 * t + k / 4)) for k in range(56)]})
    return out


class FeatureTests(unittest.TestCase):
    def test_complete_window_is_valid_and_motion_raises_variance(self):
        _, still = window_features(window_packets(), 0, 4)
        _, moving = window_features(window_packets(motion=0.3), 0, 4)
        self.assertEqual(set(still), set(WITHIN_FEATURES))
        self.assertGreater(moving['tstd_mean_db'], still['tstd_mean_db'] + 1)

    def test_missing_packets_and_gaps_are_explicitly_invalid(self):
        quality, features = window_features(window_packets(drop=range(0, 6)), 0, 4)
        self.assertIsNone(features)
        self.assertFalse(quality['valid'])
        self.assertEqual(quality['packets'], 14)
        quality = window_quality(window_packets(drop=(8, 9, 10, 11, 12)), 0, 4)
        self.assertIn('gap', ' '.join(quality['reasons']))
        self.assertEqual(quality['counter_gaps'], 5)
        quality = window_quality(window_packets(drop=(4, 10)), 0, 4)
        self.assertTrue(quality['valid'])
        self.assertEqual(quality['counter_gaps'], 2)

    def test_counter_reset_invalidates_window(self):
        quality = window_quality(window_packets(reset_at=10), 0, 4)
        self.assertFalse(quality['valid'])
        self.assertEqual(quality['counter_resets'], 1)

    def test_host_gap_channel_change_and_bad_amplitudes_are_rejected(self):
        packets = window_packets()
        packets[10]['t'] = 3.5
        self.assertFalse(window_quality(packets, 0, 4)['valid'])
        packets = window_packets()
        packets[10]['channel'] = 6
        self.assertFalse(window_quality(packets, 0, 4)['valid'])
        packets = window_packets()
        packets[0]['spectrum'][0] = float('nan')
        quality, features = window_features(packets, 0, 4)
        self.assertFalse(quality['valid'])
        self.assertIsNone(features)

    def test_reference_cannot_span_reset(self):
        with self.assertRaisesRegex(ValueError, 'reset'):
            build_reference(window_packets(n=50, reset_at=25))

    def test_reference_features_and_minimum_reference(self):
        ref = build_reference(window_packets(n=40))
        _, features = window_features(window_packets(), 0, 4, ref)
        self.assertAlmostEqual(features['ref_shape_median_db'], 0, places=6)
        with self.assertRaises(ValueError):
            build_reference(window_packets(n=20))


class CollectionTests(unittest.TestCase):
    def test_schedule_is_balanced_in_blocks(self):
        items = schedule(5, seed=3)
        self.assertEqual(len(items), 15)
        for b in range(5):
            self.assertEqual(sorted(i['label'] for i in items[3 * b:3 * b + 3]), sorted(LABELS))

    def test_labels_guard_reference_and_requeue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            simulate_session(root, root/'ds', 'S01', per_class=1)
            sessions = load_sessions(root/'ds')
            recs = sessions['S01']['recordings']
            self.assertEqual(sorted(r['label'] for r in recs), sorted(LABELS))
            for r in recs:
                self.assertAlmostEqual(r['usable_start_t'] - r['capture_start_t'], GUARD_SECONDS)
                self.assertAlmostEqual(r['capture_end_t'] - r['usable_end_t'], GUARD_SECONDS)
                self.assertLess(r['reference']['end_t'], r['usable_start_t'])
                self.assertEqual(r['person_id'], 'none' if r['label'] == 'EMPTY' else 'P01')
                self.assertTrue(r['quality_ok'])
            collection = Collection(root/'ds', root/'recordings'/'live-S01', root)
            with self.assertRaises(ValueError):
                collection.start_session({'session_id': 'S01', 'person_id': 'P01', 'layout_id': 'sim'}, 0)
            collection.start_session({'session_id': 'S01', 'person_id': 'P01', 'layout_id': 'sim', 'resume': True}, 0)
            self.assertEqual(collection.pending, [])
            with self.assertRaises(ValueError):
                collection.start_recording(None, 0)

    def test_reference_loss_aborts_recording_and_flag_requeues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = Collection(root/'ds', root/'rec', root)
            c.start_session({'session_id': 'S09', 'person_id': 'P01', 'layout_id': 'sim', 'per_class': 1}, 0)
            c.request_reference(0)
            c.reference_started(15)
            c.reference_completed({'start_t': 15, 'end_t': 25, 'packets': 51}, 25)
            label = c.pending[0]['label']
            other = next(l for l in LABELS if l not in (label, 'EMPTY') and l != label)
            wrong = next(p for l, ps in POSITIONS.items() if l != label for p in ps if l == other)
            with self.assertRaises(ValueError):
                c.start_recording(wrong, 30)
            c.start_recording(None, 30)
            c.reference_lost('Device restarted.', 50)
            self.assertIsNone(c.active)
            self.assertIsNone(c.reference)
            self.assertEqual(c.pending[0]['label'], label)
            c.request_reference(60)
            c.reference_started(75)
            c.reference_completed({'start_t': 75, 'end_t': 85, 'packets': 51}, 85)
            c.start_recording(None, 90)
            t = 90
            while c.active:
                t += 0.2
                c.add({'t': t, 'id': int(t * 5)})
                c.tick(t)
            self.assertTrue(c.last_completed['quality_ok'])
            c.flag_last('not in position', t)
            self.assertEqual(c.pending[-1]['label'], label)
            events = [json.loads(l)['event'] for l in (root/'ds'/'S09'/'labels.jsonl').read_text().splitlines()]
            self.assertIn('recording_aborted', events)
            self.assertIn('recording_flagged', events)
            self.assertEqual(load_sessions(root/'ds')['S09']['recordings'][0]['flagged'], 'not in position')

    def test_low_packet_rate_is_requeued(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = Collection(root/'ds', root/'rec', root)
            c.start_session({'session_id': 'S08', 'person_id': 'P01', 'layout_id': 'sim', 'per_class': 1}, 0)
            c.reference = {'reference_id': 'r'}
            c.start_recording(None, 0)
            t = 0
            while c.active:
                t += 0.5
                c.add({'t': t, 'id': int(t * 5)})
                c.tick(t)
            self.assertFalse(c.last_completed['quality_ok'])
            self.assertEqual(len(c.pending), 3)


class LoaderTests(unittest.TestCase):
    def test_reference_provenance_and_session_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            simulate_session(root, root/'ds', 'S01', per_class=1)
            sessions = load_sessions(root/'ds')
            validate_intervals(interval_manifest(sessions, list(sessions), root))
            clone = copy.deepcopy(sessions['S01'])
            clone['session_id'] = 'S02'
            for r in clone['recordings']:
                r['session_id'] = 'S02'
                r['recording_id'] = r['recording_id'].replace('S01', 'S02')
            sessions['S02'] = clone
            with self.assertRaisesRegex(ValueError, 'Leakage'):
                validate_intervals(interval_manifest(sessions, list(sessions), root))
            del sessions['S02']
            sessions['S01']['recordings'][0]['reference'] = {
                **sessions['S01']['recordings'][0]['reference'], 'reference_id': 'other-session-reference'}
            with self.assertRaisesRegex(ValueError, 'reference must'):
                interval_manifest(sessions, list(sessions), root)

    def test_reference_cannot_overlap_any_labeled_capture(self):
        spans = [{'source': '/raw', 'session_id': 'S01', 'kind': 'capture', 'start': 10, 'end': 40},
                 {'source': '/raw', 'session_id': 'S01', 'kind': 'reference', 'start': 20, 'end': 30}]
        with self.assertRaisesRegex(ValueError, 'Leakage'):
            validate_intervals(spans)

    def test_raw_rows_are_verified_and_misalignment_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream = Stream(root/'rec', random.Random(1), 1.0)
            for _ in range(30):
                stream.step('EMPTY')
            stream.writer.writerow(HEADER)
            for _ in range(10):
                stream.step('EMPTY')
            stream.close()
            packets = load_packets(root/'rec')
            self.assertEqual(len(packets), 40)
            self.assertTrue(np.allclose(packets[5]['spectrum'], stream.points[5]['spectrum']))
            self.assertTrue(verify_raw(root/'rec')['ok'])
            lines = (root/'rec'/'timing.jsonl').read_text().splitlines()
            (root/'rec'/'timing.jsonl').write_text('\n'.join(lines[:3] + lines[4:5] + lines[3:4] + lines[5:]) + '\n')
            with self.assertRaises(AlignmentError):
                load_packets(root/'rec')


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.ds = cls.root/'ds'
        for i, sid in enumerate(('S01', 'S02', 'S03', 'S04')):
            simulate_session(cls.root, cls.ds, sid, per_class=2, seed=i, drop=0.03)
        cls.old_grid = presence_ml.GRID
        presence_ml.GRID = {'feature_set': ('within', 'within+reference'), 'max_depth': (None,), 'min_samples_leaf': (1,), 'max_features': ('sqrt',)}

    @classmethod
    def tearDownClass(cls):
        presence_ml.GRID = cls.old_grid
        cls.tmp.cleanup()

    def run_cli(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return presence_ml.main(['--dataset', str(self.ds), '--root', str(self.root), *argv])

    def test_end_to_end_split_train_evaluate(self):
        with self.assertRaises(SystemExit):
            self.run_cli('train', '--task', 'walk-vs-empty', '--output', str(self.root/'m0'))
        self.assertEqual(self.run_cli('split', '--test-sessions', 'S04'), 0)
        with self.assertRaises(SystemExit):
            self.run_cli('split', '--test-sessions', 'S03')
        for task in ('walk-vs-empty', 'three-class'):
            out = self.root/f'model-{task}'
            original_get = PacketCache.get
            def no_test_reads(cache, source):
                self.assertNotIn('live-S04', source, 'Training read held-out raw packets')
                return original_get(cache, source)
            with patch.object(PacketCache, 'get', no_test_reads):
                self.assertEqual(self.run_cli('train', '--task', task, '--output', str(out)), 0)
            with self.assertRaises(SystemExit):
                self.run_cli('train', '--task', task, '--output', str(out))
            meta = json.loads((out/'metadata.json').read_text())
            self.assertEqual(meta['train_sessions'], ['S01', 'S02', 'S03'])
            self.assertNotIn('S04', {r.split('-R')[0] for r in meta['train_recordings']})
            self.assertIn('threshold_baseline', meta['validation'])
            self.assertEqual(self.run_cli('evaluate', '--model', str(out)), 0)
            result = json.loads(next(out.glob('evaluation-*.json')).read_text())
            rf = result['report']['random_forest']
            self.assertEqual(result['summary']['test_sessions'], ['S04'])
            for key in ('confusion_matrix', 'per_class', 'empty_false_positive_rate'):
                self.assertIn(key, rf)
            self.assertGreater(result['report']['latency_ms']['windows_timed'], 0)
            self.assertGreater(rf['macro_f1'], 0.9)
            self.assertIn('MISSING', result['report']['live_policy']['confusion_columns'])
            self.assertIn('UNCERTAIN', result['report']['live_policy']['confusion_columns'])

            bundle = __import__('csi_live_model').load_bundle(out)
            self.assertIsNotNone(bundle['latest_evaluation'])
            sessions = load_sessions(self.ds)
            rows = [r for r in windows(sessions, ['S04'], self.root) if r['features'] and r['label'] in bundle['classes']]
            live = LiveClassifier(bundle)
            if bundle['uses_reference']:
                self.assertEqual(live.update(rows[0]['packets'], rows[0]['end_t'])['status'], 'reference_needed')
                live.reference = rows[0]['reference']
            first = live.update(rows[0]['packets'], rows[0]['end_t'])
            self.assertEqual(first['status'], 'ok')
            self.assertAlmostEqual(sum(first['smoothed']), 1)
            gap = live.update(rows[0]['packets'][:5], rows[0]['end_t'])
            self.assertEqual(gap['status'], 'insufficient')
            self.assertIsNone(gap['smoothed'])
            live.clear_reference()
            self.assertIsNone(live.latest)

    def test_smoothing_does_not_hide_new_uncertainty_or_disagreement(self):
        classes = ['EMPTY', 'PERSON_WALKING']
        previous = [{'probabilities': [0.95, 0.05]}] * 2
        for newest in ([0.5, 0.5], [0.05, 0.95]):
            _, label = smooth(previous + [{'probabilities': newest}], classes)
            self.assertEqual(label, 'UNCERTAIN')

    def test_smoothing_reports_uncertainty(self):
        class Even:
            def predict_proba(self, x):
                return np.array([[0.5, 0.5]])
        bundle = {'model': Even(), 'classes': ['EMPTY', 'PERSON_WALKING'], 'window_s': 4.0, 'uses_reference': False,
                  'feature_names': list(WITHIN_FEATURES)}
        live = LiveClassifier(bundle)
        result = live.update(window_packets(), 4.1)
        self.assertEqual(result['label'], 'UNCERTAIN')
        self.assertEqual(result['smoothed'], [0.5, 0.5])


if __name__ == '__main__':
    unittest.main()
