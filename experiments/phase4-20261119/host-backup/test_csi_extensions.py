"""Synthetic software checks only, never evidence of real presence/counting performance."""
import contextlib
import copy
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from csi_baseline import assess_baseline
from csi_collect import ALL_LABELS, Collection, schedule
from csi_dataset import load_sessions, windows, PacketCache, load_packets, AlignmentError
from csi_features import FEATURE_SETS, build_reference, window_features, vector
from csi_hierarchy import HierarchicalRF, motion_labels
from csi_live_model import LiveClassifier, load_bundle
from csi_metrics import Calibration
from csi_signal import MotionIndicator
from test_presence import Stream, window_packets
import presence_ml
import presence_compare


def extended_session(root, sid):
    ds = root/'ds'
    stream = Stream(root/'recordings'/sid, random.Random(4), 1.)
    c = Collection(ds, stream.folder, root)
    c.start_session({'session_id': sid, 'person_id': 'A', 'second_person_id': 'B',
                     'layout_id': 'test', 'include_two': True, 'per_class': 3}, 0)
    c.request_reference(0, 30)
    while c.tick(stream.t) != 'begin_reference':
        stream.step('EMPTY')
    c.reference_started(stream.t)
    ref = [stream.step('EMPTY') for _ in range(151)]
    c.reference_completed({'start_t': ref[0]['t'], 'end_t': ref[-1]['t'], 'packets': len(ref),
                            'duration_s': 30, 'noise_db': 0, 'threshold_db': 1}, stream.t)
    while c.pending:
        c.start_recording(None, stream.t)
        while c.active:
            point = stream.step(c.active['label'])
            c.add(point)
            c.tick(stream.t)
        for _ in range(5):
            stream.step('EMPTY')
    c.end_session(stream.t)
    stream.close()
    return ds


class SignalBaselineTests(unittest.TestCase):
    def test_empty_session_metadata_does_not_count_as_training_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            collection = Collection(root/'ds', root/'raw', root)
            for sid in ('A1', 'A2'):
                collection.start_session({'session_id': sid, 'person_id': 'P1', 'layout_id': 'fixed'}, 0)
                collection.end_session(1)
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                presence_ml.main(['--dataset', str(root/'ds'), '--root', str(root), 'status'])
            self.assertIn('3 more training session(s) with usable recordings', text.getvalue())

    def test_completed_interval_snapshot_ignores_inflight_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            s = Stream(root/'raw', random.Random(4), 1.)
            for _ in range(30):
                s.step('EMPTY')
            s.close()
            # An in-flight/unmatched row after the completed interval is not training data.
            with (root/'raw'/'timing.jsonl').open('a') as file:
                file.write(json.dumps({'t': 100, 'row': 999, 'id': 999, 'device_us': 100})+'\n')
            self.assertEqual(len(load_packets(root/'raw', until_t=4.1)), 20)
            with self.assertRaises(AlignmentError):
                load_packets(root/'raw')
    def test_provisional_has_no_class_probabilities_and_expires(self):
        m = MotionIndicator()
        still = window_packets()
        moving = window_packets(motion=.6)
        for p in still + moving:
            p['channel'] = 11
        self.assertEqual(m.update(still, 4)['label'], 'LOW_MOTION')
        result = m.update(moving, 4)
        self.assertEqual(result['label'], 'MOTION_LIKELY')
        self.assertIsNone(result['probabilities'])
        self.assertEqual(m.update(moving, 10)['label'], 'INSUFFICIENT_DATA')

    def test_baseline_durations_robust_stats_and_contamination(self):
        for duration in (10, 30):
            points = window_packets(n=duration * 5 + 1)
            result = assess_baseline(points, duration)
            self.assertTrue(result['accepted'])
            self.assertEqual(len(result['robust']['mad_db']), 56)
            self.assertEqual(len(result['robust']['iqr_db']), 56)
            bad = window_packets(n=duration * 5 + 1, motion=.8)
            self.assertFalse(assess_baseline(bad, duration)['accepted'])
            self.assertFalse(assess_baseline(points[::2], duration)['accepted'])
        with self.assertRaises(ValueError):
            build_reference(window_packets(n=51), 30)

    def test_one_motion_spike_rejected_and_no_automatic_baseline(self):
        points = window_packets(n=151)
        points[60]['spectrum'] = [100.] * 28 + [1.] * 28
        self.assertFalse(assess_baseline(points, 30)['accepted'])
        cal = Calibration()
        for p in points:
            p['channel'] = 11
            cal.add(p)
        self.assertIsNone(cal.reference)

    def test_calibration_thirty_seconds_and_rejection(self):
        cal = Calibration()
        cal.begin(0, 30)
        for p in window_packets(n=152):
            p['channel'] = 11
            cal.add(p)
            if p['t'] < 30:
                self.assertIsNone(cal.reference)
        self.assertIsNotNone(cal.reference)
        self.assertEqual(cal.state()['duration_s'], 30)
        cal.begin(0, 10)
        for p in window_packets(n=52, motion=.8):
            p['channel'] = 11
            cal.add(p)
        self.assertIsNone(cal.reference)
        self.assertFalse(cal.state()['baseline_quality']['accepted'])

    def test_feature_windows_finite_and_motion_sensitive(self):
        for duration in (2., 4., 8.):
            p = window_packets(n=int(duration * 5), motion=.3)
            quality, f = window_features(p, 0, duration, enhanced=True)
            self.assertTrue(quality['valid'])
            self.assertTrue(np.isfinite(vector(f, FEATURE_SETS['enhanced'])).all())
            self.assertGreater(f['derivative_rms_db_s'], 0)
            self.assertLessEqual(abs(f['autocorr_lag5']), 1 + 1e-9)

    def test_manual_reference_cannot_erase_presence_for_rf(self):
        live = LiveClassifier({'model': None, 'classes': ['EMPTY', 'PERSON_WALKING'], 'uses_reference': True})
        live.set_reference(window_packets(n=151), 'manual')
        self.assertIsNone(live.reference)


class OccupancyComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        for sid in ('A1', 'A2', 'T1'):
            cls.ds = extended_session(cls.root, sid)
        with contextlib.redirect_stdout(io.StringIO()):
            presence_ml.main(['--dataset', str(cls.ds), '--root', str(cls.root),
                              'split', '--test-sessions', 'T1'])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_two_person_participants_scenarios_and_guards(self):
        sessions = load_sessions(self.ds)
        records = [r for r in sessions['A1']['recordings'] if r['label'] == 'TWO_PEOPLE']
        self.assertEqual({r['scenario'] for r in records}, {'BOTH_STANDING', 'ONE_WALKING', 'BOTH_WALKING'})
        self.assertTrue(all(r['participant_ids'] == ['A', 'B'] for r in records))
        self.assertTrue(all(r['usable_start_t'] - r['capture_start_t'] == 2 for r in records))
        for block in range(3):
            self.assertEqual({r['label'] for r in schedule(3, 1, labels=ALL_LABELS)[block*4:(block+1)*4]}, set(ALL_LABELS))

    def test_reject_duplicate_two_participant_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            c = Collection(Path(folder)/'ds', Path(folder)/'raw', Path(folder))
            with self.assertRaises(ValueError):
                c.start_session({'session_id': 'X', 'person_id': 'A', 'second_person_id': 'A',
                                 'layout_id': 'fixed', 'include_two': True}, 0)

    def test_pairing_and_hierarchy_probabilities(self):
        sessions = load_sessions(self.ds)
        configs = presence_compare.variants('four-class')
        rows, quality = presence_compare.paired_windows(sessions, ['A1'], self.root, configs, 'four-class')
        endpoints = [{presence_compare.key(r) for r in group} for group in rows]
        self.assertTrue(all(k == endpoints[0] for k in endpoints))
        self.assertTrue(all(q['common_windows'] > 0 for q in quality))
        config, data = configs[-1], rows[-1]
        model = presence_ml.fit_model(config, data, jobs=1)
        x = presence_ml.matrix(data, FEATURE_SETS[config['feature_set']])
        proba = model.predict_proba(x)
        self.assertEqual(proba.shape[1], 4)
        self.assertTrue(np.allclose(proba.sum(axis=1), 1))
        self.assertEqual(set(model.classes_), set(ALL_LABELS))
        invalid = copy.deepcopy(data)
        next(r for r in invalid if r['label'] == 'TWO_PEOPLE')['scenario'] = None
        with self.assertRaises(ValueError):
            motion_labels(invalid)

    def test_comparison_train_test_and_live_schema(self):
        out = self.root/'experiment'
        options = presence_compare.variants('four-class')
        # Two real pipeline configurations, fewer candidates for fast software regression.
        configs = [options[0], options[-1]]
        original_get = PacketCache.get
        def no_test_read(cache, source):
            self.assertNotIn('recordings/T1', source)
            return original_get(cache, source)
        with patch.object(presence_compare, 'variants', return_value=configs), patch.object(PacketCache, 'get', no_test_read):
            with contextlib.redirect_stdout(io.StringIO()):
                presence_compare.main(['--dataset', str(self.ds), '--root', str(self.root), 'train',
                                       '--task', 'four-class', '--output', str(out)])
        plan = json.loads((out/'comparison.json').read_text())
        report_path = self.root/'report.json'
        with contextlib.redirect_stdout(io.StringIO()):
            presence_compare.main(['--dataset', str(self.ds), '--root', str(self.root), 'evaluate',
                                   '--experiment', str(out), '--output', str(report_path)])
        result = json.loads(report_path.read_text())
        self.assertEqual(result['selected_on_validation'], plan['selected_on_validation'])
        self.assertTrue(result['test_does_not_select'])
        for report in result['reports']:
            self.assertIn('standing_walking', report)
            self.assertIn('one_vs_two', report)
            self.assertIn('uncertainty_rate', report['live_policy'])
        bundle = load_bundle(out/'candidate-01')
        rows = windows(load_sessions(self.ds), ['T1'], self.root, window_s=bundle['window_s'],
                       baseline_s=bundle['baseline_s'], enhanced=bundle['enhanced'])
        live = LiveClassifier(bundle)
        live.reference = rows[0]['reference']
        self.assertEqual(live.update(rows[0]['packets'], rows[0]['end_t'])['status'], 'ok')
        self.assertEqual(live.update([], rows[0]['end_t'] + 20)['status'], 'insufficient')
        broken = copy.deepcopy(bundle)
        broken['feature_names'] = ['wrong']
        path = self.root/'broken-model'
        path.mkdir()
        import joblib
        joblib.dump(broken, path/'model.joblib')
        with self.assertRaisesRegex(ValueError, 'schema'):
            load_bundle(path)


if __name__ == '__main__':
    unittest.main()
