"""Phase-3 synthetic plumbing/regression tests. Not accuracy or hardware evidence."""
import copy
import json
import tempfile
import unittest
import threading
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np

from csi_evaluation import (validate_partition, validate_source_separation, recording_report,
                            probability_metrics, TemperatureCalibration, select_threshold)
from csi_fusion import ClockMap, ReceiverAligner, feature_fusion, decision_fusion, ExperimentalOccupancy
from csi_live_model import LiveClassifier
from csi_quality import approved_baseline, normalized_spectrum, assess_signal
from csi_replay import Replay, offline_parity
from csi_runtime import inference_step
from csi_signal import MotionIndicator
from csi_temporal import temporal_matrix
from csi_features import build_reference, window_quality
from test_presence import window_packets
from test_csi_phase2 import fixture_bundle
from presence_evaluate import frozen_inputs
from replay_dashboard import ReplayView, handler_for


def packets(n=200, receiver='rx'):
    return [dict(p, channel=11, receiver_id=receiver) for p in window_packets(n=n)]


def rows(sid='A'):
    return [{'session_id': sid, 'recording_id': sid+str(i//2), 'source': '/synthetic/'+sid,
             'label': ['EMPTY', 'PERSON_WALKING'][i//2], 'start_t': i*2., 'end_t': i*2.+4.,
             'features': {'shape_tstd_mean_db': float(i)}} for i in range(4)]


class EvaluationTests(unittest.TestCase):
    def test_partitions_reject_recording_session_source_and_time_overlap(self):
        a, b = rows('A'), rows('B')
        validate_partition(a, b)
        with self.assertRaises(ValueError):
            validate_partition(a, a)
        b = [{**r, 'source': a[0]['source']} for r in b]
        with self.assertRaises(ValueError):
            validate_partition(a, b)
        with self.assertRaises(ValueError):
            validate_partition(a, b, session_level=False)
        with self.assertRaises(ValueError):
            validate_source_separation(a, b)

    def test_recording_unit_and_unknown_denominators(self):
        r = rows()
        report = recording_report(r, ['EMPTY', 'EMPTY', 'UNKNOWN', 'PERSON_WALKING'],
                                  ['EMPTY', 'PERSON_WALKING'], repetitions=50)
        self.assertEqual(report['recording_metrics']['n'], 2)
        self.assertEqual(report['recording_metrics']['unknown_rate'], .5)
        self.assertEqual(report['recording_metrics']['per_class']['PERSON_WALKING']['false_negative_rate'], 1.)
        again = recording_report(r, ['EMPTY', 'EMPTY', 'UNKNOWN', 'PERSON_WALKING'],
                                 ['EMPTY', 'PERSON_WALKING'], repetitions=50)
        self.assertEqual(report, again)

    def test_calibration_rejects_fit_overlap_and_frozen_test(self):
        a, b = rows('A'), rows('B')
        p = np.array([[.8, .2], [.7, .3], [.2, .8], [.1, .9]])
        model = TemperatureCalibration().fit(p, b, a, ['T'])
        self.assertTrue(np.allclose(model.transform(p).sum(axis=1), 1))
        with self.assertRaises(ValueError):
            TemperatureCalibration().fit(p, b, a, ['B'])
        with self.assertRaises(ValueError):
            TemperatureCalibration().fit(p, a, a, ['T'])
        with self.assertRaises(ValueError):
            TemperatureCalibration().fit(p, b, a, ['A'])
        m = probability_metrics(p, [r['label'] for r in b], model.classes)
        self.assertTrue(np.isfinite(m['log_loss']))
        result = select_threshold(p, b, model.classes, fit_rows=a, calibration_sessions=['B'],
                                  frozen_test_sessions=['T'])
        self.assertIsNotNone(result['selected'])
        with self.assertRaises(ValueError):
            select_threshold(p, b, model.classes, fit_rows=a, calibration_sessions=['B'],
                             frozen_test_sessions=['B'])

    def test_temporal_context_has_no_future_or_cross_recording_samples(self):
        r = rows()
        first = temporal_matrix(r[:3], ['shape_tstd_mean_db'])
        all_rows = temporal_matrix(r, ['shape_tstd_mean_db'])
        self.assertEqual(first, all_rows[:3])
        self.assertEqual(all_rows[2][-1], 1.)  # new recording resets context

    def test_final_freeze_checks_split_calibration_and_checkpoint_hash(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'split.json').write_text(json.dumps({'test_sessions': ['T']}))
            (path/'model.joblib').write_text('synthetic bytes, never deserialized')
            (path/'protocol.json').write_text('{}')
            args = SimpleNamespace(dataset=path, model=path, protocol=path/'protocol.json')
            b = fixture_bundle()
            b['split_sha256'] = hashlib.sha256(json.dumps(['T']).encode()).hexdigest()
            protocol = {'frozen_test_sessions': ['T'], 'calibration_sessions': ['C']}
            before = frozen_inputs(args, b, protocol)
            (path/'model.joblib').write_text('changed synthetic bytes')
            self.assertNotEqual(before['model_sha256'], frozen_inputs(args, b, protocol)['model_sha256'])
            with self.assertRaises(ValueError):
                frozen_inputs(args, {**b, 'train_sessions': ['A', 'C']}, protocol)
            with self.assertRaises(ValueError):
                frozen_inputs(args, {**b, 'split_sha256': 'wrong'}, protocol)


class RuntimeTests(unittest.TestCase):
    def test_normalization_uses_fixed_reference_and_is_finite(self):
        p = packets()
        baseline = approved_baseline(p[:51], 'empty_room_dataset')
        before = copy.deepcopy(baseline)
        z = normalized_spectrum([a*2 for a in p[-1]['spectrum']], baseline)
        self.assertTrue(np.isfinite(z).all())
        self.assertGreater(np.median(z), 0)
        health = assess_signal([dict(q, t=q['t']+400) for q in p[:20]], 404.1, baseline)
        self.assertIn('baseline older', ' '.join(health['warnings']))
        self.assertEqual(before, baseline)
        self.assertFalse(health['automatic_recalibration'])

    def test_health_flags_loss_reset_identity_and_malformed(self):
        p = packets(20)
        self.assertTrue(assess_signal(p, 4.1, expected_receiver='rx')['valid'])
        for bad in (p[:5], [dict(q, receiver_id='other') for q in p],
                    [*p[:-1], dict(p[-1], spectrum=[float('nan')]*56)],
                    [*p[:-1], dict(p[-1], id=1)]):
            self.assertFalse(assess_signal(bad, 4.1, expected_receiver='rx')['valid'])
        self.assertFalse(window_quality([dict(q, channel=0) for q in p], .1, 4.1)['valid'])
        with self.assertRaises(ValueError):
            build_reference([None])

    def test_runtime_discards_future_and_cannot_promote_malformed(self):
        p = packets(40)
        b = inference_step(p, 4.1, MotionIndicator(), receiver_id='rx', mode='replay')
        a = inference_step(p[:20], 4.1, MotionIndicator(), receiver_id='rx', mode='replay')
        self.assertEqual(a['provisional']['score_db'], b['provisional']['score_db'])
        bad = [*p[:19], dict(p[19], spectrum=[float('nan')]*56)]
        r = inference_step(bad, 4.1, MotionIndicator(), receiver_id='rx')
        self.assertEqual(r['label'], 'UNKNOWN')
        self.assertIsNone(r['provisional']['score_db'])

    def test_replay_offline_probability_parity(self):
        live = LiveClassifier(fixture_bundle())
        replay = Replay(packets(), [], 'rx', live)
        result = offline_parity(replay, range(5, 30))
        self.assertTrue(result['passed'])
        self.assertEqual(result['max_abs_probability_difference'], 0.)

    def test_replay_faults_disconnect_and_reference_invalidation(self):
        p = packets()
        event = {'t': p[50]['t'], 'event': 'dataset_reference_completed',
                 'reference': {'start_t': p[0]['t'], 'end_t': p[50]['t'], 'duration_s': 10}}
        replay = Replay(p, [event], 'rx', faults={'disconnect_at': 20})
        results = replay.run()
        self.assertTrue(any(r['health']['baseline_status'] == 'approved_snapshot' for r in results))
        self.assertEqual(results[-1]['mode'], 'simulation')
        self.assertEqual(results[-1]['label'], 'UNKNOWN')
        self.assertFalse(results[-1]['health']['connected'])
        self.assertIsNone(replay.baseline)
        self.assertTrue(any('disconnect' in e['reason'] for e in replay.audit))
        for fault in ({'drop_every': 2}, {'malformed_every': 5}):
            r = Replay(p, [], 'rx', faults=fault).run()
            self.assertFalse(any(x['health']['valid'] for x in r))

    def test_failed_baseline_replacement_preserves_approved_reference(self):
        live = LiveClassifier(fixture_bundle())
        live.set_reference(packets(51), 'empty_room_dataset')
        previous = copy.deepcopy(live.reference)
        with self.assertRaises(ValueError):
            live.set_reference(packets(5), 'empty_room_dataset')
        self.assertEqual(previous, live.reference)

    def test_replay_rejects_reverse_decisions(self):
        replay = Replay(packets(), [], 'rx')
        replay.step(5.)
        with self.assertRaises(ValueError):
            replay.step(4.)

    def test_sparse_replay_preserves_reference_event_causality(self):
        p = packets(1000)
        event = {'t': p[50]['t'], 'event': 'dataset_reference_completed',
                 'reference': {'start_t': p[0]['t'], 'end_t': p[50]['t'], 'duration_s': 10}}
        replay = Replay(p, [event], 'rx')
        replay.step(180.)
        self.assertIsNotNone(replay.baseline)  # reference no longer in 600-packet buffer
        future = {**event, 'reference': {**event['reference'], 'end_t': 20.}}
        invalid = Replay(p, [future], 'rx')
        invalid.step(30.)
        self.assertIsNone(invalid.baseline)
        ended = Replay(p, [{'t': 12., 'event': 'stream_failed'}], 'rx')
        self.assertFalse(ended.step(30.)['health']['connected'])


class FusionTests(unittest.TestCase):
    def make_fusion(self):
        clocks = {r: ClockMap([(0, 100.), (1e6, 101.), (2e6, 102.)], 'host-A') for r in ('rx1', 'rx2')}
        baselines = {r: {**approved_baseline([dict(p, t=p['t']+90) for p in packets(51, r)],
                                           'empty_room_dataset'), 'time_domain': 'host-A'} for r in clocks}
        return ReceiverAligner(tuple(clocks), clocks, baselines)

    def test_alignment_receiver_normalization_and_missing_masks(self):
        fusion = self.make_fusion()
        for r in ('rx1', 'rx2'):
            for p in packets(40, r):
                fusion.add(r, p)
        snapshot = fusion.snapshot(108.)
        self.assertEqual(snapshot['values'].shape, (2, 20, 56))
        self.assertTrue(snapshot['mask'].all())
        self.assertEqual(feature_fusion(snapshot).shape, (226,))
        missing = self.make_fusion()
        for p in packets(40, 'rx1'):
            missing.add('rx1', p)
        self.assertIn('rx2', missing.snapshot(108.)['missing_receivers'])

    def test_clock_fit_future_and_reset_are_rejected(self):
        with self.assertRaises(ValueError):
            ClockMap([(0, 1), (1e6, 3), (2e6, 5)], 'host')
        fusion = self.make_fusion()
        with self.assertRaises(ValueError):
            fusion.snapshot(101.)
        p = packets(1, 'rx1')[0]
        fusion.add('rx1', p)
        with self.assertRaises(ValueError):
            fusion.add('rx1', p)

    def test_disagreement_missing_and_stale_decisions_are_unknown(self):
        classes = ['EMPTY', 'PERSON_WALKING']
        one = {'t': 10., 'classes': classes, 'probabilities': [.9, .1], 'quality_valid': True}
        two = {**one, 'probabilities': [.1, .9]}
        for d in ({'a': one}, {'a': one, 'b': two}, {'a': one, 'b': {**one, 't': 5.}}):
            self.assertEqual(decision_fusion(d, ['a', 'b'], classes, 10.)['label'], 'UNKNOWN')
        self.assertEqual(decision_fusion({'a': one, 'b': one}, ['a', 'b'], classes, 10.)['label'], 'EMPTY')

    def test_counting_disabled_even_after_synthetic_fit(self):
        x = np.arange(18).reshape(9, 2)
        labels = ['ZERO', 'ONE', 'MULTIPLE']*3
        sessions = ['A']*3 + ['B']*3 + ['C']*3
        scenarios = ['BOTH_STANDING', 'ONE_WALKING', 'BOTH_WALKING']*3
        count = ExperimentalOccupancy().fit(x, labels, sessions, scenarios)
        self.assertFalse(count.predict(x)['enabled'])
        self.assertTrue(np.allclose(count.research_probabilities(x).sum(axis=1), 1))


class ReplayDashboardTests(unittest.TestCase):
    def test_read_only_http_and_terminal_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            results = Replay(packets(30), [], 'rx', faults={'disconnect_at': 5.}).run()
            (path/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
            (path/'manifest.json').write_text(json.dumps({'source': folder, 'sha256': {},
                                                        'mode': 'simulation', 'receiver_id': 'rx'}))
            with patch('replay_dashboard.load_packets', return_value=packets(30)):
                view = ReplayView(path)
                state = view.state(elapsed=100.)
                self.assertTrue(state['read_only'])
                self.assertEqual(state['mode'], 'simulation')
                self.assertEqual(state['status'], 'Stopped')
                self.assertFalse(state['signal_health']['connected'])
                json.dumps(state, allow_nan=False)
                with self.assertRaises(ValueError):
                    ReplayView(path, start_t=float('nan'))
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(view))
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            url = 'http://127.0.0.1:'+str(server.server_address[1])
            try:
                with urllib.request.urlopen(url+'/state', timeout=2) as response:
                    self.assertTrue(json.load(response)['read_only'])
                with urllib.request.urlopen(url+'/', timeout=2) as response:
                    self.assertIn(b'acquisition-mode', response.read())
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(urllib.request.Request(url+'/calibrate', method='POST'), timeout=2)
                self.assertEqual(error.exception.code, 405)
                error.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
