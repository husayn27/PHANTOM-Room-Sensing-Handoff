"""Synthetic software regressions only, never claims of human detection accuracy."""
import copy
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from csi_features import FEATURE_VERSION, FEATURE_SETS, build_reference
from csi_live_model import LiveClassifier, load_bundle
from test_presence import window_packets
from test_csi_live_hysteresis import ScriptedModel, shifted
from presence_cnn import paired_inputs, compare


def fixture_bundle():
    names = list(FEATURE_SETS['within'])
    model = RandomForestClassifier(n_estimators=2, random_state=0).fit(
        np.array([[0.] * len(names), [1.] * len(names)]), ['EMPTY', 'PERSON_WALKING'])
    return dict(model=model, feature_version=FEATURE_VERSION, feature_set='within',
                feature_names=names, classes=list(model.classes_), window_s=4., uses_reference=False,
                enhanced=False, spatial=False, task='walk-vs-empty',
                train_sessions=['A', 'B'], frozen_test_sessions=['T'],
                train_intervals=[dict(source='/synthetic/'+s, session_id=s, recording_id=s+'-R001',
                                     kind='capture', start=10, end=40) for s in ['A', 'B']],
                validation_summary={'macro_f1': .5}, split_sha256='0'*64,
                data_origin='operator_labeled_csi', cohort='test-fixture-only')


class ProvenanceTests(unittest.TestCase):
    def test_schema_origin_cohort_and_holdout_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            good = fixture_bundle()
            joblib.dump(good, p/'model.joblib')
            loaded = load_bundle(p, expected_cohort='test-fixture-only')
            self.assertEqual(len(loaded['model_id']), 16)
            with self.assertRaisesRegex(ValueError, 'cohort'):
                load_bundle(p, expected_cohort='rx-fixed-scale-v1')
            for changed in [dict(data_origin='synthetic'), dict(train_sessions=['A']),
                            dict(frozen_test_sessions=['A']), dict(enhanced=True),
                            dict(cohort=None), dict(spatial=True), dict(split_sha256=None)]:
                joblib.dump({**good, **changed}, p/'model.joblib')
                with self.assertRaises(ValueError):
                    load_bundle(p)

    def test_missing_window_breaks_challenger_chain(self):
        b = fixture_bundle()
        b['model'] = ScriptedModel([[.9, .1], [.1, .9]])
        live = LiveClassifier(b)
        live.update(window_packets(), 4.)
        self.assertIsNone(live.update([], 8.)['probabilities'])
        self.assertIsNone(live._displayed)
        result = live.update(shifted(window_packets(), 8.), 12.)
        self.assertEqual(result['label'], 'PERSON_WALKING')

    def test_invalid_probabilities_never_escape(self):
        for p in ([float('nan'), 0.], [-.1, 1.1], [.3, .3]):
            b = fixture_bundle()
            b['model'] = ScriptedModel([p])
            live = LiveClassifier(b)
            with self.assertRaisesRegex(ValueError, 'probabilities'):
                live.update(window_packets(), 4.)
            self.assertIsNone(live.latest)
            self.assertFalse(live.recent)

    def test_reference_age_and_replacement_reset(self):
        b = fixture_bundle()
        live = LiveClassifier(b)
        live._displayed = 'EMPTY'
        live.set_reference(window_packets(n=151), 'empty_room_dataset')
        self.assertIsNone(live._displayed)
        self.assertIsNotNone(live.reference)

    def test_twelve_second_live_window(self):
        b = fixture_bundle()
        b.update(window_s=12., model=ScriptedModel([[.9, .1]]))
        self.assertEqual(LiveClassifier(b).update(window_packets(n=60), 12.)['status'], 'ok')


class CnnComparisonTests(unittest.TestCase):
    def test_common_valid_rows_and_whole_session_exclusion(self):
        names = FEATURE_SETS['enhanced+spatial+reference']
        rows = []
        for sid in ('A', 'B', 'C'):
            for label in ('EMPTY', 'PERSON_STANDING', 'PERSON_WALKING'):
                rows.append(dict(session_id=sid, recording_id=sid+label, start_t=0, end_t=4.,
                                 packets=window_packets(), label=label, features={n: .1 for n in names}))
        rows.append({**rows[0], 'features': None})
        kept, tensors, excluded = paired_inputs(rows)
        self.assertEqual((len(kept), len(tensors), len(excluded)), (9, 9, 1))
        reports = compare(kept, tensors, ['T'], epochs=1)
        for r in reports:
            self.assertNotIn(r['held_session'], r['fit_sessions'])
            self.assertNotEqual(r['held_session'], r['early_stopping_session'])
            self.assertNotIn(r['early_stopping_session'], r['fit_sessions'])
            self.assertEqual(r['cnn']['windows'], r['rf']['windows'])
        with self.assertRaises(ValueError):
            compare(kept, tensors, ['A'], epochs=1)


if __name__ == '__main__':
    unittest.main()
