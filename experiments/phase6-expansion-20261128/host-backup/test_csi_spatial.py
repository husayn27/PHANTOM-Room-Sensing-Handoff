"""Tests for the additive spatial/persistence feature set (experiments/overnight-20261119).

Synthetic software checks only, never evidence of real presence/counting performance.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from csi_collect import ALL_LABELS
from csi_dataset import load_sessions, windows
from csi_features import (FEATURE_SETS, MOTION_FEATURES, REFERENCE_FEATURES, SPATIAL_FEATURES,
                          WINDOW_CHOICES, WITHIN_FEATURES, build_reference, window_features)
from csi_live_model import LiveClassifier
from test_csi_extensions import extended_session
from test_presence import window_packets


def standing_packets(n=20):
    """Flat spectrum with a 30% attenuation band on subcarriers 20-35, like a body shadow."""
    out = window_packets(n)
    for p in out:
        p['spectrum'] = [a * 0.7 if 20 <= k < 36 else a for k, a in enumerate(p['spectrum'])]
    return out


class SpatialFeatureTests(unittest.TestCase):
    def setUp(self):
        self.reference = build_reference(window_packets(n=40))

    def test_spatial_features_present_and_finite(self):
        quality, f = window_features(window_packets(n=20), 0, 4, self.reference,
                                     enhanced=True, spatial=True)
        self.assertTrue(quality['valid'])
        for name in SPATIAL_FEATURES:
            self.assertIn(name, f)
        self.assertTrue(np.isfinite([f[name] for name in SPATIAL_FEATURES]).all())
        self.assertEqual(set(f), set(FEATURE_SETS['enhanced+spatial+reference']))

    def test_spatial_requires_reference(self):
        with self.assertRaises(ValueError):
            window_features(window_packets(n=20), 0, 4, None, spatial=True)

    def test_body_shadow_raises_spatial_features(self):
        _, standing = window_features(standing_packets(), 0, 4, self.reference, spatial=True)
        _, empty = window_features(window_packets(n=20), 0, 4, self.reference, spatial=True)
        # 30% attenuation is a -3.1 dB shift on 16 of 56 subcarriers.
        self.assertGreater(standing['top5_abs_delta_db'], 2.5)
        self.assertGreater(standing['max_abs_delta_db'], 2.5)
        self.assertGreater(standing['profile_selectivity_db'], empty['profile_selectivity_db'])
        self.assertGreaterEqual(standing['longest_exceed_run_s'], 3)
        self.assertLess(empty['top5_abs_delta_db'], 0.5)
        self.assertEqual(empty['longest_exceed_run_s'], 0)

    def test_existing_feature_sets_unchanged_by_spatial_option(self):
        _, f = window_features(window_packets(n=20), 0, 4, self.reference, enhanced=True)
        self.assertEqual(set(f), set(WITHIN_FEATURES + MOTION_FEATURES + REFERENCE_FEATURES))
        self.assertEqual(set(FEATURE_SETS['within']), set(WITHIN_FEATURES))
        self.assertIn('enhanced+spatial+reference', FEATURE_SETS)

    def test_twelve_second_window_choice(self):
        self.assertIn(12.0, WINDOW_CHOICES)
        quality, f = window_features(window_packets(n=60), 0, 12, self.reference,
                                     enhanced=True, spatial=True)
        self.assertTrue(quality['valid'])
        self.assertIsNotNone(f)

    def test_spatial_set_flows_through_dataset_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ds = extended_session(root, 'S1')
            sessions = load_sessions(ds)
            rows = windows(sessions, ['S1'], root, window_s=12.0, spatial=True, enhanced=True)
            self.assertTrue(rows)
            self.assertTrue(all(r['features'] for r in rows))
            for name in SPATIAL_FEATURES:
                self.assertIn(name, rows[0]['features'])

    def test_live_classifier_recomputes_spatial_features_for_spatial_bundle(self):
        calls = []
        import csi_features
        original = csi_features.spatial_features

        def spy(packets, start, end, reference):
            calls.append(1)
            return original(packets, start, end, reference)

        class DummyModel:
            classes_ = ['EMPTY', 'PERSON_STANDING']

            def predict_proba(self, x):
                return np.array([[0.8, 0.2]])

        bundle = {'model': DummyModel(), 'classes': ['EMPTY', 'PERSON_STANDING'],
                  'uses_reference': True, 'spatial': True, 'enhanced': True, 'window_s': 4.0,
                  'feature_names': list(FEATURE_SETS['enhanced+spatial+reference']),
                  'baseline_s': None}
        live = LiveClassifier(bundle)
        live.set_reference(window_packets(n=40), 'empty_room_dataset')
        csi_features.spatial_features = spy
        try:
            result = live.update(window_packets(n=20), 4.0)
        finally:
            csi_features.spatial_features = original
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['raw_label'], 'EMPTY')
        self.assertTrue(calls, 'spatial features must be recomputed live for spatial bundles')


if __name__ == '__main__':
    unittest.main()
