"""Synthetic smoke tests for the optional 1D CNN. Never evidence of real accuracy."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import csi_cnn
from test_presence import window_packets


def synthetic_windows(n_per_class=6, window_s=4.0):
    """Two classes separable by construction: class 1 has a 30% attenuation band."""
    tensors, labels = [], []
    n = int(window_s * 5)
    for label in (0, 1):
        for i in range(n_per_class):
            packets = window_packets(n=n)
            rng = np.random.default_rng(i + label * 100)
            for p in packets:
                spectrum = np.array(p['spectrum']) * (1 + rng.normal(0, 0.02, 56))
                if label:
                    spectrum[20:36] *= 0.7
                p['spectrum'] = spectrum.tolist()
            quality, tensor = csi_cnn.window_tensor(packets, 0, window_s)
            assert quality['valid'], quality['reasons']
            tensors.append(tensor)
            labels.append(label)
    return tensors, labels


class CnnSmokeTests(unittest.TestCase):
    def test_window_tensor_shape_and_quality(self):
        quality, tensor = csi_cnn.window_tensor(window_packets(n=20), 0, 4.0)
        self.assertTrue(quality['valid'])
        self.assertEqual(tensor.shape, (56, 20))
        self.assertTrue(np.isfinite(tensor).all())
        bad, none_tensor = csi_cnn.window_tensor(window_packets(n=5), 0, 4.0)
        self.assertFalse(bad['valid'])
        self.assertIsNone(none_tensor)

    def test_forward_backward_and_overfit_tiny(self):
        torch = csi_cnn._torch()
        tensors, labels = synthetic_windows()
        model = csi_cnn.build_model(2)
        out = model(torch.from_numpy(np.stack(tensors)))
        self.assertEqual(tuple(out.shape), (len(tensors), 2))
        self.assertTrue(np.isfinite(out.detach().numpy()).all())
        before = [p.detach().clone() for p in model.parameters()]
        history = csi_cnn.fit(model, tensors, labels, epochs=40)
        self.assertLess(history[-1], history[0])
        self.assertLess(history[-1], 0.1)  # optimization sanity on separable synthetic data
        self.assertTrue(any(not np.allclose(a.numpy(), b.detach().numpy())
                            for a, b in zip(before, model.parameters())))
        probs = csi_cnn.probabilities(model, tensors)
        self.assertTrue((probs.sum(axis=1) - 1 < 1e-5).all())

    def test_save_load_round_trip_and_provenance_gate(self):
        tensors, labels = synthetic_windows(n_per_class=3)
        model = csi_cnn.build_model(2)
        csi_cnn.fit(model, tensors, labels, epochs=3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'cnn-smoke'
            meta = {'classes': ['EMPTY', 'PERSON_STANDING'], 'trained_on': 'synthetic',
                    'note': 'synthetic smoke bundle, not a real model'}
            csi_cnn.save_bundle(model, path, meta)
            with self.assertRaises(ValueError):
                csi_cnn.load_bundle(path)
            loaded, loaded_meta = csi_cnn.load_bundle(path, research_only=True)
            self.assertEqual(loaded_meta['classes'], ['EMPTY', 'PERSON_STANDING'])
            np.testing.assert_allclose(csi_cnn.probabilities(loaded, tensors),
                                       csi_cnn.probabilities(model, tensors), atol=1e-6)
            # A bundle without real training provenance must refuse to load as a model.
            bad = Path(folder)/'cnn-bad'
            csi_cnn.save_bundle(model, bad, {'classes': ['A', 'B'], 'trained_on': 'synthetic'})
            with self.assertRaises(ValueError):
                csi_cnn.load_bundle(bad)

    def test_session_partition_and_determinism(self):
        train, val = csi_cnn.session_partition(['S01'] * 3 + ['S03'] * 3, ['S03'], ['S05', 'S06'])
        self.assertFalse((train & val).any())
        for groups, held in [(['S01', 'S05'], ['S01']), (['S01'], ['S01'])]:
            with self.assertRaises(ValueError):
                csi_cnn.session_partition(groups, held, ['S05', 'S06'])
        x, y = synthetic_windows(3)
        outputs = []
        for _ in range(2):
            model = csi_cnn.build_model(2, seed=8)
            csi_cnn.fit(model, x, y, epochs=8, seed=9, validation=(x, y),
                        train_sessions=['A'], validation_sessions=['B'], min_delta=100, patience=2)
            self.assertEqual(model.training_diagnostics['epochs_run'], 3)
            self.assertTrue(model.training_diagnostics['restored_best'])
            outputs.append(csi_cnn.probabilities(model, x))
        np.testing.assert_array_equal(*outputs)
        with self.assertRaises(ValueError):
            csi_cnn.fit(model, x, y, validation=(x, y), train_sessions=['A'], validation_sessions=['A'])


if __name__ == '__main__':
    unittest.main()
