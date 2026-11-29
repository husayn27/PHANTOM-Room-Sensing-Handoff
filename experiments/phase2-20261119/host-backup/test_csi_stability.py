"""Tests for csi_stability profile diagnostics. Synthetic packets only."""
import math
import unittest

import numpy as np

from csi_stability import profile_diagnostics, split_half_correlation

RATE = 5
CARRIERS = 56


def packet(t, i, amplitudes):
    return {'t': t, 'id': i, 'rssi': -55, 'channel': 11,
            'device_unwrapped_us': int(t * 1e6), 'spectrum': list(amplitudes)}


def make_span(t0, seconds, base, noise=0.02, shift=None, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(int(seconds * RATE)):
        t = t0 + i / RATE
        amps = np.array(base, dtype=float)
        if shift is not None:
            amps = amps * (10 ** (np.array(shift) / 20))
        amps = amps * (10 ** (rng.normal(0, noise, CARRIERS) / 20))
        out.append(packet(t, i, amps))
    return out


def reference_from(packets):
    spectra = np.array([p['spectrum'] for p in packets])
    ref = np.median(20 * np.log10(np.maximum(1.0, spectra)), axis=0)
    return {'reference_db': list(ref)}


class StabilityTests(unittest.TestCase):
    def test_stable_shift_scores_high(self):
        rng = np.random.default_rng(1)
        base = rng.uniform(20, 60, CARRIERS).tolist()
        ref_pk = make_span(0, 30, base, seed=1)
        reference = reference_from(ref_pk)
        shift = rng.normal(0, 0.5, CARRIERS)  # fixed dB shift pattern
        test_pk = make_span(40, 26, base, shift=shift, seed=2)
        diag = profile_diagnostics(test_pk, 40, 66, reference)
        self.assertGreater(diag['split_half_correlation'], 0.9)
        self.assertGreater(diag['rms_db'], 0.3)
        self.assertNotIn('profile not temporally stable within the interval', diag['flags'])

    def test_unstable_subcarrier_overlap_flag(self):
        rng = np.random.default_rng(2)
        base = rng.uniform(20, 60, CARRIERS).tolist()
        ref_pk = make_span(0, 30, base, noise=0.01, seed=3)
        reference = reference_from(ref_pk)
        # Window where a few subcarriers fluctuate wildly AND dominate the profile.
        packets = []
        for i in range(int(26 * RATE)):
            t = 40 + i / RATE
            amps = np.array(base, dtype=float)
            for k in range(5):
                amps[k] *= 10 ** (rng.normal(1.5, 2.5) / 20)
            amps += rng.normal(0, 0.3, CARRIERS)
            packets.append(packet(t, i, np.maximum(1, amps)))
        diag = profile_diagnostics(packets, 40, 66, reference)
        self.assertGreaterEqual(diag['overlap_strong_unstable'], 3)
        self.assertIn('strongest subcarriers are also the most unstable', diag['flags'])

    def test_drift_alignment_flag_and_band_edge(self):
        rng = np.random.default_rng(3)
        base = rng.uniform(20, 60, CARRIERS).tolist()
        ref_pk = make_span(0, 30, base, noise=0.01, seed=4)
        reference = reference_from(ref_pk)
        drift = np.zeros(CARRIERS)
        drift[48:] = 0.8  # band-edge drift mode
        test_pk = make_span(40, 26, base, shift=drift, noise=0.02, seed=5)
        diag = profile_diagnostics(test_pk, 40, 66, reference,
                                   drift_vector=drift)
        self.assertGreater(diag['band_edge_energy_fraction'], 0.8)
        self.assertIn('response concentrated in band-edge subcarriers (drift/AGC-prone)', diag['flags'])
        self.assertGreater(diag['drift_alignment_r'], 0.9)
        self.assertIn('profile aligned with empty-room drift mode', diag['flags'])

    def test_split_half_needs_packets(self):
        base = np.full(CARRIERS, 30.0)
        ref_pk = make_span(0, 30, base.tolist(), seed=6)
        reference = reference_from(ref_pk)
        few = make_span(40, 1.0, base.tolist(), seed=7)
        self.assertIsNone(split_half_correlation(few, 40, 44, reference))


if __name__ == '__main__':
    unittest.main()
