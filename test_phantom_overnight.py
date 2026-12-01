"""Regression tests for the overnight-20261201 analysis pipeline.

Synthetic data only; no recordings are touched.
"""
import base64
import zlib

import numpy as np

import csi_metrics
from phantom_classroom_dataset import _decode_csi_z, _radar_vec
from phantom_rep_study_classroom import (REPS, _n_splits_grouped, run_cv,
                                         trial_grid, trial_labels)

CARRIERS = csi_metrics.CARRIERS


def _csi_hex(payload_bytes, rssi=-55, seq=1):
    raw = bytes([v & 0xFF for v in payload_bytes])
    b64 = base64.b64encode(raw).decode()
    head = f"CSI_B64,{seq},{rssi},0,0,0,0,0,0,0,0,0,{len(raw)},1,"
    crc = zlib.crc32(raw, zlib.crc32(head.encode()))
    text = f"{head}{crc:08x},{b64}"
    return text.encode().hex()


def test_csi_decode_roundtrip():
    payload = [(i * 7) % 256 for i in range(256)]
    z, rssi, ok = _decode_csi_z(_csi_hex(payload, rssi=-61))
    assert ok and rssi == -61
    assert z.shape == (56,) and z.dtype == np.complex64
    # first carrier k=-28: Python -28 % 64 == 36, so byte 2*(64+36)=200, Q at 201
    def s(v):
        return v - 256 if v > 127 else v
    assert z[0].real == s(payload[200]) and z[0].imag == s(payload[201])


def test_csi_decode_rejects_bad_crc():
    payload = [(i * 7) % 256 for i in range(256)]
    hx = _csi_hex(payload)
    raw = bytearray(bytes.fromhex(hx))
    raw[10] ^= 0x01  # corrupt one ASCII char inside the CRC'd head
    _z, _r, ok = _decode_csi_z(raw.hex())
    assert not ok


def test_csi_decode_rejects_garbage():
    assert _decode_csi_z("zzzz")[2] is False
    assert _decode_csi_z("")[2] is False


def test_radar_vec_fields():
    v = _radar_vec(dict(detection_distance_cm=250, moving_energy=12,
                        stationary_energy=3, moving_target=True,
                        stationary_target=False, reported_presence=True))
    assert v == [2.5, 12.0, 3.0, 1.0, 0.0, 1.0]
    assert _radar_vec(None) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_trial_labels_mapping():
    t = dict(occupant_count=0, participants={}, two_person_activity=None)
    assert trial_labels(t)["occ"] == "EMPTY"
    assert trial_labels(t)["cls3"] == "EMPTY"
    t = dict(occupant_count=1, participants={"P1": "walking"}, two_person_activity=None)
    lab = trial_labels(t)
    assert lab["cls3"] == "WALKING" and lab["movement"] == "moderate"
    assert lab["activity"] == "walking"
    t = dict(occupant_count=2, participants={"P1": "x", "P2": "y"},
             two_person_activity="both_sitting")
    lab = trial_labels(t)
    assert lab["occ"] == "OCCUPIED" and lab["cls3"] == "STATIONARY"
    assert lab["movement"] == "stationary"


def test_grid_and_windows_shape():
    rng = np.random.default_rng(0)
    n = 200
    t = np.arange(n, dtype=np.int64) * 50_000_000  # exactly 20 Hz
    z = rng.standard_normal((n, 56)) + 1j * rng.standard_normal((n, 56))
    g, gz, mask = trial_grid(z.astype(np.complex64), t)
    assert gz.shape[1] == 56 and mask.mean() > 0.99
    for rep in ("raw_amp", "common_mode", "norm_amp", "phase_diff_adj", "corr_eig",
                "stft", "autocorr", "periodicity", "temporal_var", "wavelet"):
        f = REPS[rep](gz, {})
        assert np.isfinite(f).all(), rep


def test_n_splits_grouped_uses_group_counts():
    y = np.array(["A"] * 99 + ["B"] * 6)
    g = np.array(["a1"] * 33 + ["a2"] * 33 + ["a3"] * 33 + ["b1"] * 2 + ["b2"] * 2 + ["b3"] * 2)
    assert _n_splits_grouped(y, g) == 3  # min over classes of GROUP counts (3), not 5


def test_run_cv_handles_degenerate_folds():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 8))
    y = np.array(["A"] * 36 + ["B"] * 4)
    g = np.array([f"a{i}" for i in range(9) for _ in range(4)] + ["b1"] * 2 + ["b2"] * 2)
    r = run_cv(X, y, g, seed=0)
    assert r is not None and 0.0 <= r["balanced_acc"] <= 1.0


def test_run_cv_rejects_single_class():
    assert run_cv(np.zeros((4, 3)), np.array(["A"] * 4), np.array(["a", "b", "c", "d"])) is None
