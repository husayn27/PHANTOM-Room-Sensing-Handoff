"""Tests for phantom_csi20 (native 20 Hz CSI signal processing)."""
import base64
import json
import math
import zlib

import numpy as np
import pytest

import csi_metrics
import phantom_csi20 as m


def make_payload(seed=0):
    rng = np.random.default_rng(seed)
    return [int(v) for v in rng.integers(-128, 128, 256)]


def make_b64_line(seq, device_us, payload, rssi=-60):
    b64 = base64.b64encode(bytes(v & 0xFF for v in payload)).decode()
    head = f"CSI_B64,{seq},{rssi},11,1,0,0,0,-97,11,0,{device_us},256,1,".encode()
    crc = zlib.crc32(base64.b64decode(b64), zlib.crc32(head))
    return (head + f"{crc:08x},{b64}\r\n".encode()).decode()


def make_events(tmp_path, packets):
    """packets: list of (seq, device_us, payload, rssi). Returns events.jsonl path."""
    lines = []
    for i, (seq, dev, payload, rssi) in enumerate(packets):
        raw = make_b64_line(seq, dev, payload, rssi)
        spectrum = [math.hypot(payload[2 * (64 + k % 64)], payload[2 * (64 + k % 64) + 1])
                    for k in csi_metrics.CARRIERS]
        payload_obj = dict(device_us=dev, epoch=1, host_ns=1_000_000_000 + i * 50_000_000,
                           identity="e0:8c:fe:e6:79:d0", raw_hex=raw.encode().hex(),
                           sensor="csi1", sequence=seq,
                           values=dict(channel=11, rssi=rssi, spectrum=spectrum))
        lines.append(json.dumps(dict(index=i, kind="csi_packet", payload=payload_obj,
                                     previous="0" * 64, sha256="0" * 64)))
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_iq_from_payload_roundtrip():
    payload = make_payload()
    h = m.iq_from_payload(payload)
    assert h.shape == (64,) and np.iscomplexobj(h)
    for k in (-32, -20, 1, 28, 31):
        i, q = payload[2 * (64 + k % 64)], payload[2 * (64 + k % 64) + 1]
        assert h[k % 64] == complex(i, q)
    with pytest.raises(ValueError):
        m.iq_from_payload(payload[:128])


def test_iq56_matches_logged_amplitudes():
    payload = make_payload(1)
    h56 = m.iq56_from_payload(payload)
    for j, k in enumerate(csi_metrics.CARRIERS):
        amp = math.hypot(payload[2 * (64 + k % 64)], payload[2 * (64 + k % 64) + 1])
        assert abs(abs(h56[j]) - amp) < 1e-9


def test_loader_streams_b64(tmp_path):
    packets = [(s, 10_000 + s * 50_000, make_payload(s), -60) for s in range(1, 51)]
    path = make_events(tmp_path, packets)
    data = m.load_csi(path)
    assert data["spectrum"].shape == (50, 56)
    assert data["iq"].shape == (50, 64)
    assert data["t_s"][-1] == pytest.approx(49 * 0.05)
    assert data["rssi"].mean() == -60
    assert np.allclose(np.abs(data["iq"][7][[k % 64 for k in m.CARRIERS]]),
                       data["spectrum"][7])


def test_loader_no_iq_mode(tmp_path):
    packets = [(s, 10_000 + s * 50_000, make_payload(s), -60) for s in range(1, 11)]
    data = m.load_csi(make_events(tmp_path, packets), want_iq=False)
    assert data["iq"] is None and data["spectrum"].shape == (10, 56)


def test_gap_stats_clean_and_lossy():
    n = 400
    seq = np.arange(1, n + 1)
    t = seq * 0.05
    g = m.gap_stats(t, seq)
    assert g["mean_rate_hz"] == pytest.approx(20.0, rel=1e-2)
    assert g["lost_packets"] == 0
    # drop 10 packets
    keep = np.ones(n, bool)
    keep[100:110] = False
    g2 = m.gap_stats(t[keep], seq[keep])
    assert g2["lost_packets"] == 10
    assert g2["dt_max_ms"] == pytest.approx(11 * 50.0)


def test_downsample_20_to_5():
    n = 400
    seq = np.arange(1, n + 1)
    data = dict(sequence=seq, t_s=seq * 0.05)
    idx = m.downsample_to_rate(data, 5.0)
    assert len(idx) == pytest.approx(n / 4, rel=0.02)
    assert np.all(seq[idx] % 4 == 0)
    # already-5 Hz stream stays untouched
    idx5 = m.downsample_to_rate(dict(sequence=seq, t_s=seq * 0.2), 5.0)
    assert len(idx5) == n


def test_stft_resolves_doppler_band():
    fs = 20.0
    t = np.arange(0, 30, 1 / fs)
    x = np.zeros((len(t), 56))
    x[:, :] = 20.0
    x[:, 10] += 5 * np.sin(2 * np.pi * 7.0 * t)   # 7 Hz tone: only resolvable at 20 Hz
    x[:, 20] += 5 * np.sin(2 * np.pi * 1.5 * t)
    f, tt, p = m.stft_spectrogram(x, fs=fs, window_s=4.0)
    assert f[-1] <= 10.0 and f[-1] > 9.0
    peak7 = f[np.argmax(p[:, :, 10].sum(axis=1))]
    peak15 = f[np.argmax(p[:, :, 20].sum(axis=1))]
    assert peak7 == pytest.approx(7.0, abs=0.5)
    assert peak15 == pytest.approx(1.5, abs=0.5)
    # 5 Hz stream: 7 Hz aliases, 1.5 Hz survives
    f5, _, p5 = m.stft_spectrogram(x[::4], fs=5.0, window_s=4.0)
    assert f5[-1] <= 2.5
    assert f5[np.argmax(p5[:, :, 20].sum(axis=1))] == pytest.approx(1.5, abs=0.5)


def test_band_power_ratios_sum_to_one():
    freqs = np.linspace(0, 10, 41)
    rng = np.random.default_rng(0)
    power = rng.random((41, 20, 56)) + 0.01
    labels, ratios = m.band_power_ratios(freqs, power)
    assert labels[0] == "0.05-0.5 Hz" and labels[-1] == "6.0-10.0 Hz"
    assert np.allclose(ratios.sum(axis=0), 1.0, atol=1e-9)


def test_background_and_motion_intensity():
    fs = 20.0
    rng = np.random.default_rng(7)
    x = 30.0 + rng.normal(0, 0.3, (600, 56))
    x[200:230] += 10.0  # 1.5 s motion burst (shorter than half the bg window)
    idx, bg, resid = m.motion_intensity(x, fs=fs, bg_window_s=5.0, out_window_s=1.0)
    assert bg.shape == x.shape
    assert idx.argmax() in range(9, 13)  # burst lands near second 10-11.5
    assert idx[:5].mean() < idx.max() * 0.5


def test_correlation_and_covariance():
    rng = np.random.default_rng(2)
    shape = np.linspace(20, 40, 56)  # stable cross-subcarrier shape
    calm = shape + rng.normal(0, 0.05, (400, 56))
    active = shape + rng.normal(0, 3.0, (400, 56))
    c_calm, m_calm = m.subcarrier_correlation(calm)
    _, m_active = m.subcarrier_correlation(active)
    assert c_calm > 0.9 and m_active > m_calm
    cov, corr = m.subcarrier_covariance(active)
    assert cov.shape == (56, 56) and np.allclose(np.diag(corr), 1.0)


def test_pca_modes_rank():
    rng = np.random.default_rng(3)
    t = np.arange(400)
    x = (5 * np.sin(2 * np.pi * 0.1 * t)[:, None] * np.ones((1, 56))
         + rng.normal(0, 0.01, (400, 56)) + 30)
    p = m.pca_temporal_modes(x, n_modes=3)
    assert p["explained"][0] > 0.95
    assert p["temporal"].shape == (400, 3)


def test_fine_variance_scales():
    x = np.random.default_rng(4).normal(30, 1, (800, 56))
    fv = m.fine_variance(x, fs=20.0, window_s=(0.5, 1.0, 4.0))
    assert fv["0.5s"].shape == (80, 56) and fv["4.0s"].shape == (10, 56)
    assert fv["0.5s"].mean() == pytest.approx(1.0, rel=0.3)


def test_environmental_change_step():
    x = np.full((2000, 56), 30.0)
    x[1500:] *= 1.5  # physical change at sample 1500
    level, shape = m.environmental_change(x, fs=20.0, window_s=5.0, reference_frac=0.1)
    assert len(level) == 20  # 2000 samples / 5 s windows at 20 Hz
    assert abs(level[-1]) > 3.0  # ~3.5 dB level shift detected
    assert abs(level[0]) < 0.5


def test_sanitize_phase_iq():
    # common phase offset per packet must cancel
    t = np.arange(200)
    iq = np.zeros((200, 64), dtype=complex)
    iq[:, 1] = 10 * np.exp(1j * 0.01 * t)                # reference carrier (+1)
    iq[:, 5] = 8 * np.exp(1j * (0.01 * t + 0.5))         # static relative phase
    iq *= np.exp(1j * 0.2 * t)[:, None]                  # common CFO offset
    ph = m.sanitize_phase_iq(iq)
    j5 = m.CARRIERS.index(5)
    assert ph[:, j5].std() < 0.05  # CFO canceled; residual ~ constant 0.5 rad
    assert np.allclose(np.angle(np.exp(1j * ph[:, j5].mean())), 0.5, atol=0.05)
