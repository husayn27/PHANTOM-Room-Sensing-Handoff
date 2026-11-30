"""Native 20 Hz CSI signal processing for PHANTOM Phase 3 (signal-level, unlabeled).

This module is deliberately signal-level: the 20 Hz soak is UNLABELED, so nothing here
makes occupancy/activity claims. It provides:

  * a streaming loader for CSI events from a sealed acquisition journal
    (handles legacy text CSI_DATA rows and compact CSI_B64 rows via csi_packet),
  * extraction of the full 64-carrier signed I/Q payload (which the compact base64
    format DOES preserve inside data_b64/raw_hex; see FORMAT_AUDIT below),
  * native 20 Hz features: STFT spectrograms (Doppler band 0.05-10 Hz), multi-scale
    windows, subcarrier covariance/correlation, fine temporal variance, PCA temporal
    modes, slow-median background subtraction, a motion intensity index,
    stability/environmental-change metrics, and Doppler-band power ratios,
  * a decimation path to the legacy 5 Hz rate mirroring
    phantom_adaptive.at_training_rate semantics (every k-th packet by transmitter
    sequence counter, k derived from the radio clock so loss does not bias it).

FORMAT_AUDIT (verified against csi_packet.py + firmware):
  * CSI_B64 payload = 256 signed bytes = 128 interleaved (imag, imag?) pairs; the
    esp-csi layout used by csi_packet.decode()/csi_metrics.spectrum() reads carrier
    k at bytes (2*(64+k%64), 2*(64+k%64)+1) as (I, Q) for k in -32..31.
  * The 56 amplitudes logged in csi_packet events are hypot(I, Q) over CARRIERS =
    -28..-1, 1..28 (csi_metrics.CARRIERS). Phase is recoverable from raw_hex.
"""
import base64
import binascii
import csv
import json
import math
import zlib

import numpy as np

import csi_metrics
import csi_packet

CARRIERS = csi_metrics.CARRIERS          # 56 carriers: -28..-1, 1..28
N_SUBCARRIERS = len(CARRIERS)            # 56
N_IQ_CARRIERS = 64                       # carriers -32..31 in the raw payload
NOMINAL_RATE_HZ = 20.0
LEGACY_RATE_HZ = 5.0
NYQUIST_20HZ = NOMINAL_RATE_HZ / 2       # 10 Hz resolvable Doppler at 20 Hz
NYQUIST_5HZ = LEGACY_RATE_HZ / 2         # 2.5 Hz at legacy rate

# Doppler bands (Hz) used for band-power ratios.
DOPPLER_BANDS = ((0.05, 0.5), (0.5, 2.0), (2.0, 6.0), (6.0, 10.0))

IQ_AVAILABLE_NOTE = (
    "I/Q IS available: the CSI_B64 compact format base64-encodes the same 256 signed "
    "bytes as the legacy text format, so per-carrier phase can be reconstructed from "
    "raw_hex (or serial.bin). Phase sanitization is therefore possible at 20 Hz."
)


def iq_from_payload(payload):
    """256 signed bytes -> complex64 array of 64 carriers (k = -32..31)."""
    if len(payload) != 256:
        raise ValueError("CSI payload must be 256 signed bytes")
    p = np.asarray(payload, dtype=np.float64)
    i = p[2 * (64 + np.arange(N_IQ_CARRIERS) % 64)]
    q = p[2 * (64 + np.arange(N_IQ_CARRIERS) % 64) + 1]
    return (i + 1j * q).astype(np.complex128)


def iq56_from_payload(payload):
    """Complex I/Q restricted to the 56 logged CARRIERS, in the same order."""
    h = iq_from_payload(payload)
    return np.array([h[(k % 64)] for k in CARRIERS])


def iq_from_line(line):
    """Raw serial line (bytes, CSI_B64 or CSI_DATA) -> complex I/Q, 64 carriers.

    Public so the live app can recover phase from journal raw_hex without
    duplicating the compact/legacy parsing paths.
    """
    return _parse_raw_line(line)[1]


def _parse_raw_line(line):
    """One serial line (bytes) -> (spectrum[56], iq[64], payload) via csi_packet."""
    text = line.decode("utf-8").strip()
    if text.startswith("CSI_B64,"):
        row = csi_packet.compact_row(text)
        point = csi_packet.decode(row)
        payload = json.loads(row["data"])
    elif text.startswith("CSI_DATA,"):
        fields = next(csv.reader([text]))
        row = dict(zip(csi_packet.COMPACT_HEADER and _text_header(fields), fields))
        point = csi_packet.decode(row)
        payload = json.loads(row["data"])
    else:
        raise ValueError("not a CSI line")
    return np.asarray(point["spectrum"], dtype=float), iq_from_payload(payload), point


def _text_header(fields):
    """Legacy text rows carry the full esp-csi CSV header; build names positionally.

    csi_packet.decode only reads a handful of keys, so positional names matching the
    deployed firmware header are sufficient.
    """
    names = ["type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth",
             "smoothing", "not_sounding", "aggregation", "stbc", "fec_coding", "sgi",
             "noise_floor", "ampdu_cnt", "channel", "secondary_channel",
             "local_timestamp", "ant", "sig_len", "rx_format", "len", "first_word", "data"]
    if len(fields) < len(names):
        raise ValueError("CSI text column mismatch")
    return names


def iter_csi_packets(events_path, want_iq=True):
    """Stream csi_packet events from a sealed events.jsonl (never loads the whole file).

    Yields dicts: sequence, device_us (unwrapped 64-bit radio clock), host_ns, rssi,
    spectrum (float64[56] amplitudes), iq (complex128[64] or None).
    """
    with open(events_path, "rb") as fh:
        for line in fh:
            if b'"csi_packet"' not in line:
                continue
            entry = json.loads(line)
            if entry.get("kind") != "csi_packet":
                continue
            p = entry["payload"]
            raw = bytes.fromhex(p["raw_hex"])
            spectrum, iq, _ = _parse_raw_line(raw)
            yield dict(sequence=p["sequence"], device_us=p["device_us"],
                       host_ns=p["host_ns"], rssi=p["values"]["rssi"],
                       spectrum=spectrum, iq=iq if want_iq else None)


def load_csi(events_path, want_iq=True):
    """Materialize an acquisition's CSI into arrays (t_s, spectrum[T,56], iq[T,64], rssi[T]).

    t_s is seconds from the first packet on the unwrapped radio clock. Only intended
    for soak-scale files (~37k packets -> ~25 MB), not for unbounded streams.
    """
    t, spec, iq, rssi, seq = [], [], [], [], []
    for p in iter_csi_packets(events_path, want_iq=want_iq):
        t.append(p["device_us"])
        spec.append(p["spectrum"])
        rssi.append(p["rssi"])
        seq.append(p["sequence"])
        if want_iq:
            iq.append(p["iq"])
    if not t:
        raise ValueError("no CSI packets in acquisition")
    t_s = (np.asarray(t, dtype=np.int64) - t[0]) / 1e6
    return dict(t_s=t_s, spectrum=np.asarray(spec), rssi=np.asarray(rssi, dtype=float),
                sequence=np.asarray(seq, dtype=np.int64),
                iq=np.asarray(iq) if want_iq else None)


def gap_stats(t_s, sequence, nominal_hz=NOMINAL_RATE_HZ):
    """Rate/gap statistics from the unwrapped radio clock and TX sequence counter."""
    dt = np.diff(t_s)
    seq_gaps = np.diff(sequence) - 1
    return dict(duration_s=float(t_s[-1] - t_s[0]), packets=int(len(t_s)),
                mean_rate_hz=float((len(t_s) - 1) / max(t_s[-1] - t_s[0], 1e-9)),
                dt_median_ms=float(np.median(dt) * 1e3),
                dt_p99_ms=float(np.percentile(dt, 99) * 1e3),
                dt_max_ms=float(dt.max() * 1e3),
                lost_packets=int(np.clip(seq_gaps, 0, None).sum()),
                loss_fraction=float(np.clip(seq_gaps, 0, None).sum()
                                    / max(sequence[-1] - sequence[0] + 1, 1)),
                jitter_ms=float(np.std(dt - 1.0 / nominal_hz) * 1e3))


def downsample_to_rate(packets, rate_hz=LEGACY_RATE_HZ):
    """Decimate to the legacy training rate, mirroring phantom_adaptive.at_training_rate.

    Keeps every k-th packet by transmitter sequence counter, where
    k = round(steps/span_s/rate_hz) comes from the radio clock, so packet loss does not
    bias the decimation and k == 1 when already at or below the target rate.
    'packets' may be any sequence of dicts with 'sequence' and 'device_us' keys, or a
    dict of arrays from load_csi (then indices are returned).
    """
    if isinstance(packets, dict):
        seq, dev = packets["sequence"], packets["t_s"] * 1e6
        if len(seq) < 2:
            return np.arange(len(seq))
        span_s = (dev[-1] - dev[0]) / 1e6
        steps = int(seq[-1] - seq[0])
        if span_s <= 0 or steps <= 0:
            return np.arange(len(seq))
        k = round(steps / span_s / rate_hz)
        if k <= 1:
            return np.arange(len(seq))
        return np.nonzero(seq % k == 0)[0]
    if len(packets) < 2:
        return list(packets)
    span_s = (packets[-1]["device_us"] - packets[0]["device_us"]) / 1e6
    steps = packets[-1]["sequence"] - packets[0]["sequence"]
    if span_s <= 0 or steps <= 0:
        return list(packets)
    k = round(steps / span_s / rate_hz)
    return packets if k <= 1 else [p for p in packets if p["sequence"] % k == 0]


def regular_grid(t_s, x, fs=NOMINAL_RATE_HZ):
    """Interpolate irregular packet times onto a uniform grid at fs (linear, per column).

    Gaps are bridged by linear interpolation; a boolean mask marks samples that lay
    inside a gap longer than 3 nominal periods (excluded from statistics upstream).
    """
    grid = np.arange(t_s[0], t_s[-1], 1.0 / fs)
    out = np.empty((len(grid),) + x.shape[1:], dtype=float)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(grid, t_s, x[:, c])
    src_dt = np.diff(t_s)
    gap_mask = np.zeros(len(grid), dtype=bool)
    big = np.nonzero(src_dt > 3.0 / fs)[0]
    for gi in big:
        gap_mask |= (grid >= t_s[gi]) & (grid <= t_s[gi + 1])
    return grid, out, gap_mask


def stft_spectrogram(x, fs=NOMINAL_RATE_HZ, window_s=4.0, overlap=0.75):
    """Per-subcarrier STFT power spectrogram of a [T, S] amplitude matrix.

    Returns (freqs, times, power[f, t, S]). window_s=4 s gives 0.25 Hz resolution,
    resolving Doppler up to fs/2 (10 Hz at 20 Hz vs 2.5 Hz at 5 Hz).
    """
    from scipy.signal import stft
    nperseg = max(8, int(round(window_s * fs)))
    noverlap = int(round(nperseg * overlap))
    f, tt, z = stft(x, fs=fs, axis=0, nperseg=nperseg, noverlap=noverlap,
                    window="hann", detrend="constant", padded=True, boundary=None)
    # scipy returns [f, S, t]; present as [f, t, S]
    return f, tt, np.transpose(np.abs(z) ** 2, (0, 2, 1))


def band_power(freqs, power, bands=DOPPLER_BANDS):
    """Integrate spectrogram power into Doppler bands. Returns (labels, energy[b, ...])."""
    labels, energy = [], []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        labels.append(f"{lo}-{hi} Hz")
        energy.append(power[m].sum(axis=0) if m.any() else np.zeros(power.shape[1:]))
    return labels, np.asarray(energy)


def band_power_ratios(freqs, power, bands=DOPPLER_BANDS):
    """Band energies normalized by total in-band power (spectral-shape view)."""
    labels, energy = band_power(freqs, power, bands)
    total = energy.sum(axis=0)
    return labels, energy / np.maximum(total, 1e-30)


def slow_median_background(x, fs=NOMINAL_RATE_HZ, window_s=30.0):
    """Adaptive background: slow rolling median per subcarrier (env tracking)."""
    from scipy.ndimage import median_filter
    size = max(3, int(round(window_s * fs)) | 1)
    return median_filter(x, size=(size, 1), mode="nearest")


def motion_intensity(x, fs=NOMINAL_RATE_HZ, bg_window_s=30.0, out_window_s=1.0):
    """Background-subtracted motion intensity index (arbitrary units, UNLABELED).

    Residual = |x - slow_median(x)|; index = per-out-window mean over time and
    subcarriers of the residual, normalized by the per-subcarrier background level.
    """
    bg = slow_median_background(x, fs, bg_window_s)
    resid = np.abs(x - bg) / np.maximum(bg, 1e-6)
    w = max(1, int(round(out_window_s * fs)))
    n = len(resid) // w * w
    trimmed = resid[:n].reshape(-1, w, x.shape[1])
    return trimmed.mean(axis=(1, 2)), bg, resid


def subcarrier_correlation(x):
    """Mean consecutive-frame Pearson correlation of per-subcarrier normalized spectra.

    Mirrors phantom_adaptive.csi_features normalization: per-packet gain-normalize,
    remove per-packet mean, correlate consecutive frames. Returns (mean_corr, motion).
    """
    n = x / np.maximum(x.mean(axis=1, keepdims=True), 1e-6)
    c = n - n.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(c, axis=1)
    corr = (c[1:] * c[:-1]).sum(1) / np.maximum(norms[1:] * norms[:-1], 1e-12)
    corr = corr[np.isfinite(corr)]
    return float(corr.mean()), float(1.0 - corr.mean())


def subcarrier_covariance(x):
    """Subcarrier covariance/correlation matrices over time ([56,56] each)."""
    xc = x - x.mean(axis=0, keepdims=True)
    cov = xc.T @ xc / max(len(x) - 1, 1)
    d = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    return cov, cov / np.outer(d, d)


def pca_temporal_modes(x, n_modes=4):
    """PCA on the centered amplitude matrix: temporal modes + explained variance."""
    xc = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2
    return dict(explained=var / max(var.sum(), 1e-30), components=vt[:n_modes],
                temporal=u[:, :n_modes] * s[:n_modes])


def fine_variance(x, fs=NOMINAL_RATE_HZ, window_s=(0.5, 1.0, 4.0)):
    """Multi-scale temporal variance: per-subcarrier variance within sliding windows."""
    out = {}
    for w_s in window_s:
        w = max(2, int(round(w_s * fs)))
        n = len(x) // w * w
        trimmed = x[:n].reshape(-1, w, x.shape[1])
        out[f"{w_s}s"] = trimmed.var(axis=1)  # [nwin, S] per-subcarrier variance
    return out


def environmental_change(x, fs=NOMINAL_RATE_HZ, window_s=60.0, reference_frac=0.05):
    """Slow environmental drift: level/shape change (dB) of windowed median spectra
    versus a reference taken from the first reference_frac of the recording.

    Uses csi_metrics.compare semantics: level = median dB shift (gain/environment),
    shape = RMS of the level-removed dB pattern (physical multipath rearrangement).
    """
    from statistics import median
    n_ref = max(1, int(len(x) * reference_frac))
    ref = [median(col) for col in zip(*(csi_metrics.decibels(a) for a in x[:n_ref]))]
    w = max(1, int(round(window_s * fs)))
    n = len(x) // w * w
    med = np.median(x[:n].reshape(-1, w, x.shape[1]), axis=1)
    levels, shapes = [], []
    for row in med:
        c = csi_metrics.compare(list(row), ref)
        levels.append(c["level_db"])
        shapes.append(c["shape_db"])
    return np.asarray(levels), np.asarray(shapes)


def sanitize_phase_iq(iq):
    """Sanitized phase from the [T, 64] complex I/Q matrix.

    Common per-packet phase offset (timing/CFO) is removed by referencing every
    carrier to the phase of carrier +1, then phases are unwrapped per carrier over
    time. Returns [T, 56] phases aligned with CARRIERS.
    """
    ref = np.angle(iq[:, (1 % 64)])
    idx = np.array([k % 64 for k in CARRIERS])
    rel = np.angle(iq[:, idx]) - ref[:, None]
    return np.unwrap(rel, axis=0)
