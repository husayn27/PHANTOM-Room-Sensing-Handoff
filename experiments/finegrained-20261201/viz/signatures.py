#!/usr/bin/env python3
"""Ph3 shared library: load streams, compute physically-motivated CSI
signature series per trial/window. No labels are used in any computation
here except to group trials for comparison plots.

Units/conventions:
- CSI grid is 20 Hz (Nyquist 10 Hz). Spectral features never exceed it.
- Motion intensity = mean over subcarriers of |d(amp)/dt| per packet.
- phase_adj features use same-packet adjacent-subcarrier differences only.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STREAMS = os.path.join(HERE, "..", "data", "streams.npz")
LABELS = os.path.join(HERE, "..", "data", "streams-labels.json")
FS = 20.0

_ds = None
_labels = None


def load():
    global _ds, _labels
    if _ds is None:
        _ds = np.load(STREAMS)
        _labels = json.load(open(LABELS))["trials"]
    return _ds, _labels


def train_trial_ids(activity=None, split="train"):
    _, labels = load()
    out = []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != split:
            continue
        if activity is None or lab["activity"] == activity:
            out.append(tid)
    return out


def trial_arrays(tid):
    ds, _ = load()
    p = f"{tid}__"
    return dict(
        t=ds[p + "csi_grid_t"], z=ds[p + "csi_z"], amp=ds[p + "csi_amp"],
        phase_uw=ds[p + "csi_phase_uw"], phase_adj=ds[p + "csi_phase_adj"],
        rssi=ds[p + "csi_rssi"], mask=ds[p + "csi_mask"],
        radar1=(ds[p + "radar1_grid_t"], ds[p + "radar1_grid_x"], ds[p + "radar1_grid_mask"]),
        radar2=(ds[p + "radar2_grid_t"], ds[p + "radar2_grid_x"], ds[p + "radar2_grid_mask"]),
        aux=(ds[p + "aux_grid_t"], ds[p + "aux_grid_x"], ds[p + "aux_grid_mask"]),
    )


def motion_intensity(amp, mask=None):
    """Mean over subcarriers of |d amp/dt|, per packet (NaN-safe)."""
    d = np.abs(np.diff(amp, axis=0))
    mi = np.nanmean(d, axis=1)
    if mask is not None:
        ok = mask[1:] & mask[:-1]
        mi = np.where(ok, mi, np.nan)
    return mi


def spectrum(x, fs=FS):
    """Hann-windowed rFFT magnitude of detrended x; returns (freqs, mag)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) < 16:
        return np.array([]), np.array([])
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    return freqs, X


def autocorr(x, max_lag=None):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) < 8:
        return np.array([])
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    if ac[0] <= 0:
        return np.zeros(max_lag or len(x))
    ac = ac / ac[0]
    return ac[:max_lag] if max_lag else ac


def ac_peak(x, fs=FS, min_lag_s=0.2, max_lag_s=2.5):
    """First strong ACF peak in [min_lag, max_lag] -> (lag_s, strength)."""
    ac = autocorr(x)
    if len(ac) < int(max_lag_s * fs):
        return None, None
    lo, hi = int(min_lag_s * fs), int(max_lag_s * fs)
    seg = ac[lo:hi]
    i = int(np.argmax(seg))
    return (lo + i) / fs, float(seg[i])


def scalogram(x, fs=FS, freqs=None):
    """Minimal complex-Morlet CWT via FFT convolution (no pywt dependency)."""
    x = np.asarray(x, dtype=np.float64)
    nans = np.isnan(x)
    x = np.where(nans, 0.0, x - np.nanmean(x))
    if freqs is None:
        freqs = np.linspace(0.3, 9.0, 24)
    n = len(x)
    out = np.empty((len(freqs), n), dtype=np.float32)
    X = np.fft.fft(x)
    t = np.arange(n) / fs
    w = np.fft.fftfreq(n, 1 / fs)
    for i, f0 in enumerate(freqs):
        s = 1.5 / f0  # ~1.5 s envelope at 1 Hz, narrower at higher f
        mor = np.exp(2j * np.pi * f0 * t) * np.exp(-t ** 2 / (2 * s ** 2))
        conv = np.fft.ifft(X * np.fft.fft(mor))
        out[i] = np.abs(conv[:n])
    return freqs, out


def subcarrier_var_profile(amp, mask=None):
    a = amp if mask is None else np.where(mask[:, None], amp, np.nan)
    return np.nanvar(a, axis=0)


def amp_corr(amp, mask=None):
    a = amp if mask is None else np.where(mask[:, None], amp, np.nan)
    a = a - np.nanmean(a, axis=0, keepdims=True)
    c = np.corrcoef(np.nan_to_num(a, nan=0.0).T)
    return np.nan_to_num(c, nan=0.0)


BANDS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 10.0))


def window_signature(amp, phase_adj, mask):
    """~24-d window signature from raw streams (no learned components)."""
    mi = motion_intensity(amp, mask)
    mi_valid = mi[~np.isnan(mi)]
    fr, mag = spectrum(mi)
    if len(fr) == 0:
        return None
    total = mag.sum() + 1e-12
    centroid = float((fr * mag).sum() / total)
    dom_i = int(np.argmax(mag[1:]) + 1) if len(mag) > 1 else 0
    lag, strength = ac_peak(mi)
    band_e = [float(mag[(fr >= lo) & (fr < hi)].sum() / total) for lo, hi in BANDS]
    pa = phase_adj if mask is None else np.where(mask[:, None], phase_adj, np.nan)
    pa_std = np.nanstd(pa, axis=0)
    prof = subcarrier_var_profile(amp, mask)
    c = amp_corr(amp, mask)
    eig = np.linalg.eigvalsh(c)[::-1][:3] / len(c)
    feats = [np.nanmean(mi_valid) if len(mi_valid) else 0.0,
             np.nanmax(mi) if len(mi_valid) else 0.0,
             np.nanstd(mi) if len(mi_valid) else 0.0,
             centroid, float(fr[dom_i]) if len(fr) else 0.0,
             float(mag[dom_i] / total) if len(fr) else 0.0,
             lag or 0.0, strength or 0.0]
    feats += band_e
    feats += [float(np.nanmean(pa_std)), float(np.nanmax(pa_std)),
              float(np.nanmean(prof)), float(np.nanmax(prof)),
              float(np.std(prof))]
    feats += [float(e) for e in eig]
    return np.asarray(feats, dtype=np.float64)


FEATURE_NAMES = ["mi_mean", "mi_max", "mi_std", "spec_centroid", "spec_domfreq",
                 "spec_domfrac", "ac_lag", "ac_strength",
                 "band_0_0.5", "band_0.5_1", "band_1_2", "band_2_4", "band_4_8", "band_8_10",
                 "phase_adj_std_mean", "phase_adj_std_max",
                 "prof_mean", "prof_max", "prof_std", "eig1", "eig2", "eig3"]


def iter_windows(tid, length_s=4.0, hop_frac=0.5, min_cover=0.9):
    """Yield (start_s, amp_w, phase_adj_w, mask_w) on the 20 Hz grid."""
    a = trial_arrays(tid)
    n = int(length_s * FS)
    hop = max(1, int(n * hop_frac))
    amp, pa, mask = a["amp"], a["phase_adj"], a["mask"]
    for s in range(0, len(amp) - n + 1, hop):
        m = mask[s:s + n]
        if m.mean() < min_cover:
            continue
        yield s / FS, amp[s:s + n], pa[s:s + n], m
