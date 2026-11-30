"""Phase 2 (sigproc-01): experimental CSI signal-representation library.

Goal: determine which representations of native 20 Hz complex CSI RETAIN motion
information (csi20-01: meaningful motion energy lives below ~2 Hz on this link)
while REJECTING environmental change (gain drift, gain steps, common-mode
interference, slowly drifting multipath).

Scope discipline (why each method is here, or not):

  INCLUDED
    raw_amplitude           - baseline; what the deployed stack uses.
    amp_gain_normalized     - per-packet gain removal (AGC/gain-drift rejection);
                              mirrors phantom_adaptive.csi_features normalization.
    common_mode_removed     - mean-subcarrier subtraction; targets the measured
                              dominant PCA mode (97.1% common-mode on the soak).
    pca_residual            - data-driven generalization of common-mode removal
                              (project out top temporal mode(s)).
    complex_iq              - full signed I/Q; upper bound on linear info.
    sanitized_phase         - csi20-01 measured coherence 0.999; phase is available
                              and is a candidate breathing/micro-motion carrier (H4).
    phase_diff_adjacent     - inter-subcarrier phase slope; cancels per-packet CFO.
    phase_diff_reference    - phase vs reference carrier +1 (sanitize semantics).
    median_residual         - adaptive noise/outlier filtering (robust median).
    lowpass_smooth          - cheap moving-average low-pass (noise floor reduction).
    wavelet_haar_motion     - multi-resolution; pywt is NOT installed, so a numpy
                              Haar DWT is implemented here (documented).
    stft_band_ratio         - time-frequency band-shape (csi20 conventions).
    autocorr_lag            - temporal correlation structure at motion timescales.
    spectral_entropy        - tonal-vs-noise discriminator (motion is narrowband).
    fine_variance           - multi-scale variance 0.5/1/4 s (csi20 conventions).
    adaptive_background     - slow-median background subtraction (csi20 semantics,
                              windowed variant for evaluation).
    subcarrier_correlation  - consecutive-frame shape correlation (deployed metric).
    cusum                   - change-point detection on a motion index. Full BOCPD
                              is deliberately NOT used: one RX pair, 20 Hz, and a
                              Pi-5 target make the conjugate two-sided CUSUM the
                              right complexity point; BOCPD's run-length posterior
                              buys nothing when the decision we need is "did a step
                              occur", at ~50x the compute and a prior we cannot
                              calibrate on unlabeled data.

  EXCLUDED (with reason)
    ICA                     - physically unmotivated here: 56 subcarriers are
                              frequency samples of ONE SISO channel, not a sensor
                              array; there are no independent mixtures to unmix.
                              Also iterative/nondeterministic vs a fixed budget.
    Deep/autoencoder reps   - no labeled data; out of scope for a representation
                              screen.

All functions are pure numpy/scipy. sklearn is NOT used (PCA via numpy SVD).

Evaluation API: every representation maps a window (amplitudes [T,56], complex I/Q
[T,56], fs) to a scalar MOTION INDEX (higher = more motion-like structure). That
common currency lets one table compare motion retention and perturbation rejection.

Run `python3 phantom_csi_reps.py` to reproduce experiments/wifi-research/
20261130-sigproc-01/results.json + figures (synthetic robustness screen, unlabeled
soak characterization, compute-cost measurements).
"""
import json
import math
import os
import time
import tracemalloc

import numpy as np

import csi_metrics
import phantom_csi20 as csi20

CARRIERS = csi20.CARRIERS
N_SUB = len(CARRIERS)                       # 56
FS = csi20.NOMINAL_RATE_HZ                  # 20 Hz
MOTION_BAND = (0.25, 2.0)                   # Hz; csi20-01: motion energy < ~2 Hz
WINDOW_S = 4.0
HOP_S = 2.0

REPO = os.path.dirname(os.path.abspath(__file__))
SOAK_EVENTS = os.path.join(
    REPO, "recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz",
    "radar2/events.jsonl")
OUT_DIR = os.path.join(REPO, "experiments/wifi-research/20261130-sigproc-01")


# ----------------------------------------------------------------------------- core
def _bandpass_fft(z, fs, band=MOTION_BAND):
    """Per-column linear-detrend + FFT-domain band-pass (real signals)."""
    z = np.asarray(z, dtype=float)
    t = np.arange(z.shape[0])
    if z.shape[0] > 2:
        fit = np.polyfit(t, z, 1)
        z = z - (fit[0][None, :] * t[:, None] + fit[1][None, :])
    else:
        z = z - z.mean(axis=0, keepdims=True)
    n = z.shape[0]
    Z = np.fft.rfft(z, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    keep = (freqs >= band[0]) & (freqs <= band[1])
    Z[~keep] = 0.0
    return np.fft.irfft(Z, n=n, axis=0)


def _motion_bandpower(z, fs, band=MOTION_BAND):
    """Generic motion index for time-series reps: mean per-column motion-band power."""
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.shape[0] < 8:
        return 0.0
    return float(np.mean(np.var(_bandpass_fft(z, fs, band), axis=0)))


def _windowed(spec, iq, fs=FS, window_s=WINDOW_S, hop_s=HOP_S):
    """Yield (spec_win, iq_win) sliding windows."""
    w = max(8, int(round(window_s * fs)))
    hop = max(1, int(round(hop_s * fs)))
    for s in range(0, len(spec) - w + 1, hop):
        yield spec[s:s + w], (iq[s:s + w] if iq is not None else None)


def _series_index(transform, spec, iq, fs=FS, window_s=WINDOW_S, hop_s=HOP_S):
    """Apply a time-series transform per window, return per-window motion indices."""
    out = []
    for sw, iw in _windowed(spec, iq, fs, window_s, hop_s):
        z = transform(sw, iw, fs)
        out.append(_motion_bandpower(np.atleast_2d(z), fs))
    return np.asarray(out)


def _feature_index(feature, spec, iq, fs=FS, window_s=WINDOW_S, hop_s=HOP_S):
    out = []
    for sw, iw in _windowed(spec, iq, fs, window_s, hop_s):
        out.append(feature(sw, iw, fs))
    return np.asarray(out, dtype=float)


def _phase_window(iq_win):
    """Per-window sanitized phase, referenced to carrier +1, unwrapped in time."""
    ref = np.angle(iq_win[:, (1 % 64)]) if iq_win.shape[1] == 64 else np.angle(iq_win[:, 28])
    rel = np.angle(iq_win) - ref[:, None]
    return np.unwrap(rel, axis=0)


# ------------------------------------------------------------ time-series transforms
def rep_raw_amplitude(sw, iw, fs):
    return sw


def rep_amp_gain_normalized(sw, iw, fs):
    """Per-packet gain removal: divide each packet by its mean over subcarriers."""
    return sw / np.maximum(sw.mean(axis=1, keepdims=True), 1e-6)


def rep_common_mode_removed(sw, iw, fs):
    """Gain-normalized, then subtract the per-packet mean over subcarriers."""
    n = rep_amp_gain_normalized(sw, iw, fs)
    return n - n.mean(axis=1, keepdims=True)


def rep_pca_residual(sw, iw, fs):
    """Remove the top temporal PCA mode (data-driven common-mode removal)."""
    n = rep_amp_gain_normalized(sw, iw, fs)
    xc = n - n.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    return xc - np.outer(u[:, 0] * s[0], vt[0])


def rep_complex_iq(sw, iw, fs):
    """Real and imaginary parts stacked: [T, 112]."""
    iq56 = iw if iw.shape[1] == N_SUB else iw[:, [k % 64 for k in CARRIERS]]
    return np.concatenate([iq56.real, iq56.imag], axis=1)


def rep_sanitized_phase(sw, iw, fs):
    """Per-window sanitize (carrier +1 reference). Streaming equivalent: csi20."""
    iq56 = iw if iw.shape[1] == N_SUB else iw[:, [k % 64 for k in CARRIERS]]
    return _phase_window(iq56)


def rep_phase_diff_adjacent(sw, iw, fs):
    """Phase difference between adjacent logged subcarriers (cancels per-packet CFO)."""
    iq56 = iw if iw.shape[1] == N_SUB else iw[:, [k % 64 for k in CARRIERS]]
    d = np.angle(iq56[:, 1:] * np.conj(iq56[:, :-1]))
    return np.unwrap(d, axis=0)


def rep_phase_diff_reference(sw, iw, fs):
    """Phase vs reference carrier +1 (same reference as sanitize_phase_iq)."""
    return rep_sanitized_phase(sw, iw, fs)


def rep_median_residual(sw, iw, fs):
    """Robust adaptive filter: residual after per-subcarrier rolling median (1 s)."""
    from scipy.ndimage import median_filter
    size = max(3, int(round(1.0 * fs)) | 1)
    return sw - median_filter(sw, size=(size, 1), mode="nearest")


def rep_lowpass_smooth(sw, iw, fs):
    """Moving-average low-pass (0.25 s) of gain-normalized amplitude."""
    n = rep_amp_gain_normalized(sw, iw, fs)
    w = max(1, int(round(0.25 * fs)))
    k = np.ones(w) / w
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, n)


def _haar_dwt_levels(x):
    """Full Haar DWT per column. Returns list [cA_L, cD_L, ..., cD_1] (numpy impl;
    pywt is not installed in this environment)."""
    coeffs = []
    a = np.asarray(x, dtype=float)
    # pad up to the next power of two (edge replication) so every level stays even
    n = 1 << int(np.ceil(np.log2(max(a.shape[0], 2))))
    if a.shape[0] < n:
        a = np.concatenate([a, np.repeat(a[-1:], n - a.shape[0], axis=0)], axis=0)
    while a.shape[0] >= 2:
        even, odd = a[0::2], a[1::2]
        cA = (even + odd) / math.sqrt(2.0)
        cD = (even - odd) / math.sqrt(2.0)
        coeffs.append(cD)
        a = cA
    coeffs.append(a)
    return coeffs[::-1]  # [cA_L, cD_L, ..., cD_1]


def _haar_idwt_levels(coeffs):
    a = coeffs[0]
    for cD in coeffs[1:]:
        even = (a + cD) / math.sqrt(2.0)
        odd = (a - cD) / math.sqrt(2.0)
        out = np.empty((2 * a.shape[0],) + a.shape[1:])
        out[0::2], out[1::2] = even, odd
        a = out
    return a


def haar_reconstruct_band(x, fs, band=MOTION_BAND):
    """Keep only Haar detail levels whose pseudo-frequency lands in `band`.

    Level-l detail (l = 1 finest) centers near fs / 2**l; keeps l with
    band[0] <= fs/2**l <= band[1] * 2 (one-octave tolerance on the upper edge).
    """
    coeffs = _haar_dwt_levels(x)
    L = len(coeffs) - 1
    out = [np.zeros_like(c) for c in coeffs]
    for l in range(1, L + 1):
        center = fs / (2.0 ** l)
        if band[0] <= center <= 2.0 * band[1]:
            out[L - l + 1] = coeffs[L - l + 1]
    rec = _haar_idwt_levels(out)
    return rec[:len(x)] if len(rec) >= len(x) else np.pad(rec, ((0, len(x) - len(rec)),) + ((0, 0),) * (rec.ndim - 1), mode="edge")


def rep_wavelet_haar_motion(sw, iw, fs):
    """Motion-band Haar reconstruction of gain-normalized amplitude."""
    return haar_reconstruct_band(rep_amp_gain_normalized(sw, iw, fs), fs)


# ------------------------------------------------------------------ window features
def feat_stft_band_ratio(sw, iw, fs):
    """Motion-band fraction of total Doppler power (csi20 STFT conventions)."""
    n = rep_amp_gain_normalized(sw, iw, fs)
    freqs, _, power = csi20.stft_spectrogram(n, fs=fs, window_s=WINDOW_S, overlap=0.5)
    tot = power[(freqs >= 0.05) & (freqs <= fs / 2)].sum()
    mot = power[(freqs >= MOTION_BAND[0]) & (freqs <= MOTION_BAND[1])].sum()
    return float(mot / max(tot, 1e-30))


def feat_autocorr_lag(sw, iw, fs):
    """Mean per-subcarrier autocorrelation at lag 0.5 s of detrended amplitude.

    Periodic motion at 0.3-2 Hz raises |autocorr| at motion timescales vs white
    noise (whose autocorr is ~0 at lag > 0)."""
    n = rep_common_mode_removed(sw, iw, fs)
    lag = max(1, int(round(0.5 * fs)))
    z = n - n.mean(axis=0, keepdims=True)
    v = np.maximum((z * z).mean(axis=0), 1e-30)
    ac = (z[lag:] * z[:-lag]).mean(axis=0) / v
    return float(np.mean(np.abs(ac)))


def feat_spectral_entropy(sw, iw, fs):
    """Negative mean spectral entropy (higher = more tonal = more motion-like)."""
    n = rep_common_mode_removed(sw, iw, fs)
    Z = np.abs(np.fft.rfft(n - n.mean(axis=0, keepdims=True), axis=0)) ** 2
    p = Z / np.maximum(Z.sum(axis=0, keepdims=True), 1e-30)
    ent = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=0) / math.log(Z.shape[0])
    return float(-ent.mean())


def feat_fine_variance(sw, iw, fs):
    """Mean per-subcarrier variance at the 0.5 s scale (csi20 fine_variance)."""
    n = rep_amp_gain_normalized(sw, iw, fs)
    fv = csi20.fine_variance(n, fs=fs, window_s=(0.5,))
    return float(fv["0.5s"].mean())


def feat_adaptive_background(sw, iw, fs):
    """Windowed adaptive-background motion intensity (csi20 semantics; 2 s bg inside
    a 4 s window; streaming deployments should use csi20.motion_intensity at 30 s)."""
    n = rep_amp_gain_normalized(sw, iw, fs)
    idx, _, _ = csi20.motion_intensity(n, fs=fs, bg_window_s=2.0, out_window_s=0.5)
    return float(idx.mean())


def feat_subcarrier_correlation(sw, iw, fs):
    """Deployed shape-correlation motion metric: 1 - mean consecutive-frame corr."""
    return csi20.subcarrier_correlation(sw)[1]


def feat_cusum(sw, iw, fs):
    """Two-sided CUSUM on the within-window background-subtracted motion index.

    Max CUSUM statistic in the window; a genuine level step accumulates linearly
    while noise random-walks as sqrt(t). (Deliberate substitute for BOCPD - see
    module docstring.)"""
    n = rep_amp_gain_normalized(sw, iw, fs)
    idx, _, _ = csi20.motion_intensity(n, fs=fs, bg_window_s=2.0, out_window_s=0.25)
    if len(idx) < 4:
        return 0.0
    mu, sd = idx.mean(), max(idx.std(), 1e-12)
    z = (idx - mu) / sd
    drift = 0.5
    sp = np.maximum.accumulate(np.maximum(0.0, np.cumsum(z - drift)))
    sm = np.maximum.accumulate(np.maximum(0.0, np.cumsum(-z - drift)))
    return float(max(sp[-1], sm[-1]))


# registry: name -> (callable, needs_iq, kind)
REPRESENTATIONS = {
    "raw_amplitude":        (rep_raw_amplitude, False, "series"),
    "amp_gain_normalized":  (rep_amp_gain_normalized, False, "series"),
    "common_mode_removed":  (rep_common_mode_removed, False, "series"),
    "pca_residual":         (rep_pca_residual, False, "series"),
    "complex_iq":           (rep_complex_iq, True, "series"),
    "sanitized_phase":      (rep_sanitized_phase, True, "series"),
    "phase_diff_adjacent":  (rep_phase_diff_adjacent, True, "series"),
    "phase_diff_reference": (rep_phase_diff_reference, True, "series"),
    "median_residual":      (rep_median_residual, False, "series"),
    "lowpass_smooth":       (rep_lowpass_smooth, False, "series"),
    "wavelet_haar_motion":  (rep_wavelet_haar_motion, False, "series"),
    "stft_band_ratio":      (feat_stft_band_ratio, False, "feature"),
    "autocorr_lag":         (feat_autocorr_lag, False, "feature"),
    "spectral_entropy":     (feat_spectral_entropy, False, "feature"),
    "fine_variance":        (feat_fine_variance, False, "feature"),
    "adaptive_background":  (feat_adaptive_background, False, "feature"),
    "subcarrier_correlation": (feat_subcarrier_correlation, False, "feature"),
    "cusum":                (feat_cusum, False, "feature"),
}


def motion_index_series(name, spec, iq, fs=FS, window_s=WINDOW_S, hop_s=HOP_S):
    """Per-window motion-index series for a representation."""
    fn, needs_iq, kind = REPRESENTATIONS[name]
    if needs_iq and iq is None:
        raise ValueError(f"{name} requires I/Q")
    iq56 = None
    if iq is not None:
        iq56 = iq if iq.shape[1] == N_SUB else iq[:, [k % 64 for k in CARRIERS]]
    if kind == "series":
        return _series_index(fn, spec, iq56, fs, window_s, hop_s)
    return _feature_index(fn, spec, iq56, fs, window_s, hop_s)


# ------------------------------------------------------------------- synthetic data
def synthetic_csi(duration_s=120.0, fs=FS, n_sub=N_SUB, seed=0,
                  motion=True, perturbation=None):
    """Controlled synthetic CSI: per-subcarrier complex Gaussian channel with an
    optional injected Doppler motion component and one environmental perturbation.

    Returns (spec[T,S] amplitudes, iq56[T,S] complex, motion_mask[T]).
    Amplitude scale/spread follows the soak (median ~23, per-subcarrier means 5-31).
    """
    rng = np.random.default_rng(seed)
    T = int(round(duration_s * fs))
    t = np.arange(T) / fs
    mu = rng.uniform(5.0, 31.0, n_sub)                    # static per-subcarrier level
    sigma = mu * 0.08                                     # amplitude-noise scale
    h = (rng.normal(0, sigma / math.sqrt(2), (T, n_sub))
         + 1j * rng.normal(0, sigma / math.sqrt(2), (T, n_sub)))
    h += mu[None, :] / math.sqrt(2) * (1 + 1j)

    motion_mask = np.zeros(T, dtype=bool)
    if motion:
        f_m = rng.uniform(0.3, 2.0)                       # injected Doppler (Hz)
        sel = rng.random(n_sub) < 0.40                    # moving multipath subset
        m = np.sin(2 * np.pi * f_m * t[:, None]
                   + rng.uniform(0, 2 * np.pi, n_sub)[None, :])
        half = T // 4
        motion_mask[half:T - half] = True                 # motion active in middle half
        seg = np.ix_(np.nonzero(motion_mask)[0], np.nonzero(sel)[0])
        # walking-scale modulation (soak motion-index residuals are ~7-23% of bg)
        h[seg] *= ((1 + 0.20 * m[seg]) * np.exp(1j * 0.40 * m[seg]))
    else:
        f_m = None

    if perturbation == "gain_drift":
        h *= (1.0 + 0.15 * (t / t[-1]) + 0.05 * np.sin(2 * np.pi * 0.01 * t))[:, None]
    elif perturbation == "gain_step":
        h[T // 2:] *= 1.5
    elif perturbation == "common_mode":
        c = (np.sin(2 * np.pi * 0.4 * t) + 0.5 * np.sin(2 * np.pi * 0.13 * t))
        h += (0.15 * mu.mean() * c)[:, None]              # same fluctuation everywhere
    elif perturbation == "multipath_drift":
        # correlated per-subcarrier phase random walk (groups of ~8 subcarriers)
        n_groups = max(1, n_sub // 8)
        walks = np.cumsum(rng.normal(0, 0.03, (T, n_groups)), axis=0)
        walks -= walks.mean(axis=0, keepdims=True)
        group = np.arange(n_sub) % n_groups
        h *= np.exp(1j * walks[:, group])
    elif perturbation is not None:
        raise ValueError(f"unknown perturbation {perturbation}")

    spec = np.abs(h)
    return spec, h, motion_mask, f_m


PERTURBATIONS = ("gain_drift", "gain_step", "common_mode", "multipath_drift")


def evaluate_synthetic(seeds=(0, 1, 2, 3), duration_s=120.0, fs=FS):
    """Core screen: per representation x perturbation, motion detectability retained
    vs clean, and false-motion inflation in no-motion controls.

    detectability d' = (mean idx | motion - mean idx | no motion) / pooled std,
    computed within one synthetic run using the motion_mask segments. Retention is
    reported in dB as 20*log10(d'_perturbed / d'_clean). Inflation is the ratio of
    no-motion-segment index std under perturbation vs clean (>1 = perturbation leaks
    into the index -> false-motion risk).
    """
    results = {name: {"clean": [], **{p: [] for p in PERTURBATIONS},
                      "inflation": {p: [] for p in PERTURBATIONS}}
               for name in REPRESENTATIONS}
    dprime_clean_nomotion = {name: [] for name in REPRESENTATIONS}

    for seed in seeds:
        base = {}
        for pert in (None,) + PERTURBATIONS:
            for has_motion in (True, False):
                spec, iq, mask, _ = synthetic_csi(
                    duration_s=duration_s, fs=fs, seed=seed,
                    motion=has_motion, perturbation=pert)
                base[(pert, has_motion)] = (spec, iq, mask)
        for name in REPRESENTATIONS:
            idx_clean = motion_index_series(name, *base[(None, True)][:2], fs=fs)
            mask = base[(None, True)][2]
            wmask = _window_mask(len(idx_clean), len(mask), mask)
            d_clean = _dprime(idx_clean, wmask)
            results[name]["clean"].append(d_clean)
            for pert in PERTURBATIONS:
                idx_p = motion_index_series(name, *base[(pert, True)][:2], fs=fs)
                d_p = _dprime(idx_p, wmask)
                ret_db = 20 * math.log10(max(d_p, 1e-9) / max(d_clean, 1e-9))
                results[name][pert].append(ret_db)
            # false-motion inflation: no-motion control, perturbed vs clean
            idx_nm_c = motion_index_series(name, *base[(None, False)][:2], fs=fs)
            for pert in PERTURBATIONS:
                idx_nm_p = motion_index_series(name, *base[(pert, False)][:2], fs=fs)
                infl = float(np.std(idx_nm_p) / max(np.std(idx_nm_c), 1e-30))
                results[name]["inflation"][pert].append(infl)
            dprime_clean_nomotion[name].append(float(np.mean(idx_nm_c)))

    out = {}
    for name in REPRESENTATIONS:
        r = results[name]
        out[name] = {
            "dprime_clean": float(np.mean(r["clean"])),
            "retention_db": {p: float(np.mean(r[p])) for p in PERTURBATIONS},
            "inflation": {p: float(np.mean(r["inflation"][p])) for p in PERTURBATIONS},
        }
    return out


def _window_mask(nwin, T, mask):
    """Map sample-level motion mask to window-level (majority of window samples)."""
    w, hop = int(WINDOW_S * FS), int(HOP_S * FS)
    out = np.zeros(nwin, dtype=bool)
    for i in range(nwin):
        seg = mask[i * hop:i * hop + w]
        out[i] = seg.mean() > 0.5 if len(seg) else False
    return out


def _dprime(idx, mask):
    a, b = idx[mask], idx[~mask]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = math.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / max(pooled, 1e-12))


# ------------------------------------------------------- real-data characterization
def characterize_soak(events_path=SOAK_EVENTS, max_windows=None):
    """Unlabeled stability characterization on the 30.6 min 20 Hz soak.

    EXPLORATORY ONLY: room state unknown, no occupancy claims. Metrics per
    representation: temporal drift (per-hour slope of windowed index), index CV,
    common-mode fraction of the transformed stream, PCA concentration, spectral
    entropy distribution of the transformed stream.
    """
    data = csi20.load_csi(events_path, want_iq=True)
    grid, spec_g, gap = csi20.regular_grid(data["t_s"], data["spectrum"], fs=FS)
    iq56 = data["iq"][:, [k % 64 for k in CARRIERS]]
    iq_g = np.empty((len(grid), N_SUB), dtype=complex)
    for c in range(N_SUB):
        iq_g[:, c] = (np.interp(grid, data["t_s"], iq56[:, c].real)
                      + 1j * np.interp(grid, data["t_s"], iq56[:, c].imag))
    dur_h = (grid[-1] - grid[0]) / 3600.0
    t_win = np.arange(0, len(spec_g) - int(WINDOW_S * FS) + 1,
                      int(HOP_S * FS)) / FS / 3600.0

    out = {"duration_h": dur_h, "gap_fraction": float(gap.mean()), "reps": {}}
    for name in REPRESENTATIONS:
        idx = motion_index_series(name, spec_g, iq_g, fs=FS)
        if max_windows:
            idx = idx[:max_windows]
        slope = float(np.polyfit(t_win[:len(idx)], idx, 1)[0]) if len(idx) > 2 else 0.0
        rec = dict(index_mean=float(idx.mean()), index_cv=float(idx.std()
                   / max(abs(idx.mean()), 1e-30)), drift_per_h=slope,
                   n_windows=int(len(idx)))
        # stream-level structure metrics on the transformed representation
        fn, needs_iq, kind = REPRESENTATIONS[name]
        if kind == "series":
            z = fn(spec_g[:4000], iq_g[:4000] if needs_iq else None, FS)
            z = np.asarray(z, dtype=float)
            zc = z - z.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(zc, compute_uv=False) ** 2
            rec["pca_top1_explained"] = float(sv[0] / max(sv.sum(), 1e-30))
            rec["common_mode_fraction"] = float(
                (zc.mean(axis=1, keepdims=True) * np.ones_like(zc)).var()
                / max(zc.var(), 1e-30))
            rec["spectral_entropy_mean"] = _stream_entropy(z, FS)
        out["reps"][name] = rec
    return out


def _stream_entropy(z, fs):
    Z = np.abs(np.fft.rfft(z - z.mean(axis=0, keepdims=True), axis=0)) ** 2
    p = Z / np.maximum(Z.sum(axis=0, keepdims=True), 1e-30)
    ent = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=0) / math.log(Z.shape[0])
    return float(ent.mean())


# -------------------------------------------------------------------- compute cost
def measure_cost(reps=3, reps_timing=25):
    """Measured ms per 4 s window (56 subcarriers, 80 packets) per representation,
    on THIS machine (Apple Silicon Mac, Python). Memory = tracemalloc peak per call.
    Pi 5 verdicts apply the 4-8x single-thread scaling convention from
    docs/PHANTOM_PI5_COMPATIBILITY.md (ESTIMATE, not measured on Pi)."""
    spec, iq, _, _ = synthetic_csi(duration_s=WINDOW_S, seed=7)
    out = {}
    for name, (fn, needs_iq, kind) in REPRESENTATIONS.items():
        args = (spec, iq if needs_iq else None, FS)
        fn(*args)  # warm up
        best = []
        tracemalloc.start()
        for _ in range(reps_timing):
            t0 = time.perf_counter()
            fn(*args)
            best.append((time.perf_counter() - t0) * 1e3)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ms = float(np.median(best))
        pi_ms = (4 * ms, 8 * ms)   # ESTIMATE per compat-doc convention
        # budget: decisions hop 0.4 s (2.5 Hz); per-packet streaming budget 50 ms
        feasible = pi_ms[1] < 400.0
        out[name] = dict(mac_ms=ms, mac_ms_min=float(min(best)),
                         peak_kib=peak / 1024.0,
                         pi5_ms_estimate=list(pi_ms),
                         realtime_400ms_mac=ms < 400.0,
                         realtime_400ms_pi5_estimate=feasible)
    return out


# --------------------------------------------------------------------------- driver
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    print("[1/3] synthetic robustness screen ...")
    synth = evaluate_synthetic()
    print("[2/3] unlabeled soak characterization ...")
    soak = characterize_soak()
    print("[3/3] compute cost ...")
    cost = measure_cost()

    results = dict(experiment="20261130-sigproc-01", fs=FS, motion_band=MOTION_BAND,
                   window_s=WINDOW_S, hop_s=HOP_S,
                   synthetic=synth, soak=soak, cost=cost,
                   notes=dict(
                       labels="soak UNLABELED; characterization is exploratory only",
                       pi5="Pi numbers are ESTIMATES via the 4-8x convention in "
                           "docs/PHANTOM_PI5_COMPATIBILITY.md; Mac numbers measured",
                       pywt="pywt NOT installed; Haar DWT implemented in numpy"))
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)

    # figure 1: retention heatmap
    names = list(REPRESENTATIONS)
    R = np.array([[synth[n]["retention_db"][p] for p in PERTURBATIONS] for n in names])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(np.clip(R, -20, 5), cmap="RdYlGn", vmin=-20, vmax=5, aspect="auto")
    ax.set_xticks(range(len(PERTURBATIONS)), PERTURBATIONS, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(PERTURBATIONS)):
            ax.text(j, i, f"{R[i, j]:+.1f}", ha="center", va="center", fontsize=6)
    ax.set_title("Motion detectability retention vs clean (dB); 0 = unchanged")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figures", "retention_heatmap.png"), dpi=140)
    plt.close(fig)

    # figure 2: cost
    fig, ax = plt.subplots(figsize=(8, 4))
    ms = [cost[n]["mac_ms"] for n in names]
    ax.barh(names, ms)
    ax.set_xlabel("ms per 4 s window (Mac, measured)")
    ax.axvline(400, color="r", ls="--", label="0.4 s decision budget")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figures", "compute_cost.png"), dpi=140)
    plt.close(fig)
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
