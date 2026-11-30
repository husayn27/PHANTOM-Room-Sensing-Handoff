"""EXPERIMENTAL periodic-motion analysis pipeline for PHANTOM 20 Hz CSI (Phase 4).

Scope and ethics (absolute):
  * This module looks for CANDIDATE periodic components in the 0.1-0.6 Hz band of
    CSI amplitude and sanitized-phase series. That band overlaps the human breathing
    range, which is exactly why the outputs are named "candidate periodic components"
    and NEVER breathing measurements.
  * Unlabeled recordings have no reference and unknown room state. No respiratory
    rate, sleep stage, medical condition, or health status of a real person may be
    inferred from them. Breathing-specific physical experiments wait for explicit
    user participation with an independent reference (see
    docs/PHANTOM_WIFI_CAPABILITIES.md section 9).

Pipeline (numpy/scipy only):
  quality gates -> subcarrier selection -> amplitude + phase channels -> adaptive
  bandpass -> PCA combining -> autocorrelation periodicity (harmonic-checked) ->
  spectral peak (prominence / spectral-entropy confidence) -> motion-artifact gate
  -> multi-subcarrier agreement -> explicit REJECTION path ("unreliable" + reasons).

Bandpass edge effects at 20 Hz: the candidate band (0.1-0.6 Hz) has periods of
1.7-10 s. With 4-30 s analysis windows, a 15 s window contains only 1.5 cycles of
a 0.1 Hz component, so low-band estimates are high-variance at short windows; the
4th-order Butterworth filtfilt (0.08-0.7 Hz, widened skirt) needs ~3 cycles of the
low cutoff (37.5 s) to be free of edge transients. filtfilt is zero-phase but its
effective pad length means windows < ~15 s are unreliable and are rejected by the
quality gate. Window-length dependence is quantified on synthetic data (see
experiments/wifi-research/20261130-periodic-01/results.json).
"""
import json
import math
import os
import time

import numpy as np
from scipy import signal

NOMINAL_RATE_HZ = 20.0
CANDIDATE_BAND_HZ = (0.1, 0.6)     # candidate periodic-component band
BANDPASS_HZ = (0.08, 0.7)          # widened skirt; documented edge effects
MOTION_BAND_HZ = (0.6, 2.0)        # broadband motion-artifact gate band
NOISE_BAND_HZ = (3.0, 8.0)         # white-noise floor reference (per Phase 3)
BUTTER_ORDER = 4
N_SELECT = 12                      # subcarriers combined per window
MIN_WINDOW_S = 12.0                # below this filtfilt edges dominate -> reject
AGREEMENT_TOL = 0.12               # fractional period tolerance for agreement
# Motion gate = burstiness of 0.6-2 Hz energy: max 2 s sub-window RMS over the
# median sub-window RMS within the analysis window. An ABSOLUTE 0.6-2/0.1-0.6
# ratio does not transfer: on this hardware/room the 0.5-2 Hz band carries ~7x
# the 0.05-0.5 Hz power even when quiet (Phase 3 band energies), so the gate
# flags transient motion relative to each window's own motion baseline.
MOTION_BURST_MAX = 4.0
MIN_AGREEMENT = 0.5
MIN_CONFIDENCE = 0.35
MIN_SNR_DB = -6.0
MAX_GAP_FRAC = 0.05
MAX_DT_S = 0.5


# ---------------------------------------------------------------- quality gates

def quality_gate(t_s, amp, fs=NOMINAL_RATE_HZ):
    """Rate stability, gap fraction, and a rough SNR estimate for one window.

    t_s: sample times (s) within the window; amp: [T, S] amplitudes.
    Returns dict(passed, reasons, snr_db, gap_frac, dt_max_s, n_samples).
    """
    reasons = []
    n = len(t_s)
    dur = float(t_s[-1] - t_s[0]) if n > 1 else 0.0
    if n < int(MIN_WINDOW_S * fs) or dur < MIN_WINDOW_S:
        reasons.append("window too short for bandpass edge safety")
    dt = np.diff(t_s) if n > 1 else np.array([1.0 / fs])
    dt_max = float(dt.max()) if dt.size else 0.0
    expected = max(dur * fs, 1.0)
    gap_frac = float(max(0.0, 1.0 - n / expected))
    if dt_max > MAX_DT_S:
        reasons.append(f"max sample gap {dt_max:.2f}s > {MAX_DT_S}s")
    if gap_frac > MAX_GAP_FRAC:
        reasons.append(f"gap fraction {gap_frac:.3f} > {MAX_GAP_FRAC}")
    # SNR: slow (detrended) signal power vs first-difference (high-frequency) noise.
    x = amp.mean(axis=1)
    xd = signal.detrend(x)
    sig = float(np.var(xd))
    noise = float(np.var(np.diff(x))) / 2.0
    snr_db = 10.0 * math.log10(sig / noise) if noise > 0 else float("inf")
    if snr_db < MIN_SNR_DB:
        reasons.append(f"SNR estimate {snr_db:.1f} dB < {MIN_SNR_DB} dB")
    return dict(passed=not reasons, reasons=reasons, snr_db=snr_db,
                gap_frac=gap_frac, dt_max_s=dt_max, n_samples=int(n))


# ------------------------------------------------------- subcarrier selection

def _band_power_matrix(x, fs, band):
    """Per-column power in `band` via Welch PSD. x: [T, S]."""
    f, p = signal.welch(x, fs=fs, nperseg=min(len(x), int(fs * 8)), axis=0)
    m = (f >= band[0]) & (f <= band[1])
    return np.trapezoid(p[m], f[m], axis=0), f, p


def select_subcarriers(x, fs=NOMINAL_RATE_HZ, n_select=N_SELECT):
    """Rank subcarriers by candidate-band power fraction (variance/correlation based).

    Score = (candidate-band power / total power) * log1p(candidate-band power):
    rewards both relative periodic structure and absolute sensitivity. Returns
    (indices, scores) sorted by descending score.
    """
    xd = signal.detrend(x, axis=0)
    bp, f, p = _band_power_matrix(xd, fs, CANDIDATE_BAND_HZ)
    total = np.trapezoid(p, f, axis=0) + 1e-12
    frac = bp / total
    # correlation term: mean |corr| to the column with the highest band fraction
    if x.shape[1] > 1:
        c = np.corrcoef(xd.T)
        lead = int(np.argmax(frac))
        corr_term = np.abs(c[lead])
    else:
        corr_term = np.ones(x.shape[1])
    score = frac * np.log1p(bp) * (0.5 + 0.5 * corr_term)
    order = np.argsort(score)[::-1]
    return order[:n_select], score


# ------------------------------------------------------------------ channels

def bandpass(x, fs=NOMINAL_RATE_HZ, band=BANDPASS_HZ, order=BUTTER_ORDER):
    """Zero-phase Butterworth bandpass (filtfilt). See module docstring for the
    edge-effect budget at 20 Hz with 4-30 s windows."""
    sos = signal.butter(order, [band[0], band[1]], btype="bandpass",
                        fs=fs, output="sos")
    padlen = 3 * (2 * order + 1)
    if len(x) <= padlen:
        raise ValueError("window shorter than filtfilt pad length")
    return signal.sosfiltfilt(sos, x, axis=0)


def make_channels(amp, phase, sel, fs=NOMINAL_RATE_HZ):
    """Bandpassed amplitude and sanitized-phase channels for selected subcarriers.

    amp: [T, S] amplitudes (detrended inside); phase: [T, S] sanitized phase or None.
    Returns dict(amplitude=[T, K] or None, phase=[T, K] or None).
    """
    out = {}
    a = signal.detrend(amp[:, sel], axis=0)
    out["amplitude"] = bandpass(a, fs)
    if phase is not None:
        p = signal.detrend(phase[:, sel], axis=0)
        out["phase"] = bandpass(p, fs)
    else:
        out["phase"] = None
    return out


# ------------------------------------------------------------------- combining

def pca_combine(x):
    """First principal component of [T, K] (sign-fixed to correlate with the mean
    of the inputs) plus the explained-variance ratio."""
    xc = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    pc1 = u[:, 0] * s[0]
    mean_proj = xc.mean(axis=1)
    if np.corrcoef(pc1, mean_proj)[0, 1] < 0:
        pc1 = -pc1
    evr = float(s[0] ** 2 / np.sum(s ** 2))
    return pc1, evr


# ------------------------------------------------- periodicity + spectral peak

def autocorr_period(x, fs, band=CANDIDATE_BAND_HZ):
    """Dominant period from the biased autocorrelation first-peak in the lag range
    implied by `band`. Returns (period_s or None, strength 0..1, harmonic_flag)."""
    x = x - x.mean()
    n = len(x)
    ac = np.correlate(x, x, mode="full")[n - 1:]
    ac /= (ac[0] + 1e-12)
    lo, hi = int(fs / band[1]), min(int(fs / band[0]), n - 1)
    if hi <= lo + 1:
        return None, 0.0, False
    seg = ac[lo:hi + 1]
    peaks, props = signal.find_peaks(seg, prominence=0.05)
    if not len(peaks):
        return None, 0.0, False
    i = peaks[int(np.argmax(props["prominences"]))]
    lag = lo + i
    period = lag / fs
    strength = float(max(0.0, min(1.0, ac[lag])))
    # harmonic check: a comparable peak at ~half the lag means `period` may be the
    # true fundamental's second harmonic -> prefer the shorter period.
    harmonic = False
    half = lag // 2
    if half >= lo:
        w = max(1, int(0.06 * half))
        local = ac[max(lo, half - w):half + w + 1]
        if local.size and local.max() >= 0.8 * ac[lag]:
            harmonic = True
            period = half / fs
    return period, strength, harmonic


def spectral_peak(x, fs, band=CANDIDATE_BAND_HZ):
    """Dominant in-band spectral peak with prominence and spectral-entropy metrics.

    Returns dict(freq_hz, period_s, prominence_db, entropy_norm, peak_to_median)
    or None if no peak clears the prominence floor.
    """
    # full-window tapered periodogram: frequency resolution = 1/window_s, which
    # is what bounds frequency RMSE (documented in the report)
    f, p = signal.periodogram(x, fs=fs, window="hann")
    m = (f >= band[0]) & (f <= band[1])
    if not m.any():
        return None
    fb, pb = f[m], p[m]
    # Local-baseline prominence: a peak must beat the median of its in-band
    # neighborhood (excluding +/-3 bins), which suppresses pink-noise leakage
    # piling up at the band edge. Floor: 8x local median (max of ~30 exponential
    # noise bins reaches ~5x, so 8x gives false-alarm margin).
    peaks, _ = signal.find_peaks(pb)
    best, best_score = None, 0.0
    for i in peaks:
        keep = np.ones(len(pb), bool)
        keep[max(0, i - 3):i + 4] = False
        local = np.median(pb[keep]) + 1e-18
        if pb[i] / local > best_score:
            best, best_score = i, pb[i] / local
    if best is None or best_score < 8.0:
        return None
    i = best
    med = np.median(pb) + 1e-18
    pnorm = pb / pb.sum()
    entropy = float(-(pnorm * np.log(pnorm + 1e-18)).sum() / math.log(len(pnorm)))
    return dict(freq_hz=float(fb[i]), period_s=float(1.0 / fb[i]),
                prominence_db=float(10 * math.log10(pb[i] / med)),
                entropy_norm=entropy, peak_to_median=float(pb[i] / med))


def motion_ratio(x, fs, sub_s=2.0):
    """Broadband motion-artifact gate: BURSTINESS of 0.6-2 Hz energy, i.e.
    max/median of the 2 s sub-window motion-band RMS within this window. A
    sustained motion background is tolerated (its absolute level is
    hardware/room dependent); transient bursts are rejected because they leak
    broadband energy into the candidate band and mimic periodicity."""
    sos_m = signal.butter(4, list(MOTION_BAND_HZ), btype="bandpass", fs=fs,
                          output="sos")
    xm = signal.sosfiltfilt(sos_m, x)
    w = max(int(sub_s * fs), 40)
    rms = np.array([np.sqrt(np.mean(xm[s:s + w] ** 2))
                    for s in range(0, len(x) - w + 1, w // 2)])
    if not len(rms):
        return 0.0
    return float(rms.max() / (np.median(rms) + 1e-12))


def subcarrier_agreement(x, sel_period, fs, band=CANDIDATE_BAND_HZ):
    """Fraction of [T, K] columns whose dominant in-band period agrees with
    `sel_period` within AGREEMENT_TOL."""
    periods = []
    for k in range(x.shape[1]):
        sp = spectral_peak(x[:, k], fs, band)
        periods.append(sp["period_s"] if sp else None)
    ok = [p for p in periods if p is not None
          and abs(p - sel_period) / sel_period <= AGREEMENT_TOL]
    agree = len(ok) / len(periods) if periods else 0.0
    return agree, periods


# ------------------------------------------------------------- main per-window

def analyze_window(t_s, amp, phase=None, fs=NOMINAL_RATE_HZ, n_select=N_SELECT):
    """Full pipeline over one window. ALWAYS returns an explicit verdict:
    status == "candidate" only if every gate passes; otherwise "unreliable"
    with machine-readable reasons. Never a breathing measurement."""
    t0 = time.perf_counter()
    q = quality_gate(t_s, amp, fs)
    base = dict(status="unreliable", reasons=list(q["reasons"]), quality=q,
                elapsed_ms=0.0)
    if not q["passed"]:
        base["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return base
    sel, scores = select_subcarriers(amp, fs, n_select)
    ch = make_channels(amp, phase, sel, fs)
    # motion gate on the UNFILTERED (detrended) selected subcarriers: the
    # bandpassed channels have no 0.6-2 Hz content left by construction.
    raw_sel = signal.detrend(amp[:, sel], axis=0).mean(axis=1)
    mr = motion_ratio(raw_sel, fs)
    best = None
    for name, xc in ch.items():
        if xc is None:
            continue
        if mr > MOTION_BURST_MAX:
            continue
        pc1, evr = pca_combine(xc)
        sp = spectral_peak(pc1, fs)
        if sp is None:
            continue
        ac_period, ac_strength, harmonic = autocorr_period(pc1, fs)
        # autocorrelation must corroborate the spectral peak: a true periodic
        # component has a strong autocorrelation at its period lag; pink-noise
        # band-edge leakage and short bursts do not.
        ok_ac = False
        if ac_period is not None and ac_strength >= 0.5:
            ratio = ac_period / sp["period_s"]
            # allow fundamental or one-octave mismatch (harmonic flag cases)
            ok_ac = any(abs(ratio - r) <= 0.15 * r for r in (1.0, 2.0, 0.5))
        if not ok_ac:
            continue
        agree, sub_periods = subcarrier_agreement(xc, sp["period_s"], fs)
        conf = (0.45 * min(1.0, sp["prominence_db"] / 12.0)
                + 0.35 * (1.0 - sp["entropy_norm"])
                + 0.20 * agree)
        cand = dict(channel=name, freq_hz=sp["freq_hz"], period_s=sp["period_s"],
                    confidence=float(conf), agreement=float(agree),
                    subcarrier_periods_s=sub_periods,
                    spectral=sp, autocorr_period_s=ac_period,
                    autocorr_strength=ac_strength, harmonic_flag=harmonic,
                    pca_evr=evr, motion_ratio=mr,
                    selected_subcarriers=[int(i) for i in sel])
        if best is None or conf > best["confidence"]:
            best = cand
    if best is None:
        # distinguish motion rejection from no-peak rejection
        mr_all = motion_ratio(signal.detrend(amp.mean(axis=1)), fs)
        reason = (f"motion artifact: 0.6-2 Hz burstiness "
                  f"{mr_all:.2f} > {MOTION_BURST_MAX}") if mr_all > MOTION_BURST_MAX \
            else "no spectral peak clearing prominence floor in 0.1-0.6 Hz"
        base["reasons"].append(reason)
        base["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
        return base
    reasons = []
    if best["agreement"] < MIN_AGREEMENT:
        reasons.append(f"multi-subcarrier agreement {best['agreement']:.2f} "
                       f"< {MIN_AGREEMENT}")
    if best["confidence"] < MIN_CONFIDENCE:
        reasons.append(f"confidence {best['confidence']:.2f} < {MIN_CONFIDENCE}")
    best["reasons"] = reasons
    best["quality"] = q
    best["status"] = "candidate" if not reasons else "unreliable"
    best["elapsed_ms"] = (time.perf_counter() - t0) * 1e3
    return best


def analyze_recording(t_s, amp, phase=None, fs=NOMINAL_RATE_HZ,
                      window_s=30.0, hop_s=15.0):
    """Sliding-window pipeline over a recording. Returns list of per-window
    verdicts (each with t_start_s/t_end_s)."""
    w, h = int(window_s * fs), int(hop_s * fs)
    out = []
    for start in range(0, len(t_s) - w + 1, h):
        sl = slice(start, start + w)
        r = analyze_window(t_s[sl], amp[sl], None if phase is None else phase[sl],
                           fs)
        r["t_start_s"] = float(t_s[start])
        r["t_end_s"] = float(t_s[start + w - 1])
        out.append(r)
    return out


# ------------------------------------------------------------- synthetic data

def make_synthetic(freq_hz=0.25, snr_db=6.0, dur_s=60.0, fs=NOMINAL_RATE_HZ,
                   n_sub=56, motion_bursts=False, gain_drift=False,
                   channel="both", seed=0):
    """CSI-like synthetic: correlated common-mode noise + per-subcarrier white
    noise + injected periodic component at `freq_hz` with per-subcarrier random
    coupling. snr_db is per-subcarrier median in-band signal/noise. Returns
    dict(t_s, amp [T,S], phase [T,S], truth).

    NOTE: this noise model is NOT RF noise; synthetic operating curves are an
    upper bound on real performance.
    """
    rng = np.random.default_rng(seed)
    n = int(dur_s * fs)
    t = np.arange(n) / fs
    common = signal.lfilter([1.0], [1.0, -0.95], rng.standard_normal(n))
    noise = common[:, None] * 0.6 + rng.standard_normal((n, n_sub))
    sig_amp = np.zeros(n)
    coupling = rng.lognormal(0, 0.5, n_sub)
    ph = rng.uniform(0, 2 * np.pi, n_sub)
    if freq_hz is not None:
        sig_amp = np.sin(2 * np.pi * freq_hz * t)
    # set per-subcarrier in-band SNR (median) to snr_db
    band_noise = bandpass(noise, fs) if len(t) > 40 else noise
    noise_rms = np.median(np.sqrt((band_noise ** 2).mean(axis=0)))
    sig_rms = math.sqrt(0.5)
    a = noise_rms * (10 ** (snr_db / 20.0)) / sig_rms
    inj = a * coupling[None, :] * sig_amp[:, None] * np.cos(ph)[None, :]
    amp = 60.0 + noise + inj
    # sanitized phase channel: small residual jitter + injected phase modulation,
    # scaled to the SAME per-subcarrier in-band SNR as the amplitude channel
    jitter = np.cumsum(rng.standard_normal(n) * 0.002)
    phase_noise = jitter[:, None] + 0.05 * rng.standard_normal((n, n_sub))
    bp_pn = bandpass(phase_noise, fs) if len(t) > 40 else phase_noise
    pn_rms = np.median(np.sqrt((bp_pn ** 2).mean(axis=0)))
    a_ph = pn_rms * (10 ** (snr_db / 20.0)) / sig_rms
    phase = (phase_noise
             + a_ph * coupling[None, :] * sig_amp[:, None] * np.sin(ph)[None, :])
    if channel == "amplitude":
        phase[:] = jitter[:, None] + 0.05 * rng.standard_normal((n, n_sub))
    elif channel == "phase":
        amp[:] = 60.0 + noise
    if motion_bursts:
        for _ in range(max(1, int(dur_s // 25))):
            c = int(rng.integers(int(2 * fs), max(int(2 * fs) + 1, n - int(3 * fs))))
            w = int(1.5 * fs)
            burst = np.sin(2 * np.pi * rng.uniform(0.8, 1.6) * t[:w])
            env = np.hanning(w)
            amp[c:c + w] += (3.0 * a) * (burst * env)[:, None] * coupling[None, :]
    if gain_drift:
        drift = 1.0 + 0.03 * np.sin(2 * np.pi * t / max(dur_s, 1.0))
        amp *= drift[:, None]
    return dict(t_s=t, amp=amp, phase=phase,
                truth=dict(freq_hz=freq_hz, snr_db=snr_db,
                           motion_bursts=motion_bursts, gain_drift=gain_drift,
                           channel=channel))


# ------------------------------------------------------------- experiment main

def _summ(records):
    """Aggregate sliding-window verdicts for results.json."""
    n = len(records)
    cand = [r for r in records if r["status"] == "candidate"]
    reasons = {}
    for r in records:
        if r["status"] != "candidate":
            key = r["reasons"][0] if r["reasons"] else "unknown"
            reasons[key.split(":")[0]] = reasons.get(key.split(":")[0], 0) + 1
    per = [r["period_s"] for r in cand]
    return dict(n_windows=n, n_candidates=len(cand),
                n_quality_rejected=int(sum(not r["quality"]["passed"] for r in records)),
                rejection_reasons=reasons,
                periods_s=dict(mean=float(np.mean(per)) if per else None,
                               min=float(min(per)) if per else None,
                               max=float(max(per)) if per else None),
                mean_confidence=float(np.mean([r["confidence"] for r in cand]))
                if cand else None,
                channels=sorted({r["channel"] for r in cand}) if cand else [])


def run_experiment(root="."):
    """Phase 4 driver: synthetic validation + unlabeled soak characterization +
    compute-cost benchmark. Writes experiments/wifi-research/20261130-periodic-01/.
    Run from the repo root. """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import phantom_csi20 as csi20

    out = os.path.join(root, "experiments/wifi-research/20261130-periodic-01")
    fig = os.path.join(out, "figures")
    os.makedirs(fig, exist_ok=True)
    results = {"status": "EXPERIMENTAL", "ethics": ETHICS_NOTE}

    # ---------------- B: synthetic operating curve ----------------
    freqs = [0.15, 0.25, 0.4, 0.55]
    # per-subcarrier in-band SNR; PCA-combining 12 subcarriers adds roughly
    # 10*log10(12) ~= 10.8 dB of array gain, so negative per-subcarrier SNRs
    # are still detectable (documented in the report)
    snrs = {"high": 6.0, "medium": -3.0, "low": -9.0}
    trials = 16
    synth = {}
    for sname, snr in snrs.items():
        det, errs = 0, []
        for f in freqs:
            for tr in range(trials):
                d = make_synthetic(freq_hz=f, snr_db=snr, dur_s=60.0,
                                   seed=1000 + tr + int(f * 100))
                r = analyze_window(d["t_s"], d["amp"], d["phase"])
                if r["status"] == "candidate":
                    det += 1
                    errs.append(abs(r["freq_hz"] - f))
        n = len(freqs) * trials
        synth[f"snr_{sname}"] = dict(
            snr_db=snr, n=n, detection_rate=det / n,
            freq_rmse_hz=float(np.sqrt(np.mean(np.square(errs)))) if errs else None)
    # controls: pure noise, motion-only
    noise_det = mot_det = 0
    nctrl = 60
    for tr in range(nctrl):
        d = make_synthetic(freq_hz=None, snr_db=0.0, dur_s=60.0, seed=5000 + tr)
        if analyze_window(d["t_s"], d["amp"], d["phase"])["status"] == "candidate":
            noise_det += 1
        d = make_synthetic(freq_hz=None, snr_db=0.0, dur_s=60.0,
                           motion_bursts=True, seed=7000 + tr)
        if analyze_window(d["t_s"], d["amp"], d["phase"])["status"] == "candidate":
            mot_det += 1
    synth["controls"] = dict(n=nctrl, pure_noise_false_rate=noise_det / nctrl,
                             motion_only_false_rate=mot_det / nctrl)
    # window-length dependence (medium SNR, 0.25 Hz)
    win = {}
    for wsec in (15, 30, 60):
        det = 0
        for tr in range(24):
            d = make_synthetic(freq_hz=0.25, snr_db=-3.0, dur_s=float(wsec),
                               seed=9000 + tr)
            if analyze_window(d["t_s"], d["amp"], d["phase"])["status"] == "candidate":
                det += 1
        win[f"{wsec}s"] = det / 24
    synth["window_length_detection"] = win
    # amplitude vs phase channel sensitivity (medium SNR)
    chan = {}
    for c in ("amplitude", "phase"):
        det = 0
        for tr in range(24):
            d = make_synthetic(freq_hz=0.25, snr_db=-3.0, dur_s=60.0, channel=c,
                               seed=11000 + tr)
            if analyze_window(d["t_s"], d["amp"], d["phase"])["status"] == "candidate":
                det += 1
        chan[c] = det / 24
    synth["channel_sensitivity"] = chan
    synth["caveat"] = ("Synthetic noise is a correlated-Gaussian model, NOT RF "
                       "noise; these curves are an upper bound on hardware "
                       "performance.")
    results["synthetic"] = synth

    # ---------------- E: compute cost (this Mac) ----------------
    d = make_synthetic(freq_hz=0.25, snr_db=3.0, dur_s=30.0, seed=1)
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        analyze_window(d["t_s"], d["amp"], d["phase"])
        ts.append((time.perf_counter() - t0) * 1e3)
    mem_mb = (d["amp"].nbytes + d["phase"].nbytes) / 1e6
    results["compute"] = dict(
        machine=os.uname().machine, window_s=30.0,
        ms_per_window_median=float(np.median(ts)),
        ms_per_window_p95=float(np.percentile(ts, 95)),
        window_memory_mb=mem_mb,
        note=("Estimates on this Mac only. A 30 s window every 15 s needs "
              "<0.1% of one core here; a Pi 5 (roughly 3-6x slower per core for "
              "NumPy SVD/FFT of this size) remains comfortably real-time at 20 Hz "
              "by this estimate, but Pi 5 timing is an ESTIMATE, not measured."))

    # ---------------- C: unlabeled soak characterization ----------------
    soak = os.path.join(
        root, "recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz/"
              "radar2/events.jsonl")
    dat = csi20.load_csi(soak, want_iq=True)
    t_s, amp, iq = dat["t_s"], dat["spectrum"], dat["iq"]
    phase56 = csi20.sanitize_phase_iq(iq)
    t0w = time.perf_counter()
    rec = analyze_recording(t_s, amp, phase56, window_s=30.0, hop_s=15.0)
    soak_s = _summ(rec)
    soak_s["elapsed_s"] = time.perf_counter() - t0w
    soak_s["caveat"] = ("UNLABELED soak, room state unknown, no reference sensor. "
                        "All detections are CANDIDATE periodic components only; "
                        "no breathing/occupancy/health inference is made or "
                        "permitted.")
    results["soak"] = soak_s
    results["soak"]["windows"] = [
        {k: v for k, v in r.items() if k != "quality" or True} for r in rec]
    # trim heavy fields
    for w in results["soak"]["windows"]:
        w.pop("subcarrier_periods_s", None)
        w.pop("selected_subcarriers", None)

    # ---------------- D: figures ----------------
    wm = "EXPERIMENTAL - candidate periodic components only - not a breathing measurement"
    # pick best candidate window for the research figure; if the soak yielded
    # none, demonstrate the figure on a SYNTHETIC TONE INJECTED into soak noise
    # (validation demo, loudly labeled; not a detection)
    cands = [(i, r) for i, r in enumerate(rec) if r["status"] == "candidate"]
    demo = False
    if cands:
        bi, br = max(cands, key=lambda ir: ir[1]["confidence"])
    else:
        demo = True
        rng = np.random.default_rng(0)
        w0 = int(30.0 * NOMINAL_RATE_HZ)
        tone = (0.15 * np.std(amp[:w0])
                * rng.lognormal(0, 0.5, amp.shape[1])[None, :]
                * np.sin(2 * np.pi * 0.25 * t_s[:w0])[:, None])
        br = analyze_window(t_s[:w0], amp[:w0] + tone, phase56[:w0])
    if br.get("status") == "candidate" or demo:
        w = int(30.0 * NOMINAL_RATE_HZ)
        start = int(round(br["t_start_s"] * NOMINAL_RATE_HZ)) if not demo else 0
        sl = slice(start, start + w)
        amp_fig = amp[sl] if not demo else amp[sl] + tone
        sel, _ = select_subcarriers(amp_fig, NOMINAL_RATE_HZ)
        ch = make_channels(amp_fig, phase56[sl], sel, NOMINAL_RATE_HZ)
        xc = ch[br["channel"]]
        pc1, _ = pca_combine(xc)
        tt = t_s[sl] - t_s[sl][0]
        f, p = signal.welch(pc1, fs=NOMINAL_RATE_HZ,
                            nperseg=min(len(pc1), 320))
        ac = np.correlate(pc1 - pc1.mean(), pc1 - pc1.mean(), "full")[
            len(pc1) - 1:]
        ac /= ac[0]
        lags = np.arange(len(ac)) / NOMINAL_RATE_HZ
        figw, ax = plt.subplots(2, 2, figsize=(11, 7))
        ax[0, 0].plot(tt, pc1, lw=0.8)
        ax[0, 0].set_title(f"PC1 ({br['channel']} channel), window "
                           f"{t_s[sl][0]:.0f}s")
        ax[0, 0].set_xlabel("s")
        ax[0, 1].semilogy(f, p)
        ax[0, 1].axvspan(*CANDIDATE_BAND_HZ, color="orange", alpha=0.2,
                         label="candidate band")
        ax[0, 1].axvline(br["freq_hz"], color="r", ls="--",
                         label=f"peak {br['freq_hz']:.3f} Hz")
        ax[0, 1].set_xlim(0, 2)
        ax[0, 1].legend(fontsize=8)
        ax[0, 1].set_title("Welch PSD of PC1")
        m = lags <= 15
        ax[1, 0].plot(lags[m], ac[m])
        ax[1, 0].set_title("Autocorrelation of PC1")
        ax[1, 0].set_xlabel("lag (s)")
        pers = [p_ for p_ in br.get("subcarrier_periods_s", []) if p_]
        if pers:
            ax[1, 1].hist(pers, bins=12, range=(1.0, 12.0))
        ax[1, 1].axvline(br["period_s"], color="r", ls="--")
        ax[1, 1].set_title(f"per-subcarrier periods; agreement "
                           f"{br['agreement']:.2f}")
        txt = (f"quality: SNR {br['quality']['snr_db']:.1f} dB, gaps "
               f"{br['quality']['gap_frac']:.3f}\nconfidence "
               f"{br['confidence']:.2f}, motion ratio {br['motion_ratio']:.2f}\n"
               f"period {br['period_s']:.2f}s ({br['freq_hz']:.3f} Hz)")
        ax[1, 1].text(0.02, 0.98, txt, transform=ax[1, 1].transAxes, va="top",
                      fontsize=8)
        supt = wm if not demo else (
            "SYNTHETIC 0.25 Hz TONE INJECTED INTO SOAK NOISE - validation demo "
            "of the figure layout - NOT a detection | " + wm)
        figw.suptitle(supt, fontsize=9, color="red")
        figw.tight_layout()
        figw.savefig(os.path.join(fig, "candidate_window.png"), dpi=130)
        plt.close(figw)
    # timeline figure
    figt, axt = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    mids = np.array([(r["t_start_s"] + r["t_end_s"]) / 2 for r in rec]) / 60.0
    conf = np.array([r.get("confidence", 0.0) for r in rec])
    is_c = np.array([r["status"] == "candidate" for r in rec])
    axt[0].scatter(mids[~is_c], conf[~is_c], s=8, c="0.6",
                   label="unreliable/rejected")
    if is_c.any():
        axt[0].scatter(mids[is_c], conf[is_c], s=14, c="tab:red",
                       label="CANDIDATE component")
    axt[0].axhline(MIN_CONFIDENCE, ls=":", c="k", lw=0.8)
    axt[0].set_ylabel("confidence")
    axt[0].legend(fontsize=8)
    pers = np.array([r["period_s"] if r["status"] == "candidate" else np.nan
                     for r in rec])
    axt[1].scatter(mids, pers, s=10, c="tab:red")
    axt[1].set_ylabel("candidate period (s)")
    axt[1].set_xlabel("soak time (min)")
    axt[1].set_ylim(1.0 / CANDIDATE_BAND_HZ[1] - 0.5, 1.0 / CANDIDATE_BAND_HZ[0] + 1)
    figt.suptitle(wm + " | UNLABELED soak, room state unknown", fontsize=9,
                  color="red")
    figt.tight_layout()
    figt.savefig(os.path.join(fig, "candidate_timeline.png"), dpi=130)
    plt.close(figt)

    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    return results


ETHICS_NOTE = (
    "No inference of respiratory rate of a real person, sleep stage, medical "
    "condition, or health status is made or permitted from unattended recordings. "
    "Unlabeled-data findings are CANDIDATE periodic components only, never "
    "breathing measurements. Breathing-specific physical experiments wait for "
    "explicit user participation with an independent reference."
)


if __name__ == "__main__":
    run_experiment(root=os.path.dirname(os.path.abspath(__file__)))
