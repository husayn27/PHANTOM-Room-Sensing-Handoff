"""Label-free Wi-Fi CSI environmental change detection (Phase 10, envintel-01).

Signal-level only. Nothing in this module detects, labels, or implies people,
presence, or activity. Every detection is an "environmental change candidate":
a mechanism-agnostic statement that the wireless channel statistics changed.

Detectors (all numpy/scipy, all on a [T, 56] amplitude matrix at fs Hz):

  * AdaptiveChannelMonitor  - EWMA baselines + quantile/z alarms on per-sample
                              channels (motion index, level-change dB).
  * covariance_change_scores- sliding-window subcarrier covariance/correlation
                              change vs a reference window; Frobenius and
                              affine-invariant geodesic distances.
  * PCAReconScorer          - small-k subspace fit on a reference segment;
                              per-window reconstruction error as a change score.
  * cusum                   - one-sided CUSUM change-point detection on a score.
  * segment_events          - group contiguous alarms into candidate events
                              (onset/peak/offset/duration/magnitude).
  * classify_event          - signature-only typing: transient vs persistent,
                              level-shift vs shape-change vs variance-change,
                              common-mode vs subcarrier-specific. Types describe
                              signal behavior, never causes.

Synthetic validation helpers (synthetic_baseline + INJECTORS) build soak-like
CSI and inject gain step, slow drift, single-subcarrier failure, broadband
transient, correlated multipath change, and variance doubling. Injections are
synthetic modifications of synthetic or recorded data and are labeled as such.
"""
from dataclasses import dataclass, field

import numpy as np

FS = 20.0  # nominal native rate of the 20 Hz soak


# ---------------------------------------------------------------------------
# score channels
# ---------------------------------------------------------------------------

def slow_median(x, fs=FS, window_s=30.0):
    """Slow rolling median per subcarrier (adaptive background)."""
    from scipy.ndimage import median_filter
    size = max(3, int(round(window_s * fs)) | 1)
    return median_filter(x, size=(size, 1), mode="nearest")


def motion_index(x, fs=FS, bg_window_s=30.0, out_window_s=1.0):
    """Background-subtracted motion index, 1 value per out_window_s seconds.

    UNLABELED signal statistic: mean |x - slow_median(x)| / background over time
    and subcarriers. High values mean the channel is fluctuating, nothing more.
    """
    bg = slow_median(x, fs, bg_window_s)
    resid = np.abs(x - bg) / np.maximum(bg, 1e-6)
    w = max(1, int(round(out_window_s * fs)))
    n = len(resid) // w * w
    return resid[:n].reshape(-1, w, x.shape[1]).mean(axis=(1, 2))


def level_change_db(x, fs=FS, window_s=2.0, ref_window_s=120.0):
    """Level change (dB) of each window's median spectrum vs an EWMA reference.

    Room-relative statistic (EWMA reference tracks slow state); it is NOT a
    motion proxy (see adapt-01: self-referenced dB change does not correlate
    with radar moving energy). Returns (scores[n_win], times_s[n_win]).
    """
    db = 20.0 * np.log10(np.maximum(x, 1e-9))
    w = max(1, int(round(window_s * fs)))
    n = len(db) // w * w
    med = np.median(db[:n].reshape(-1, w, db.shape[1]), axis=1)
    ref = np.array(med[0])
    alpha = w / max(ref_window_s * fs, w)
    scores = []
    for row in med:
        scores.append(float(np.median(row - ref)))
        ref = ref + alpha * (row - ref)
    times = (np.arange(len(scores)) + 0.5) * w / fs
    return np.asarray(scores), times


# ---------------------------------------------------------------------------
# adaptive thresholding
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveChannelMonitor:
    """EWMA baseline + alarm on one score stream.

    Two alarm modes:
      * quantile: alarm when score > threshold (calibrated from a quiet baseline
        via calibrate_quantile at a target false-alarm budget).
      * zscore:   alarm when score > ewma_mean + k * ewma_std (adapts online).

    The EWMA adapts only on non-alarm samples so alarms do not inflate the
    baseline. Per-channel instances: one per score stream.
    """
    alpha: float = 0.02
    k: float = 6.0
    mode: str = "quantile"
    threshold: float = None
    mean: float = field(init=False, default=None)
    var: float = field(init=False, default=None)

    def calibrate_quantile(self, quiet_scores, fa_budget_per_hour=1.0, window_s=1.0):
        """Pick a threshold from quiet-baseline scores for a FA budget.

        budget -> allowed alarm fraction = fa_per_hour * window_s / 3600.
        Hybrid: the empirical quantile, floored by a Gaussian-extrapolated
        threshold (mean + z*std) so budgets beyond the quiet sample's tail
        resolution (e.g. 1/hr on a 10 min baseline) still get a threshold.
        """
        from scipy.stats import norm
        s = np.asarray(quiet_scores, dtype=float)
        frac = min(0.5, fa_budget_per_hour * window_s / 3600.0)
        q = 100.0 * (1.0 - frac)
        empirical = float(np.percentile(s, q))
        gaussian = float(s.mean() + (norm.ppf(1.0 - frac) + 1.5) * s.std())
        self.threshold = max(empirical, gaussian)
        return self.threshold

    def update(self, score):
        """One score in, alarm bool out (streaming)."""
        if self.mean is None:
            self.mean, self.var = score, 1e-12
            return False
        std = np.sqrt(max(self.var, 1e-12))
        if self.mode == "quantile":
            if self.threshold is None:
                raise ValueError("calibrate_quantile first")
            alarm = score > self.threshold
        else:
            alarm = score > self.mean + self.k * std
        if not alarm:
            self.mean += self.alpha * (score - self.mean)
            self.var += self.alpha * ((score - self.mean) ** 2 - self.var)
        return bool(alarm)

    def alarms(self, scores):
        return np.array([self.update(float(s)) for s in scores], dtype=bool)


# ---------------------------------------------------------------------------
# covariance change
# ---------------------------------------------------------------------------

def _corr(a):
    c = a - a.mean(axis=0, keepdims=True)
    d = np.sqrt(np.maximum((c * c).sum(0), 1e-30))
    c = c / d
    return c.T @ c


def covariance_change_scores(x, fs=FS, ref_window_s=60.0, test_window_s=10.0,
                             hop_s=5.0):
    """Subcarrier covariance-structure change, SLIDING test vs ROLLING reference.

    At each hop the test window [t, t+test_window_s) is compared against the
    ref_window_s immediately before it. Scores:
      * frobenius: ||C_t - C_r||_F / ||C_r||_F on correlation matrices of
        per-frame gain-normalized log amplitudes (level-invariant by
        construction: common-mode gain steps are NOT visible to this score).
      * geodesic:  affine-invariant distance between raw-amplitude SPD
        covariance matrices (level-SENSITIVE), with shrinkage.
    Rolling reference => a persistent change decays after ~ref_window_s; this
    is an onset detector, and persistent-change follow-through is CUSUM's job.
    Returns dict(times_s, frobenius, geodesic).
    """
    z = np.log10(np.maximum(x, 1e-9))
    z = z - z.mean(axis=1, keepdims=True)  # gain-normalized (level-invariant)
    r = int(round(ref_window_s * fs))
    w, hop = int(round(test_window_s * fs)), int(round(hop_s * fs))
    times, fro, geo = [], [], []
    eye = 1e-6 * np.eye(x.shape[1])
    for s in range(0, len(x) - w - r + 1, hop):
        ref_z, test_z = z[s:s + r], z[s + r:s + r + w]
        cr, ct = _corr(ref_z), _corr(test_z)
        fro.append(np.linalg.norm(ct - cr) / max(np.linalg.norm(cr), 1e-12))
        cov_r = np.cov(x[s:s + r], rowvar=False) + eye
        cov_t = np.cov(x[s + r:s + r + w], rowvar=False) + eye
        ev_r, vec_r = np.linalg.eigh(cov_r)
        inv_sqrt = (vec_r / np.sqrt(np.maximum(ev_r, 1e-12))) @ vec_r.T
        ev = np.linalg.eigvalsh(inv_sqrt @ cov_t @ inv_sqrt)
        geo.append(float(np.sqrt((np.log(np.maximum(ev, 1e-12)) ** 2).sum())))
        times.append((s + r + w / 2) / fs)
    return dict(times_s=np.asarray(times), frobenius=np.asarray(fro),
                geodesic=np.asarray(geo))


# ---------------------------------------------------------------------------
# PCA reconstruction error
# ---------------------------------------------------------------------------

class PCAReconScorer:
    """Small-k subspace fit on a reference segment; per-window recon error score.

    The score is mean squared reconstruction error of gain-normalized windowed
    spectra onto the reference PCA basis, normalized by the reference error, so
    quiet data sits near 1.0.
    """

    def __init__(self, n_components=3):
        self.k = n_components
        self.basis = None
        self.mean = None
        self.scale = None

    def fit(self, ref):
        n = ref / np.maximum(ref.mean(axis=1, keepdims=True), 1e-6)
        self.mean = n.mean(axis=0)
        xc = n - self.mean
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        self.basis = vt[:self.k]
        err = self._err(n)
        self.scale = float(np.median(err))
        return self

    def _err(self, n):
        xc = n - self.mean
        recon = (xc @ self.basis.T) @ self.basis
        return ((xc - recon) ** 2).mean(axis=1)

    def scores(self, x, fs=FS, window_s=4.0):
        """Per-window mean normalized recon error; returns (scores, times_s)."""
        n = x / np.maximum(x.mean(axis=1, keepdims=True), 1e-6)
        err = self._err(n) / max(self.scale, 1e-12)
        w = max(1, int(round(window_s * fs)))
        m = len(err) // w * w
        win = err[:m].reshape(-1, w).mean(axis=1)
        return win, (np.arange(len(win)) + 0.5) * w / fs


# ---------------------------------------------------------------------------
# CUSUM
# ---------------------------------------------------------------------------

def cusum(scores, mu, drift, threshold, confirm=None):
    """One-sided CUSUM change-point detection against a fixed reference.

    g[t] = max(0, g[t-1] + score[t] - mu - drift), with mu/drift/threshold
    calibrated on a quiet baseline. A changepoint is declared when g crosses
    `threshold` AND (if confirm is not None) the raw score exceeds `confirm`
    (an absolute level, typically the adaptive channel's alarm threshold);
    the confirmation ties CUSUM to the channel budget and rejects slow-wander
    accumulation. g resets after each declaration.
    Returns (g, changepoint_indices).
    """
    g = np.zeros(len(scores))
    cps = []
    in_alarm = False
    for i, s in enumerate(scores):
        if i == 0:
            continue
        g[i] = max(0.0, g[i - 1] + (s - mu) - drift)
        if g[i] > threshold and not in_alarm:
            if confirm is None or s > confirm:
                cps.append(i)
                g[i] = 0.0  # reset after declaration; restart accumulation
                in_alarm = True
            # confirm failed: do NOT latch; retry on the next sample while g
            # stays high (a real change will satisfy confirm eventually)
        elif g[i] <= 0.0:
            in_alarm = False
    return g, np.asarray(cps, dtype=int)


# ---------------------------------------------------------------------------
# event segmentation and signature typing
# ---------------------------------------------------------------------------

def segment_events(alarm, times_s, scores=None, gap_s=2.0, min_duration_s=0.0):
    """Group contiguous alarm samples into environmental change candidates.

    Alarms separated by <= gap_s are merged. Each event carries onset/peak/
    offset/duration/magnitude (peak score and integrated excess over threshold
    baseline if scores given). Labels are mechanism-agnostic.
    """
    events = []
    i, n = 0, len(alarm)
    while i < n:
        if not alarm[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (alarm[j + 1] or
                             (j + 2 < n and alarm[j + 2] and
                              times_s[j + 2] - times_s[j] <= gap_s)):
            j += 1 if alarm[j + 1] else 2
        onset, offset = times_s[i], times_s[j]
        ev = dict(onset_s=float(onset), offset_s=float(offset),
                  duration_s=float(offset - onset),
                  peak_s=float(onset), magnitude=None)
        if scores is not None:
            seg = np.asarray(scores[i:j + 1], dtype=float)
            pk = int(np.nanargmax(seg))
            ev["peak_s"] = float(times_s[i + pk])
            ev["magnitude"] = float(seg[pk])
        if ev["duration_s"] >= min_duration_s:
            events.append(ev)
        i = j + 1
    return events


def classify_event(x, fs, event, level_scores=None, level_times=None):
    """Signature-only typing of one candidate event. NEVER a cause attribution.

    Returns flags:
      persistence:  'transient' | 'persistent'  (does the level recover after?)
      change_kind:  'level-shift' | 'shape-change' | 'variance-change'
                    (dominant axis of change)
      scope:        'common-mode' | 'subcarrier-specific'
    plus numeric evidence (pre/post level dB, shape RMS dB, variance ratio,
    per-subcarrier concentration).
    """
    on, off = event["onset_s"], event["offset_s"]
    pre = x[int(max(0, on - 30) * fs):int(max(on - 2, 0) * fs)]
    during = x[int(on * fs):int(min(off + 1, len(x) / fs) * fs)]
    post = x[int(min(off + 2, len(x) / fs) * fs):int(min(off + 32, len(x) / fs) * fs)]
    db = lambda a: 20.0 * np.log10(np.maximum(a, 1e-9))
    out = dict(pre_level_db=None, post_level_db=None, shape_rms_db=None,
               variance_ratio=None, concentration=None)
    if len(pre) < 10 or len(during) < 5:
        return dict(persistence="unknown", change_kind="unknown",
                    scope="unknown", evidence=out)
    pre_med = db(np.median(pre, axis=0))
    post_med = db(np.median(post, axis=0)) if len(post) >= 10 else None
    dur_med = db(np.median(during, axis=0))

    level_shift = float(np.median(dur_med - pre_med))
    shape = dur_med - pre_med - level_shift
    shape_rms = float(np.sqrt((shape ** 2).mean()))
    # variance axis on BACKGROUND-SUBTRACTED residuals (slow wander otherwise
    # dominates raw variance and a mere gain step looks like a variance change)
    resid_pre = pre - slow_median(pre, fs, window_s=10.0)
    resid_dur = during - slow_median(during, fs, window_s=10.0)
    pre_var_sc = resid_pre.var(axis=0)
    dur_var_sc = resid_dur.var(axis=0)
    var_ratio = float(dur_var_sc.mean() / max(pre_var_sc.mean(), 1e-12))

    abs_shape = np.abs(dur_med - pre_med)
    concentration = float(abs_shape.max() / max(np.median(abs_shape), 1e-9))

    if post_med is not None:
        # persistence judged on the WORST subcarrier, so a subcarrier-specific
        # persistent change is not averaged away by the other 55 carriers
        per_sc = np.abs(post_med - pre_med)
        post_shift = float(np.median(post_med - pre_med))
        persistent = (per_sc.max() > 0.1 and
                      per_sc.max() > 0.5 * np.abs(dur_med - pre_med).max())
    else:
        post_shift, persistent = None, event["duration_s"] > 120.0

    if shape_rms > 2.0 * max(abs(level_shift), 1e-9) and shape_rms > 0.1:
        kind = "shape-change"
    elif var_ratio > 2.0 or var_ratio < 0.5:
        kind = "variance-change"
    else:
        kind = "level-shift"
    if kind == "variance-change":
        # scope from the per-subcarrier variance-ratio pattern (level/shape
        # concentration is not meaningful for a fluctuation-scale event)
        ratio_sc = dur_var_sc / np.maximum(pre_var_sc, 1e-30)
        log_r = np.log(np.maximum(ratio_sc, 1e-30))
        # log-domain spread: uniform variance changes keep max near the median
        conc_v = float(np.exp(log_r.max() - np.median(log_r)))
        # threshold 10 (not 3): per-carrier pre-window variance estimates are
        # noisy, so even uniform broadband changes spread to ~e^1.5; a true
        # few-carrier variance change spreads to ~e^7+
        scope = "subcarrier-specific" if conc_v > 10.0 else "common-mode"
    else:
        scope = "subcarrier-specific" if concentration > 3.0 else "common-mode"

    out.update(pre_level_db=0.0, post_level_db=post_shift,
               shape_rms_db=shape_rms, variance_ratio=var_ratio,
               concentration=concentration, during_level_db=level_shift)
    return dict(persistence="persistent" if persistent else "transient",
                change_kind=kind, scope=scope, evidence=out)


# ---------------------------------------------------------------------------
# synthetic validation: soak-like CSI + labeled synthetic injections
# ---------------------------------------------------------------------------

def synthetic_baseline(n_s=1800.0, fs=FS, n_sub=56, seed=0):
    """Soak-like synthetic CSI amplitudes [T, n_sub] (SYNTHETIC, no real data).

    Structure mirrors the real soak: a dominant common-mode slow component
    (the real soak's first PCA temporal mode explains 97% of variance),
    per-subcarrier low-frequency multipath wander, and white amplitude noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(n_s * fs)) / fs
    # common-mode slow breathing (dominant mode)
    common = 1.0 + 0.01 * np.sin(2 * np.pi * t / 300.0 + rng.uniform(0, 6))
    common += 0.005 * np.convolve(rng.standard_normal(len(t)),
                                  np.ones(200) / 200, mode="same")
    base = rng.uniform(20.0, 60.0, n_sub)
    out = np.empty((len(t), n_sub))
    for s in range(n_sub):
        wander = np.convolve(rng.standard_normal(len(t)),
                             np.ones(400) / 400, mode="same")
        out[:, s] = base[s] * common * (1.0 + 0.004 * wander) \
            + 0.02 * base[s] * rng.standard_normal(len(t)) * 0.05
    return np.maximum(out, 1e-3)


def _inject_gain_step(x, start_s, fs, gain_db=1.0, **_):
    """SYNTHETIC: all subcarriers step by gain_db at start_s, persistent."""
    out = x.copy()
    out[int(start_s * fs):] *= 10.0 ** (gain_db / 20.0)
    return out


def _inject_slow_drift(x, start_s, fs, drift_db=0.5, ramp_s=120.0, **_):
    """SYNTHETIC: common-mode linear drift of drift_db over ramp_s, then flat."""
    out = x.copy()
    n = len(x)
    i0 = int(start_s * fs)
    ramp = np.zeros(n)
    ramp[i0:] = np.minimum((np.arange(n - i0)) / fs / ramp_s, 1.0) * drift_db
    out *= (10.0 ** (ramp / 20.0))[:, None]
    return out


def _inject_subcarrier_failure(x, start_s, fs, subcarrier=17, **_):
    """SYNTHETIC: one subcarrier drops to noise floor, persistent."""
    out = x.copy()
    rng = np.random.default_rng(subcarrier)
    i0 = int(start_s * fs)
    out[i0:, subcarrier] = 0.02 * out[i0:, subcarrier] \
        + 0.005 * rng.standard_normal(len(out) - i0)
    return out


def _inject_broadband_transient(x, start_s, fs, duration_s=8.0, scale=4.0, **_):
    """SYNTHETIC: all subcarriers get scale x extra fluctuation for duration_s."""
    out = x.copy()
    rng = np.random.default_rng(int(start_s))
    i0, i1 = int(start_s * fs), int((start_s + duration_s) * fs)
    out[i0:i1] += (scale - 1.0) * 0.02 * out[i0:i1].mean(axis=1, keepdims=True) \
        * rng.standard_normal((i1 - i0, x.shape[1]))
    return np.maximum(out, 1e-3)


def _inject_multipath_change(x, start_s, fs, depth=0.15, **_):
    """SYNTHETIC: persistent correlated frequency-dependent gain pattern.

    Same sign pattern applied to all subcarriers via a smooth shape -> strong
    shape-change, correlated across subcarriers (physical multipath analog).
    """
    out = x.copy()
    shape = 1.0 + depth * np.sin(np.linspace(0, 3 * np.pi, x.shape[1]))
    out[int(start_s * fs):] *= shape[None, :]
    return out


def _inject_variance_doubling(x, start_s, fs, **_):
    """SYNTHETIC: additive noise variance doubles after start_s."""
    out = x.copy()
    rng = np.random.default_rng(7)
    i0 = int(start_s * fs)
    out[i0:] += 0.02 * out[i0:].mean(axis=1, keepdims=True) \
        * rng.standard_normal((len(out) - i0, x.shape[1]))
    return out


INJECTORS = dict(
    gain_step=_inject_gain_step,
    slow_drift=_inject_slow_drift,
    subcarrier_failure=_inject_subcarrier_failure,
    broadband_transient=_inject_broadband_transient,
    multipath_change=_inject_multipath_change,
    variance_doubling=_inject_variance_doubling,
)


# ---------------------------------------------------------------------------
# detector bundle used by validation and soak characterization
# ---------------------------------------------------------------------------

def build_detectors(x_ref, fs=FS, fa_budget_per_hour=1.0, quiet=None):
    """Fit all detectors on a reference/quiet segment.

    x_ref: quiet baseline matrix used for PCA fit, covariance reference and
    threshold calibration (on quiet = x_ref unless given). Returns a dict of
    fitted detector state usable by score_all.
    """
    quiet = x_ref if quiet is None else quiet
    state = {}
    mi_q = motion_index(quiet, fs)
    lc_q, _ = level_change_db(quiet, fs)
    state["motion"] = AdaptiveChannelMonitor(mode="quantile")
    state["motion"].calibrate_quantile(mi_q, fa_budget_per_hour, window_s=1.0)
    state["level"] = AdaptiveChannelMonitor(mode="quantile")
    state["level"].calibrate_quantile(np.abs(lc_q), fa_budget_per_hour,
                                      window_s=2.0)
    state["pca"] = PCAReconScorer(n_components=3).fit(x_ref)
    pr_q, _ = state["pca"].scores(quiet, fs)
    state["pca_mon"] = AdaptiveChannelMonitor(mode="quantile")
    state["pca_mon"].calibrate_quantile(pr_q, fa_budget_per_hour, window_s=4.0)
    cov_q = covariance_change_scores(quiet, fs)
    state["cov_mon"] = AdaptiveChannelMonitor(mode="quantile")
    state["cov_mon"].calibrate_quantile(cov_q["frobenius"], fa_budget_per_hour,
                                        window_s=5.0)
    state["geo_mon"] = AdaptiveChannelMonitor(mode="quantile")
    state["geo_mon"].calibrate_quantile(cov_q["geodesic"], fa_budget_per_hour,
                                        window_s=5.0)
    # CUSUM parameters from quiet level + covariance streams
    state["cusum_level"] = dict(mu=float(np.mean(np.abs(lc_q))),
                                drift=float(0.5 * np.std(lc_q)),
                                threshold=float(6.0 * np.std(lc_q)),
                                confirm=state["level"].threshold)
    state["cusum_cov"] = dict(mu=float(np.mean(cov_q["frobenius"])),
                              drift=float(0.5 * np.std(cov_q["frobenius"])),
                              threshold=float(10.0 * np.std(cov_q["frobenius"])),
                              confirm=state["cov_mon"].threshold)
    return state


def score_all(x, state, fs=FS):
    """Run every detector over x; returns score streams, alarms, and CUSUMs.

    Pure scoring pass (no event logic). All streams are mechanism-agnostic
    signal statistics.
    """
    mi = motion_index(x, fs)
    lc, lc_t = level_change_db(x, fs)
    pr, pr_t = state["pca"].scores(x, fs)
    cov = covariance_change_scores(x, fs)
    g_lv, cps_lv = cusum(lc, **state["cusum_level"])
    g_cv, cps_cv = cusum(cov["frobenius"], **state["cusum_cov"])
    return dict(
        motion=dict(scores=mi, times_s=(np.arange(len(mi)) + 0.5) * 1.0,
                    alarms=state["motion"].alarms(mi)),
        level=dict(scores=np.abs(lc), times_s=lc_t,
                   alarms=state["level"].alarms(np.abs(lc))),
        pca=dict(scores=pr, times_s=pr_t, alarms=state["pca_mon"].alarms(pr)),
        cov=dict(scores=cov["frobenius"], times_s=cov["times_s"],
                 alarms=state["cov_mon"].alarms(cov["frobenius"])),
        geodesic=dict(scores=cov["geodesic"], times_s=cov["times_s"],
                      alarms=state["geo_mon"].alarms(cov["geodesic"])),
        cusum_level=dict(g=g_lv, times_s=lc_t, changepoints=cps_lv),
        cusum_cov=dict(g=g_cv, times_s=cov["times_s"], changepoints=cps_cv),
    )


def events_for_method(scored, x, fs=FS, method="level"):
    """Turn a score_all() result into typed candidate events for one method."""
    if method.startswith("cusum"):
        key = "cusum_level" if method == "cusum_level" else "cusum_cov"
        t = scored[key]["times_s"]
        events = [dict(onset_s=float(t[i]), offset_s=float(min(t[i] + 10.0,
                                                                t[-1])),
                       duration_s=10.0, peak_s=float(t[i]),
                       magnitude=float(scored[key]["g"][i]))
                  for i in scored[key]["changepoints"]]
    else:
        ch = scored[method]
        # sub-5 s channels: require 2 s of alarm to call an event; this is the
        # documented hysteresis that turns the alarm budget into an event budget
        events = segment_events(ch["alarms"], ch["times_s"], ch["scores"],
                                min_duration_s=2.0)
    for ev in events:
        ev["typing"] = classify_event(x, fs, ev)
    return events


def detect_events(x, state, fs=FS, method="level"):
    """Score -> segment -> type candidate events for one method.

    Returns a list of mechanism-agnostic environmental change candidates with
    signature typing. For CUSUM methods the changepoints seed 10 s candidates.
    """
    return events_for_method(score_all(x, state, fs), x, fs, method)
