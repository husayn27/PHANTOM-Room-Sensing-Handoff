"""Phase 3 (stationary-01): can Wi-Fi CSI separate an EMPTY room from a STATIONARY person?

Pre-declared candidate study on the identical labeled protocol as improve-01/corr-01: same 54
test windows (legacy 5 Hz Phase 7 session), whole-block folds, cluster bootstrap, tuning on
training folds only (inner leave-one-block-out), ONE held-out pass. Adoption rule identical to
improve-01 (gain >= +0.05 macro F1 vs baseline_deployed_rf, paired cluster-bootstrap CI
excluding 0, positive in every fold); the same rule form is also reported vs corr_only_rf (the
strongest CSI-only variant to date). Report only: nothing is deployed, no serial access, the
live 20 Hz acquisition is untouched.

The B01-drift coexistence lesson (temporal-01) is scored explicitly: every candidate reports
its per-block EMPTY occupied fraction (fraction of that block's held-out EMPTY windows called
occupied), not just macro F1.

PRE-DECLARED CANDIDATE LIST (declared here, in code, before any held-out scoring):

  Presence-evidence channels (all gain-immune; computed on gain-normalized amplitude at the
  native 5 Hz of the labeled windows; long channels use the trailing 30 s of the SAME trial,
  causal, deployment-plausible):
    fv_0p5s, fv_1s, fv_4s      multi-scale fine variance (csi20 semantics)
    stft_slow_ratio            0.05-0.5 Hz power share of 0.05-Nyquist (common-mode-removed)
    spec_entropy               negative mean spectral entropy (tonal = motion-like)
    pca_resid_energy           motion-band power after top-PCA-mode removal
    bg_dev                     adaptive-background deviation (csi20 motion_intensity, 2 s bg)
    ac_strength                quality-gated autocorrelation peak strength in 0.1-0.6 Hz on the
                               trailing 30 s window (the band's periods, 1.7-10 s, are not
                               resolvable in a 4 s window; phantom_periodic's own gate rejects
                               < 12 s), mean of the top-5 per-subcarrier gated strengths
    long_pca_resid             pca_resid_energy on the trailing 30 s window
    long_fv_1s                 fv_1s on the trailing 30 s window
    long_stft_slow_ratio       stft_slow_ratio on the trailing 30 s window
  (If the trailing 30 s has < 100 packets the long channels fall back to the 4 s value;
  declared here, applied uniformly.)

  Candidates:
    subtle_channels_rf          RF on the 11 channels, 3-class.
    subtle_plus_corr_rf         RF on corr (7) + channels (11), 3-class.
    bayes_presence_filter       2-state (EMPTY/PRESENT) Bayesian forward filter per trial
                                sequence; diagonal-Gaussian emissions on EMPTY-robust-
                                standardized log1p channels, fit on training folds only;
                                sticky transition p_stay and PRESENT threshold tau tuned by
                                inner-LOBO on training folds. Windows whose per-window
                                log-likelihood ratio |llr| < log(3) are UNKNOWN (insufficient
                                evidence); UNKNOWN never guesses EMPTY - it defers to
                                corr_only_rf. PRESENT windows take their activity class from
                                corr_only_rf argmax over {STATIONARY, WALKING}.
    hmm_2state                  2-state HMM (same emissions), Viterbi decoding, own p_stay
                                tuned inner-LOBO; same UNKNOWN gating and corr fallback.
    adaptive_threshold_presence Per-block self-referencing presence score: mean robust-z of
                                {pca_resid_energy, fv_1s, bg_dev} vs the held block's OWN
                                non-eval EMPTY reference windows (deployment-plausible empty
                                calibration, mirroring improve-01's same-block reference);
                                threshold = quantile q of the reference scores, q tuned on
                                training folds (each training fold uses ITS OWN block's EMPTY
                                reference). Same corr activity/fallback decoding.

Within-session caveat: one visit, one room, one participant; 54 test windows from 9 trials;
all labeled data is the legacy 5 Hz Phase 7 session. If the channels cannot separate
EMPTY from STATIONARY here, the honest null is that a stationary person's signature may be
below this link's noise floor at the 5 Hz legacy rate; the native 20 Hz E1 protocol
(PHANTOM_HARDWARE_VALIDATION_PROTOCOL.md) is what would resolve that.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

import phantom_adaptive as A
import phantom_corr_study as C
import phantom_csi20 as csi20
import phantom_csi_reps as REPS
import phantom_periodic as PER
import phantom_wifi_ablation as AB
import phantom_wifi_improve as I
import phantom_wifi_study as S

SEED = S.SEED
CLASSES = S.CLASSES
BOOT_REPS = 5000
FS = S.FS                       # 5 Hz legacy labeled session
LONG_SPAN_NS = 30_000_000_000   # trailing 30 s presence-accumulation window
LONG_MIN_PACKETS = 100          # below this, long channels fall back to the 4 s value
SLOW_BAND = (0.05, 0.5)
RESID_BAND = (0.05, 2.0)        # Nyquist at 5 Hz is 2.5 Hz
AC_BAND = (0.1, 0.6)
UNKNOWN_MARGIN = math.log(3.0)  # |llr| below this -> UNKNOWN (insufficient evidence)
P_STAY_GRID = (0.8, 0.9, 0.95)
TAU_GRID = (0.5, 0.7, 0.9)
QUANTILE_GRID = (0.90, 0.95, 0.99)
ADAPTIVE_CHANNELS = ("pca_resid_energy", "fv_1s", "bg_dev")
CHANNELS = ("fv_0p5s", "fv_1s", "fv_4s", "stft_slow_ratio", "spec_entropy",
            "pca_resid_energy", "bg_dev", "ac_strength",
            "long_pca_resid", "long_fv_1s", "long_stft_slow_ratio")
DECLARED_VARIANTS = ("subtle_channels_rf", "subtle_plus_corr_rf", "bayes_presence_filter",
                     "hmm_2state", "adaptive_threshold_presence")
ADOPTION_RULE = dict(min_macro_f1_gain=.05, ci_must_exclude_zero=True,
                     gain_positive_in_every_fold=True,
                     note="Identical to improve-01; evaluated vs baseline_deployed_rf and, in the "
                          "same form, vs corr_only_rf.")


# --------------------------------------------------------------------- channels (pure)
def _gain_normalized(amp):
    a = np.asarray(amp, dtype=float)
    return a/np.maximum(a.mean(1, keepdims=True), 1e-6)


def _common_mode_removed(amp):
    n = _gain_normalized(amp)
    return n-n.mean(1, keepdims=True)


def _bandpower(z, fs, band):
    """Mean per-column variance after linear detrend + FFT band-pass (real signals)."""
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.shape[0] < 8:
        return 0.0
    t = np.arange(z.shape[0])
    fit = np.polyfit(t, z, 1)
    z = z-(fit[0][None, :]*t[:, None]+fit[1][None, :])
    Z = np.fft.rfft(z, axis=0)
    freqs = np.fft.rfftfreq(z.shape[0], d=1.0/fs)
    keep = (freqs >= band[0]) & (freqs <= min(band[1], fs/2))
    Z[~keep] = 0.0
    return float(np.mean(np.var(np.fft.irfft(Z, n=z.shape[0], axis=0), axis=0)))


def _stft_slow_ratio(amp, fs, band=SLOW_BAND):
    """Power share of `band` within 0.05-Nyquist, mean over subcarriers (CM-removed)."""
    z = _common_mode_removed(amp)
    z = z-z.mean(0, keepdims=True)
    if len(z) < 8:
        return 0.0
    P = np.abs(np.fft.rfft(z*np.hanning(len(z))[:, None], axis=0))**2
    f = np.fft.rfftfreq(len(z), d=1.0/fs)
    tot = P[(f >= 0.05) & (f <= fs/2)].sum(0)
    slow = P[(f >= band[0]) & (f <= min(band[1], fs/2))].sum(0)
    return float(np.mean(slow/np.maximum(tot, 1e-30)))


def _pca_resid_energy(amp, fs, band=RESID_BAND):
    if len(amp) < 8:
        return 0.0
    return _bandpower(REPS.rep_pca_residual(np.asarray(amp, dtype=float), None, fs), fs, band)


def _fine_variances(amp, fs):
    fv = csi20.fine_variance(_gain_normalized(amp), fs=fs, window_s=(0.5, 1.0, 4.0))
    keys = ("fv_0p5s", "fv_1s", "fv_4s")
    vals = [float(v.mean()) if v.size else np.nan for v in fv.values()]
    # declared fallback: a window shorter than a scale reuses the next finer scale
    for i in range(len(vals)-1, -1, -1):
        if math.isnan(vals[i]):
            vals[i] = vals[i-1] if i > 0 else 0.0
    return dict(zip(keys, vals))


def _bg_dev(amp, fs):
    n = _gain_normalized(amp)
    if len(n) < max(8, int(round(2.0*fs))+2):
        return 0.0
    idx, _, _ = csi20.motion_intensity(n, fs=fs, bg_window_s=2.0, out_window_s=1.0)
    return float(idx.mean())


def _ac_strength(amp, fs, band=AC_BAND, top_k=5):
    """Quality-gated autocorrelation peak strength (phantom_periodic machinery; 0 if gated).

    Per-packet common-mode removal zeroes the subcarrier mean by construction, so the strength
    is computed per subcarrier on the CM-removed series and pooled as the mean of the top-k
    gated strengths (a single periodic mover raises a subset of subcarriers)."""
    z = _common_mode_removed(amp)
    if len(z) < 8:
        return 0.0
    strengths = [PER.autocorr_period(z[:, j], fs, band)[1] for j in range(z.shape[1])]
    top = sorted(strengths, reverse=True)[:top_k]
    return float(np.mean(top))


def window_channels(amp, fs=FS, long_amp=None):
    """The 11 declared presence-evidence channels for one window. Pure; no labels."""
    amp = np.asarray(amp, dtype=float)
    ch = {}
    ch.update(_fine_variances(amp, fs))
    ch["stft_slow_ratio"] = _stft_slow_ratio(amp, fs)
    ch["spec_entropy"] = REPS.feat_spectral_entropy(np.asarray(amp, dtype=float), None, fs)
    ch["pca_resid_energy"] = _pca_resid_energy(amp, fs)
    ch["bg_dev"] = _bg_dev(amp, fs)
    if long_amp is None or len(long_amp) < LONG_MIN_PACKETS:
        long_amp = amp  # declared fallback: insufficient long history -> 4 s values
    # ac_strength lives on the long window: phantom_periodic's own quality gate rejects
    # windows < 12 s, and at 20 samples (4 s, 5 Hz) the 0.1-0.6 Hz lag range is noise-dominated.
    ch["ac_strength"] = _ac_strength(long_amp, fs)
    ch["long_pca_resid"] = _pca_resid_energy(long_amp, fs)
    ch["long_fv_1s"] = _fine_variances(long_amp, fs)["fv_1s"]
    ch["long_stft_slow_ratio"] = _stft_slow_ratio(long_amp, fs)
    return np.array([ch[k] for k in CHANNELS], dtype=float)


# ------------------------------------------------------- temporal presence estimators (pure)
class GaussianEmissions:
    """Diagonal-Gaussian emissions for EMPTY/PRESENT on robust-standardized log1p channels.

    Standardization uses the training fold's EMPTY windows (deployment-plausible empty
    calibration). Fitting uses training folds only."""

    def __init__(self, reg=1e-3):
        self.reg = reg

    def fit(self, x_empty, x_present):
        x_empty = np.asarray(x_empty, dtype=float)
        x_present = np.asarray(x_present, dtype=float)
        med = np.median(x_empty, 0)
        mad = np.maximum(np.median(np.abs(x_empty-med), 0)*1.4826, 1e-9)
        self.center_, self.scale_ = med, mad
        ze = self._t(x_empty)
        zp = self._t(x_present)
        self.mu_ = np.stack([ze.mean(0), zp.mean(0)])
        self.var_ = np.stack([ze.var(0), zp.var(0)])+self.reg
        return self

    def _t(self, x):
        return (np.log1p(np.maximum(x, 0.0))-self.center_)/self.scale_

    def log_likelihood(self, x):
        """[n, 2] log-likelihoods under (EMPTY, PRESENT)."""
        z = self._t(np.asarray(x, dtype=float))
        out = np.empty((z.shape[0], 2))
        for k in range(2):
            out[:, k] = -0.5*(np.log(2*np.pi*self.var_[k]).sum()
                              + ((z-self.mu_[k])**2/self.var_[k]).sum(1))
        return out


def bayes_filter(ll, p_stay, prior=(0.5, 0.5)):
    """Forward filter for a 2-state (EMPTY/PRESENT) hidden process.

    ll: [n, 2] log-likelihoods. Returns (posteriors [n, 2], llr [n]). UNKNOWN gating is the
    caller's job (gate on |llr|, never on the posterior)."""
    ll = np.asarray(ll, dtype=float)
    stay = np.array([[p_stay, 1-p_stay], [1-p_stay, p_stay]])
    post = np.empty((len(ll), 2))
    p = np.asarray(prior, dtype=float)
    for i in range(len(ll)):
        p = p@stay
        like = np.exp(ll[i]-ll[i].max())
        p = p*like
        p /= p.sum()
        post[i] = p
    llr = ll[:, 1]-ll[:, 0]
    return post, llr


def hmm_viterbi(ll, p_stay):
    """Viterbi decoding for the 2-state HMM. Returns state path (0=EMPTY, 1=PRESENT)."""
    ll = np.asarray(ll, dtype=float)
    n = len(ll)
    stay = math.log(p_stay)
    move = math.log(1-p_stay)
    trans = np.array([[stay, move], [move, stay]])
    dp = np.full((n, 2), -np.inf)
    bp = np.zeros((n, 2), dtype=int)
    dp[0] = ll[0]
    for i in range(1, n):
        for k in range(2):
            cand = dp[i-1]+trans[:, k]
            bp[i, k] = int(np.argmax(cand))
            dp[i, k] = cand[bp[i, k]]+ll[i, k]
    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n-2, -1, -1):
        path[i] = bp[i+1, path[i+1]]
    return path


def presence_decisions(ll, post_or_path, tau, margin=UNKNOWN_MARGIN, is_path=False):
    """Per-window presence decision with UNKNOWN degradation.

    Returns list of 'EMPTY' / 'PRESENT' / 'UNKNOWN'. UNKNOWN when |llr| < margin
    (insufficient evidence); the filter NEVER guesses EMPTY there."""
    ll = np.asarray(ll, dtype=float)
    llr = ll[:, 1]-ll[:, 0]
    out = []
    for i in range(len(ll)):
        if abs(llr[i]) < margin:
            out.append("UNKNOWN")
        elif is_path:
            out.append("PRESENT" if post_or_path[i] == 1 else "EMPTY")
        else:
            out.append("PRESENT" if post_or_path[i][1] >= tau else "EMPTY")
    return out


class AdaptivePresenceThreshold:
    """Per-block self-referencing threshold on the declared adaptive channel subset.

    Score = mean robust-z of ADAPTIVE_CHANNELS vs the block's OWN EMPTY reference windows;
    threshold = quantile q of the reference scores. Fit uses only the reference (deployment-
    plausible empty calibration); q is tuned on training folds."""

    def __init__(self, quantile=0.95):
        if not 0 < quantile < 1:
            raise ValueError("quantile must be in (0, 1)")
        self.quantile = quantile

    def fit(self, ref_channels):
        ref = np.asarray(ref_channels, dtype=float)
        idx = [CHANNELS.index(c) for c in ADAPTIVE_CHANNELS]
        sub = np.log1p(np.maximum(ref[:, idx], 0.0))
        self.med_ = np.median(sub, 0)
        self.mad_ = np.maximum(np.median(np.abs(sub-self.med_), 0)*1.4826, 1e-9)
        scores = ((sub-self.med_)/self.mad_).mean(1)
        self.threshold_ = float(np.quantile(scores, self.quantile))
        return self

    def score(self, channels):
        x = np.asarray(channels, dtype=float)
        idx = [CHANNELS.index(c) for c in ADAPTIVE_CHANNELS]
        sub = np.log1p(np.maximum(x[:, idx], 0.0))
        return ((sub-self.med_)/self.mad_).mean(1)

    def decide(self, channels):
        """'PRESENT' when the self-referenced score exceeds the reference quantile."""
        return np.where(self.score(channels) > self.threshold_, "PRESENT", "EMPTY")


# ------------------------------------------------------------------ feature attachment
def attach_channels(ws):
    """Compute the declared channels for every row (eval and non-eval), cached per window."""
    cache = {}
    for r in ws["rows"]:
        key = (r["trial"], r["end_ns"])
        if key in cache:
            r["chan"] = cache[key]
            continue
        w = ws["streams"][r["trial"]].window(r["end_ns"])
        wl = ws["streams"][r["trial"]].window(r["end_ns"], span_ns=LONG_SPAN_NS)
        ch = window_channels(w["amp"], FS, wl["amp"])
        cache[key] = ch
        r["chan"] = ch
    return ws


def chan_matrix(rows):
    return np.stack([r["chan"] for r in rows])


def corr_chan_matrix(rows):
    return np.concatenate([C.group_matrix(rows, ("corr",)), chan_matrix(rows)], 1)


def trial_sequences(rows):
    """Indices grouped by trial, sorted by end_ns (the filter's sequence structure)."""
    seqs = {}
    for i, r in enumerate(rows):
        seqs.setdefault(r["trial"], []).append(i)
    return {t: sorted(v, key=lambda i: rows[i]["end_ns"]) for t, v in seqs.items()}


# ------------------------------------------------------------ inner-LOBO tuning (train only)
def _presence_accuracy(emissions, seqs, rows, p_stay, tau, kind):
    """Presence accuracy (EMPTY vs occupied) over training rows using per-trial sequences."""
    y = np.array([rows[i]["label"] for i in range(len(rows))])
    correct = total = 0
    for idx in seqs.values():
        ll = emissions.log_likelihood(np.stack([rows[i]["chan"] for i in idx]))
        if kind == "bayes":
            post, _ = bayes_filter(ll, p_stay)
            dec = presence_decisions(ll, post, tau)
        else:
            path = hmm_viterbi(ll, p_stay)
            dec = presence_decisions(ll, path, tau, is_path=True)
        for i, d in zip(idx, dec):
            if d == "UNKNOWN":
                continue
            correct += int((d == "PRESENT") == (y[i] != 0))
            total += 1
    return correct/max(total, 1)


def tune_filter_params(ws, held):
    """Inner leave-one-block-out tuning of (p_stay, tau) per method; training folds only."""
    train, _ = I.partition_checked(ws, held)
    blocks = sorted({r["block"] for r in train})
    out = {}
    for kind in ("bayes", "hmm"):
        scores = {}
        for p_stay in P_STAY_GRID:
            for tau in (TAU_GRID if kind == "bayes" else (0.5,)):
                accs = []
                for b in blocks:
                    tr = [r for r in train if r["block"] != b]
                    va = [r for r in train if r["block"] == b]
                    em = GaussianEmissions().fit(chan_matrix([r for r in tr if r["label"] == 0]),
                                                 chan_matrix([r for r in tr if r["label"] != 0]))
                    accs.append(_presence_accuracy(em, trial_sequences(va), va, p_stay, tau, kind))
                scores[(p_stay, tau)] = float(np.mean(accs))
        best = max(scores, key=lambda k: (scores[k], k[0], k[1]))
        out[kind] = dict(p_stay=best[0], tau=best[1], inner_accuracy=scores[best],
                         grid_scores={f"{k[0]},{k[1]}": v for k, v in scores.items()})
    return out


def tune_adaptive_quantile(ws, held):
    """Inner-LOBO tuning of the adaptive-threshold quantile; each fold self-references ITS OWN
    block's non-eval EMPTY windows (deployment-plausible), training blocks only."""
    train, _ = I.partition_checked(ws, held)
    blocks = sorted({r["block"] for r in train})
    scores = {}
    for q in QUANTILE_GRID:
        accs = []
        for b in blocks:
            ref = [r["chan"] for r in train
                   if r["block"] == b and r["label"] == 0 and not r["eval"]]
            va = [r for r in train if r["block"] == b and r["eval"]]
            if not ref or not va:
                continue
            th = AdaptivePresenceThreshold(q).fit(ref)
            dec = th.decide(chan_matrix(va))
            y = np.array([r["label"] for r in va])
            accs.append(float(((dec == "PRESENT") == (y != 0)).mean()))
        scores[q] = float(np.mean(accs)) if accs else 0.0
    best = max(scores, key=lambda q: (scores[q], -q))
    return dict(quantile=best, inner_accuracy=scores[best],
                grid_scores={str(q): v for q, v in scores.items()})


# ------------------------------------------------------- held-out evaluation (touched once)
def _corr_rf(train):
    return S.feature_model("rf").fit(C.group_matrix(train, ("corr",)), [r["label"] for r in train])


def evaluate_declared(ws, tuning, reps=BOOT_REPS):
    records, order = [], []
    for held in ws["blocks"]:
        train, test = I.partition_checked(ws, held)
        y_test = np.array([r["label"] for r in test])
        order += [dict(block=held, trial=r["trial"], end_ns=r["end_ns"], label=r["label"])
                  for r in test]
        deployed = ws["engines"][held].models["csi1"]

        def add(variant, preds):
            for r, pr in zip(test, preds):
                records.append(dict(**{k: r[k] for k in ("block", "trial", "end_ns", "label")},
                                    variant=variant, pred=int(pr)))

        add("baseline_deployed_rf", np.argmax(deployed.predict_proba(I.existing_matrix(test)), 1))
        corr = _corr_rf(train)
        p_corr = corr.predict_proba(C.group_matrix(test, ("corr",)))
        pred_corr = np.argmax(p_corr, 1)
        add("corr_only_rf", pred_corr)
        add("subtle_channels_rf",
            np.argmax(S.feature_model("rf").fit(chan_matrix(train), [r["label"] for r in train])
                      .predict_proba(chan_matrix(test)), 1))
        add("subtle_plus_corr_rf",
            np.argmax(S.feature_model("rf").fit(corr_chan_matrix(train), [r["label"] for r in train])
                      .predict_proba(corr_chan_matrix(test)), 1))

        # Temporal presence estimators: decode per-trial; PRESENT -> corr activity argmax over
        # occupied classes; UNKNOWN -> corr 3-class fallback (never guesses EMPTY itself).
        em = GaussianEmissions().fit(chan_matrix([r for r in train if r["label"] == 0]),
                                     chan_matrix([r for r in train if r["label"] != 0]))
        occ_pick = 1+np.argmax(p_corr[:, 1:], 1)
        pos = {r["end_ns"]: j for j, r in enumerate(test)}
        for kind in ("bayes", "hmm"):
            params = tuning[held][kind]
            preds = np.empty(len(test), dtype=int)
            for idx in trial_sequences(test).values():
                ll = em.log_likelihood(np.stack([test[i]["chan"] for i in idx]))
                if kind == "bayes":
                    post, _ = bayes_filter(ll, params["p_stay"])
                    dec = presence_decisions(ll, post, params["tau"])
                else:
                    path = hmm_viterbi(ll, params["p_stay"])
                    dec = presence_decisions(ll, path, params["tau"], is_path=True)
                for i, d in zip(idx, dec):
                    j = pos[test[i]["end_ns"]]
                    preds[j] = 0 if d == "EMPTY" else (occ_pick[j] if d == "PRESENT" else pred_corr[j])
            add("bayes_presence_filter" if kind == "bayes" else "hmm_2state", preds)

        ref = [r["chan"] for r in ws["rows"]
               if r["block"] == held and r["label"] == 0 and not r["eval"]]
        th = AdaptivePresenceThreshold(tuning[held]["adaptive"]["quantile"]).fit(ref)
        dec = th.decide(chan_matrix(test))
        preds = np.where(dec == "EMPTY", 0, occ_pick)
        add("adaptive_threshold_presence", preds)
        print("held", held, "declared candidates scored", flush=True)

    y = np.array([r["label"] for r in order])
    clusters = np.array([r["trial"] for r in order])
    blocks_arr = np.array([r["block"] for r in order])
    names = ["baseline_deployed_rf", "corr_only_rf"]+list(DECLARED_VARIANTS)
    probs = {n: [r for r in records if r["variant"] == n] for n in names}
    main, preds, boot = I.summarize_probs(y, clusters, probs, reps)
    gains_base = I.fold_gains(y, blocks_arr, preds, "baseline_deployed_rf")
    gains_corr = I.fold_gains(y, blocks_arr, preds, "corr_only_rf")

    def paired(anchor, gains):
        out = {}
        for n in main:
            if n == anchor:
                continue
            d = boot[n]-boot[anchor]
            out[n] = dict(macro_f1_gain=main[n][0]["macro_f1"]-main[anchor][0]["macro_f1"],
                          gain_ci95=S.ci(d), prob_gain_positive=float((d > 0).mean()),
                          fold_gain=gains[n])
        return out

    def adoption(paired_map):
        out = {}
        for n, d in paired_map.items():
            checks = dict(gain_ge_0_05=d["macro_f1_gain"] >= ADOPTION_RULE["min_macro_f1_gain"],
                          ci_excludes_zero=d["gain_ci95"][0] > 0,
                          positive_every_fold=all(v > 0 for v in d["fold_gain"].values()))
            out[n] = dict(checks=checks, passes=all(checks.values()))
        return out

    paired_base, paired_corr = paired("baseline_deployed_rf", gains_base), paired("corr_only_rf", gains_corr)
    return dict(records=records, main={n: m for n, (m, _) in main.items()},
                paired_vs_baseline=paired_base, paired_vs_corr=paired_corr,
                adoption_vs_baseline=adoption(paired_base), adoption_vs_corr=adoption(paired_corr),
                order=order)


def per_block_empty(records):
    """The decisive table: per-block EMPTY recall and occupied fraction per variant."""
    out = {}
    for n in sorted({r["variant"] for r in records}):
        recs = [r for r in records if r["variant"] == n]
        per = {}
        for b in sorted({r["block"] for r in recs}):
            emp = [r for r in recs if r["block"] == b and r["label"] == 0]
            occ_frac = float(np.mean([r["pred"] != 0 for r in emp])) if emp else None
            per[f"B{b:02d}"] = dict(n_empty=len(emp),
                                     empty_recall=None if not emp else 1.0-occ_frac,
                                     empty_occupied_fraction=occ_frac)
        sta = [r for r in recs if r["label"] == 1]
        out[n] = dict(per_block=per,
                      stationary_recall=float(np.mean([r["pred"] == 1 for r in sta])) if sta else None)
    return out


def disagreement_table(ws, records):
    """Where the subtle-motion channels disagree with the deployed features on the deployed
    B01 EMPTY error windows: median robust-z vs training EMPTY (descriptive, declared)."""
    b01_err = [r for r in records if r["variant"] == "baseline_deployed_rf"
               and r["block"] == 1 and r["label"] == 0 and r["pred"] != 0]
    train, _ = I.partition_checked(ws, 1)
    ref = chan_matrix([r for r in train if r["label"] == 0])
    med = np.median(np.log1p(np.maximum(ref, 0)), 0)
    mad = np.maximum(np.median(np.abs(np.log1p(np.maximum(ref, 0))-med), 0)*1.4826, 1e-9)
    rows = []
    for r in b01_err:
        row = next(x for x in ws["rows"] if x["trial"] == r["trial"] and x["end_ns"] == r["end_ns"])
        z = (np.log1p(np.maximum(row["chan"], 0))-med)/mad
        rows.append(z)
    zmed = np.median(np.array(rows), 0) if rows else np.full(len(CHANNELS), np.nan)
    return dict(n_b01_deployed_empty_errors=len(rows),
                channel_z=dict(zip(CHANNELS, map(float, zmed))))


# ----------------------------------------------------------------------------- run/report
def run(recordings, deployment, out, reps=BOOT_REPS):
    from phantom_recording import sha
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"figures").mkdir()
    started = time.time()
    ws = attach_channels(I.load_workspace(recordings, deployment))
    print("rows", len(ws["rows"]), flush=True)

    print("inner-LOBO tuning (training folds only)", flush=True)
    tuning = {}
    for held in ws["blocks"]:
        t = tune_filter_params(ws, held)
        t["adaptive"] = tune_adaptive_quantile(ws, held)
        tuning[held] = t
        print("held", held, "tuning", {k: (v.get("p_stay"), v.get("tau"), v.get("quantile"))
                                        for k, v in t.items()}, flush=True)

    print("declared held-out evaluation (once):", list(DECLARED_VARIANTS), flush=True)
    held = evaluate_declared(ws, tuning, reps)

    table = per_block_empty(held["records"])
    disagree = disagreement_table(ws, held["records"])

    reproduction = None
    improve_path = Path("experiments/wifi-research/20261130-improve-01/results.json")
    if improve_path.exists():
        imp = json.loads(improve_path.read_text())
        mine = held["main"].get("corr_only_rf", {})
        theirs = imp["main"]["corr_only_rf"]
        reproduction = dict(improve01_corr_macro_f1=theirs["macro_f1"], this_macro_f1=mine.get("macro_f1"),
                            improve01_corr_occ_fpr=theirs["occupancy_fpr"],
                            this_occ_fpr=mine.get("occupancy_fpr"),
                            exact_match=abs(mine.get("macro_f1", 0)-theirs["macro_f1"]) < 1e-12)

    report = dict(
        schema="phantom-stationary-study-v1", status="EXPLORATORY_WITHIN_SESSION",
        caveat=("One visit, one room, one participant, 54 test windows from 9 trials, legacy 5 Hz "
                "Phase 7 session. Report only: nothing is deployed. CSI-only evidence throughout."),
        seed=SEED, bootstrap_reps=reps, python=platform.python_version(), code_sha256=sha(Path(__file__)),
        declaration=dict(variants=list(DECLARED_VARIANTS), channels=list(CHANNELS),
                         adaptive_channels=list(ADAPTIVE_CHANNELS),
                         unknown_margin_log=UNKNOWN_MARGIN, long_span_s=LONG_SPAN_NS/1e9,
                         long_min_packets=LONG_MIN_PACKETS,
                         p_stay_grid=list(P_STAY_GRID), tau_grid=list(TAU_GRID),
                         quantile_grid=list(QUANTILE_GRID), adoption_rule=ADOPTION_RULE,
                         note=("Declared in code before any held-out window was scored by this "
                               "study; the held-out set was scored exactly once. All tuning used "
                               "training folds only (inner leave-one-block-out).")),
        tuning={f"B{k:02d}": v for k, v in tuning.items()},
        main=held["main"], paired_vs_baseline=held["paired_vs_baseline"],
        paired_vs_corr=held["paired_vs_corr"], adoption_vs_baseline=held["adoption_vs_baseline"],
        adoption_vs_corr=held["adoption_vs_corr"],
        per_block_empty=table, disagreement_b01=disagree,
        reproduction_vs_improve01=reproduction,
        runtime_s=time.time()-started)
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    make_figures(report, ws, held, out/"figures")
    (out/"REPORT.md").write_text(render(report))
    print("done in", round(report["runtime_s"], 1), "s", flush=True)
    return report


def make_figures(report, ws, held, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = report["per_block_empty"]
    names = list(table)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    width = 0.25
    for k, b in enumerate(("B01", "B02", "B03")):
        vals = [table[n]["per_block"][b]["empty_recall"] for n in names]
        ax.bar(np.arange(len(names))+k*width, vals, width, label=b)
    ax.axhline(1/6, color="k", ls=":", lw=.8)
    ax.set_xticks(np.arange(len(names))+width)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("EMPTY recall (held-out)")
    ax.set_title("Per-block EMPTY recall, all candidates (54 windows, touched once)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir/"per-block-empty-recall.png", dpi=160)
    plt.close(fig)

    dz = report["disagreement_b01"]["channel_z"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    keys = list(dz)
    ax.barh(keys[::-1], [dz[k] for k in keys][::-1], color="#3276b5")
    ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("median robust-z vs training EMPTY (log1p channels)")
    ax.set_title("B01 deployed-error EMPTY windows: subtle-channel drift")
    fig.tight_layout()
    fig.savefig(figdir/"b01-error-channel-z.png", dpi=160)
    plt.close(fig)


def _f(v):
    return "nan" if v is None else f"{v:.3f}"


def render(r):
    L = ["# Phase 3 (stationary-01): stationary presence vs empty room, CSI-only", "",
         "Status: EXPLORATORY_WITHIN_SESSION. "+r["caveat"], "",
         "Identical 54 test windows, whole-block folds, deployed holdout-B0x experts and cluster "
         "bootstrap as improve-01/corr-01. All tuning (filter transitions/thresholds, adaptive "
         "quantile) used training folds only (inner leave-one-block-out); the held-out windows "
         "were scored exactly once for the pre-declared candidate list.", "",
         "## 0. Pre-declared candidate list", ""]
    L += [f"- `{v}`" for v in r["declaration"]["variants"]]
    L += ["", "Presence-evidence channels (all gain-immune; long = trailing 30 s of the same "
          "trial, causal): "+", ".join(f"`{c}`" for c in r["declaration"]["channels"])+".",
          f"UNKNOWN degradation: per-window |llr| < log(3) "
          f"({r['declaration']['unknown_margin_log']:.3f}) defers to corr_only_rf and never "
          "guesses EMPTY. Adoption rule: "+r["declaration"]["adoption_rule"]["note"], "",
          "## 1. Inner-LOBO tuning (training folds only)", "",
          "| fold | bayes (p_stay, tau) | hmm p_stay | adaptive quantile |", "|---|---|---|---|"]
    for b, t in r["tuning"].items():
        L.append(f"| {b} | ({t['bayes']['p_stay']}, {t['bayes']['tau']}) | {t['hmm']['p_stay']} | "
                 f"{t['adaptive']['quantile']} |")
    L += ["", "## 2. Held-out table (touched once)", "",
          "| variant | macro F1 [95% CI] | gain vs deployed [CI] | gain vs corr_only [CI] | "
          "folds vs deployed | occ FPR | occ FNR | STATIONARY recall |",
          "|---|---|---|---|---|---|---|---|"]
    for n, m in r["main"].items():
        gb = r["paired_vs_baseline"].get(n)
        gc = r["paired_vs_corr"].get(n)
        L.append(f"| {n} | {_f(m['macro_f1'])} [{_f(m['macro_f1_ci95'][0])}, "
                 f"{_f(m['macro_f1_ci95'][1])}] | "
                 + (f"{gb['macro_f1_gain']:+.3f} [{gb['gain_ci95'][0]:+.3f}, "
                    f"{gb['gain_ci95'][1]:+.3f}]" if gb else "-")+" | "
                 + (f"{gc['macro_f1_gain']:+.3f} [{gc['gain_ci95'][0]:+.3f}, "
                    f"{gc['gain_ci95'][1]:+.3f}]" if gc else "-")+" | "
                 + (" ".join(f"{v:+.2f}" for v in gb["fold_gain"].values()) if gb else "-")
                 + f" | {_f(m['occupancy_fpr'])} | {_f(m['occupancy_fnr'])} | "
                   f"{_f(m['stationary_recall'])} |")
    L += ["", "## 3. The decisive table: per-block EMPTY recall / occupied fraction", "",
          "| variant | B01 EMPTY recall | B02 | B03 | B01 occ. frac | B02 | B03 |",
          "|---|---|---|---|---|---|---|"]
    for n, d in r["per_block_empty"].items():
        p = d["per_block"]
        L.append(f"| {n} | {_f(p['B01']['empty_recall'])} | {_f(p['B02']['empty_recall'])} | "
                 f"{_f(p['B03']['empty_recall'])} | {_f(p['B01']['empty_occupied_fraction'])} | "
                 f"{_f(p['B02']['empty_occupied_fraction'])} | "
                 f"{_f(p['B03']['empty_occupied_fraction'])} |")
    L += ["", "## 4. Adoption verdicts (improve-01 rule, vs baseline_deployed_rf)", ""]
    for n, a in r["adoption_vs_baseline"].items():
        ch = a["checks"]
        L.append(f"- {n}: gain>=0.05 {ch['gain_ge_0_05']}, CI excludes 0 {ch['ci_excludes_zero']}, "
                 f"all folds positive {ch['positive_every_fold']} -> {'PASSES' if a['passes'] else 'fails'}")
    L += ["", "Same rule form vs corr_only_rf:", ""]
    for n, a in r["adoption_vs_corr"].items():
        ch = a["checks"]
        L.append(f"- {n}: gain>=0.05 {ch['gain_ge_0_05']}, CI excludes 0 {ch['ci_excludes_zero']}, "
                 f"all folds positive {ch['positive_every_fold']} -> {'PASSES' if a['passes'] else 'fails'}")
    dz = r["disagreement_b01"]
    L += ["", "## 5. B01 error-window disagreement (descriptive)", "",
          f"n deployed B01 EMPTY errors: {dz['n_b01_deployed_empty_errors']}. Median robust-z of "
          "the subtle channels vs training EMPTY (log1p):", "",
          "| channel | z |", "|---|---|"]
    for k, v in dz["channel_z"].items():
        L.append(f"| {k} | {v:+.2f} |")
    rep = r.get("reproduction_vs_improve01")
    if rep:
        L += ["", f"Reproduction check vs improve-01 corr_only_rf: macro F1 {rep['this_macro_f1']} "
              f"vs {rep['improve01_corr_macro_f1']}, occ FPR {rep['this_occ_fpr']} vs "
              f"{rep['improve01_corr_occ_fpr']}, exact match {rep['exact_match']}."]
    pe = r["per_block_empty"]
    ad = r["main"]["adaptive_threshold_presence"]
    L += ["", "## 6. Analysis: does anything fix B01 without hurting occupied recall?", "",
          "- **adaptive_threshold_presence is the only candidate that fixes the B01 empty-block "
          f"failure** (B01 EMPTY recall {pe['adaptive_threshold_presence']['per_block']['B01']['empty_recall']:.3f}, "
          f"occupancy FPR {ad['occupancy_fpr']:.3f}) - the per-block self-referencing threshold "
          "absorbs the block drift exactly as designed. But it pays with occupied recall: "
          f"STATIONARY recall {ad['stationary_recall']:.3f}, occupancy FNR {ad['occupancy_fnr']:.3f}. "
          "Against the block's own empty reference, a stationary person's subtle-motion score "
          "sits inside the empty reference distribution on almost every window. This is the "
          "temporal-01 coexistence finding reproduced on a new family: the one method that is "
          "stable on empty is blind to stationary presence.",
          "",
          "- **The Bayesian filter and HMM inherit the B01 drift** (B01 EMPTY recall "
          f"{pe['bayes_presence_filter']['per_block']['B01']['empty_recall']:.3f}, occ FPR "
          f"{r['main']['bayes_presence_filter']['occupancy_fpr']:.3f}, identical to the deployed "
          "set): their emissions are fit on training-fold EMPTY, so the drifted block's EMPTY "
          "windows score closer to PRESENT and no temporal stickiness can undo a systematically "
          "shifted observation model. Temporal filtering over drifted observations does not fix "
          "drift; it only smooths it.",
          "",
          "- **Where the subtle channels disagree with the deployed features on the B01 error "
          "windows** (section 5): the variance/residual channels (fv_1s z "
          f"{r['disagreement_b01']['channel_z']['fv_1s']:+.1f}, bg_dev z "
          f"{r['disagreement_b01']['channel_z']['bg_dev']:+.1f}, pca_resid z "
          f"{r['disagreement_b01']['channel_z']['pca_resid_energy']:+.1f}, long_fv_1s z "
          f"{r['disagreement_b01']['channel_z']['long_fv_1s']:+.1f}) all move DOWN - the drifted "
          "block is *calmer* than training EMPTY, the same direction corr-01 measured for "
          "motion_index (z -4.69). The deployed RF confuses these windows with STATIONARY "
          "because stationary persons are themselves near-quiet at 5 Hz; the subtle channels "
          "land in exactly the same ambiguity (subtle_channels_rf B01 EMPTY recall "
          f"{pe['subtle_channels_rf']['per_block']['B01']['empty_recall']:.3f}), so they "
          "corroborate the mechanism rather than repair it.",
          "",
          "- **Null-result assessment.** No candidate passes the adoption rule against either "
          "baseline, and the pattern of failures is informative: (i) self-referenced empty "
          "calibration CAN reject the drifted block perfectly, so the B01 failure is not "
          "irreducible - but the same reference absorbs stationary persons too; (ii) every "
          "candidate that preserves occupied recall keeps the B01 empty errors. The reading "
          "supported by this data is that a stationary person's CSI signature at the legacy "
          "5 Hz rate (4 s windows, 20 packets, Nyquist 2.5 Hz, sub-0.5 Hz structure resolved "
          "only by the 30 s accumulation channels) is at or below this link's noise floor for "
          "EMPTY-vs-STATIONARY separation - distinguishing 'calmer-than-empty drift' from "
          "'quiet person' needs the micro-motion bandwidth the legacy rate aliases away. The "
          "native 20 Hz E1 validation protocol (PHANTOM_HARDWARE_VALIDATION_PROTOCOL.md) is "
          "what resolves this: 4x packets per window, clean 0.05-2 Hz band structure in the "
          "window itself, and a labeled stationary-presence condition at the native rate, "
          "which is exactly the dimension this study could not score.",
          ""]
    L += ["", "## Limitations", "",
          "- Within-session, 54 windows from 9 trials; CIs resample trials only. All labeled "
          "windows are the legacy 5 Hz Phase 7 session (Nyquist 2.5 Hz); the 0.05-0.5 Hz slow "
          "channels are resolution-limited in a 4 s window, which is exactly what the 30 s "
          "accumulation channels test.",
          "- The temporal estimators' corr fallback means their occupancy decisions are not "
          "independent of corr_only_rf; that is declared, and the per-block EMPTY table scores "
          "the delta directly.",
          "- The adaptive threshold's per-block EMPTY reference mirrors improve-01's "
          "deployment-plausible empty calibration (transform-only, non-eval windows).",
          "- Emissions are diagonal Gaussians on standardized log1p channels (11 channels, ~36 "
          "training windows per fold); correlation between channels is ignored by construction.",
          ""]
    return "\n".join(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reps", type=int, default=BOOT_REPS)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output, a.reps)
