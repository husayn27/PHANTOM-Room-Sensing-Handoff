#!/usr/bin/env python3
"""Ph4 feature library: advanced CSI window features organized in families
for ablation. Every function takes (amp, phase_uw, phase_adj, mask, ctx)
and returns (values, names). All computations respect the 20 Hz Nyquist
(10 Hz) and the single-chain hardware constraint.

Families: amp_basic, amp_temporal, amp_bg, phase, freq, periodicity,
burst, corr, shape.
"""
import numpy as np
from scipy.signal import find_peaks

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "viz"))
import signatures as S  # noqa: E402

BANDS = S.BANDS
EPS = 1e-12


def _valid_mask1d(mask):
    return mask if mask is not None else None


def _masked(a, mask):
    return np.where(mask[:, None], a, np.nan) if mask is not None else a


def _stats_cols(x, prefix, names, out, funcs=("nanmean", "nanstd")):
    for f in funcs:
        vals = getattr(np, f)(x, axis=0)
        out.extend(np.asarray(vals, dtype=np.float64).tolist())
        names.extend([f"{prefix}_{f}_{j}" for j in range(x.shape[1])])


# ---------------------------------------------------------------- amplitude
def f_amp_basic(amp, phase_uw, phase_adj, mask, ctx):
    a = _masked(amp, mask)
    out, names = [], []
    _stats_cols(a, "amp_mean", names, out, ("nanmean",))
    _stats_cols(a, "amp_std", names, out, ("nanstd",))
    med = np.nanmedian(a, axis=0)
    mad = np.nanmedian(np.abs(a - med), axis=0)
    out.extend(med.tolist()); names.extend([f"amp_med_{j}" for j in range(56)])
    out.extend(mad.tolist()); names.extend([f"amp_mad_{j}" for j in range(56)])
    loga = 20 * np.log10(np.maximum(a, 1.0))
    _stats_cols(loga, "logamp", names, out, ("nanmean", "nanstd"))
    dyn = np.nanmax(a, axis=0) - np.nanmin(a, axis=0)
    out.extend(dyn.tolist()); names.extend([f"amp_dyn_{j}" for j in range(56)])
    cm = a - np.nanmean(a, axis=1, keepdims=True)
    _stats_cols(cm, "cm", names, out, ("nanmean", "nanstd"))
    n = a / np.maximum(np.nansum(a, axis=1, keepdims=True), EPS)
    _stats_cols(n, "namp", names, out, ("nanstd",))
    return out, names


def f_amp_temporal(amp, phase_uw, phase_adj, mask, ctx):
    a = _masked(amp, mask)
    out, names = [], []
    d1 = np.diff(a, axis=0)
    d2 = np.diff(a, axis=0, n=2)
    m1 = mask[1:] & mask[:-1] if mask is not None else None
    m2 = mask[2:] & mask[:-2] if mask is not None else None
    d1 = _masked(d1, m1)
    d2 = _masked(d2, m2)
    ad1 = np.abs(d1)
    out += [np.nanmean(ad1), np.nanmax(ad1), np.nanstd(ad1),
            np.nanpercentile(ad1, 90)]
    names += ["d1_absmean", "d1_absmax", "d1_std", "d1_p90"]
    out += [np.nanmean(np.abs(d2)), np.nanmax(np.abs(d2))]
    names += ["d2_absmean", "d2_absmax"]
    _stats_cols(ad1, "d1col", names, out, ("nanmean",))
    mi = S.motion_intensity(amp, mask)
    miv = mi[~np.isnan(mi)]
    if len(miv) < 4:
        miv = np.zeros(4)
    rms = np.sqrt(np.nanmean(a ** 2, axis=1))
    out += [np.nanmean(miv), np.nanmax(miv), np.nanstd(miv),
            np.nanpercentile(miv, 90), np.nanpercentile(miv, 10),
            np.nanstd(rms), np.nanmax(rms) - np.nanmin(rms)]
    names += ["mi_mean", "mi_max", "mi_std", "mi_p90", "mi_p10",
              "rms_std", "rms_range"]
    # subcarrier energy distribution: share of top-8 carriers by variance
    prof = np.nanvar(a, axis=0)
    srt = np.sort(prof)[::-1]
    tot = prof.sum() + EPS
    out += [srt[:8].sum() / tot, srt[:16].sum() / tot, float(np.argmax(prof)) / 55.0]
    names += ["energy_top8", "energy_top16", "energy_argmax_norm"]
    # regional amplitude ratios (thirds of the band)
    thirds = np.array_split(np.nanmean(a, axis=0), 3)
    r = [t.mean() for t in thirds]
    out += [r[0] / (r[2] + EPS), (r[1] / ((r[0] + r[2]) / 2 + EPS))]
    names += ["ratio_lo_hi", "ratio_mid_edges"]
    return out, names


def f_amp_bg(amp, phase_uw, phase_adj, mask, ctx):
    bg = (ctx or {}).get("bg_amp")
    if bg is None:
        return [], []
    a = _masked(amp, mask)
    dev = a - bg[None, :]
    out, names = [], []
    _stats_cols(dev, "bg_dev", names, out, ("nanmean", "nanstd"))
    absdev = np.abs(dev)
    out += [np.nanmean(absdev), np.nanmax(absdev)]
    names += ["bg_absdev_mean", "bg_absdev_max"]
    return out, names


# ---------------------------------------------------------------- phase
def f_phase(amp, phase_uw, phase_adj, mask, ctx):
    out, names = [], []
    pu = _masked(phase_uw, mask)
    padj = _masked(phase_adj, mask)
    # temporal variation of phase per carrier
    pv = np.nanstd(pu, axis=0)
    out += [np.nanmean(pv), np.nanmax(pv), np.nanstd(pv)]
    names += ["phase_tvar_mean", "phase_tvar_max", "phase_tvar_std"]
    _stats_cols(pv[None, :], "phase_tvar_col", names, out, ("nanmean",))
    # detrended phase stats (per-carrier linear detrend)
    n = pu.shape[0]
    t = np.arange(n)[:, None]
    pm = np.nanmean(pu, axis=0, keepdims=True)
    slope = np.nansum((t - t.mean()) * (pu - pm), axis=0) / (np.nansum((t - t.mean()) ** 2) + EPS)
    detr = pu - (t * slope[None, :] + pm)
    _stats_cols(detr, "phase_detr", names, out, ("nanstd",))
    # adjacent-carrier diff temporal stats
    pa_std = np.nanstd(padj, axis=0)
    out += [np.nanmean(pa_std), np.nanmax(pa_std)]
    names += ["padj_std_mean", "padj_std_max"]
    # lag-1 phase coherence per carrier (single chain, temporal)
    dphi = np.diff(pu, axis=0)
    m1 = mask[1:] & mask[:-1] if mask is not None else None
    dphi = _masked(dphi, m1)
    coh = np.abs(np.nanmean(np.exp(1j * dphi), axis=0))
    out += [np.nanmean(coh), np.nanmin(coh), np.nanstd(coh)]
    names += ["phase_coh_mean", "phase_coh_min", "phase_coh_std"]
    # phase-amplitude relationship per carrier
    a = _masked(amp, mask)
    am = a - np.nanmean(a, axis=0, keepdims=True)
    pm2 = pu - np.nanmean(pu, axis=0, keepdims=True)
    num = np.nanmean(am * pm2, axis=0)
    den = np.sqrt(np.nanmean(am ** 2, axis=0) * np.nanmean(pm2 ** 2, axis=0)) + EPS
    pac = num / den
    out += [np.nanmean(pac), np.nanmean(np.abs(pac)), np.nanmax(np.abs(pac))]
    names += ["phaseamp_corr_mean", "phaseamp_abscorr_mean", "phaseamp_abscorr_max"]
    return out, names


# ---------------------------------------------------------------- frequency
def _mi_spectrum(amp, mask):
    mi = S.motion_intensity(amp, mask)
    fr, mag = S.spectrum(mi)
    return mi, fr, mag


def f_freq(amp, phase_uw, phase_adj, mask, ctx):
    out, names = [], []
    mi, fr, mag = _mi_spectrum(amp, mask)
    if len(fr) == 0:
        n_out = 5 + len(BANDS) + 1 + 8 + 4
        return [0.0] * n_out, [f"freq_{i}" for i in range(n_out)]
    total = mag.sum() + EPS
    centroid = float((fr * mag).sum() / total)
    bandwidth = float(np.sqrt(((fr - centroid) ** 2 * mag).sum() / total))
    p = mag / total
    entropy = float(-(p * np.log(p + EPS)).sum() / np.log(len(p)))
    dom_i = int(np.argmax(mag[1:]) + 1) if len(mag) > 1 else 0
    out += [centroid, bandwidth, entropy, float(fr[dom_i]), float(mag[dom_i] / total)]
    names += ["spec_centroid", "spec_bandwidth", "spec_entropy", "spec_domfreq", "spec_domfrac"]
    for lo, hi in BANDS:
        out.append(float(mag[(fr >= lo) & (fr < hi)].sum() / total))
        names.append(f"band_{lo}_{hi}")
    # Doppler-justified spread: width of the dominant peak region
    peak = mag[dom_i]
    width = float((mag > 0.5 * peak).sum() * (fr[1] - fr[0])) if len(fr) > 1 else 0.0
    out.append(width); names.append("doppler_spread_hz")
    # STFT: 4 sub-windows band-energy temporal variance
    miv = mi[~np.isnan(mi)]
    if len(miv) >= 16:
        subs = np.array_split(miv, 4)
        be = []
        for sb in subs:
            fr2, mg2 = S.spectrum(sb)
            be.append([mg2[(fr2 >= lo) & (fr2 < hi)].sum() / (mg2.sum() + EPS)
                       if len(fr2) else 0.0 for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 10))])
        be = np.asarray(be)
        out += list(np.std(be, axis=0)) + list(np.mean(be, axis=0))
    else:
        out += [0.0] * 8
    names += ["stft_var_b01", "stft_var_b13", "stft_var_b36", "stft_var_b610",
              "stft_mean_b01", "stft_mean_b13", "stft_mean_b36", "stft_mean_b610"]
    # Morlet wavelet band energies at 4 scales
    if len(miv) >= 32:
        freqs_w, C = S.scalogram(miv, freqs=np.array([0.5, 1.5, 3.0, 6.0]))
        e = (C ** 2).mean(axis=1)
        out += list(e / (e.sum() + EPS))
    else:
        out += [0.0] * 4
    names += ["cwt_0.5", "cwt_1.5", "cwt_3.0", "cwt_6.0"]
    return out, names


def f_periodicity(amp, phase_uw, phase_adj, mask, ctx):
    mi = S.motion_intensity(amp, mask)
    miv = mi[~np.isnan(mi)]
    out, names = [], []
    lag, strength = S.ac_peak(miv)
    ac = S.autocorr(miv, max_lag=int(2.5 * S.FS))
    out += [lag or 0.0, strength or 0.0]
    names += ["ac_lag", "ac_strength"]
    out += [float(ac[int(0.5 * S.FS)]) if len(ac) > int(0.5 * S.FS) else 0.0,
            float(ac[int(1.0 * S.FS)]) if len(ac) > int(1.0 * S.FS) else 0.0,
            float(np.trapezoid(np.clip(ac, 0, None)) / max(len(ac), 1)) if len(ac) else 0.0]
    names += ["ac_0.5s", "ac_1.0s", "ac_area"]
    if len(miv) >= 8:
        zc = np.mean(np.abs(np.diff(np.sign(miv - miv.mean()))) > 0)
        crest = np.max(np.abs(miv)) / (np.sqrt(np.mean(miv ** 2)) + EPS)
        pk, props = find_peaks(miv, distance=int(0.25 * S.FS),
                               prominence=np.std(miv) * 0.5)
        if len(pk) >= 2:
            ipi = np.diff(pk) / S.FS
            out += [float(zc), float(crest), float(len(pk) / (len(miv) / S.FS)),
                    float(np.mean(ipi)), float(np.std(ipi))]
        else:
            out += [float(zc), float(crest), 0.0, 0.0, 0.0]
    else:
        out += [0.0] * 5
    names += ["zcr", "crest", "peak_rate", "ipi_mean", "ipi_std"]
    return out, names


def f_burst(amp, phase_uw, phase_adj, mask, ctx):
    mi = S.motion_intensity(amp, mask)
    miv = mi[~np.isnan(mi)]
    out, names = [], []
    if len(miv) < 8:
        return [0.0] * 8, [f"burst_{i}" for i in range(8)]
    thr = np.median(miv) + 1.5 * np.median(np.abs(miv - np.median(miv)))
    above = miv > thr
    frac = float(above.mean())
    runs, cur = [], 0
    for v in above:
        cur = cur + 1 if v else 0
        if cur and (not v or len(runs) * 0 == 0):
            pass
        if not v and cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    runs = np.asarray(runs) if runs else np.zeros(1)
    # edge energy ratios: onset/cessation indicators
    k = max(1, len(miv) // 8)
    edge_first = miv[:k].mean() / (miv.mean() + EPS)
    edge_last = miv[-k:].mean() / (miv.mean() + EPS)
    argmx = float(np.argmax(miv)) / len(miv)
    quiet = 0
    cur = 0
    for v in above:
        if not v:
            cur += 1; quiet = max(quiet, cur)
        else:
            cur = 0
    out += [frac, float(len(runs)), float(runs.mean() / S.FS),
            float(runs.max() / S.FS), float(quiet / S.FS),
            float(edge_first), float(edge_last), argmx]
    names += ["burst_frac", "burst_n", "burst_len_mean_s", "burst_len_max_s",
              "quiet_max_s", "edge_first_ratio", "edge_last_ratio", "mi_argmax_pos"]
    return out, names


# ---------------------------------------------------------------- cross-subcarrier
def f_corr(amp, phase_uw, phase_adj, mask, ctx):
    out, names = [], []
    c = S.amp_corr(amp, mask)
    eig = np.linalg.eigvalsh(c)[::-1]
    tot = eig.sum() + EPS
    out += list((eig[:6] / tot))
    names += [f"eig_{i+1}" for i in range(6)]
    off = c[~np.eye(56, dtype=bool)]
    out += [float(np.mean(off)), float(np.std(off)), float(np.percentile(off, 90))]
    names += ["corr_off_mean", "corr_off_std", "corr_off_p90"]
    out += [float(eig[0] / (eig[:3].sum() + EPS))]
    names += ["eig_concentration"]
    # correlation stability across window halves
    a = _masked(amp, mask)
    h = a.shape[0] // 2
    if h >= 16:
        c1 = S.amp_corr(a[:h], None)
        c2 = S.amp_corr(a[h:], None)
        num = np.linalg.norm(c1 - c2, "fro")
        den = np.linalg.norm(c1, "fro") + np.linalg.norm(c2, "fro") + EPS
        stab = 1.0 - num / den
    else:
        stab = 0.0
    out += [float(stab)]
    names += ["corr_stability"]
    return out, names


def f_shape(amp, phase_uw, phase_adj, mask, ctx):
    prof = S.subcarrier_var_profile(amp, mask)
    out, names = [], []
    x = np.arange(56, dtype=np.float64)
    p = prof / (prof.sum() + EPS)
    mean_c = float((x * p).sum())
    var_c = float(((x - mean_c) ** 2 * p).sum())
    skew = float(((x - mean_c) ** 3 * p).sum() / (var_c ** 1.5 + EPS))
    out += [float(prof.mean()), float(prof.max()), float(prof.std()),
            mean_c / 55.0, float(np.sqrt(var_c)) / 55.0, skew]
    names += ["prof_mean", "prof_max", "prof_std", "prof_centroid", "prof_spread", "prof_skew"]
    bg_prof = (ctx or {}).get("bg_prof")
    if bg_prof is not None:
        cc = np.corrcoef(prof, bg_prof)[0, 1]
        out += [float(cc)]
        names += ["prof_bg_corr"]
    return out, names


def f_shipped(amp, phase_uw, phase_adj, mask, ctx):
    """Exact reproduction of the P6 baseline reps (parity control):
    common_mode + norm_amp + pca(8) on RAW amplitude (unmasked, matching
    build_windows). Requires ctx["pca_mu"], ctx["pca_v"] (train-fit)."""
    a = amp.astype(np.float64)
    nc = a.shape[1]

    def stats(x):
        return np.concatenate([np.nanmean(x, axis=0), np.nanstd(x, axis=0)])

    cm = stats(a - a.mean(axis=1, keepdims=True))
    nm = stats(a / np.maximum(a.sum(axis=1, keepdims=True), 1e-9))
    if (ctx or {}).get("pca_mu") is not None:
        proj = (a - ctx["pca_mu"]) @ ctx["pca_v"].T
        pc = np.concatenate([proj.mean(axis=0), proj.std(axis=0)])
    else:
        pc = np.zeros(16)
    out = np.concatenate([cm, nm, pc])
    idx = [f"m{c}" for c in range(nc)] + [f"s{c}" for c in range(nc)]
    names = ([f"cm.{n}" for n in idx] + [f"nm.{n}" for n in idx] +
             [f"pca.{n}" for n in [f"m{k}" for k in range(8)] + [f"s{k}" for k in range(8)]])
    return out, names


FAMILIES = {
    "amp_basic": f_amp_basic,
    "amp_temporal": f_amp_temporal,
    "amp_bg": f_amp_bg,
    "phase": f_phase,
    "freq": f_freq,
    "periodicity": f_periodicity,
    "burst": f_burst,
    "corr": f_corr,
    "shape": f_shape,
    "shipped": f_shipped,
}


def compute_window(amp, phase_uw, phase_adj, mask, ctx, families):
    """-> (values, names) concatenated over the requested families."""
    vals, names = [], []
    for fam in families:
        v, n = FAMILIES[fam](amp, phase_uw, phase_adj, mask, ctx)
        vals.extend(v)
        names.extend([f"{fam}.{x}" for x in n])
    return np.asarray(vals, dtype=np.float64), names
