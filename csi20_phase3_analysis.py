"""Phase 3 analysis: what does native 20 Hz CSI add over the legacy 5 Hz rate?

Signal-level only: the soak is UNLABELED. Produces
experiments/wifi-research/20261130-csi20-01/{results.json,REPORT.md,figures/}.
"""
import json
import os

import numpy as np

import phantom_csi20 as m

SOAK = "recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz/radar2/events.jsonl"
BASELINE5 = "recordings/bedroom/acquisition-20261130T023015Z-baseline/radar2/events.jsonl"
OUT = "experiments/wifi-research/20261130-csi20-01"
FIG = os.path.join(OUT, "figures")


def band_summary(freqs, power_t, bands=m.DOPPLER_BANDS):
    """Mean band energy over time, summed over subcarriers."""
    labels, energy = m.band_power(freqs, power_t.mean(axis=2, keepdims=True), bands)
    return labels, energy[:, :, 0].mean(axis=1)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG, exist_ok=True)
    results = {}

    print("loading 20 Hz soak (streaming)...")
    data = m.load_csi(SOAK, want_iq=True)
    t_s, spec, iq, rssi, seq = (data[k] for k in ("t_s", "spectrum", "iq", "rssi", "sequence"))

    # ---- 1. format audit ------------------------------------------------
    gaps = m.gap_stats(t_s, seq)
    rssi_stats = dict(min=float(rssi.min()), mean=float(rssi.mean()), max=float(rssi.max()))
    audit = dict(
        format="CSI_B64 compact base64 rows (type_b64 header), 115200 baud console",
        subcarriers_logged=m.N_SUBCARRIERS, carriers=list(m.CARRIERS[:3]) + ["..."] + list(m.CARRIERS[-3:]),
        payload_bytes=256, iq_carriers=m.N_IQ_CARRIERS,
        iq_available=True, iq_note=m.IQ_AVAILABLE_NOTE,
        rssi=rssi_stats, gaps=gaps)
    results["format_audit"] = audit
    print("gap stats:", json.dumps(gaps, indent=1))

    # ---- regular grids at 20 Hz and decimated 5 Hz ----------------------
    fs = m.NOMINAL_RATE_HZ
    idx5 = m.downsample_to_rate(data, m.LEGACY_RATE_HZ)
    results["decimation"] = dict(
        method="every k-th packet by TX sequence counter, k=round(steps/span_s/target); "
               "mirrors phantom_adaptive.at_training_rate (radio-clock derived, loss-unbiased)",
        target_hz=m.LEGACY_RATE_HZ, kept=int(len(idx5)), total=int(len(seq)),
        effective_ratio=float(len(seq) / len(idx5)))
    grid20, x20, gapmask = m.regular_grid(t_s, spec, fs=fs)
    grid5, x5, _ = m.regular_grid(t_s[idx5], spec[idx5], fs=m.LEGACY_RATE_HZ)

    # most variable subcarrier (background-subtracted residual std)
    bg20 = m.slow_median_background(x20, fs=fs, window_s=30.0)
    resid20 = x20 - bg20
    sc = int(np.argmax(resid20.std(axis=0)))
    results["most_variable_subcarrier"] = dict(index=sc, carrier=int(m.CARRIERS[sc]),
                                               residual_std=float(resid20[:, sc].std()))

    # ---- 2. spectrogram comparison --------------------------------------
    f20, tt20, p20 = m.stft_spectrogram(x20[:, [sc]], fs=fs, window_s=4.0)
    f5, tt5, p5 = m.stft_spectrogram(x5[:, [sc]], fs=m.LEGACY_RATE_HZ, window_s=4.0)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, f, tt, p, title in (
            (axes[0], f20, tt20, p20, "20 Hz native (Nyquist 10 Hz)"),
            (axes[1], f5, tt5, p5, "decimated 5 Hz (Nyquist 2.5 Hz)")):
        im = ax.pcolormesh(tt, f, 10 * np.log10(p[:, :, 0] + 1e-12), shading="auto",
                           cmap="magma")
        ax.set_ylabel("Doppler Hz")
        ax.set_title(f"Subcarrier {m.CARRIERS[sc]} spectrogram, {title}")
        fig.colorbar(im, ax=ax, label="dB")
    axes[1].set_xlabel("time in soak (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "spectrogram_comparison.png"), dpi=110)
    plt.close(fig)

    # ---- Doppler band energy: real signal vs noise above 2.5 Hz ---------
    f20f, tt20f, p20f = m.stft_spectrogram(x20, fs=fs, window_s=4.0)
    labels, band_e = m.band_power(f20f, p20f)          # [band, t, S]
    band_mean = band_e.mean(axis=(1, 2))
    total = band_mean.sum()
    # white-noise surrogate: temporally shuffled data destroys real structure but
    # keeps the amplitude distribution; a white spectrum is the noise expectation.
    rng = np.random.default_rng(42)
    n_surr = 8
    surr_hi = []
    for _ in range(n_surr):
        xs = x20[rng.permutation(len(x20))]
        _, _, ps = m.stft_spectrogram(xs, fs=fs, window_s=4.0)
        _, es = m.band_power(f20f, ps)
        e = es.mean(axis=(1, 2))
        surr_hi.append(e[2:].sum() / e.sum())
    surr_hi = np.array(surr_hi)
    hi_real = float(band_mean[2:].sum() / total)
    hi_white = float((f20f >= 2.5).sum() / ((f20f >= 0.05).sum()))
    results["doppler_bands"] = dict(
        labels=labels, mean_energy=band_mean.tolist(),
        fraction_above_2p5_hz_real=hi_real,
        fraction_above_2p5_hz_white_noise_expectation=hi_white,
        fraction_above_2p5_hz_shuffled_surrogate_mean=float(surr_hi.mean()),
        fraction_above_2p5_hz_shuffled_surrogate_p95=float(np.percentile(surr_hi, 95)),
        excess_over_surrogate=float(hi_real - surr_hi.mean()))
    print("band fractions:", results["doppler_bands"])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    norm = band_mean / total
    ax.bar(labels, norm, color=["#486", "#694", "#c83", "#c43"])
    ax.axhline(hi_white, ls="--", c="gray", label="white-noise expectation >2.5 Hz")
    ax.set_ylabel("fraction of 0.05-10 Hz Doppler power")
    ax.set_title("Doppler band energy, full 30.6 min soak (UNLABELED)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "doppler_band_energy.png"), dpi=110)
    plt.close(fig)

    # ---- transient / step response: 20 Hz vs decimated 5 Hz -------------
    env = np.abs(resid20).mean(axis=1)
    k = int(round(len(t_s) / len(idx5)))
    env5 = np.abs(x5 - m.slow_median_background(x5, fs=m.LEGACY_RATE_HZ, window_s=30.0)).mean(axis=1)
    peak = int(np.argmax(env))
    half = int(10 * fs)
    lo, hi = max(0, peak - half), min(len(env), peak + half)
    seg5 = (grid5 >= grid20[lo]) & (grid5 <= grid20[hi - 1])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(grid20[lo:hi] - grid20[peak], env[lo:hi], lw=1, label="20 Hz native")
    ax.plot(grid5[seg5] - grid20[peak], env5[seg5], "o-", ms=4, label="decimated 5 Hz")
    ax.set_xlabel("s relative to strongest transient")
    ax.set_ylabel("mean |residual| (arbitrary units)")
    ax.set_title("Transient timing detail: 20 Hz vs 5 Hz (UNLABELED)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "transient_detail.png"), dpi=110)
    plt.close(fig)

    # rise-time quantification over the strongest 50 transients
    order = np.argsort(env)[::-1]
    chosen, last = [], -1e9
    for i in order:
        if i - last > 2 * fs:
            chosen.append(i)
            last = i
        if len(chosen) == 50:
            break
    rise20, rise5 = [], []
    for i in chosen:
        lo2, hi2 = max(0, i - int(fs)), min(len(env), i + int(fs))
        e20 = env[lo2:hi2]
        base, top = np.percentile(e20, 20), e20.max()
        thr = base + 0.5 * (top - base)
        above = np.nonzero(e20[:int(fs)] >= thr)[0]
        if len(above):
            rise20.append((i - (lo2 + above[0])) / fs)
        w5 = env5[max(0, int((lo2) / k)):min(len(env5), int(hi2 / k) + 1)]
        if len(w5) > 4:
            base5, top5 = np.percentile(w5, 20), w5.max()
            above5 = np.nonzero(w5 >= base5 + 0.5 * (top5 - base5))[0]
            if len(above5):
                rise5.append((i - (lo2 + above5[0] * k)) / fs)
    results["transients"] = dict(
        n_transients=len(rise20),
        rise_time_to_peak_20hz_s=dict(median=float(np.median(rise20)) if rise20 else None),
        rise_time_to_peak_5hz_s=dict(median=float(np.median(rise5)) if rise5 else None),
        timing_quantum_20hz_s=1 / fs, timing_quantum_5hz_s=1 / m.LEGACY_RATE_HZ,
        note="rise time = transient-onset-threshold crossing to peak; 5 Hz values are "
             "quantized to 0.2 s and alias short rises")

    # ---- feature deltas: correlation / variance at both rates -----------
    corr20, mot20 = m.subcarrier_correlation(x20)
    corr5, mot5 = m.subcarrier_correlation(x5)
    fv20 = m.fine_variance(x20, fs=fs)
    fv5 = m.fine_variance(x5, fs=m.LEGACY_RATE_HZ)
    results["feature_deltas"] = dict(
        consecutive_frame_correlation={"20hz": corr20, "5hz": corr5},
        motion_metric_1_minus_corr={"20hz": mot20, "5hz": mot5},
        note="correlation is computed on consecutive packets, so 20 Hz compares 50 ms "
             "apart and 5 Hz 200 ms apart; the metric is rate-dependent by construction",
        fine_variance_mean={k2: float(v.mean()) for k2, v in fv20.items()},
        fine_variance_mean_5hz={k2: float(v.mean()) for k2, v in fv5.items()},
        fine_variance_cv_over_windows_20hz={k2: float(v.mean(1).std() / max(v.mean(), 1e-12))
                                            for k2, v in fv20.items()})

    # ---- 3. native 20 Hz feature summary over full soak ------------------
    mi, bg, resid = m.motion_intensity(x20, fs=fs, bg_window_s=30.0, out_window_s=1.0)
    level, shape = m.environmental_change(x20, fs=fs, window_s=60.0)
    pca = m.pca_temporal_modes(x20, n_modes=4)
    cov, corr_m = m.subcarrier_covariance(x20)
    ph = m.sanitize_phase_iq(iq)
    # phase stability: per-carrier circular std of sanitized phase in 1 s windows
    phv = np.array([np.angle(np.exp(1j * ph[i:i + int(fs)]).mean(axis=0))
                    for i in range(0, len(ph) - int(fs), int(fs))])
    results["native_20hz_summary"] = dict(
        motion_intensity=dict(mean=float(mi.mean()), p95=float(np.percentile(mi, 95)),
                              max=float(mi.max())),
        environmental_change_db=dict(level_abs_max=float(np.abs(level).max()),
                                     level_drift_end=float(level[-1]),
                                     shape_rms_max=float(shape.max())),
        pca_explained_first4=[float(v) for v in pca["explained"][:4]],
        sanitized_phase_available=True,
        sanitized_phase_window_dispersion_mean=float(
            np.abs(np.exp(1j * ph).mean(axis=0)).mean()),
        label="UNLABELED signal-level results; no occupancy/activity claims")

    tmi = np.arange(len(mi)) * 1.0
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(tmi, mi, lw=0.6)
    axes[0].set_ylabel("motion intensity (a.u.)")
    axes[0].set_title("Native 20 Hz soak summary (UNLABELED)")
    tev = (np.arange(len(level)) + 0.5) * 60.0
    axes[1].plot(tev, level, lw=1, label="level dB")
    axes[1].plot(tev, shape, lw=1, label="shape rms dB")
    axes[1].set_ylabel("environmental change (dB)")
    axes[1].legend()
    fsum = f20f
    axes[2].plot(tt20f, 10 * np.log10(band_e[2].mean(axis=1) + 1e-12), lw=0.6,
                 label="2-6 Hz")
    axes[2].plot(tt20f, 10 * np.log10(band_e[3].mean(axis=1) + 1e-12), lw=0.6,
                 label="6-10 Hz")
    axes[2].plot(tt20f, 10 * np.log10(band_e[1].mean(axis=1) + 1e-12), lw=0.6,
                 label="0.5-2 Hz")
    axes[2].set_ylabel("band power dB")
    axes[2].set_xlabel("time in soak (s)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "soak_summary.png"), dpi=110)
    plt.close(fig)

    results["conclusion"] = dict(
        energy_above_2p5_hz="see doppler_bands: real fraction vs white-noise and "
                            "shuffled-surrogate baselines",
        iq_verdict=m.IQ_AVAILABLE_NOTE,
        unlabeled="all results are signal-level; no occupancy/activity accuracy claims")
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote", os.path.join(OUT, "results.json"))


if __name__ == "__main__":
    main()
