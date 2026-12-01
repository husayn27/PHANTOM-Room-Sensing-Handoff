#!/usr/bin/env python3
"""Ph5: event segmentation on the CSI motion-intensity stream.

Three independent segmenters (no external dependencies):
1. adaptive threshold with hysteresis on motion intensity (MI)
2. binary change-point segmentation (squared-error gain) on a small
   multivariate series (MI + top amp-PC projections)
3. tiny Gaussian HMM (diagonal covariance, EM implemented in-repo)

Caveat (recorded, Ph5 report): classroom ground truth is trial-level only;
no within-trial boundary annotations exist. Segmentation quality is
evaluated indirectly: discovered structure on transition trials and
downstream event-based classification (vs fixed windows).
"""
import numpy as np

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "viz"))
import signatures as S  # noqa: E402

FS = S.FS


# ---------------------------------------------------------------- 1. adaptive
def adaptive_segments(mi, fs=FS, k=1.5, min_seg_s=0.3, merge_gap_s=0.25,
                      smooth_s=0.15):
    """MI -> (active_mask, segments[(start,end)] in seconds).
    Threshold = rolling median + k * rolling MAD; hysteresis via smoothing."""
    x = np.asarray(mi, dtype=np.float64)
    x = np.where(np.isnan(x), np.nanmedian(x), x)
    w = max(1, int(smooth_s * fs))
    xs = np.convolve(x, np.ones(w) / w, "same")
    med = np.median(xs)
    mad = np.median(np.abs(xs - med)) + 1e-12
    thr = med + k * mad
    active = xs > thr
    min_len = max(1, int(min_seg_s * fs))
    segs = []
    i = 0
    n = len(active)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            if j - i >= min_len:
                segs.append([i, j])
            i = j
        else:
            i += 1
    # merge segments separated by short gaps
    merged = []
    gap_max = int(merge_gap_s * fs)
    for s in segs:
        if merged and s[0] - merged[-1][1] <= gap_max:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    mask = np.zeros(n, bool)
    for a, b in merged:
        mask[a:b] = True
    return mask, [(a / fs, b / fs) for a, b in merged], thr


# ---------------------------------------------------------------- 2. change points
def _series(amp, mask, n_pc=3):
    mi = np.nan_to_num(S.motion_intensity(amp, mask), nan=0.0)
    a = np.where(mask[:, None], amp, np.nan) if mask is not None else amp
    a = np.nan_to_num(a, nan=np.nanmean(a))
    a = a - a.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(a[::4], full_matrices=False)
    pcs = a @ vt[:n_pc].T
    n = min(len(mi), len(pcs))
    X = np.column_stack([mi[:n], pcs[:n]])
    return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)


def change_points(series, max_k=6, min_len=None):
    """Binary segmentation by squared-error gain (top-down)."""
    n = len(series)
    min_len = min_len or max(8, n // 40)
    seg_cost = lambda a, b: ((series[a:b] - series[a:b].mean(axis=0)) ** 2).sum()

    def gain(a, b, m):
        return seg_cost(a, b) - seg_cost(a, m) - seg_cost(m, b)

    cps = []
    spans = [(0, n)]
    while spans and len(cps) < max_k:
        best = None
        for a, b in spans:
            if b - a < 2 * min_len:
                continue
            gains = [(gain(a, b, m), m, a, b) for m in range(a + min_len, b - min_len)]
            if not gains:
                continue
            g = max(gains)
            if best is None or g[0] > best[0]:
                best = g
        if best is None or best[0] <= 0:
            break
        _, m, a, b = best
        cps.append(m)
        spans.remove((a, b))
        spans += [(a, m), (m, b)]
    return sorted(cps)


# ---------------------------------------------------------------- 3. tiny HMM
class TinyHMM:
    """Gaussian HMM, diagonal covariance, EM. states ordered by mean level."""

    def __init__(self, n_states=3, n_iter=30, seed=0):
        self.k = n_states
        self.n_iter = n_iter
        self.rng = np.random.RandomState(seed)

    def fit(self, X):
        n, d = X.shape
        k = self.k
        qs = np.quantile(X.mean(axis=1), np.linspace(0.05, 0.95, k))
        dist = np.abs(X.mean(axis=1)[:, None] - qs[None, :])
        z = np.argmin(dist, axis=1)
        self.pi = np.bincount(z, minlength=k) / n + 1e-6
        self.trans = np.full((k, k), 0.05 / (k - 1))
        np.fill_diagonal(self.trans, 0.95)
        self.mu = np.stack([X[z == i].mean(axis=0) if (z == i).any()
                            else X.mean(axis=0) for i in range(k)])
        self.var = np.stack([X[z == i].var(axis=0) + 1e-3 if (z == i).any()
                             else X.var(axis=0) + 1e-3 for i in range(k)])
        for _ in range(self.n_iter):
            logB = self._log_emission(X)
            logA = np.log(self.trans)
            la = np.zeros((n, k))
            la[0] = np.log(self.pi) + logB[0]
            for t in range(1, n):
                la[t] = logB[t] + (la[t - 1][:, None] + logA).max(axis=0) * 0 + \
                    np.logaddexp.reduce(la[t - 1][:, None] + logA, axis=0)
            lb = np.zeros((n, k))
            for t in range(n - 2, -1, -1):
                lb[t] = np.logaddexp.reduce(logA + logB[t + 1][None, :] + lb[t + 1][None, :], axis=1)
            lg = la + lb
            lg -= lg.max(axis=1, keepdims=True)
            g = np.exp(lg)
            g /= g.sum(axis=1, keepdims=True)
            xi = np.zeros((k, k))
            for t in range(n - 1):
                m = (la[t][:, None] + logA + logB[t + 1][None, :] + lb[t + 1][None, :])
                m -= m.max()
                xi += np.exp(m)
            self.trans = xi / xi.sum(axis=1, keepdims=True)
            self.pi = g[0] / g[0].sum()
            self.mu = (g.T @ X) / (g.sum(axis=0)[:, None] + 1e-12)
            self.var = (g.T @ (X ** 2)) / (g.sum(axis=0)[:, None] + 1e-12) - self.mu ** 2 + 1e-6
        order = np.argsort(self.mu.mean(axis=1))
        self.order = order
        return self

    def _log_emission(self, X):
        return -0.5 * (((X[:, None, :] - self.mu[None]) ** 2) / self.var[None]
                       + np.log(2 * np.pi * self.var[None])).sum(axis=2)

    def viterbi(self, X):
        logB = self._log_emission(X)
        logA = np.log(self.trans)
        n = len(X)
        dp = np.zeros((n, self.k))
        bp = np.zeros((n, self.k), int)
        dp[0] = np.log(self.pi + 1e-12) + logB[0]
        for t in range(1, n):
            cand = dp[t - 1][:, None] + logA
            bp[t] = cand.argmax(axis=0)
            dp[t] = logB[t] + cand.max(axis=0)
        z = np.zeros(n, int)
        z[-1] = dp[-1].argmax()
        for t in range(n - 2, -1, -1):
            z[t] = bp[t + 1, z[t + 1]]
        remap = {old: new for new, old in enumerate(self.order)}
        return np.vectorize(remap.get)(z)


def segments_from_states(z, fs=FS):
    """Runs of constant state -> [(start_s, end_s, state)]."""
    out = []
    i = 0
    while i < len(z):
        j = i
        while j < len(z) and z[j] == z[i]:
            j += 1
        out.append((i / fs, j / fs, int(z[i])))
        i = j
    return out
