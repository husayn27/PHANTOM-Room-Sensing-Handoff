#!/usr/bin/env python3
"""NEW-D tests. SIMULATED tensors only (mechanics, no performance claims)."""
import numpy as np
import torch

from multilink_models import (FrameGRU, LinkTransformer, MultiTask, SetMLP,
                              apply_link_dropout, parameter_count)


def _batch(B=3, L=4, D=16, seed=0):
    rng = np.random.RandomState(seed)
    feat = torch.tensor(rng.rand(B, L, D), dtype=torch.float32)
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, 2] = False      # one absent link in sample 1
    mask[2, :2] = False     # two absent in sample 2
    feat[~mask] = 0.0
    qual = torch.tensor(rng.uniform(0.5, 1.0, (B, L)), dtype=torch.float32)
    qual[~mask] = 0.0
    return feat, mask, qual


def test_set_mlp_variable_links_and_permutation_invariance():
    m = SetMLP(feat_dim=16, n_classes=12).eval()
    feat, mask, qual = _batch()
    out = m(feat, mask, qual)
    assert out.shape == (3, 12)
    # permutation invariance over links (order of link axis irrelevant)
    perm = torch.randperm(4)
    out_p = m(feat[:, perm], mask[:, perm], qual[:, perm])
    assert torch.allclose(out, out_p, atol=1e-5)
    # absent links contribute nothing: zero vs random values at masked slots
    feat2 = feat.clone()
    feat2[1, 2] = torch.randn(16) * 100
    assert torch.allclose(m(feat, mask, qual), m(feat2, mask, qual), atol=1e-5)


def test_link_transformer_mask_and_quality():
    m = LinkTransformer(feat_dim=16, n_links=4, n_classes=12).eval()
    feat, mask, qual = _batch()
    out = m(feat, mask, qual)
    assert out.shape == (3, 12)
    # masked token values do not affect output
    feat2 = feat.clone()
    feat2[2, 0] = torch.randn(16) * 50
    assert torch.allclose(m(feat, mask, qual), m(feat2, mask, qual), atol=1e-4)
    # all-absent sample is finite (degenerate frame handling)
    mask0 = torch.zeros(1, 4, dtype=torch.bool)
    out0 = m(feat[:1], mask0, qual[:1])
    assert torch.isfinite(out0).all()


def test_frame_gru_temporal():
    m = FrameGRU(frame_dim=40, n_classes=12)
    frames = torch.randn(5, 7, 40)
    out = m(frames)
    assert out.shape == (5, 12)
    assert m.embedding(frames).shape == (5, 64)


def test_multitask_heads():
    trunk = SetMLP(feat_dim=16, n_classes=12).eval()
    mt = MultiTask(trunk, n_activity=12, n_count=3)
    feat, mask, qual = _batch()
    out = mt(feat, mask, qual)
    assert out["activity"].shape == (3, 12)
    assert out["count"].shape == (3, 3)
    assert out["embedding"].shape[0] == 3


def test_link_dropout():
    rng = np.random.RandomState(0)
    feat, mask, qual = _batch(B=8)
    f2, m2, q2 = apply_link_dropout(feat, mask, 0.5, rng=rng, quality=qual)
    assert (m2.sum(dim=1) >= 1).all()               # min_links respected
    assert (m2.sum(dim=1) <= mask.sum(dim=1)).all()  # only drops
    assert (f2[~m2] == 0).all()                      # dropped values zeroed
    assert (q2[~m2] == 0).all()
    # p=0 is identity
    f3, m3 = apply_link_dropout(feat, mask, 0.0, rng=np.random.RandomState(1))
    assert torch.equal(m3, mask) and torch.equal(f3, feat)


def test_parameter_counts_small():
    for m in (SetMLP(224, n_classes=12),
              LinkTransformer(224, n_links=12, n_classes=12),
              FrameGRU(4 * 224 + 3 * 12, n_classes=12)):
        assert parameter_count(m) < 250_000, parameter_count(m)
