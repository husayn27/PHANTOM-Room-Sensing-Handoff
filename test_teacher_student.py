#!/usr/bin/env python3
"""NEW-F tests. SIMULATED tensors only (mechanics, no performance claims)."""
import numpy as np
import torch

from teacher_student import DistillationLoss, RadarTeacher, assert_student_features


def test_distillation_loss_terms():
    loss = DistillationLoss(temperature=4.0, alpha=0.5)
    s = torch.randn(8, 5, requires_grad=True)
    t = torch.randn(8, 5)
    y = torch.randint(0, 5, (8,))
    v = loss(s, t, y)
    assert v.ndim == 0 and torch.isfinite(v)
    v.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    # alpha=1 reduces to plain CE
    ce_only = DistillationLoss(alpha=1.0)
    assert torch.allclose(ce_only(s.detach(), t, y),
                          torch.nn.functional.cross_entropy(s.detach(), y))
    # perfect teacher match beats mismatch (distillation term direction)
    matched = DistillationLoss(alpha=0.0)(s.detach(), s.detach(), y)
    other = DistillationLoss(alpha=0.0)(s.detach(), t, y)
    assert matched < other


def test_radar_teacher_soft_labels():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.RandomState(0)
    X = rng.rand(40, 6)
    y = rng.randint(0, 3, 40)
    teacher = RadarTeacher(lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=500))).fit(X, y)
    soft = teacher.soft_labels(X)
    assert soft.shape == (40, 3)
    assert torch.allclose(soft.exp().sum(dim=1),
                          torch.ones(40), atol=1e-4)  # log-probs normalize


def test_leakage_guard():
    assert assert_student_features(["shipped.cm.mean", "shipped.pca.0"])
    for bad in (["rad_distance.mean"], ["csi.ok", "aux_radar.var"],
                ["amp.mean", "radar_pc"]):
        try:
            assert_student_features(bad)
            raise SystemExit(f"guard missed {bad}")
        except AssertionError:
            pass
