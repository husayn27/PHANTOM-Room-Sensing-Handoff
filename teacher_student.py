#!/usr/bin/env python3
"""phantom-hardware NEW-F: radar-as-teacher distillation (training-time only).

Design (docs/TEACHER_STUDENT.md): the teacher sees fused CSI+radar features
(Ph9: radar helps statics, CSI carries gestures); the student is Wi-Fi-only
and must remain deployable without radar. Leakage guards are code-enforced
where possible:

- Teacher outputs are computed ONCE on train folds and frozen (soft-label
  cache); the student never receives radar columns - assert_student_features()
  checks the feature namespace.
- DistillationLoss: alpha * CE(hard) + (1-alpha) * KL(student || teacher) * T^2
  (standard Hinton form; T^2 keeps gradient scale temperature-independent).
- RadarTeacher wraps any fitted sklearn-style pipeline with predict_proba.

Nothing here trains on real data yet; mechanics are tested on simulated
tensors. Phase-10 protocol (MULTILINK_MODELS.md) governs evaluation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "phantom-teacher-student-v1"


class DistillationLoss(nn.Module):
    """alpha*CE(hard) + (1-alpha)*KL(student_T || teacher_T) * T^2."""

    def __init__(self, temperature=4.0, alpha=0.5):
        super().__init__()
        assert 0.0 <= alpha <= 1.0
        self.T = float(temperature)
        self.alpha = float(alpha)

    def forward(self, student_logits, teacher_logits, hard_labels):
        ce = F.cross_entropy(student_logits, hard_labels)
        log_p = F.log_softmax(student_logits / self.T, dim=-1)
        q = F.softmax(teacher_logits / self.T, dim=-1)
        kl = F.kl_div(log_p, q, reduction="batchmean")
        return self.alpha * ce + (1.0 - self.alpha) * kl * (self.T ** 2)


class RadarTeacher:
    """Fits on fused features, emits frozen soft labels for train folds.
    predict_proba-compatible (sklearn pipelines qualify)."""

    def __init__(self, make_pipeline):
        self.make_pipeline = make_pipeline
        self.model = None

    def fit(self, X_fused, y):
        self.model = self.make_pipeline()
        self.model.fit(X_fused, y)
        return self

    def soft_labels(self, X_fused):
        """Teacher probabilities -> log-space cache for the distiller."""
        if self.model is None:
            raise RuntimeError("teacher not fitted")
        p = self.model.predict_proba(X_fused)
        return torch.tensor(np.log(np.clip(p, 1e-9, 1.0)), dtype=torch.float32)


def assert_student_features(names, forbidden=("rad_", "radar", "aux_")):
    """Leakage guard: raise if any student feature name looks radar-derived.
    Call with the feature-name list before student training."""
    bad = [n for n in names if any(f in str(n) for f in forbidden)]
    if bad:
        raise AssertionError(f"radar leakage in student features: {bad[:5]}")
    return True
