#!/usr/bin/env python3
"""phantom-hardware NEW-D: candidate Wi-Fi NN architectures + heads.

Input contract (from multilink_dsp):
- Per-link features: float tensor (B, L, D) with mask (B, L) and quality (B, L)
  produced per aligned window. L is the registry's expected-link count; absent
  links are masked out. Feature dim D comes from the per-link extractor
  (shipped family = 224 dims at the window level).
- Assembled frames: float tensor (B, T, 4D+3L) from CrossLinkAssembler for
  temporal models.

Candidates (all small on purpose - the Ph13 lesson: at few trials per class,
capacity is the enemy and fold noise is huge; these are dev-time architectures
whose validation is the Phase-10 grouped, paired-by-seed protocol):

1. SetMLP          DeepSets: shared per-link encoder, quality-weighted mean +
                   max pooling over present links, classifier head. Naturally
                   variable-link and permutation-invariant over links.
2. LinkTransformer Link tokens = Linear(feat) + link-id embedding + quality
                   scalar; tiny transformer encoder over PRESENT links only;
                   masked mean pool -> head. Learns inter-link interactions.
3. FrameGRU        GRU over assembled cross-link frames -> last hidden -> head.
                   Temporal baseline consuming the NEW-C assembler output.

Heads: classifier (activity/core5/macro4 share the trunk, separate linear
heads via MultiTask wrapper), count head (3-way), embedding() exposes the
penultimate representation for LOF novelty (the deployed novelty path, Ph12).

NEW-G hook: apply_link_dropout() implements missing-link augmentation at the
tensor level; reposition detection lives in NEW-G, not here.
"""
import numpy as np
import torch
import torch.nn as nn

SCHEMA = "phantom-multilink-models-v1"


def apply_link_dropout(feat, mask, p, rng=None, min_links=1, quality=None):
    """Missing-link augmentation (NEW-G): drop each present link with prob p,
    keep at least min_links. Returns new (feat, mask[, quality]); dropped links
    are masked AND zeroed so no information leaks through the feature values."""
    rng = np.random.RandomState() if rng is None else rng
    feat = feat.clone()
    mask = mask.clone()
    quality = None if quality is None else quality.clone()
    B, L = mask.shape
    for b in range(B):
        present = torch.nonzero(mask[b]).flatten()
        if len(present) <= min_links:
            continue
        drop = torch.tensor(rng.rand(len(present)) < p)
        keep_n = int((~drop).sum())
        if keep_n < min_links:  # rescue random links to reach min_links
            idx = rng.choice(len(present), size=min_links, replace=False)
            drop = torch.ones(len(present), dtype=torch.bool)
            drop[idx] = False
        victims = present[drop]
        mask[b, victims] = False
        feat[b, victims] = 0.0
        if quality is not None:
            quality[b, victims] = 0.0
    return (feat, mask) if quality is None else (feat, mask, quality)


class SetMLP(nn.Module):
    """DeepSets over links: shared encoder -> quality-weighted mean + max pool."""

    def __init__(self, feat_dim, hidden=128, embed=64, n_classes=12, dropout=0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, embed), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(2 * embed, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes))
        self.embed_dim = 2 * embed

    def trunk(self, feat, mask, quality=None):
        """feat (B,L,D), mask (B,L) -> pooled embedding (B,2E)."""
        e = self.encoder(feat)                                  # (B,L,E)
        m = mask.unsqueeze(-1).float()
        w = m if quality is None else quality.unsqueeze(-1).float() * m
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-9)
        wmean = (w * e).sum(dim=1)
        neg = torch.where(mask.unsqueeze(-1), e,
                          torch.full_like(e, -1e9))
        wmax = neg.max(dim=1).values
        wmax = torch.where(mask.any(dim=1, keepdim=True), wmax,
                           torch.zeros_like(wmax))
        return torch.cat([wmean, wmax], dim=-1)

    def forward(self, feat, mask, quality=None):
        return self.head(self.trunk(feat, mask, quality))

    def embedding(self, feat, mask, quality=None):
        return self.trunk(feat, mask, quality)


class LinkTransformer(nn.Module):
    """Tiny transformer over link tokens (present links only contribute)."""

    def __init__(self, feat_dim, n_links, d_model=64, nhead=4, layers=2,
                 n_classes=12, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(feat_dim + 1, d_model)  # feat + quality scalar
        self.link_emb = nn.Embedding(n_links, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.embed_dim = d_model

    def trunk(self, feat, mask, quality=None):
        B, L, _ = feat.shape
        q = torch.ones(B, L, 1, device=feat.device) if quality is None \
            else quality.unsqueeze(-1).float()
        tok = self.proj(torch.cat([feat, q], dim=-1))
        tok = tok + self.link_emb.weight.unsqueeze(0)
        pad = ~mask  # src_key_padding_mask: True = ignore
        h = self.encoder(tok, src_key_padding_mask=pad)
        h = self.norm(h)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return pooled

    def forward(self, feat, mask, quality=None):
        return self.head(self.trunk(feat, mask, quality))

    def embedding(self, feat, mask, quality=None):
        return self.trunk(feat, mask, quality)


class FrameGRU(nn.Module):
    """Temporal baseline over assembled cross-link frames (B,T,4D+3L)."""

    def __init__(self, frame_dim, hidden=64, layers=1, n_classes=12, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(frame_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, n_classes)
        self.embed_dim = hidden

    def trunk(self, frames):
        out, _ = self.gru(frames)
        return out[:, -1]

    def forward(self, frames):
        return self.head(self.trunk(frames))

    def embedding(self, frames):
        return self.trunk(frames)


class MultiTask(nn.Module):
    """Shared trunk + per-task heads: activity (fine), count3, and a marker
    for the NEW-E zone head once room geometry is configured."""

    def __init__(self, trunk, n_activity, n_count=3, n_zone=None):
        super().__init__()
        self.trunk = trunk
        self.activity_head = nn.Linear(trunk.embed_dim, n_activity)
        self.count_head = nn.Linear(trunk.embed_dim, n_count)
        self.zone_head = (nn.Linear(trunk.embed_dim, n_zone)
                          if n_zone else None)

    def forward(self, *args, **kw):
        e = (self.trunk.embedding(*args, **kw) if hasattr(self.trunk, "embedding")
             else self.trunk.trunk(*args, **kw))
        out = {"activity": self.activity_head(e), "count": self.count_head(e)}
        if self.zone_head is not None:
            out["zone"] = self.zone_head(e)
        out["embedding"] = e
        return out


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


CATALOG = {
    "set_mlp": lambda feat_dim, n_links, n_classes, **kw: SetMLP(
        feat_dim, n_classes=n_classes, **kw),
    "link_transformer": lambda feat_dim, n_links, n_classes, **kw:
        LinkTransformer(feat_dim, n_links, n_classes=n_classes, **kw),
    "frame_gru": lambda frame_dim, n_classes, **kw: FrameGRU(
        frame_dim, n_classes=n_classes, **kw),
}
