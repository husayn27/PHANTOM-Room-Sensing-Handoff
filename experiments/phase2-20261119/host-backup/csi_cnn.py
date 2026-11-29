"""Optional 1D CNN experiment over raw CSI amplitude windows.

NOT TRAINED on real data. This module provides the model, the exact window->tensor
transform (same quality gates and device-time resampling as the feature pipeline),
and save/load helpers. It must only be trained through a protocol identical to
presence_ml (same sessions, same split, same intervals) and must never be presented
as a live model unless a bundle with real training provenance exists.
"""
import json
from pathlib import Path

import numpy as np

from csi_features import NOMINAL_RATE_HZ, _uniform_series, window_quality, select

ARCHITECTURE = 'conv1d_v1'
INPUT_CHANNELS = 56


def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise RuntimeError('csi_cnn requires PyTorch; it is optional and not needed for the RF pipeline') from exc


def window_tensor(packets, start, end):
    """(quality, tensor) with tensor shape (56, T) or None when the window is invalid.

    dB amplitudes with the per-timestep common level removed (shape space), so the
    common-mode gain artifact cannot move the input. T = window_s * NOMINAL_RATE_HZ.
    """
    inside = select(packets, start, end)
    quality = window_quality(inside, start, end)
    if not quality['valid']:
        return quality, None
    db = 20 * np.log10(np.maximum(1.0, np.array([p['spectrum'] for p in inside], dtype=float)))
    uniform, interpolated = _uniform_series(inside, start, end, db)
    quality['interpolated_fraction'] = interpolated
    shape = uniform - np.median(uniform, axis=1, keepdims=True)
    # Fixed scaling: zero mean per window, unit global std. No per-subcarrier fitting,
    # so there is no statistics leakage between train and test windows.
    shape = shape - shape.mean()
    scale = shape.std()
    if scale > 1e-9:
        shape = shape / scale
    return quality, shape.T.astype(np.float32)  # (channels=56, time)


def build_model(n_classes, seed=0):
    torch = _torch()
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Conv1d(INPUT_CHANNELS, 32, kernel_size=5, padding=2), torch.nn.ReLU(),
        torch.nn.Conv1d(32, 32, kernel_size=5, padding=2), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(),
        torch.nn.Linear(32, n_classes))


def fit(model, tensors, labels, epochs=30, lr=1e-3, seed=0):
    """Small full-batch trainer for smoke tests and future identical-split training."""
    torch = _torch()
    torch.manual_seed(seed)
    x = torch.from_numpy(np.stack(tensors))
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    history = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        history.append(float(loss))
    return history


def probabilities(model, tensors):
    torch = _torch()
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.stack(tensors))).numpy()
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def save_bundle(model, folder, meta):
    """Save weights plus the metadata needed to audit provenance later."""
    torch = _torch()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), folder/'cnn.pt')
    (folder/'cnn.json').write_text(json.dumps(dict(meta, architecture=ARCHITECTURE), indent=2) + '\n')


def load_bundle(folder):
    folder = Path(folder)
    meta = json.loads((folder/'cnn.json').read_text())
    if meta.get('architecture') != ARCHITECTURE:
        raise ValueError('CNN architecture mismatch')
    if not meta.get('trained_on') == 'operator_labeled_csi':
        raise ValueError('CNN bundle lacks real training provenance; refusing to present it as trained')
    model = build_model(len(meta['classes']), seed=0)
    torch = _torch()
    model.load_state_dict(torch.load(folder/'cnn.pt', weights_only=True))
    model.eval()
    return model, meta
