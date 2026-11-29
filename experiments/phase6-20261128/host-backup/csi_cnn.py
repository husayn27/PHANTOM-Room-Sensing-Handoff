"""Optional 1D CNN experiment over raw CSI amplitude windows.

NOT TRAINED on real data. This module provides the model, the exact window->tensor
transform (same quality gates and device-time resampling as the feature pipeline),
and save/load helpers. It must only be trained through a protocol identical to
presence_ml (same sessions, same split, same intervals) and must never be presented
as a live model unless a bundle with real training provenance exists.
"""
import json
import copy
from pathlib import Path

import numpy as np

from csi_features import NOMINAL_RATE_HZ, _uniform_series, window_quality, select

ARCHITECTURE = 'conv1d_v2'
NORMALIZATION = 'per_timestep_median_then_window_global_std_v1'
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


def build_model(n_classes, seed=0, dropout=0.1):
    torch = _torch()
    if n_classes < 2 or not 0 <= dropout < 1:
        raise ValueError('Need at least two classes and dropout in [0,1)')
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Conv1d(INPUT_CHANNELS, 32, kernel_size=5, padding=2), torch.nn.ReLU(),
        torch.nn.Conv1d(32, 32, kernel_size=5, padding=2), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(), torch.nn.Dropout(dropout),
        torch.nn.Linear(32, n_classes))
    model.cnn_config = {'seed': seed, 'dropout': dropout}
    return model.cpu()


def session_partition(session_ids, validation_sessions, frozen_test_sessions):
    """Never use windows from a session in both fitting and early stopping."""
    groups = np.asarray(session_ids)
    validation, frozen = set(validation_sessions), set(frozen_test_sessions)
    if not validation or frozen & set(groups) or not validation <= set(groups):
        raise ValueError('Invalid session partition or frozen-test exposure')
    train = ~np.isin(groups, list(validation))
    if not train.any():
        raise ValueError('Need a separate training session')
    return train, ~train


def _arrays(tensors, labels, n_classes):
    x, y = np.asarray(tensors, dtype=np.float32), np.asarray(labels)
    if (x.ndim != 3 or x.shape[1] != INPUT_CHANNELS or x.shape[2] < 2
            or not np.isfinite(x).all() or y.shape != (len(x),)
            or y.dtype.kind not in 'iu' or len(x) == 0
            or np.any(y < 0) or np.any(y >= n_classes)):
        raise ValueError('Invalid finite (N,56,T) tensors or integer class labels')
    return x, y.astype(np.int64)


def fit(model, tensors, labels, epochs=30, lr=1e-3, seed=0, weight_decay=1e-3,
        validation=None, train_sessions=None, validation_sessions=None,
        patience=5, min_delta=1e-4):
    """Deterministic CPU full-batch training; optional whole-session early stopping.

    No validation means optimization smoke-test only. Real-data training must pass
    session-separated validation, never a random window split.
    """
    torch = _torch()
    if epochs < 1 or patience < 1 or min_delta < 0 or lr <= 0 or weight_decay < 0:
        raise ValueError('Invalid training configuration')
    torch.manual_seed(seed)
    model.cpu()
    xx, yy = _arrays(tensors, labels, model[-1].out_features)
    counts = np.bincount(yy, minlength=model[-1].out_features)
    if (counts == 0).any():
        raise ValueError('Training partition must contain every class')
    x, y = torch.from_numpy(xx), torch.from_numpy(yy)
    val = None
    if validation is not None:
        if (not train_sessions or not validation_sessions
                or set(train_sessions) & set(validation_sessions)):
            raise ValueError('Early stopping requires disjoint whole sessions')
        vx, vy = _arrays(*validation, model[-1].out_features)
        if vx.shape[1:] != xx.shape[1:]:
            raise ValueError('Validation tensor shape mismatch')
        val = torch.from_numpy(vx), torch.from_numpy(vy)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    weights = torch.tensor(len(yy) / (len(counts) * counts), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    history = []
    val_history, best_state, best_epoch, bad = [], None, 0, 0
    best = float('inf')
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite CNN loss')
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if val is not None:
            model.eval()
            with torch.no_grad():
                value = float(loss_fn(model(val[0]), val[1]))
            if not np.isfinite(value):
                raise ValueError('Non-finite validation loss')
            val_history.append(value)
            if value < best - min_delta:
                best, best_epoch, bad = value, len(history), 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.training_config = dict(epochs=epochs, lr=lr, seed=seed, weight_decay=weight_decay,
                                 patience=patience, min_delta=min_delta, class_weights=weights.tolist(),
                                 device='cpu', train_sessions=sorted(set(train_sessions or [])),
                                 validation_sessions=sorted(set(validation_sessions or [])))
    model.training_diagnostics = {'validation_loss': val_history, 'best_epoch': best_epoch,
                                  'epochs_run': len(history), 'restored_best': best_state is not None}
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
    (folder/'cnn.json').write_text(json.dumps(dict(
        meta, architecture=ARCHITECTURE, normalization=NORMALIZATION,
        model_config=model.cnn_config, training_config=getattr(model, 'training_config', {}),
        training_diagnostics=getattr(model, 'training_diagnostics', {})), indent=2) + '\n')


def load_bundle(folder, research_only=False):
    folder = Path(folder)
    meta = json.loads((folder/'cnn.json').read_text())
    if meta.get('architecture') != ARCHITECTURE or meta.get('normalization') != NORMALIZATION:
        raise ValueError('CNN architecture mismatch')
    classes = meta.get('classes', [])
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError('Invalid CNN classes')
    config = meta.get('training_config', {})
    if not research_only and (meta.get('trained_on') != 'operator_labeled_csi'
            or not meta.get('cohort') or not meta.get('split_sha256')
            or not meta.get('train_intervals') or not config.get('train_sessions')
            or not config.get('validation_sessions')
            or set(config['train_sessions']) & set(config['validation_sessions'])
            or not meta.get('training_diagnostics', {}).get('restored_best')):
        raise ValueError('CNN bundle lacks real training provenance; refusing to present it as trained')
    if not research_only:
        from csi_dataset import validate_intervals
        from csi_evaluation import validate_source_separation
        fit, validation = meta['train_intervals'], meta.get('validation_intervals', [])
        frozen = set(meta.get('frozen_test_sessions', []))
        if (not frozen or not validation or meta.get('window_s') not in (2., 4., 8., 12.)
                or frozen & set(config['train_sessions'] + config['validation_sessions'])
                or {r['session_id'] for r in fit} != set(config['train_sessions'])
                or {r['session_id'] for r in validation} != set(config['validation_sessions'])):
            raise ValueError('CNN source/session/frozen-split provenance incomplete')
        validate_intervals(fit + validation)
        validate_source_separation(fit, validation)
    model = build_model(len(classes), **meta['model_config'])
    torch = _torch()
    model.load_state_dict(torch.load(folder/'cnn.pt', weights_only=True, map_location='cpu'))
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Non-finite CNN weights')
    model.training_config = copy.deepcopy(meta['training_config'])
    model.training_diagnostics = copy.deepcopy(meta['training_diagnostics'])
    model.eval()
    return model, meta
