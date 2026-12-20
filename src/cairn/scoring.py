"""What a private round reveals about who trained: the input to `cairn.lazy`.

Used by the coordinator and recomputed by witnesses. It only combines group means, which already
carry their own privacy noise, with the public model and the sponsor's validation data, so it costs
no further privacy.
"""

from __future__ import annotations

import base64

import numpy as np
import torch

from cairn.lazy import COPIES, MAX_CLASSES, RoundSignal
from cairn.ml.data import Dataset
from cairn.ml.models import FlatModel
from cairn.protocol import GroupResult, JobSpec, Signal

RECORDS_PER_CLASS = 512


def class_gradients(
    spec: JobSpec, params: np.ndarray, data: Dataset, base: np.ndarray | None = None, device: str = "cpu"
) -> np.ndarray:
    """One row per class of validation records: the gradient of its mean loss at `params`."""
    kind = np.zeros(len(data), np.int64) if spec.model.objective == "lm" else data.y % MAX_CLASSES
    fm = FlatModel(spec.model, torch.float32, device, base)
    step = 16 if spec.model.arch == "transformer" else 512
    rows = []
    for c in np.unique(kind):
        ix = np.flatnonzero(kind == c)[:RECORDS_PER_CLASS]
        total = torch.zeros(fm.n, device=device)
        for i in range(0, len(ix), step):
            flat = torch.from_numpy(params.copy()).to(device).requires_grad_(True)
            x = torch.from_numpy(data.x[ix[i : i + step]]).to(device)
            y = torch.from_numpy(data.y[ix[i : i + step]]).to(device)
            (g,) = torch.autograd.grad(fm.losses(flat, x, y)[0].sum(), flat)
            total += g
        rows.append((total / len(ix)).cpu().numpy())
    return np.stack(rows).astype(np.float64)


def round_signal(gradients: np.ndarray, deltas: list[np.ndarray], past: list[np.ndarray]) -> Signal | None:
    """`past` holds the public model updates of earlier rounds, latest first. None if one group says it all."""
    if len(deltas) < 2:
        return None
    size = gradients.shape[1]
    copies = np.zeros((COPIES, size))
    for i, u in enumerate(past[:COPIES]):
        copies[i] = -u.astype(np.float64)
    ways = np.concatenate([gradients, copies])
    groups = np.stack([d.astype(np.float64) for d in deltas])
    parts = [ways @ ways.T, -(groups @ ways.T), np.linalg.norm(groups, axis=1)]
    flat = np.concatenate([p.ravel() for p in parts]).astype("<f4")
    if not np.isfinite(flat).all():
        return None
    return Signal(classes=len(gradients), size=size, data=base64.b64encode(flat.tobytes()).decode())


def unpack(signal: Signal, groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = signal.classes + COPIES
    flat = np.frombuffer(base64.b64decode(signal.data, validate=True), "<f4").astype(np.float64)
    if flat.size != k * k + groups * k + groups or not np.isfinite(flat).all():
        raise ValueError("round signal has the wrong size")
    return flat[: k * k].reshape(k, k), flat[k * k : k * k + groups * k].reshape(groups, k), flat[k * k + groups * k :]


def read_signal(signal: Signal | None, groups: list[GroupResult]) -> RoundSignal | None:
    """For the ledger. `groups` are the round's results; the signal covers the accepted ones in order."""
    if signal is None:
        return None
    members = [tuple(g.survivors) for g in groups if g.accepted]
    gram, dots, norms = unpack(signal, len(members))
    return RoundSignal(members, signal.classes, gram, dots, norms, signal.size)


def same_signal(a: Signal | None, b: Signal | None, groups: int) -> bool:
    """Equal up to what different hardware may round differently."""
    if a is None or b is None:
        return a is b
    if (a.classes, a.size) != (b.classes, b.size):
        return False
    for x, y in zip(unpack(a, groups), unpack(b, groups), strict=True):
        if np.abs(x - y).max(initial=0.0) > 1e-3 * max(np.abs(y).max(initial=0.0), 1e-12):
            return False
    return True
