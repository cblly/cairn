"""Training loops: record-level DP-SGD (`train_private`), audited replay (`train_compute`)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from cairn.ml.data import Dataset, check_tokens
from cairn.ml.models import FlatModel, check_params
from cairn.protocol import DPConfig, ModelSpec, TrainConfig

_CHUNK_BYTES = 192 * 1024 * 1024  # budget for the (chunk, n_params) per-record gradient matrix
_MAX_CHUNK = 2048


class SecureRandom:
    """Randomness straight from the operating system's CSPRNG (os.urandom).

    There is deliberately no way to seed this. Sampling and noise in DP-SGD must be
    unpredictable to everyone, including the coordinator that configures the job.
    """

    _BLOCK = 1 << 22  # doubles per urandom call

    def uniform(self, n: int) -> np.ndarray:
        """n doubles in [0, 1) with 53 random bits each."""
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, self._BLOCK):
            m = min(self._BLOCK, n - start)
            bits = np.frombuffer(os.urandom(8 * m), dtype=np.uint64) >> np.uint64(11)
            out[start : start + m] = bits.astype(np.float64) * (1.0 / (1 << 53))
        return out

    def normal(self, n: int) -> np.ndarray:
        """n standard normal doubles (Box-Muller on CSPRNG uniforms)."""
        m = (n + 1) // 2
        u1 = 1.0 - self.uniform(m)  # (0, 1]
        u2 = self.uniform(m)
        r = np.sqrt(-2.0 * np.log(u1))
        ang = 2.0 * math.pi * u2
        return np.concatenate([r * np.cos(ang), r * np.sin(ang)])[:n]


def _check_data(spec: ModelSpec, data: Dataset) -> None:
    if len(data) < 1:
        raise ValueError("empty dataset")
    if tuple(data.x.shape[1:]) != tuple(spec.input_shape):
        raise ValueError(f"data has shape {data.x.shape[1:]}, model expects {spec.input_shape}")
    if spec.arch == "transformer":
        check_tokens(spec, data.x)
    if int(data.y.min()) < 0 or int(data.y.max()) >= spec.num_classes:
        raise ValueError("labels outside [0, num_classes)")


def _check_finite_params(params: np.ndarray) -> None:
    if not np.isfinite(params).all():
        raise ValueError("parameters contain NaN or infinity")


def train_private(
    spec: ModelSpec,
    params: np.ndarray,
    data: Dataset,
    train: TrainConfig,
    dp: DPConfig,
    device: str = "cpu",
    *,
    base: np.ndarray | None = None,
    _rng: SecureRandom | None = None,
) -> np.ndarray:
    """Record-level DP-SGD. Returns the parameter delta (float32).

    Each of `train.local_steps` steps: Poisson-sample records at `train.sample_rate`, clip each
    record's gradient to L2 `dp.clip_norm`, add N(0, (noise_multiplier*clip_norm)^2) to the SUM
    of clipped gradients, divide by the EXPECTED batch size sample_rate*n and step. An empty
    sample still adds noise and steps. `_rng` exists only so tests can count calls; the default
    and only production source is the OS CSPRNG.
    """
    params = check_params(spec, params)
    _check_finite_params(params)
    _check_data(spec, data)
    rng = _rng if _rng is not None else SecureRandom()
    n = len(data)
    q = float(train.sample_rate)
    expected_batch = q * n
    sigma = float(dp.noise_multiplier) * float(dp.clip_norm)
    clip = float(dp.clip_norm)
    lr = float(train.learning_rate)

    fm = FlatModel(spec, torch.float32, device, base)
    flat = torch.from_numpy(params.copy()).to(device)
    d = fm.n
    x_all = torch.from_numpy(data.x).to(device)
    y_all = torch.from_numpy(data.y).to(device)

    def loss_one(p: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return fm.losses(p, x.unsqueeze(0), y.unsqueeze(0))[0].squeeze(0)

    per_record_grads = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0))
    chunk = max(1, min(_MAX_CHUNK, _CHUNK_BYTES // (4 * d)))
    if spec.arch == "transformer":
        chunk = min(chunk, 64)  # activations, not gradients, are what fills memory here

    for _ in range(train.local_steps):
        keep = np.flatnonzero(rng.uniform(n) < q)
        gsum = torch.zeros(d, dtype=torch.float32, device=device)
        for start in range(0, keep.shape[0], chunk):
            sel = torch.from_numpy(keep[start : start + chunk]).to(device)
            g = per_record_grads(flat, x_all[sel], y_all[sel])  # (b, d)
            norms = torch.linalg.vector_norm(g, dim=1)
            finite = torch.isfinite(norms)
            g = torch.where(finite.unsqueeze(1), g, torch.zeros_like(g))
            scale = torch.where(
                finite, torch.clamp(clip / (norms + 1e-12), max=1.0), torch.zeros_like(norms)
            )
            gsum += (g * scale.unsqueeze(1)).sum(dim=0)
        noise = torch.from_numpy(rng.normal(d) * sigma).to(device=device, dtype=torch.float32)
        flat = flat - lr * (gsum + noise) / expected_batch
    delta = (flat.detach().cpu() - torch.from_numpy(params)).numpy()
    return delta.astype(np.float32, copy=False)


SEGMENT_STEPS = 25
MAX_SEGMENTS = 256


def segment_bounds(local_steps: int) -> list[tuple[int, int]]:
    """Compute training is cut into short segments, so that an auditor can replay a few of them."""
    size = max(SEGMENT_STEPS, -(-local_steps // MAX_SEGMENTS))
    return [(i, min(i + size, local_steps)) for i in range(0, local_steps, size)]


def _batches(n: int, bs: int, seed: int) -> Iterator[np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    while True:
        order = rng.permutation(n)
        for pos in range(0, n - bs + 1, bs):
            yield order[pos : pos + bs]


class ComputeRun:
    """Deterministic minibatch SGD for audited work.

    Every segment starts from a float32 checkpoint (the change so far from the round's starting
    model), so its result depends only on that checkpoint and the segment number. On CPU the
    arithmetic is float64; other devices use float32, as does the CPU with `single=True`.
    """

    def __init__(
        self, spec: ModelSpec, params: np.ndarray, data: Dataset, train: TrainConfig, seed: int, device: str = "cpu",
        *, base: np.ndarray | None = None, single: bool = False,
    ) -> None:
        self.params = check_params(spec, params)
        _check_finite_params(self.params)
        _check_data(spec, data)
        if int(seed) < 0:
            raise ValueError("seed must be non-negative")
        self.dtype = torch.float64 if device == "cpu" and not single else torch.float32
        self.fm = FlatModel(spec, self.dtype, device, base)
        self.device, self.train, self.seed = device, train, int(seed)
        self.x = torch.from_numpy(data.x).to(device=device, dtype=self.dtype)
        self.y = torch.from_numpy(data.y).to(device)
        self.n = len(data)
        self.bs = min(int(train.batch_size), self.n)
        self.bounds = segment_bounds(train.local_steps)

    def segment(self, index: int, delta: np.ndarray) -> np.ndarray:
        """The checkpoint after segment `index`, given the one before it."""
        first, last = self.bounds[index]
        if delta.shape != self.params.shape or delta.dtype != np.float32:
            raise ValueError("checkpoint has the wrong shape or type")
        start = self.params.astype(np.float64) + delta.astype(np.float64)
        flat = torch.from_numpy(start).to(device=self.device, dtype=self.dtype).requires_grad_(True)
        lr = float(self.train.learning_rate)
        for batch in islice(_batches(self.n, self.bs, self.seed), first, last):
            sel = torch.from_numpy(batch).to(self.device)
            loss = self.fm.losses(flat, self.x[sel], self.y[sel])[0].mean()
            (grad,) = torch.autograd.grad(loss, flat)
            with torch.no_grad():
                flat -= lr * grad
        return (flat.detach().cpu().to(torch.float64).numpy() - self.params.astype(np.float64)).astype(np.float32)

    def run(self, keep: Callable[[np.ndarray], None] | None = None) -> np.ndarray:
        delta = np.zeros_like(self.params)
        for i in range(len(self.bounds)):
            delta = self.segment(i, delta)
            if keep is not None:
                keep(delta)
        return delta


def train_compute(
    spec: ModelSpec,
    params: np.ndarray,
    data: Dataset,
    train: TrainConfig,
    seed: int,
    device: str = "cpu",
    *,
    base: np.ndarray | None = None,
    single: bool = False,
    keep: Callable[[np.ndarray], None] | None = None,
) -> np.ndarray:
    """All segments of a compute task. Returns the float32 delta; `keep` receives each checkpoint."""
    return ComputeRun(spec, params, data, train, seed, device, base=base, single=single).run(keep)


@dataclass
class EvalResult:
    loss: float
    accuracy: float


def evaluate(
    spec: ModelSpec, params: np.ndarray, data: Dataset, *, base: np.ndarray | None = None, device: str = "cpu"
) -> EvalResult:
    params = check_params(spec, params)
    _check_data(spec, data)
    fm = FlatModel(spec, torch.float32, device, base)
    flat = torch.from_numpy(params.copy()).to(device)
    total_loss = 0.0
    correct = 0.0
    step = 32 if spec.arch == "transformer" else 4096
    n = len(data)
    with torch.no_grad():
        for start in range(0, n, step):
            x = torch.from_numpy(data.x[start : start + step]).to(device)
            y = torch.from_numpy(data.y[start : start + step]).to(device)
            loss, acc = fm.losses(flat, x, y)
            total_loss += float(loss.sum())
            correct += float(acc.sum())
    return EvalResult(loss=total_loss / n, accuracy=correct / n)
