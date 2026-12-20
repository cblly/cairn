import math
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import stats

import cairn.ml.training as training
from cairn.ml.data import Dataset
from cairn.ml.models import FlatModel, build_model, init_params, num_params
from cairn.ml.training import SecureRandom, evaluate, train_compute, train_private
from cairn.protocol import DPConfig, ModelSpec, TrainConfig


def blobs(n=600, d=4, classes=2, seed=0, shift=2.5):
    centers = np.random.default_rng(99).normal(size=(classes, d)) * shift  # fixed task
    r = np.random.default_rng(seed)
    y = r.integers(0, classes, n)
    x = centers[y] + r.normal(size=(n, d))
    return Dataset(x.astype(np.float32), y.astype(np.int64))


class FixedRng:
    """Deterministic stand-in used only to isolate clipping from sampling and noise."""

    def __init__(self, sample_all: bool, noise: float = 0.0):
        self.sample_all, self.noise = sample_all, noise

    def uniform(self, n):
        return np.zeros(n) if self.sample_all else np.ones(n)

    def normal(self, d):
        return np.full(d, self.noise)


def dp(noise=1.0, clip=1.0):
    return DPConfig(noise_multiplier=noise, clip_norm=clip, delta=1e-5)


def tc(lr=0.1, steps=1, q=0.5, bs=16):
    return TrainConfig(learning_rate=lr, local_steps=steps, batch_size=bs, sample_rate=q)


@pytest.mark.parametrize(
    "spec",
    [
        ModelSpec(arch="logreg", input_shape=[5], num_classes=3),
        ModelSpec(arch="mlp", input_shape=[5], num_classes=3, hidden=[7, 4]),
        ModelSpec(arch="cnn", input_shape=[1, 8, 8], num_classes=3),
        ModelSpec(arch="cnn", input_shape=[8, 8], num_classes=3, hidden=[10]),
        ModelSpec(arch="cnn", input_shape=[3, 6, 6], num_classes=2),
    ],
)
def test_models_flat_params(spec):
    n = num_params(spec)
    p = init_params(spec, 5)
    assert p.dtype == np.float32 and p.shape == (n,) and np.isfinite(p).all()
    assert np.array_equal(p, init_params(spec, 5))
    assert not np.array_equal(p, init_params(spec, 6))
    assert not any("BatchNorm" in type(m).__name__ for m in build_model(spec).modules())
    shape = tuple(spec.input_shape)
    x = np.random.default_rng(0).normal(size=(4, *shape)).astype(np.float32)
    fm = FlatModel(spec)
    out = fm.logits(torch.from_numpy(p), torch.from_numpy(x))
    ref = build_model(spec)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(p), ref.parameters())
    assert torch.allclose(out, ref(torch.from_numpy(x)), atol=1e-6)
    assert out.shape == (4, spec.num_classes)


def test_param_count_values():
    assert num_params(ModelSpec(arch="logreg", input_shape=[5], num_classes=3)) == 5 * 3 + 3
    assert (
        num_params(ModelSpec(arch="mlp", input_shape=[5], num_classes=3, hidden=[7]))
        == 5 * 7 + 7 + 7 * 3 + 3
    )


def test_wrong_params_rejected():
    spec = ModelSpec(arch="logreg", input_shape=[4], num_classes=2)
    ds = blobs()
    p = init_params(spec, 0)
    for bad in (p[:-1], p.astype(np.float64), np.full_like(p, np.nan)):
        with pytest.raises(ValueError):
            train_private(spec, bad, ds, tc(), dp())
        with pytest.raises(ValueError):
            train_compute(spec, bad, ds, tc(), 1)


def test_data_spec_mismatch_rejected():
    spec = ModelSpec(arch="logreg", input_shape=[5], num_classes=2)
    with pytest.raises(ValueError):
        train_private(spec, init_params(spec, 0), blobs(), tc(), dp())
    spec2 = ModelSpec(arch="logreg", input_shape=[4], num_classes=2)
    ds = blobs(classes=3)
    with pytest.raises(ValueError):
        train_compute(spec2, init_params(spec2, 0), ds, tc(), 1)


def test_evaluate_matches_numpy():
    spec = ModelSpec(arch="logreg", input_shape=[4], num_classes=3)
    ds = blobs(n=50, classes=3)
    p = init_params(spec, 3)
    w = p[:12].reshape(3, 4)
    b = p[12:]
    z = ds.x @ w.T + b
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    ref_loss = float(-logp[np.arange(50), ds.y].mean())
    ref_acc = float((z.argmax(1) == ds.y).mean())
    r = evaluate(spec, p, ds)
    assert r.loss == pytest.approx(ref_loss, rel=1e-4)
    assert r.accuracy == pytest.approx(ref_acc)


# ------------------------------------------------------------------- DP behaviour


def test_noise_scale_measured_with_os_entropy():
    """With sampling probability ~0 every batch is empty; the delta is pure noise.

    delta = -lr * N(0, (sigma*C)^2) / (q*n), so z = -delta*q*n/lr must be N(0, (sigma*C)^2).
    This uses the real secure RNG path end to end.
    """
    spec = ModelSpec(arch="logreg", input_shape=[100], num_classes=50)  # 5050 params
    n, q, lr = 1000, 1e-9, 0.7
    ds = Dataset(np.zeros((n, 100), np.float32), np.zeros(n, np.int64))
    p = init_params(spec, 0)
    sigma, clip = 1.3, 2.0
    zs = []
    for _ in range(8):
        d = train_private(spec, p, ds, tc(lr=lr, steps=1, q=q), dp(sigma, clip))
        zs.append(-d.astype(np.float64) * q * n / lr)
    z = np.concatenate(zs)
    target = sigma * clip
    assert z.size == 8 * 5050
    assert abs(z.mean()) < 4 * target / math.sqrt(z.size)
    assert z.std() == pytest.approx(target, rel=0.02)
    assert stats.kstest(z / target, "norm").pvalue > 1e-5
    assert stats.kurtosis(z) == pytest.approx(0, abs=0.1)


def test_empty_batch_still_adds_noise_and_steps():
    spec = ModelSpec(arch="logreg", input_shape=[3], num_classes=2)
    ds = blobs(n=10, d=3)
    p = init_params(spec, 0)
    d = train_private(spec, p, ds, tc(lr=0.5, steps=1, q=0.5), dp(1.0, 1.0), _rng=FixedRng(False, 1.0))
    # no records sampled, noise forced to 1: delta = -lr * sigma*C * 1 / (q*n)
    assert np.allclose(d, -0.5 * 1.0 / (0.5 * 10), atol=1e-6)


def test_steps_accumulate():
    spec = ModelSpec(arch="logreg", input_shape=[3], num_classes=2)
    ds = blobs(n=10, d=3)
    p = init_params(spec, 0)
    d = train_private(spec, p, ds, tc(lr=0.5, steps=7, q=0.5), dp(1.0, 1.0), _rng=FixedRng(False, 1.0))
    assert np.allclose(d, -7 * 0.5 / 5, atol=1e-5)


def manual_clipped_sum(spec, p, ds, clip, idx):
    total = np.zeros_like(p, dtype=np.float64)
    for i in idx:
        flat = torch.from_numpy(p.copy()).requires_grad_(True)
        fm = FlatModel(spec)
        loss = F.cross_entropy(fm.logits(flat, torch.from_numpy(ds.x[i : i + 1])), torch.from_numpy(ds.y[i : i + 1]))
        (g,) = torch.autograd.grad(loss, flat)
        g = g.numpy().astype(np.float64)
        total += g * min(1.0, clip / (np.linalg.norm(g) + 1e-12))
    return total


@pytest.mark.parametrize("clip", [0.05, 1.0, 100.0])
def test_per_record_clipping_matches_reference(clip):
    spec = ModelSpec(arch="mlp", input_shape=[4], num_classes=3, hidden=[6])
    ds = blobs(n=12, d=4, classes=3)
    x = ds.x.copy()
    x[3] *= 500  # one outlier with an enormous gradient
    ds = Dataset(x, ds.y)
    p = init_params(spec, 2)
    q, lr = 1.0, 0.3
    d = train_private(spec, p, ds, tc(lr=lr, q=q), dp(1.0, clip), _rng=FixedRng(True, 0.0))
    ref = -lr * manual_clipped_sum(spec, p, ds, clip, range(12)) / (q * 12)
    assert np.allclose(d, ref, atol=2e-6, rtol=1e-4)
    # the bound that matters for sensitivity: norm of the summed update <= n * clip
    assert np.linalg.norm(d) * q * 12 / lr <= 12 * clip * (1 + 1e-5)


def test_single_record_influence_bounded_by_clip():
    spec = ModelSpec(arch="mlp", input_shape=[4], num_classes=3, hidden=[6])
    base = blobs(n=9, d=4, classes=3)
    p = init_params(spec, 2)
    clip, lr = 0.5, 1.0
    outs = []
    for scale in (1.0, 1e3, 1e6):
        x = np.vstack([base.x, 5 * scale * np.ones((1, 4), np.float32)])
        y = np.append(base.y, 1)
        outs.append(train_private(spec, p, Dataset(x, y), tc(lr=lr, q=1.0), dp(1.0, clip), _rng=FixedRng(True)))
    without = train_private(spec, p, Dataset(base.x, base.y), tc(lr=lr, q=1.0), dp(1.0, clip), _rng=FixedRng(True))
    # compare sums (undo the 1/n factor): adding any record moves the sum by at most `clip`
    for o in outs:
        moved = o * 10 / lr - without * 9 / lr
        assert np.linalg.norm(moved) <= clip * (1 + 1e-4)


def test_nonfinite_gradient_contributes_nothing():
    spec = ModelSpec(arch="logreg", input_shape=[3], num_classes=2)
    ds = blobs(n=5, d=3)
    x = ds.x.copy()
    x[0] = np.float32(3e38)  # overflows in the forward pass -> non-finite gradient
    p = init_params(spec, 0)
    d = train_private(spec, p, Dataset(x, ds.y), tc(q=1.0), dp(1.0, 1.0), _rng=FixedRng(True))
    assert np.isfinite(d).all()


def test_chunking_does_not_change_result(monkeypatch):
    spec = ModelSpec(arch="mlp", input_shape=[4], num_classes=3, hidden=[6])
    ds = blobs(n=40, d=4, classes=3)
    p = init_params(spec, 2)
    a = train_private(spec, p, ds, tc(q=1.0, steps=3), dp(), _rng=FixedRng(True, 0.5))
    monkeypatch.setattr(training, "_CHUNK_BYTES", 4 * num_params(spec) * 3)  # 3 records per chunk
    b = train_private(spec, p, ds, tc(q=1.0, steps=3), dp(), _rng=FixedRng(True, 0.5))
    assert np.allclose(a, b, atol=1e-6)


def test_entropy_comes_from_os_and_cannot_be_seeded(monkeypatch):
    spec = ModelSpec(arch="logreg", input_shape=[4], num_classes=2)
    ds = blobs(n=50)
    p = init_params(spec, 0)
    calls = []
    real = os.urandom

    def spy(n):
        calls.append(n)
        return real(n)

    monkeypatch.setattr(training.os, "urandom", spy)
    runs = []
    for _ in range(2):
        np.random.seed(1234)
        torch.manual_seed(1234)
        runs.append(train_private(spec, p, ds, tc(q=0.3, steps=3), dp()))
    assert calls, "os.urandom was never used"
    assert not np.array_equal(runs[0], runs[1])
    import inspect

    sig = inspect.signature(train_private)
    assert not any("seed" in name for name in sig.parameters)
    assert not any("seed" in name for name in inspect.signature(SecureRandom).parameters)


def test_secure_random_distributions():
    r = SecureRandom()
    u = r.uniform(200_000)
    assert u.min() >= 0 and u.max() < 1
    assert stats.kstest(u, "uniform").pvalue > 1e-5
    z = r.normal(200_001)
    assert z.shape == (200_001,)
    assert stats.kstest(z, "norm").pvalue > 1e-5


def test_poisson_sampling_rate():
    r = SecureRandom()
    n, q = 200_000, 0.03
    k = int((r.uniform(n) < q).sum())
    assert abs(k - q * n) < 5 * math.sqrt(n * q * (1 - q))


def test_private_training_learns_despite_noise():
    spec = ModelSpec(arch="mlp", input_shape=[4], num_classes=2, hidden=[16])
    ds = blobs(n=2000, d=4)
    test = blobs(n=500, d=4, seed=5)  # same task, fresh samples
    p = init_params(spec, 1)
    before = evaluate(spec, p, test)
    cfg, dpc = tc(lr=0.5, steps=60, q=0.1), dp(noise=0.8, clip=1.0)
    d = train_private(spec, p, ds, cfg, dpc)
    after = evaluate(spec, p + d, test)
    assert after.loss < before.loss * 0.6
    assert after.accuracy > 0.9


# -------------------------------------------------------------------- compute mode


def test_compute_deterministic_and_seed_sensitive():
    spec = ModelSpec(arch="mlp", input_shape=[4], num_classes=2, hidden=[8])
    ds = blobs(n=300)
    p = init_params(spec, 1)
    cfg = tc(lr=0.2, steps=25, bs=32)
    a = train_compute(spec, p, ds, cfg, 7)
    b = train_compute(spec, p, ds, cfg, 7)
    c = train_compute(spec, p, ds, cfg, 8)
    assert a.dtype == np.float32 and np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert evaluate(spec, p + a, ds).loss < evaluate(spec, p, ds).loss * 0.5


def test_compute_reproducible_across_thread_counts():
    spec = ModelSpec(arch="mlp", input_shape=[16], num_classes=3, hidden=[64, 32])
    ds = blobs(n=2000, d=16, classes=3)
    p = init_params(spec, 1)
    cfg = tc(lr=0.05, steps=30, bs=256)
    old = torch.get_num_threads()
    try:
        outs = []
        for t in (1, 2, 4):
            torch.set_num_threads(t)
            outs.append(train_compute(spec, p, ds, cfg, 11))
    finally:
        torch.set_num_threads(old)
    for o in outs[1:]:
        # audits tolerate relative L2 error 1e-2; we are many orders better
        rel = np.linalg.norm(o - outs[0]) / np.linalg.norm(outs[0])
        assert rel < 1e-6


def test_compute_cnn_learns():
    spec = ModelSpec(arch="cnn", input_shape=[1, 8, 8], num_classes=2)
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 200)
    x = r.normal(size=(200, 1, 8, 8)).astype(np.float32) * 0.3
    x[y == 1, :, :4, :] += 1.0  # class 1 has a bright top half
    ds = Dataset(x, y.astype(np.int64))
    p = init_params(spec, 3)
    d = train_compute(spec, p, ds, tc(lr=0.1, steps=80, bs=32), 5)
    assert evaluate(spec, p + d, ds).accuracy > 0.95


def test_compute_batch_larger_than_data():
    spec = ModelSpec(arch="logreg", input_shape=[4], num_classes=2)
    ds = blobs(n=10)
    d = train_compute(spec, init_params(spec, 0), ds, tc(steps=3, bs=1000), 1)
    assert np.isfinite(d).all() and d.shape == (num_params(spec),)
