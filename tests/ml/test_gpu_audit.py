"""Honest GPU work must survive a CPU audit; partial work must not. Needs the CUDA build of PyTorch."""

import numpy as np
import pytest
import torch

from cairn import audit
from cairn.ml.data import Dataset
from cairn.ml.models import init_params
from cairn.ml.training import ComputeRun, train_compute, train_private
from cairn.protocol import DPConfig, JobSpec, ModelSpec, TrainConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")

MODELS = {
    "mlp": ModelSpec(arch="mlp", input_shape=[32], num_classes=5, hidden=[128, 64]),
    "cnn": ModelSpec(arch="cnn", input_shape=[1, 16, 16], num_classes=5, hidden=[32]),
    "transformer": ModelSpec(arch="transformer", input_shape=[32], num_classes=2, objective="lm", vocab_size=200,
                             d_model=64, n_layers=2, n_heads=4),
}


def data(spec, n=256):
    rng = np.random.default_rng(0)
    if spec.arch == "transformer":
        x = (rng.integers(0, 200, (n, 1)) + 3 * np.arange(32)) % 200
        return Dataset(x.astype(np.float32), np.zeros(n, np.int64))
    y = rng.integers(0, 5, n)
    x = rng.normal(size=(n, *spec.input_shape)) + y.reshape(-1, *[1] * len(spec.input_shape)) * 0.3
    return Dataset(x.astype(np.float32), y.astype(np.int64))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("steps", [20, 300])
def test_gpu_work_passes_and_skipped_work_is_caught(name, steps):
    spec = MODELS[name]
    job = JobSpec(name="t", mode="compute", model=spec, rounds=1, reward_per_round=1, min_nodes=1, max_nodes=1,
                  train=TrainConfig(learning_rate=0.1, local_steps=steps, batch_size=32),
                  validation_sha256="0" * 64, shard_sha256s=["0" * 64])
    d, p = data(spec), init_params(spec, 0)
    kept = [np.zeros_like(p)]
    gpu = train_compute(spec, p, d, job.train, 5, "cuda", keep=kept.append)
    for device in ("cpu", "cuda"):
        a = audit.Auditor(job, p, d, 5, device=device)
        for i in range(0, a.count, max(1, a.count // 4)):
            assert a.segment(i, kept[i], kept[i + 1]).kind == "pass"
        last = a.count - 1
        run = ComputeRun(spec, p, d, job.train, 5, "cuda")
        first, end = run.bounds[last]
        run.bounds[last] = (first, first + (end - first) * 4 // 5)  # a fifth of one segment left out
        assert a.segment(last, kept[last], run.segment(last, kept[last])).kind != "pass"
        assert a.segment(last, kept[last], kept[last]).kind in ("slash", "reject")
    assert audit.Auditor(job, p, d, 5).whole(np.zeros_like(gpu)).kind in ("slash", "reject")


def test_private_training_runs_on_the_gpu():
    spec = MODELS["transformer"]
    out = train_private(spec, init_params(spec, 0), data(spec), TrainConfig(learning_rate=0.1, local_steps=3, batch_size=1, sample_rate=0.2),
                        DPConfig(noise_multiplier=1, clip_norm=1, delta=1e-5), "cuda")
    assert np.isfinite(out).all() and np.any(out)
