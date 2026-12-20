import hashlib

import numpy as np
import pytest
import torch

from cairn import audit
from cairn.ml.data import DataError, Dataset, from_npz_bytes, to_npz_bytes
from cairn.ml.models import FlatModel, init_params, num_base_params, num_params
from cairn.ml.training import ComputeRun, evaluate, segment_bounds, train_compute, train_private
from cairn.protocol import DPConfig, JobSpec, ModelSpec, TrainConfig


def lm_spec(**kw):
    base = dict(arch="transformer", input_shape=[12], num_classes=2, objective="lm", vocab_size=20,
                d_model=32, n_layers=2, n_heads=4)
    return ModelSpec(**{**base, **kw})


def sequences(n, seed, vocab=20, t=12, step=1):
    """Each sequence counts up from a random start, so the next token is predictable."""
    start = np.random.default_rng(seed).integers(0, vocab, n)
    x = (start[:, None] + step * np.arange(t)[None]) % vocab
    return Dataset(x=x.astype(np.float32), y=np.zeros(n, np.int64))


def with_lora(rank=4, **kw):
    full = lm_spec(**kw)
    base = init_params(full, 3)
    return lm_spec(lora_rank=rank, base_sha256=hashlib.sha256(base.tobytes()).hexdigest(), **kw), full, base


def test_full_transformer_learns():
    spec = lm_spec()
    p = init_params(spec, 0)
    d = train_compute(spec, p, sequences(256, 1), TrainConfig(learning_rate=0.5, local_steps=150, batch_size=32), 1)
    assert evaluate(spec, p + d, sequences(64, 2)).accuracy > 0.95 > evaluate(spec, p, sequences(64, 2)).accuracy + 0.5


def test_lora_trains_only_adapters_and_starts_at_the_base_model():
    spec, full, base = with_lora()
    assert num_base_params(spec) == num_params(full) == base.size
    assert num_params(spec) < num_params(full) / 4
    p = init_params(spec, 0)
    x = torch.from_numpy(sequences(4, 5).x)
    a = FlatModel(spec, base=base).logits(torch.from_numpy(p), x)
    b = FlatModel(full).logits(torch.from_numpy(base), x)
    assert torch.allclose(a, b, atol=1e-5)
    with pytest.raises(ValueError, match="frozen base"):
        evaluate(spec, p, sequences(4, 2))
    with pytest.raises(ValueError, match="frozen base"):
        evaluate(spec, p, sequences(4, 2), base=base[:-1])


def test_lora_adapts_a_pretrained_model_to_a_new_task():
    cfg = TrainConfig(learning_rate=0.5, local_steps=150, batch_size=32)
    full = lm_spec()
    base = init_params(full, 0)
    base = base + train_compute(full, base, sequences(256, 1), cfg, 1)
    spec = lm_spec(lora_rank=8, base_sha256=hashlib.sha256(base.tobytes()).hexdigest())
    p = init_params(spec, 0)
    gentle = cfg.model_copy(update={"learning_rate": 0.15, "local_steps": 400})
    d = train_compute(spec, p, sequences(256, 1, step=2), gentle, 1, base=base)
    test = sequences(64, 2, step=2)
    before, after = evaluate(spec, p, test, base=base), evaluate(spec, p + d, test, base=base)
    assert before.accuracy < 0.1 and after.accuracy > 0.35 and after.loss < before.loss / 2


def test_record_gradients_are_clipped_for_transformers():
    """With no visible noise, one step on one sequence moves at most lr * clip / expected batch."""
    spec, _, base = with_lora()
    one = sequences(1, 1)
    d = train_private(spec, init_params(spec, 0), one,
                      TrainConfig(learning_rate=1.0, local_steps=1, batch_size=1, sample_rate=1.0),
                      DPConfig.model_construct(noise_multiplier=1e-9, clip_norm=0.01, delta=1e-5), base=base)
    assert np.linalg.norm(d) == pytest.approx(0.01, rel=1e-2)


def test_classifier_head_and_private_training():
    spec = lm_spec(objective="classify", num_classes=3)
    d = train_private(spec, init_params(spec, 0), sequences(32, 1),
                      TrainConfig(learning_rate=0.1, local_steps=2, batch_size=1, sample_rate=0.5),
                      DPConfig(noise_multiplier=1, clip_norm=1, delta=1e-5))
    assert d.shape == (num_params(spec),) and np.isfinite(d).all()


@pytest.mark.parametrize("bad", [20.0, -1.0, 0.5])
def test_token_ids_out_of_range_are_refused(bad):
    ds = sequences(4, 1)
    ds.x[1, 1] = bad
    with pytest.raises(DataError):
        from_npz_bytes(to_npz_bytes(ds), lm_spec())


@pytest.mark.parametrize("kw", [dict(n_heads=5), dict(vocab_size=0), dict(lora_rank=4), dict(input_shape=[2, 2]),
                                dict(hidden=[3]), dict(arch="mlp")])
def test_bad_specs(kw):
    with pytest.raises(ValueError):
        lm_spec(**kw)


def test_huge_spec_is_measured_without_allocating():
    assert num_params(lm_spec(vocab_size=1_000_000, d_model=4096, n_layers=96, n_heads=64)) > 10**10


def job(steps=40, lr=0.1):
    return JobSpec(name="t", mode="compute", model=lm_spec(), rounds=1, reward_per_round=1, min_nodes=1, max_nodes=1,
                   train=TrainConfig(learning_rate=lr, local_steps=steps, batch_size=16),
                   validation_sha256="0" * 64, shard_sha256s=["0" * 64])


def test_segments_replay_exactly_and_chain_into_the_whole():
    spec, shard = job(steps=60), sequences(128, 1)
    p, kept = init_params(spec.model, 0), []
    whole = train_compute(spec.model, p, shard, spec.train, 7, keep=kept.append)
    assert len(kept) == len(segment_bounds(60)) == 3 and np.array_equal(kept[-1], whole)
    run = ComputeRun(spec.model, p, shard, spec.train, 7)
    assert np.array_equal(run.segment(1, kept[0]), kept[1])
    assert segment_bounds(10_000)[-1][1] == 10_000 and len(segment_bounds(10_000)) <= 256


def test_segment_audit_catches_one_skipped_step():
    spec, shard = job(steps=75), sequences(128, 1)
    p, kept = init_params(spec.model, 0), [np.zeros(num_params(spec.model), np.float32)]
    train_compute(spec.model, p, shard, spec.train, 7, single=True, keep=kept.append)
    a = audit.Auditor(spec, p, shard, 7)
    assert all(a.segment(i, kept[i], kept[i + 1]).kind == "pass" for i in range(3))
    short = ComputeRun(spec.model, p, shard, spec.train, 7, single=True)
    short.bounds[1] = (25, 49)  # one step of 25 left out
    assert a.segment(1, kept[1], short.segment(1, kept[1])).kind == "reject"
    short.bounds[1] = (25, 30)
    assert a.segment(1, kept[1], short.segment(1, kept[1])).kind == "slash"
    assert a.segment(1, kept[1], kept[1]).kind == "slash"  # nothing done at all
    assert a.segment(1, kept[1], np.full_like(p, np.nan)).kind == "slash"
    assert a.segment(1, np.full_like(p, np.nan), kept[2]).kind == "reject"


def test_whole_replay_without_checkpoints():
    spec, shard = job(), sequences(128, 1)
    p = init_params(spec.model, 0)
    a = audit.Auditor(spec, p, shard, 7)
    assert a.whole(train_compute(spec.model, p, shard, spec.train, 7, single=True)).kind == "pass"
    assert a.whole(np.zeros_like(p)).kind == "slash"


def test_chaotic_job_never_slashes(monkeypatch):
    spec, shard = job(steps=2), sequences(64, 1)
    p = init_params(spec.model, 0)
    honest = train_compute(spec.model, p, shard, spec.train, 1)
    a = audit.Auditor(spec, p, shard, 1)
    real = a.single.segment
    monkeypatch.setattr(a.single, "segment", lambda i, d: (d + (real(i, d) - d) * 1.5).astype(np.float32))
    assert a.whole(honest * 1.4).kind == "unclear"
    assert a.whole(np.zeros_like(p)).kind == "reject"
