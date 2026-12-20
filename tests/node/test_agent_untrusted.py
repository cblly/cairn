"""The agent must refuse a malicious coordinator."""

import threading

import numpy as np
import pytest

from cairn.ml import training as mltrain
from cairn.node.agent import NODE_LEDGER_KEY, DPLimits, NodeAgent, NodeLimits
from cairn.node.errors import FatalNodeError, SecurityViolation
from cairn.privacy.accountant import PrivacyLedger
from cairn.protocol import EncryptedShare, Task

from .fakes import (FakeChain, FakeCoordinator, compute_spec, compute_task, make_data, new_account,
                    private_spec)


def agent_for(fake, spec=None, **kw):
    spec = spec or fake.spec
    kw.setdefault("chain", FakeChain(spec))
    return NodeAgent("http://fake", new_account(), 1, client=fake.client(), join_interval=0, **kw)


def run(agent):
    return agent.run(threading.Event())


@pytest.fixture
def count_training(monkeypatch):
    calls = []
    real = mltrain.train_compute
    monkeypatch.setattr(mltrain, "train_compute", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    return calls


def test_honest_compute_round_trains_once(count_training):
    fake = FakeCoordinator(compute_spec(), tasks=[compute_task()])
    agent = agent_for(fake)
    assert run(agent) == "job_done"
    assert len(count_training) == 1
    assert fake.posts["/v1/rounds/r1/compute"] == 1
    assert agent.stats.rounds_trained == 1


def test_wrong_coordinator_address():
    fake = FakeCoordinator(compute_spec(), info_address="0x" + "ee" * 20)
    agent = agent_for(fake)
    with pytest.raises(SecurityViolation, match="expected"):
        run(agent)
    assert not [r for r in fake.log if r[1] != "/v1/info"]  # nothing signed or sent


def test_explicit_pin_beats_chain_and_info():
    fake = FakeCoordinator(compute_spec(), info_address="0x" + "ee" * 20)
    agent = agent_for(fake, expected_coordinator="0x" + "ee" * 20, chain=FakeChain(fake.spec))
    with pytest.raises(SecurityViolation, match="on-chain coordinator"):
        run(agent)  # info matches the pin, but the on-chain job names a different coordinator


def test_spec_hash_not_matching_chain():
    fake = FakeCoordinator(compute_spec())
    chain = FakeChain(fake.spec)
    chain.spec_hash_override = "0x" + "12" * 32
    with pytest.raises(SecurityViolation, match="on-chain commitment"):
        run(agent_for(fake, chain=chain))


def test_spec_changed_after_verification(count_training):
    spec = compute_spec()
    changed = spec.model_copy(update={"reward_per_round": 1})
    fake = FakeCoordinator(spec, tasks=[compute_task("r1"), compute_task("r2")], spec_after_first_task=changed)
    agent = agent_for(fake)
    with pytest.raises(SecurityViolation, match="changed the job spec"):
        run(agent)
    assert not count_training


def test_unverifiable_spec_refused_without_chain():
    fake = FakeCoordinator(compute_spec())
    agent = NodeAgent("http://fake", new_account(), 1, client=fake.client())
    with pytest.raises(FatalNodeError, match="spec hash"):
        run(agent)


def test_oversize_model_architecture_refused():
    big = compute_spec().model_copy(update={"model": compute_spec().model.model_copy(
        update={"arch": "mlp", "input_shape": [3000], "hidden": [4096, 4096], "num_classes": 10})})
    fake = FakeCoordinator.__new__(FakeCoordinator)  # skip allocating the model in __post_init__
    fake.__init__(big, model=b"")
    agent = agent_for(fake, limits=NodeLimits(max_params=100_000))
    with pytest.raises(SecurityViolation, match="parameters"):
        run(agent)
    assert not any("/model" in p for _, p in fake.log)


def test_oversize_model_download_refused(count_training):
    spec = compute_spec()
    fake = FakeCoordinator(spec, tasks=[compute_task()], model=b"\0" * 4000)
    agent = agent_for(fake)
    run(agent)
    assert not count_training
    assert agent.stats.rounds_refused == 1 and agent.stats.rounds_trained == 0


def test_nonfinite_model_refused(count_training):
    spec = compute_spec()
    from cairn.ml.models import num_params
    bad = np.full(num_params(spec.model), np.nan, dtype="<f4").tobytes()
    fake = FakeCoordinator(spec, tasks=[compute_task()], model=bad)
    agent = agent_for(fake)
    run(agent)
    assert not count_training and agent.stats.rounds_refused == 1


def test_bad_shard_hash(count_training):
    spec = compute_spec()
    fake = FakeCoordinator(spec, tasks=[compute_task()], shard=b"not the committed shard")
    agent = agent_for(fake)
    run(agent)
    assert not count_training
    assert "/v1/rounds/r1/compute" not in fake.posts
    assert agent.stats.rounds_refused == 1


def test_shard_index_out_of_range(count_training):
    fake = FakeCoordinator(compute_spec(), tasks=[compute_task(shard_index=5)])
    agent = agent_for(fake)
    run(agent)
    assert not count_training and agent.stats.rounds_refused == 1


def test_repeated_round_trains_once(count_training):
    tasks = [compute_task("same"), compute_task("same"), compute_task("same", model_version=3)]
    fake = FakeCoordinator(compute_spec(), tasks=tasks)
    agent = agent_for(fake)
    run(agent)
    assert len(count_training) == 1
    assert fake.posts["/v1/rounds/same/compute"] == 1


def test_task_for_other_job_refused():
    fake = FakeCoordinator(compute_spec(), tasks=[compute_task(job_id=2)])
    with pytest.raises(SecurityViolation, match="job 2"):
        run(agent_for(fake))


def test_weak_dp_refused(tmp_path):
    fake = FakeCoordinator(private_spec(noise=0.35))
    ledger = PrivacyLedger(tmp_path / "l.json", max_epsilon=10, delta=1e-5)
    agent = agent_for(fake, dataset=make_data(), ledger=ledger, dp_limits=DPLimits(min_noise_multiplier=0.8))
    with pytest.raises(SecurityViolation, match="noise multiplier"):
        run(agent)


def test_weak_delta_and_sample_rate_refused(tmp_path):
    ledger = PrivacyLedger(tmp_path / "l.json", max_epsilon=10, delta=1e-6)
    f1 = FakeCoordinator(private_spec(delta=1e-5))
    with pytest.raises(SecurityViolation, match="delta"):
        run(agent_for(f1, dataset=make_data(), ledger=ledger))
    f2 = FakeCoordinator(private_spec(sample_rate=0.9))
    with pytest.raises(SecurityViolation, match="sample rate"):
        run(agent_for(f2, dataset=make_data(), ledger=PrivacyLedger(tmp_path / "m.json", 10, 1e-5)))


def test_private_job_needs_ledger_and_data(tmp_path):
    fake = FakeCoordinator(private_spec())
    with pytest.raises(FatalNodeError, match="dataset"):
        run(agent_for(fake))
    with pytest.raises(FatalNodeError, match="ledger"):
        run(agent_for(FakeCoordinator(private_spec()), dataset=make_data()))


def test_budget_charged_before_training_and_stops(tmp_path, monkeypatch):
    spec = private_spec(noise=0.6, sample_rate=0.5)
    fake = FakeCoordinator(spec)
    ledger = PrivacyLedger(tmp_path / "l.json", max_epsilon=0.01, delta=1e-5)  # far too small
    agent = agent_for(fake, dataset=make_data(), ledger=ledger)
    agent.startup()
    trained = []
    monkeypatch.setattr(mltrain, "train_private", lambda *a, **k: trained.append(1))

    class StubSecAgg:  # reaching _do_masked needs a completed shares phase
        pass

    agent._secagg["r9"] = (StubSecAgg(), None)
    peers = ["0x" + f"{i:02x}" * 20 for i in (1, 2)]
    task = Task(kind="masked", job_id=1, round_id="r9", model_version=0,
                incoming_shares=[EncryptedShare(sender=p, recipient=agent.address, ciphertext="AA==") for p in peers])
    fut = agent._pool.submit(agent._do_masked, task)
    agent._inflight["r9"] = fut
    fut.exception()
    agent._reap()
    assert agent.stop_reason == "budget_exhausted"
    assert not trained and agent.stats.rounds_trained == 0
    assert ledger.spent(NODE_LEDGER_KEY) == 0.0  # a refused charge changes nothing
    agent._pool.shutdown()


def test_small_mask_set_refused_without_spending(tmp_path, monkeypatch):
    spec = private_spec()
    ledger = PrivacyLedger(tmp_path / "l.json", max_epsilon=50, delta=1e-5)
    agent = agent_for(FakeCoordinator(spec), dataset=make_data(), ledger=ledger)
    agent.startup()
    agent._secagg["r1"] = (object(), None)
    peer = "0x" + "01" * 20
    task = Task(kind="masked", job_id=1, round_id="r1", model_version=0,
                incoming_shares=[EncryptedShare(sender=peer, recipient=agent.address, ciphertext="AA==")])
    with pytest.raises(SecurityViolation, match="mask set"):
        agent._do_masked(task)
    assert ledger.spent(NODE_LEDGER_KEY) == 0.0
    agent._pool.shutdown()


def test_retry_after_is_clamped_and_backoff_on_errors():
    fake = FakeCoordinator(compute_spec())
    n = {"c": 0}
    orig = fake.handler

    def flaky(req):
        if req.url.path == "/v1/tasks/next" and n["c"] < 2:
            n["c"] += 1
            import httpx
            return httpx.Response(500, json={"detail": "boom"})
        return orig(req)

    import httpx
    from cairn.node.client import CoordinatorClient
    agent = NodeAgent("http://fake", new_account(), 1, chain=FakeChain(fake.spec), join_interval=0,
                      client=CoordinatorClient("http://fake", transport=httpx.MockTransport(flaky)))
    ev = threading.Event()
    import time
    t = time.time()
    assert agent.run(ev) == "job_done"
    assert agent.stats.errors == 2 and time.time() - t >= 1.5  # exponential backoff happened


def test_ctrl_c_stops_polling():
    fake = FakeCoordinator(compute_spec(), tasks=[Task(kind="wait", retry_after=0.05)] * 1000)
    agent = agent_for(fake)
    ev = threading.Event()
    out = []
    th = threading.Thread(target=lambda: out.append(agent.run(ev)))
    th.start()
    import time
    time.sleep(0.5)
    ev.set()
    th.join(5)
    assert not th.is_alive() and out == ["stopped"]
    assert any(p.endswith("/join") for _, p in fake.log)  # heartbeat while waiting


def test_budget_is_per_node_not_per_dataset(tmp_path):
    ledger = PrivacyLedger(tmp_path / "l.json", max_epsilon=50, delta=1e-5)
    a1 = agent_for(FakeCoordinator(private_spec()), dataset=make_data(), ledger=ledger)
    ledger.charge(NODE_LEDGER_KEY, 0.2, 1.0, 50)
    spent = ledger.spent(NODE_LEDGER_KEY)
    assert spent > 0
    ds = make_data()
    x = ds.x.copy()
    x[0, 0] += 1.0  # change one row
    from cairn.ml.data import Dataset
    a2 = agent_for(FakeCoordinator(private_spec()), dataset=Dataset(x=x, y=ds.y), ledger=ledger)
    a1.startup(); a2.startup()
    assert ledger.spent(NODE_LEDGER_KEY) == spent  # nothing reset
    a1._pool.shutdown(); a2._pool.shutdown()


def test_compute_uses_the_chosen_device(monkeypatch):
    seen = []
    real = mltrain.train_compute

    def spy(spec, params, data, train, seed, device, **k):
        seen.append(device)
        return real(spec, params, data, train, seed, "cpu", **k)

    monkeypatch.setattr(mltrain, "train_compute", spy)
    run(agent_for(FakeCoordinator(compute_spec(), tasks=[compute_task("a")]), device="cuda"))
    assert seen == ["cuda"]


def test_a_coordinator_that_gives_no_valid_receipt_gets_no_more_work(count_training):
    fake = FakeCoordinator(compute_spec(), tasks=[compute_task("a"), compute_task("b"), compute_task("c")], receipt_key=b"\x09" * 32)
    agent = agent_for(fake)
    assert "without a valid receipt" in run(agent)
    assert len(count_training) <= 2 and not agent.receipts


def test_receipts_survive_a_restart(tmp_path):
    path = tmp_path / "r.json"
    agent = agent_for(FakeCoordinator(compute_spec(), tasks=[compute_task("a")]), receipts_path=path)
    run(agent)
    assert agent_for(FakeCoordinator(compute_spec()), receipts_path=path).receipts == agent.receipts != {}


def test_next_phase_waits_for_our_own_upload_to_return():
    """The last upload starts the next phase, so its task can arrive before the upload's own reply."""
    import concurrent.futures

    agent = agent_for(FakeCoordinator(compute_spec()))
    agent.startup()
    agent._inflight["r1"] = concurrent.futures.Future()
    shown = []
    agent._do_reveal = shown.append
    task = Task(kind="reveal", job_id=1, round_id="r1", segments=[0])
    agent._handle(task)
    assert not shown and ("r1", "reveal") not in agent._seen
    agent._inflight["r1"].set_result(None)
    agent._handle(task)
    agent._pool.shutdown(wait=True)
    assert len(shown) == 1
