import random

import numpy as np
import pytest

from cairn import fairpay, lazy
from cairn.fairpay import Outcome, PayLedger, cheat_rates, replay, suspects
from cairn.protocol import Complaint, DPConfig, GroupResult, JobSpec, Receipt, RoundView
from cairn.scoring import round_signal, same_signal, unpack

A = ["0x" + f"{i:040x}" for i in range(1, 25)]
POOL = 1200


def spec(pct=40, mode="private", n=12):
    return JobSpec(name="t", mode=mode, model=dict(arch="logreg", input_shape=[2], num_classes=2),
                   train=dict(learning_rate=1, local_steps=1, batch_size=1),
                   dp=DPConfig(noise_multiplier=1, clip_norm=1, delta=1e-5) if mode == "private" else None,
                   rounds=100, reward_per_round=POOL, min_nodes=4, max_nodes=24, contribution_pct=pct,
                   validation_sha256="0" * 64, shard_sha256s=[] if mode == "private" else ["0" * 64] * n)


def rnd(i, groups, n, phase="done", signal=None):
    return RoundView(id=f"1-{i}", job_id=1, index=i, phase=phase, participants=n, deadline=None, groups=groups,
                     val_loss=None, val_accuracy=None, started_at=0, finished_at=1, signal=signal)


def group(i, members, fault="", survivors=None):
    return GroupResult(group_id=i, members=members, accepted=not fault, fault=fault,
                       survivors=members if survivors is None else survivors)


def simulate(bad, rounds, seed, n=12, size=4, freq=1.0):
    rng, history = random.Random(seed), []
    for i in range(rounds):
        order = A[:n]
        rng.shuffle(order)
        poison = {a for a in bad if rng.random() < freq}
        gs = [order[k : k + size] for k in range(0, n, size)]
        results = [group(g, m, "harm" if poison & set(m) else "") for g, m in enumerate(gs)]
        history.append(rnd(i, results, n, "done" if any(r.accepted for r in results) else "failed"))
    return history


@pytest.mark.parametrize("seed", range(10))
def test_honest_nodes_are_made_whole_and_the_cheater_gets_nothing(seed):
    led = replay(spec(), simulate(A[:1], 10, seed), True)
    slot = POOL // 12
    assert led.earned.get(A[0], 0) == 0 and led.suspects() == {A[0]}
    assert all(led.earned[a] >= 0.9 * slot * 10 for a in A[1:12])


def test_total_never_exceeds_the_pool_and_never_shrinks():
    for seed in range(20):
        led, before = PayLedger(spec()), {}
        for r in simulate(A[:3], 25, seed, freq=0.5):
            led.add(r)
            assert all(led.earned.get(a, 0) >= v for a, v in before.items())
            before = dict(led.earned)
            assert sum(led.earned.values()) + sum(led.held.values()) <= POOL * led.completed
        led.finish()
        assert sum(led.earned.values()) <= POOL * led.completed and not led.held
        with pytest.raises(ValueError):
            led.add(rnd(99, [], 12))


def test_settled_pay_does_not_depend_on_later_rounds():
    history = simulate(A[:2], 14, 5)
    ten = replay(spec(), history[:10], False).earned
    later = PayLedger(spec())
    for r in history:
        later.add(r)
        if later.completed == 10:
            assert later.earned == ten


def test_failed_rounds_pay_nothing_but_count_as_evidence():
    led = PayLedger(spec())
    led.add(rnd(0, [group(0, A[:4], "harm")], 4, "failed"))
    led.finish()
    assert not led.earned and len(led.outcomes) == 1


def test_dropouts_do_not_cost_the_others_their_base_pay():
    led = PayLedger(spec(pct=40))
    led.add(rnd(0, [group(0, A[:4], "dropout", survivors=A[1:4]), group(1, A[4:8])], 8))
    slot = POOL // 8
    assert A[0] not in led.earned and led.earned[A[1]] == slot - slot * 40 // 100


def test_round_crediting_too_many_nodes_is_refused():
    with pytest.raises(ValueError):
        PayLedger(spec()).add(rnd(0, [group(0, A[:4])], 3))


def test_compute_pay_is_immediate():
    led = PayLedger(spec(mode="compute"))
    led.add(rnd(0, [group(0, A[:1]), group(1, A[1:2], "harm"), group(2, A[2:3], "dropout", survivors=[]),
                    group(3, A[3:4])], 4))
    assert led.earned == {A[0]: POOL // 4, A[3]: POOL // 4} and not led.held


def lazy_history(lazy_rounds, rounds=20):
    """Nodes train on made-up class directions; A[0] sends only noise in `lazy_rounds`."""
    rng, g, history = random.Random(1), np.random.default_rng(1), []
    ways = g.normal(size=(3, 4000))
    mix = g.dirichlet(np.ones(3), size=12)
    for i in range(rounds):
        order = A[:12]
        rng.shuffle(order)
        gs = [order[k : k + 4] for k in range(0, 12, 4)]

        def update(a):
            k = A.index(a)
            real = 0.0 if k == 0 and i in lazy_rounds else -(mix[k] @ ways)
            return real + g.normal(size=4000) * 3

        deltas = [np.mean([update(a) for a in m], axis=0).astype(np.float32) for m in gs]
        history.append(rnd(i, [group(n, m) for n, m in enumerate(gs)], 12, signal=round_signal(ways, deltas, [])))
    return history


def test_a_lazy_node_loses_the_held_part_first_and_everything_if_it_goes_on():
    slot = POOL // 12
    led = replay(spec(pct=40), lazy_history(range(20)), True)
    base = slot - slot * 40 // 100
    assert led.earned[A[0]] == 10 * base  # the first ten rounds' base pay, then nothing
    assert all(led.earned[a] == 20 * slot for a in A[1:12])


def test_a_node_found_lazy_once_gets_its_held_pay_if_it_trains_again():
    led = PayLedger(spec(pct=40))
    history = lazy_history(range(10), rounds=70)
    for r in history[:10]:
        led.add(r)
    assert led.probation == {A[0]}
    led.signals.clear()  # as if the early rounds had aged out of the window
    for r in history[10:20]:
        led.add(r)
    slot = POOL // 12
    assert not led.probation and led.earned[A[0]] == 10 * (slot - slot * 40 // 100) + 10 * slot


def test_noise_and_thin_evidence_never_flag_anyone():
    for r in (lazy_history(range(20), rounds=4), lazy_history([])):
        led = replay(spec(), r, True)
        assert led.held == {} and all(led.earned[a] == len(r) * (POOL // 12) for a in A[1:12])
    assert not suspects([Outcome(tuple(A[:4]), True)] * 2)


def test_a_correction_pays_one_slot_once():
    led = PayLedger(spec())
    r = rnd(0, [group(0, A[:4], "dropout", survivors=A[1:4]), group(1, A[4:8])], 8)
    led.add(r)
    led.finish()
    c = Complaint(round_id=r.id, node=A[0], receipts=[Receipt(kind="masked", digest="0" * 64, signature="")])
    led.correct(r, c)
    assert led.earned[A[0]] == POOL // 8 and sum(led.earned.values()) <= POOL
    with pytest.raises(ValueError):
        led.correct(r, c)


def test_rates_are_bit_identical_on_repeat():
    h = [Outcome(tuple(g.survivors), not g.accepted) for r in simulate(A[:2], 20, 3) for g in r.groups]
    assert cheat_rates(h) == cheat_rates(list(h))


def test_signal_roundtrip_and_comparison():
    g = np.random.default_rng(0)
    ways, deltas = g.normal(size=(3, 500)), [g.normal(size=500).astype(np.float32) for _ in range(2)]
    s = round_signal(ways, deltas, [deltas[0]])
    assert round_signal(ways, deltas[:1], []) is None
    gram, dots, norms = unpack(s, 2)
    assert gram.shape == (6, 6) and np.allclose(gram[:3, :3], ways @ ways.T, rtol=1e-5)
    assert np.allclose(norms, [np.linalg.norm(d) for d in deltas], rtol=1e-5) and dots.shape == (2, 6)
    assert same_signal(s, round_signal(ways * (1 + 1e-6), deltas, [deltas[0]]), 2)
    assert not same_signal(s, round_signal(ways, [deltas[0] * 1.1, deltas[1]], [deltas[0]]), 2)
    assert not same_signal(s, None, 2) and same_signal(None, None, 0)
    with pytest.raises(ValueError):
        unpack(s, 3)


def test_settlement_constants_are_protocol():
    """Witnesses must agree on these: changing one changes pay, so it needs a protocol version bump."""
    assert (fairpay.SETTLE_EVERY, fairpay.BLAME_CUTOFF) == (10, 50)
    assert (lazy.VOLUME_BELOW, lazy.EVIDENCE_BELOW, lazy.VOLUME_SIGMAS, lazy.COPY_ABOVE, lazy.COPY_SIGMAS) == (0.4, 0.15, 3.5, 0.3, 4.5)
