"""Whole network in one process: InMemoryChain, real coordinator over localhost HTTP, real nodes."""

import pytest

from cairn.node.simulate import run_simulation


def _check_common(rep, rounds):
    assert rep.status == "completed"
    assert len(rep.accuracies) == rounds
    assert rep.final_accuracy > rep.initial_accuracy + 0.1
    assert rep.final_accuracy > 0.85
    paid = sum(n.earned for n in rep.nodes)
    assert paid > 0
    # everything the coordinator allocated was claimable and claimed on the in-memory chain
    assert all(n.claimed_on_chain == n.earned for n in rep.nodes)
    assert paid <= rep.reward_per_round * rounds


def test_private_mode_end_to_end():
    rep = run_simulation("private", nodes=4, rounds=3, say=lambda *_: None, timeout_s=300)
    _check_common(rep, 3)
    for n in rep.nodes:
        assert n.rounds_trained == 3
        assert 0 < n.epsilon < 30  # budget was charged, and not exceeded
        assert n.earned > 0
    assert sum(n.earned for n in rep.nodes) == 3 * rep.reward_per_round


def test_private_mode_with_cheater_group_unpaid():
    rep = run_simulation("private", nodes=6, rounds=3, cheater=True, say=lambda *_: None, timeout_s=400)
    _check_common(rep, 3)
    cheater = [n for n in rep.nodes if n.role == "cheater"][0]
    honest = [n for n in rep.nodes if n.role == "honest"]
    assert cheater.earned == 0  # a poisoned update never gets paid
    assert sum(n.earned for n in honest) > 0


def test_compute_mode_end_to_end():
    rep = run_simulation("compute", nodes=4, rounds=3, say=lambda *_: None, timeout_s=300)
    _check_common(rep, 3)
    assert sum(n.earned for n in rep.nodes) == 3 * rep.reward_per_round
    assert all(n.epsilon is None for n in rep.nodes)


def test_compute_mode_cheater_earns_nothing_and_dropout_survives():
    rep = run_simulation("compute", nodes=5, rounds=3, cheater=True, dropout=True,
                         say=lambda *_: None, timeout_s=500)
    _check_common(rep, 3)
    cheater = [n for n in rep.nodes if n.role == "cheater"][0]
    assert cheater.earned == 0
    assert sum(n.earned for n in rep.nodes if n.role == "honest") > 0


def test_rejects_silly_parameters():
    from cairn.node.errors import CairnError

    with pytest.raises(CairnError):
        run_simulation("private", nodes=2, rounds=1, say=lambda *_: None)
    with pytest.raises(CairnError):
        run_simulation("nope", nodes=4, rounds=1, say=lambda *_: None)
