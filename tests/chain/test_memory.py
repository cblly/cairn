"""InMemoryChain must behave like the contracts. The same scenarios as contracts/test/*.ts,
plus a randomised invariant run."""

import random
import threading

import pytest

from cairn.chain import merkle
from cairn.chain.errors import ChainRevert
from cairn.chain.memory import ALREADY_DONE, InMemoryChain

E = 10**18
SPEC = "0x" + "ab" * 32
EVIDENCE = "0x" + "cd" * 32
_ev = iter(range(1, 10**9))


def ev() -> str:
    """A fresh evidence hash: they are single-use."""
    return "0x" + f"{next(_ev):064x}"


ADMIN = "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266"
COORD = "0x70997970c51812dc3a010c7d01b50e0d17dc79c8"
SPONSOR = "0x" + "52" * 20
SPONSOR2 = "0x" + "53" * 20
OUTSIDER = "0x" + "99" * 20


def node(i: int) -> str:
    return "0x" + f"{0xA000 + i:040x}"


def make(**kw) -> InMemoryChain:
    params = dict(
        min_stake=1000 * E,
        unbonding_period=1000,
        slash_delay=100,
        fee_bps=250,
        challenge_period=100,
        arbiter_timeout=200,
        close_delay=300,
        start_time=1_000_000,
    )
    params.update(kw)
    c = InMemoryChain(**params)
    for a in [SPONSOR, SPONSOR2, OUTSIDER, *(node(i) for i in range(6))]:
        c.fund(a, 1_000_000 * E)
    return c


def new_job(c: InMemoryChain, reward=100 * E, rounds=10, sponsor=SPONSOR, coordinator=COORD) -> int:
    return c.create_job(sponsor, SPEC, reward, rounds, coordinator)


def settle(c: InMemoryChain, job_id: int, earnings: dict[str, int], rounds: int):
    root, proofs = merkle.build(job_id, earnings)
    c.propose_root(job_id, root, sum(earnings.values()), rounds)
    c.advance(c.challenge_period)
    c.finalize_root(job_id)
    return root, proofs


def reverts(error: str):
    return pytest.raises(ChainRevert, match=error)


def test_has_chain_client_surface():
    c = make()
    for attr in (
        "chain_id",
        "coordinator_address",
        "token_address",
        "stake_registry_address",
        "job_escrow_address",
    ):
        assert getattr(c, attr) is not None
    for m in (
        "min_stake",
        "stake_of",
        "is_active_node",
        "now",
        "get_job",
        "pending_root",
        "propose_root",
        "finalize_root",
        "claimed",
        "propose_slash",
    ):
        assert callable(getattr(c, m))


# ------------------------------------------------------------------ clock


def test_clock_is_controllable_and_monotonic():
    c = make()
    assert c.now() == 1_000_000
    assert c.advance(50) == 1_000_050
    assert c.set_time(1_000_100) == 1_000_100
    with pytest.raises(ValueError):
        c.advance(-1)
    with pytest.raises(ValueError):
        c.set_time(5)


def test_default_clock_follows_wall_time():
    import time

    c = InMemoryChain()
    assert abs(c.now() - time.time()) < 3


# ------------------------------------------------------------------ stake registry


def test_stake_unstake_withdraw():
    c = make()
    n = node(0)
    c.stake(n, 999 * E)
    assert not c.is_active_node(n)
    c.stake(n, 1 * E)
    assert c.is_active_node(n) and c.stake_of(n) == 1000 * E
    with reverts("ZeroAmount"):
        c.stake(n, 0)
    with reverts("InsufficientStake"):
        c.request_unstake(n, 1001 * E)
    c.request_unstake(n, 400 * E)
    assert c.stake_of(n) == 600 * E and not c.is_active_node(n)
    with reverts("StillUnbonding"):
        c.withdraw(n)
    c.advance(1000)
    before = c.balance_of(n)
    c.withdraw(n)
    assert c.balance_of(n) - before == 400 * E
    with reverts("NothingToWithdraw"):
        c.withdraw(n)


def test_stake_needs_balance_and_is_atomic():
    c = InMemoryChain(start_time=1)
    with reverts("ERC20InsufficientBalance"):
        c.stake(node(0), E)
    assert c.stake_of(node(0)) == 0 and c.total_held() == 0


def test_second_unstake_restarts_wait():
    c = make()
    n = node(0)
    c.stake(n, 2000 * E)
    c.request_unstake(n, 500 * E)
    c.advance(990)
    c.request_unstake(n, 500 * E)
    c.advance(20)
    with reverts("StillUnbonding"):
        c.withdraw(n)
    c.advance(1000)
    c.withdraw(n)
    assert c.unbonding_of(n)[0] == 0


def test_slash_roles_delay_and_execution():
    c = make()
    n = node(0)
    c.stake(n, 2000 * E)
    with reverts("AccessControlUnauthorizedAccount"):
        c.propose_slash(n, 300 * E, ev(), sender=OUTSIDER)
    c.propose_slash(n, 300 * E, ev())
    assert c.slash_count() == 1 and c.reserved(n) == 300 * E
    with reverts("SlashNotReady"):
        c.execute_slash(1)
    c.advance(100)
    t0 = c.balance_of(ADMIN)
    c.execute_slash(1)
    assert c.balance_of(ADMIN) - t0 == 300 * E
    assert c.stake_of(n) == 1700 * E and c.reserved(n) == 0
    with reverts("SlashNotPending"):
        c.execute_slash(1)
    with reverts("UnknownSlash"):
        c.execute_slash(9)
    with reverts("SlashNotPending"):
        c.veto_slash(1)


def test_veto():
    c = make()
    n = node(0)
    c.stake(n, 2000 * E)
    c.propose_slash(n, 300 * E, ev())
    with reverts("AccessControlUnauthorizedAccount"):
        c.veto_slash(1, sender=COORD)
    c.veto_slash(1)
    assert c.reserved(n) == 0
    c.advance(100)
    with reverts("SlashNotPending"):
        c.execute_slash(1)


def test_slash_takes_stake_then_unbonding_and_blocks_withdrawal():
    c = make()
    n = node(0)
    c.stake(n, 2000 * E)
    c.request_unstake(n, 1500 * E)  # 500 bonded, 1500 unbonding
    c.propose_slash(n, 1800 * E, ev())
    c.advance(1000)
    assert c.withdrawable(n) == 200 * E
    c.withdraw(n)
    assert c.unbonding_of(n)[0] == 1300 * E
    c.execute_slash(1)
    assert c.stake_of(n) == 0 and c.unbonding_of(n)[0] == 0
    assert c.balance_of(c.stake_registry_address) == 0


def test_multiple_pending_slashes_are_clamped():
    c = make()
    n = node(0)
    c.stake(n, 1000 * E)
    c.propose_slash(n, 700 * E, ev())
    c.propose_slash(n, 700 * E, ev())
    assert c.get_slash(2)["amount"] == 300 * E and c.reserved(n) == 1000 * E
    with reverts("NothingToSlash"):
        c.propose_slash(n, 1, ev())
    with reverts("NothingToSlash"):
        c.propose_slash(node(5), 1, ev())
    with reverts("ZeroAmount"):
        c.propose_slash(n, 0, ev())
    c.veto_slash(1)
    c.propose_slash(n, 900 * E, ev())
    assert c.get_slash(3)["amount"] == 700 * E


def test_evidence_is_single_use_and_retries_are_idempotent():
    """Regression: a retried proposal with the same evidence used to slash twice."""
    c = make()
    n = node(0)
    c.stake(n, 2000 * E)
    with reverts("ZeroEvidence"):
        c.propose_slash(n, E, "0x" + "00" * 32)
    first = c.propose_slash(n, 100 * E, EVIDENCE)
    assert first != ALREADY_DONE
    assert c.propose_slash(n, 100 * E, EVIDENCE) == ALREADY_DONE  # retry: no second slash
    assert c.slash_count() == 1 and c.reserved(n) == 100 * E
    with reverts("DuplicateEvidence"):
        c.propose_slash(n, 100 * E, EVIDENCE, strict=True)
    c.veto_slash(1)
    assert c.propose_slash(n, 100 * E, EVIDENCE) == ALREADY_DONE  # still used after a veto
    assert c.propose_slash(node(1), 100 * E, EVIDENCE) == ALREADY_DONE
    assert c.slash_count() == 1 and c.reserved(n) == 0


def test_is_active_accounts_for_pending_slashes():
    """Regression: a node with its whole deposit reserved used to stay active."""
    c = make()
    n = node(0)
    c.stake(n, 1500 * E)
    assert c.is_active_node(n)
    c.propose_slash(n, 600 * E, ev())
    assert not c.is_active_node(n)  # 1500 < 1000 + 600
    c.veto_slash(1)
    assert c.is_active_node(n)
    c.propose_slash(n, 1500 * E, ev())
    assert not c.is_active_node(n)
    c.stake(n, 999 * E)
    assert not c.is_active_node(n)
    c.stake(n, 1 * E)
    assert c.is_active_node(n)


# ------------------------------------------------------------------ job escrow


def test_constructor_limits():
    with reverts("FeeTooHigh"):
        InMemoryChain(fee_bps=1001)
    InMemoryChain(fee_bps=1000)
    with reverts("InvalidPeriods"):
        InMemoryChain(close_delay=19, challenge_period=10)
    with reverts("InvalidPeriods"):
        InMemoryChain(close_delay=5, challenge_period=5)
    InMemoryChain(close_delay=20, challenge_period=10)
    with reverts("InvalidPeriods"):
        InMemoryChain(unbonding_period=5, slash_delay=5)


def test_create_job():
    c = make()
    before = c.balance_of(SPONSOR)
    assert new_job(c) == 1
    assert before - c.balance_of(SPONSOR) == 1025 * E
    j = c.get_job(1)
    assert (j.sponsor, j.coordinator, j.spec_hash, j.reward_per_round, j.rounds) == (
        SPONSOR,
        COORD,
        SPEC,
        100 * E,
        10,
    )
    assert (
        not j.closing and not j.closed and j.final_total == 0 and j.final_root == "0x" + "00" * 32
    )
    assert new_job(c) == 2
    assert c.get_job(3) is None and c.get_job(0) is None
    with reverts("ZeroAmount"):
        c.create_job(SPONSOR, SPEC, 0, 1, COORD)
    with reverts("ZeroAddress"):
        c.create_job(SPONSOR, SPEC, 1, 1, "0x" + "00" * 20)
    with reverts("Panic"):
        c.create_job(SPONSOR, SPEC, 2**255, 4, COORD)
    with reverts("ERC20InsufficientBalance"):
        c.create_job(SPONSOR, SPEC, 10**30, 10, COORD)
    assert c.job_count() == 2


def test_propose_root_rules():
    c = make()
    new_job(c)
    root = "0x" + "11" * 32
    other = make()  # coordinator mismatch
    other.create_job(SPONSOR, SPEC, E, 5, OUTSIDER)
    with reverts("NotCoordinator"):
        other.propose_root(1, root, E, 1)
    with reverts("TotalNotIncreasing"):
        c.propose_root(1, "0x" + "00" * 32, 100 * E, 1)
    with reverts("TotalNotIncreasing"):
        c.propose_root(1, root, 0, 1)
    with reverts("TotalExceedsRounds"):
        c.propose_root(1, root, 100 * E + 1, 1)
    with reverts("RoundsOutOfRange"):
        c.propose_root(1, root, 100 * E, 11)
    with reverts("UnknownJob"):
        c.propose_root(9, root, 100 * E, 1)
    c.propose_root(1, root, 100 * E, 1)
    with reverts("RootAlreadyPending"):
        c.propose_root(1, root, 200 * E, 2)
    p = c.pending_root(1)
    assert p.root == root and p.cumulative_total == 100 * E and p.rounds_completed == 1
    assert p.finalizable_at == c.now() + 100 and not p.challenged


def test_totals_never_decrease():
    c = make()
    new_job(c)
    settle(c, 1, {node(0): 300 * E}, 3)
    root = "0x" + "11" * 32
    for total, rounds in [(300 * E, 3), (200 * E, 3)]:
        with reverts("TotalNotIncreasing"):
            c.propose_root(1, root, total, rounds)
    with reverts("RoundsOutOfRange"):
        c.propose_root(1, root, 350 * E, 2)
    c.propose_root(1, root, 301 * E, 4)


def test_challenge_flow():
    c = make()
    new_job(c)
    root, proofs = merkle.build(1, {node(0): 60 * E, node(1): 40 * E})
    c.propose_root(1, root, 100 * E, 1)
    with reverts("NotFinalizable"):
        c.finalize_root(1)
    with reverts("NotSponsor"):
        c.challenge_root(1, sender=OUTSIDER)
    c.challenge_root(1, sender=SPONSOR)
    with reverts("AlreadyChallenged"):
        c.challenge_root(1, sender=SPONSOR)
    assert c.pending_root(1).challenged
    c.advance(101)
    with reverts("NotFinalizable"):
        c.finalize_root(1)
    with reverts("AccessControlUnauthorizedAccount"):
        c.resolve_challenge(1, True, sender=SPONSOR)
    c.advance(200)
    c.finalize_root(1)
    assert c.get_job(1).final_total == 100 * E and c.pending_root(1) is None
    c.claim(1, node(0), 60 * E, proofs[node(0)])


def test_arbiter_accept_and_reject():
    c = make()
    new_job(c)
    root, _ = merkle.build(1, {node(0): 100 * E})
    with reverts("NoPendingRoot"):
        c.challenge_root(1, sender=SPONSOR)
    c.propose_root(1, root, 100 * E, 1)
    with reverts("NotChallenged"):
        c.resolve_challenge(1, True)
    c.challenge_root(1, sender=SPONSOR)
    c.resolve_challenge(1, True)
    c.finalize_root(1)  # immediately
    c2 = make()
    new_job(c2)
    c2.propose_root(1, root, 100 * E, 1)
    c2.challenge_root(1, sender=SPONSOR)
    c2.resolve_challenge(1, False)
    assert c2.pending_root(1) is None
    c2.propose_root(1, root, 100 * E, 1)


def test_challenge_window():
    c = make()
    new_job(c)
    c.propose_root(1, "0x" + "11" * 32, 100 * E, 1)
    c.advance(100)
    with reverts("ChallengeWindowOver"):
        c.challenge_root(1, sender=SPONSOR)


def test_fees_never_exceed_deposit_and_match_contract_rounding():
    c = make(fee_bps=333)
    reward, rounds = 1_000_000_007, 7
    c.create_job(SPONSOR, SPEC, reward, rounds, COORD)
    total = 0
    t0 = c.balance_of(ADMIN)
    for r in range(1, rounds + 1):
        total += reward
        settle(c, 1, {node(0): total}, r)
        assert c.balance_of(ADMIN) - t0 == total * 333 // 10000
        assert c.balance_of(ADMIN) - t0 <= c.fee_deposit(1)
    assert c.balance_of(ADMIN) - t0 == c.fee_deposit(1)


def test_claims():
    c = make()
    new_job(c)
    with reverts("NoFinalRoot"):
        c.claim(1, node(0), 1, [])
    _, proofs = settle(c, 1, {node(0): 60 * E, node(1): 40 * E}, 1)
    with reverts("InvalidProof"):
        c.claim(1, node(0), 61 * E, proofs[node(0)])
    with reverts("InvalidProof"):
        c.claim(1, node(2), 60 * E, proofs[node(0)])
    with reverts("InvalidProof"):
        c.claim(1, node(0), 60 * E, [])
    before = c.balance_of(node(0))
    c.claim(1, node(0), 60 * E, proofs[node(0)], sender=OUTSIDER)
    assert c.balance_of(node(0)) - before == 60 * E and c.claimed(1, node(0)) == 60 * E
    with reverts("NothingToClaim"):
        c.claim(1, node(0), 60 * E, proofs[node(0)])
    _, p2 = settle(c, 1, {node(0): 150 * E, node(1): 50 * E}, 2)
    with reverts("InvalidProof"):
        c.claim(1, node(0), 60 * E, proofs[node(0)])
    before = c.balance_of(node(0))
    c.claim(1, node(0), 150 * E, p2[node(0)])
    assert c.balance_of(node(0)) - before == 90 * E


def test_proof_for_one_job_is_useless_on_another():
    c = make()
    new_job(c)
    new_job(c)
    _, p1 = settle(c, 1, {node(0): 60 * E}, 1)
    settle(c, 2, {node(1): 100 * E}, 1)
    with reverts("InvalidProof"):
        c.claim(2, node(0), 60 * E, p1[node(0)])


def test_inflated_leaves_cannot_overdraw_or_reach_other_jobs():
    c = make()
    j1 = new_job(c, reward=10 * E, rounds=1)
    j2 = new_job(c, reward=1000 * E, rounds=1, sponsor=SPONSOR2)
    root, proofs = merkle.build(j1, {node(0): 9 * E, node(1): 9 * E})
    c.propose_root(j1, root, 10 * E, 1)
    c.advance(100)
    c.finalize_root(j1)
    c.claim(j1, node(0), 9 * E, proofs[node(0)])
    with reverts("ExceedsFinalTotal"):
        c.claim(j1, node(1), 9 * E, proofs[node(1)])
    assert c.outstanding(j2) == 1025 * E
    assert c.balance_of(c.job_escrow_address) == c.outstanding(j1) + c.outstanding(j2)


def test_close_refunds_and_blocks():
    c = make()
    new_job(c)
    with reverts("NotSponsor"):
        c.request_close(1, sender=OUTSIDER)
    with reverts("CloseNotRequested"):
        c.close(1)
    _, proofs = settle(c, 1, {node(0): 150 * E, node(1): 50 * E}, 2)
    before = c.balance_of(SPONSOR)
    c.request_close(1, sender=SPONSOR)
    with reverts("CloseAlreadyRequested"):
        c.request_close(1, sender=SPONSOR)
    assert c.get_job(1).closing
    with reverts("CloseNotReady"):
        c.close(1)
    c.advance(300)
    c.close(1)
    assert c.balance_of(SPONSOR) - before == 800 * E + 20 * E
    assert c.balance_of(c.job_escrow_address) == 200 * E
    c.claim(1, node(0), 150 * E, proofs[node(0)])
    c.claim(1, node(1), 50 * E, proofs[node(1)])
    assert c.balance_of(c.job_escrow_address) == 0 and c.outstanding(1) == 0
    with reverts("JobIsClosed"):
        c.close(1)
    with reverts("JobIsClosed"):
        c.request_close(1, sender=SPONSOR)
    with reverts("JobIsClosed"):
        c.propose_root(1, "0x" + "11" * 32, 300 * E, 3)
    assert c.get_job(1).closed


def test_close_blocked_by_pending_and_challenged_roots():
    c = make()
    new_job(c)
    root, _ = merkle.build(1, {node(0): 100 * E})
    c.propose_root(1, root, 100 * E, 1)
    c.challenge_root(1, sender=SPONSOR)
    c.request_close(1, sender=SPONSOR)
    c.advance(300)
    with reverts("RootStillPending"):
        c.close(1)
    c.resolve_challenge(1, False)
    c.advance(300)  # a ruling restarts the close clock
    c.close(1)
    assert c.balance_of(c.job_escrow_address) == 0


def test_proposal_window_after_close_request():
    c = make()
    new_job(c)
    c.request_close(1, sender=SPONSOR)
    c.advance(201)  # 300 - 100 + 1
    with reverts("ProposalWindowClosed"):
        c.propose_root(1, "0x" + "11" * 32, 100 * E, 1)
    c.advance(100)
    c.close(1)

    c = make()
    new_job(c)
    c.request_close(1, sender=SPONSOR)
    c.advance(195)
    root, proofs = merkle.build(1, {node(0): 100 * E})
    c.propose_root(1, root, 100 * E, 1)
    c.advance(100)
    c.finalize_root(1)
    c.advance(10)
    c.close(1)  # proposed after the request and never challenged: no restart
    c.claim(1, node(0), 100 * E, proofs[node(0)])


def closed_clock_events(c: InMemoryChain) -> int:
    return sum(1 for e in c.events if e.name == "CloseClockRestarted")


class TestCloseClockRegression:
    """A sponsor used to be able to run out the close clock on a pending/challenged root so that
    later earnings could never be proposed and were refunded to the sponsor."""

    def test_pending_root_finalized_after_close_delay(self):
        c = make()
        new_job(c)
        r1, _ = merkle.build(1, {node(0): 100 * E})
        c.propose_root(1, r1, 100 * E, 1)
        c.request_close(1, sender=SPONSOR)
        c.advance(350)
        c.finalize_root(1)
        assert closed_clock_events(c) == 1
        with reverts("CloseNotReady"):
            c.close(1)
        r2, p2 = merkle.build(1, {node(0): 250 * E})
        c.advance(1)  # a root proposed in the very second of the restart would count as pre-request
        c.propose_root(1, r2, 250 * E, 3)  # raised ProposalWindowClosed before the fix
        c.advance(100)
        c.finalize_root(1)
        assert closed_clock_events(c) == 1
        c.advance(300)
        c.close(1)
        c.claim(1, node(0), 250 * E, p2[node(0)])

    def test_accepted_challenge_still_counts_as_challenged(self):
        c = make()
        new_job(c)
        r1, _ = merkle.build(1, {node(0): 100 * E})
        c.propose_root(1, r1, 100 * E, 1)
        c.challenge_root(1, sender=SPONSOR)
        c.resolve_challenge(1, True)
        c.request_close(1, sender=SPONSOR)
        c.advance(350)
        c.finalize_root(1)
        assert closed_clock_events(c) == 1

    def test_root_challenged_after_request_restarts_on_timeout_finalize(self):
        c = make()
        new_job(c)
        c.request_close(1, sender=SPONSOR)
        c.advance(10)
        c.propose_root(1, "0x" + "11" * 32, 100 * E, 1)
        c.challenge_root(1, sender=SPONSOR)
        c.advance(205)
        c.finalize_root(1)
        assert closed_clock_events(c) == 1
        with reverts("CloseNotReady"):
            c.close(1)

    def test_rejected_root_restarts(self):
        c = make()
        new_job(c)
        c.propose_root(1, "0x" + "11" * 32, 100 * E, 1)
        c.challenge_root(1, sender=SPONSOR)
        c.request_close(1, sender=SPONSOR)
        c.advance(350)
        c.resolve_challenge(1, False)
        assert closed_clock_events(c) == 1
        with reverts("CloseNotReady"):
            c.close(1)
        c.propose_root(1, "0x" + "22" * 32, 100 * E, 1)

    def test_late_unchallenged_roots_do_not_restart(self):
        c = make()
        new_job(c)
        c.request_close(1, sender=SPONSOR)
        c.advance(10)
        c.propose_root(1, "0x" + "11" * 32, 100 * E, 1)
        c.advance(100)
        c.finalize_root(1)
        assert closed_clock_events(c) == 0
        c.advance(300)
        c.close(1)


def test_dust_conservation_on_close():
    c = make(fee_bps=777)
    reward = 123_456_789_123
    c.create_job(SPONSOR, SPEC, reward, 9, COORD)
    held = c.total_held()
    _, proofs = settle(c, 1, {node(0): reward * 4}, 4)
    c.request_close(1, sender=SPONSOR)
    c.advance(300)
    c.close(1)
    c.claim(1, node(0), reward * 4, proofs[node(0)])
    assert c.balance_of(c.job_escrow_address) == 0
    assert c.total_held() == held


def test_atomicity_failed_ops_change_nothing():
    c = make()
    new_job(c)
    snapshot = (dict(c._balances), c.get_job(1), c.pending_root(1), len(c._slashes))
    with pytest.raises(ChainRevert):
        c.claim(1, node(0), 5, [])
    with pytest.raises(ChainRevert):
        c.propose_root(1, "0x" + "11" * 32, 10**30, 1)
    assert snapshot == (dict(c._balances), c.get_job(1), c.pending_root(1), len(c._slashes))


def test_wallet_surface():
    c = make()
    w = c.wallet(SPONSOR)
    before = w.balance()
    assert w.create_job(SPEC, 10 * E, 5, COORD) == 1
    assert before - w.balance() == 5125 * E // 100
    n = c.wallet(node(0))
    n.stake(1500 * E)
    assert c.is_active_node(node(0))
    n.request_unstake(100 * E)
    root, proofs = merkle.build(1, {node(0): 10 * E})
    c.propose_root(1, root, 10 * E, 1)
    c.advance(100)
    w.finalize_root(1)
    n.claim(1, node(0), 10 * E, proofs[node(0)])
    w.request_close(1)
    c.advance(300)
    w.close(1)


def test_concurrent_operations_are_serialised():
    c = make()
    errors: list[Exception] = []

    def work(i: int):
        try:
            for _ in range(20):
                c.stake(node(i % 6), E)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sum(c.stake_of(node(i)) for i in range(6)) == 12 * 20 * E


# ------------------------------------------------------------------ randomised invariants


@pytest.mark.parametrize("seed", range(6))
def test_random_sequences_keep_solvency(seed):
    rng = random.Random(seed)
    fee_bps = rng.choice([0, 1, 250, 333, 777, 1000])
    c = make(
        fee_bps=fee_bps,
        challenge_period=10,
        arbiter_timeout=20,
        close_delay=30,
        unbonding_period=60,
        slash_delay=20,
    )
    supply = c.total_held()
    jobs: dict[int, dict] = {}
    trees: dict[tuple[int, str], tuple[dict, dict]] = {}
    sponsors = [SPONSOR, SPONSOR2]
    accounts = [node(i) for i in range(6)]
    pending_slashes: set[int] = set()
    ok: dict[str, int] = {}

    def attempt(fn, *a, **kw):
        try:
            fn(*a, **kw)
            return True
        except ChainRevert:
            return False

    def hit(k):
        ok[k] = ok.get(k, 0) + 1

    for _ in range(600):
        r = rng.random()
        jid = rng.choice(list(jobs)) if jobs else None
        if r < 0.08 or jid is None:
            if len(jobs) < 6:
                reward = rng.randint(1, 9) * 10 ** rng.randint(0, 15) + rng.randint(0, 999)
                rounds = rng.randint(1, 8)
                s = rng.randrange(2)
                try:
                    new = c.create_job(sponsors[s], SPEC, reward, rounds, COORD)
                except ChainRevert:
                    continue
                jobs[new] = {
                    "reward": reward,
                    "rounds": rounds,
                    "done": 0,
                    "earn": {},
                    "sponsor": sponsors[s],
                }
                hit("create")
        elif r < 0.2:
            j = jobs[jid]
            if j["done"] < j["rounds"]:
                j["done"] += 1
                pay = j["reward"] if rng.random() > 0.3 else j["reward"] * rng.randint(1, 9) // 10
                k = rng.randint(1, 6)
                for a in accounts[:k]:
                    j["earn"][a] = j["earn"].get(a, 0) + pay // k
                hit("round")
        elif r < 0.33:
            j = jobs[jid]
            dishonest = rng.random() < 0.2
            leaves = {a: (v * 3 + 1 if dishonest else v) for a, v in j["earn"].items()}
            if leaves:
                root, proofs = merkle.build(jid, leaves)
                if attempt(c.propose_root, jid, root, sum(j["earn"].values()), j["done"]):
                    trees[(jid, root)] = (leaves, proofs)
                    hit("propose")
        elif r < 0.38:
            if attempt(c.challenge_root, jid, sender=jobs[jid]["sponsor"]):
                hit("challenge")
        elif r < 0.43:
            if attempt(c.resolve_challenge, jid, rng.random() < 0.5):
                hit("resolve")
        elif r < 0.52:
            if attempt(c.finalize_root, jid):
                hit("finalize")
        elif r < 0.68:
            root = c.get_job(jid).final_root
            t = trees.get((jid, root))
            if t:
                leaves, proofs = t
                a = rng.choice(list(leaves))
                before = c.balance_of(a)
                already = c.claimed(jid, a)
                if attempt(c.claim, jid, a, leaves[a], proofs[a]):
                    assert c.balance_of(a) - before == leaves[a] - already
                    hit("claim")
        elif r < 0.72:
            if attempt(c.request_close, jid, sender=jobs[jid]["sponsor"]):
                hit("requestClose")
        elif r < 0.76:
            if attempt(c.close, jid):
                hit("close")
        elif r < 0.82:
            if attempt(c.stake, rng.choice(accounts), rng.randint(1, 500) * E):
                hit("stake")
        elif r < 0.85:
            if attempt(c.request_unstake, rng.choice(accounts), rng.randint(1, 400) * E):
                hit("unstake")
        elif r < 0.88:
            if attempt(c.withdraw, rng.choice(accounts)):
                hit("withdraw")
        elif r < 0.92:
            if attempt(c.propose_slash, rng.choice(accounts), rng.randint(1, 600) * E, ev()):
                pending_slashes.add(c.slash_count())
                hit("slash")
        elif r < 0.95 and pending_slashes:
            sid = rng.choice(sorted(pending_slashes))
            if rng.random() < 0.7:
                if attempt(c.execute_slash, sid):
                    pending_slashes.discard(sid)
                    hit("execute")
            elif attempt(c.veto_slash, sid):
                pending_slashes.discard(sid)
        else:
            c.advance(rng.randint(1, 40))

        assert c.total_held() == supply
        assert c.balance_of(c.job_escrow_address) == sum(c.outstanding(j) for j in jobs)
        for j, m in jobs.items():
            job = c.get_job(j)
            assert c.claimed_total(j) <= job.final_total <= m["reward"] * m["rounds"]
            assert c.fee_paid(j) <= c.fee_deposit(j)
        deposits = 0
        for a in accounts:
            stake, (unb, _) = c.stake_of(a), c.unbonding_of(a)
            assert c.reserved(a) <= stake + unb
            assert stake + unb - c.withdrawable(a) >= c.reserved(a)
            deposits += stake + unb
        assert c.balance_of(c.stake_registry_address) == deposits

    for k in ("create", "round", "propose", "finalize", "claim", "stake", "slash"):
        assert ok.get(k, 0) > 0, f"seed {seed} never managed {k}: {ok}"
