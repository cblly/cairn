"""Web3Chain / Wallet against a real Hardhat node that the test starts itself (see conftest.py).

Run with: uv run pytest tests/chain -m e2e
"""

from __future__ import annotations

import itertools
import random
import threading
import time

import pytest

from cairn.chain import merkle
from cairn.chain.errors import ChainConnectionError, ChainRevert, NotConfigured
from cairn.chain.memory import InMemoryChain
from cairn.chain.web3_client import (
    ALREADY_DONE,
    HARDHAT_ACCOUNTS,
    Deployment,
    Wallet,
    Web3Chain,
    load_abi,
)

from .conftest import E2E_ENV, HardhatNode

pytestmark = pytest.mark.e2e

E = 10**18
SPEC = "0x" + "ab" * 32
ADMIN, COORD, SPONSOR = 0, 1, 2
_ev = itertools.count(1)


def ev() -> str:
    """Evidence hashes are single-use, so every slash needs a fresh one."""
    return "0x" + f"{next(_ev):064x}"


def addr(i: int) -> str:
    return HARDHAT_ACCOUNTS[i].address.lower()


def token_balance(w: Wallet, who: str) -> int:
    from web3 import Web3

    return int(w._link.token.functions.balanceOf(Web3.to_checksum_address(who)).call())


def test_hardhat_dev_accounts_are_the_public_ones():
    assert addr(0) == "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266"
    assert addr(1) == "0x70997970c51812dc3a010c7d01b50e0d17dc79c8"


def test_abis_ship_with_the_package():
    for name in ("CairnToken", "StakeRegistry", "JobEscrow"):
        assert any(e["type"] == "function" for e in load_abi(name))


def test_deployment_file_and_roles(e2e):
    d = e2e.deployment
    assert d.chain_id == 31337
    assert d.coordinator == addr(COORD) and d.treasury == addr(ADMIN)
    chain = e2e.coordinator()
    assert chain.chain_id == 31337
    assert chain.coordinator_address == addr(COORD)
    assert chain.token_address == d.token
    assert chain.min_stake() == 1000 * E
    sponsor = e2e.wallet(SPONSOR)
    assert sponsor.balance() == 10_000_000 * E
    assert e2e.wallet(3).balance() == 100_000 * E
    assert sponsor.fee_bps() == 200
    reg, esc = chain._link.registry, chain._link.escrow
    cs = chain.w3.to_checksum_address
    assert reg.functions.hasRole(reg.functions.SLASHER_ROLE().call(), cs(addr(COORD))).call()
    assert esc.functions.hasRole(esc.functions.ARBITER_ROLE().call(), cs(addr(ADMIN))).call()


def test_wrong_chain_is_refused(e2e, tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(e2e.deployment_path.read_text().replace('"chainId": 31337', '"chainId": 1'))
    with pytest.raises(ChainConnectionError):
        Web3Chain.from_deployment(p)


def test_unreachable_node_gives_clear_error(e2e):
    dead = Deployment(**{**e2e.deployment.__dict__, "rpc_url": "http://127.0.0.1:9"})
    with pytest.raises(ChainConnectionError):
        Web3Chain(dead)


def test_full_lifecycle(e2e):
    chain = e2e.coordinator()
    sponsor, node_a, node_b = e2e.wallet(SPONSOR), e2e.wallet(3), e2e.wallet(4)
    treasury = e2e.wallet(ADMIN)

    assert not chain.is_active_node(node_a.address)
    node_a.stake(1500 * E)
    node_b.stake(1000 * E)
    assert chain.is_active_node(node_a.address) and chain.stake_of(node_b.address) == 1000 * E

    spent_before = sponsor.balance()
    job_id = sponsor.create_job(SPEC, 100 * E, 10, chain.coordinator_address)
    assert job_id == 1
    assert spent_before - sponsor.balance() == 1020 * E  # 1000 budget + 2% fee
    job = chain.get_job(1)
    assert job.sponsor == sponsor.address and job.coordinator == chain.coordinator_address
    assert job.spec_hash == SPEC and job.reward_per_round == 100 * E and job.rounds == 10
    assert not job.closing and not job.closed and job.final_total == 0
    assert chain.get_job(2) is None and chain.get_job(0) is None
    assert chain.pending_root(1) is None

    earnings = {node_a.address: 120 * E, node_b.address: 80 * E}
    root, proofs = merkle.build(1, earnings)
    chain.propose_root(1, root, 200 * E, 2)
    pending = chain.pending_root(1)
    assert pending.root == root and pending.cumulative_total == 200 * E and not pending.challenged
    with pytest.raises(ChainRevert) as exc:
        chain.finalize_root(1)
    assert exc.value.error == "NotFinalizable"

    # real-time wait: chain.now() must follow the wall clock without extra mining
    deadline = time.time() + 30
    while chain.now() < pending.finalizable_at and time.time() < deadline:
        time.sleep(0.25)
    assert chain.now() >= pending.finalizable_at
    t0 = treasury.balance()
    chain.finalize_root(1)
    assert treasury.balance() - t0 == 4 * E  # 2% of 200
    job = chain.get_job(1)
    assert job.final_root == root and job.final_total == 200 * E and chain.pending_root(1) is None

    before = node_a.balance()
    sponsor.claim(1, node_a.address, 120 * E, proofs[node_a.address])  # anyone may trigger
    assert node_a.balance() - before == 120 * E
    assert chain.claimed(1, node_a.address) == 120 * E
    with pytest.raises(ChainRevert) as exc:
        sponsor.claim(1, node_a.address, 120 * E, proofs[node_a.address])
    assert exc.value.error == "NothingToClaim"
    with pytest.raises(ChainRevert) as exc:
        sponsor.claim(1, node_b.address, 81 * E, proofs[node_b.address])
    assert exc.value.error == "InvalidProof"
    node_b.claim(1, node_b.address, 80 * E, proofs[node_b.address])

    before = sponsor.balance()
    sponsor.request_close(1)
    assert chain.get_job(1).closing
    with pytest.raises(ChainRevert) as exc:
        sponsor.close(1)
    assert exc.value.error == "CloseNotReady"
    e2e.advance(10)
    sponsor.close(1)
    assert sponsor.balance() - before == 800 * E + 16 * E
    assert chain.get_job(1).closed
    assert token_balance(sponsor, e2e.deployment.job_escrow) == 0


def test_staking_unstake_withdraw_and_slash(e2e):
    chain = e2e.coordinator()
    node, treasury = e2e.wallet(3), e2e.wallet(ADMIN)
    node.stake(2000 * E)
    node.request_unstake(500 * E)
    assert node.unbonding()[0] == 500 * E and chain.stake_of(node.address) == 1500 * E
    with pytest.raises(ChainRevert) as exc:
        node.withdraw()
    assert exc.value.error == "StillUnbonding"

    chain.propose_slash(node.address, 1800 * E, ev())
    sid = chain.slash_count()
    assert sid == 1
    with pytest.raises(ChainRevert) as exc:
        node.execute_slash(sid)
    assert exc.value.error == "SlashNotReady"
    assert not chain.is_active_node(node.address)  # 1500 < 1000 + 1800 reserved
    e2e.advance(20)
    t0 = treasury.balance()
    node.withdraw()  # only the 200 not at risk can leave
    assert node.unbonding()[0] == 300 * E
    node.execute_slash(sid)
    assert treasury.balance() - t0 == 1800 * E
    assert chain.stake_of(node.address) == 0 and node.unbonding()[0] == 0

    other = e2e.wallet(4)
    other.stake(1200 * E)
    chain.propose_slash(other.address, 500 * E, ev())
    e2e.wallet(ADMIN).veto_slash(chain.slash_count())
    e2e.advance(10)
    with pytest.raises(ChainRevert) as exc:
        other.execute_slash(chain.slash_count())
    assert exc.value.error == "SlashNotPending"


def test_duplicate_slash_evidence_is_idempotent(e2e):
    chain = e2e.coordinator()
    node = e2e.wallet(3)
    node.stake(2000 * E)
    evidence = ev()
    assert chain.propose_slash(node.address, 100 * E, evidence) != ALREADY_DONE
    assert chain.propose_slash(node.address, 100 * E, evidence) == ALREADY_DONE  # a retry
    assert chain.slash_count() == 1
    with pytest.raises(ChainRevert) as exc:
        chain.propose_slash(node.address, 100 * E, evidence, strict=True)
    assert exc.value.error == "DuplicateEvidence"
    e2e.wallet(ADMIN).veto_slash(1)
    assert (
        chain.propose_slash(node.address, 100 * E, evidence) == ALREADY_DONE
    )  # still used after a veto
    with pytest.raises(ChainRevert) as exc:
        chain.propose_slash(node.address, 100 * E, "0x" + "00" * 32)
    assert exc.value.error == "ZeroEvidence"
    assert chain.slash_count() == 1


def test_reverts_are_decoded(e2e):
    chain = e2e.coordinator()
    sponsor, node = e2e.wallet(SPONSOR), e2e.wallet(3)
    sponsor.create_job(SPEC, 10 * E, 5, chain.coordinator_address)
    outsider_chain = Web3Chain.from_deployment(e2e.deployment_path, HARDHAT_ACCOUNTS[5].key.hex())
    with pytest.raises(ChainRevert) as exc:
        outsider_chain.propose_root(1, "0x" + "11" * 32, E, 1)
    assert exc.value.error == "NotCoordinator"
    with pytest.raises(ChainRevert) as exc:
        outsider_chain.propose_slash(node.address, E, ev())
    assert exc.value.error == "AccessControlUnauthorizedAccount"
    with pytest.raises(ChainRevert) as exc:
        chain.propose_root(1, "0x" + "11" * 32, 51 * E, 5)
    assert exc.value.error == "TotalExceedsRounds"
    with pytest.raises(ChainRevert) as exc:
        node.stake(0)
    assert exc.value.error == "ZeroAmount"
    with pytest.raises(ChainRevert) as exc:
        node.stake(10**30)  # more than the balance
    assert exc.value.error in {"ERC20InsufficientBalance", "ERC20InsufficientAllowance"}
    with pytest.raises(ChainRevert) as exc:
        node.challenge_root(1)
    assert exc.value.error == "NotSponsor"
    ro = Web3Chain.from_deployment(e2e.deployment_path)  # no key: read-only
    with pytest.raises(NotConfigured):
        ro.propose_root(1, "0x" + "11" * 32, E, 1)
    assert ro.coordinator_address == addr(COORD)


def test_challenge_and_arbiter_on_chain(e2e):
    chain = e2e.coordinator()
    sponsor, arbiter, node = e2e.wallet(SPONSOR), e2e.wallet(ADMIN), e2e.wallet(3)
    sponsor.create_job(SPEC, 100 * E, 4, chain.coordinator_address)
    root, proofs = merkle.build(1, {node.address: 100 * E})
    chain.propose_root(1, root, 100 * E, 1)
    sponsor.challenge_root(1)
    assert chain.pending_root(1).challenged
    with pytest.raises(ChainRevert) as exc:
        sponsor.resolve_challenge(1, True)
    assert exc.value.error == "AccessControlUnauthorizedAccount"
    arbiter.resolve_challenge(1, True)
    chain.finalize_root(1)
    node.claim(1, node.address, 100 * E, proofs[node.address])
    assert chain.claimed(1, node.address) == 100 * E


def test_close_clock_restart_on_chain(e2e):
    """The sponsor cannot run out the close clock on a pending root."""
    chain = e2e.coordinator()
    sponsor, node = e2e.wallet(SPONSOR), e2e.wallet(3)
    sponsor.create_job(SPEC, 100 * E, 4, chain.coordinator_address)
    r1, _ = merkle.build(1, {node.address: 100 * E})
    chain.propose_root(1, r1, 100 * E, 1)
    sponsor.request_close(1)
    e2e.advance(30)
    chain.finalize_root(1)
    with pytest.raises(ChainRevert) as exc:
        sponsor.close(1)
    assert exc.value.error == "CloseNotReady"
    r2, proofs = merkle.build(1, {node.address: 250 * E})
    e2e.advance(1)
    chain.propose_root(1, r2, 250 * E, 3)  # ProposalWindowClosed before the fix
    e2e.advance(10)
    chain.finalize_root(1)
    e2e.advance(10)
    sponsor.close(1)
    node.claim(1, node.address, 250 * E, proofs[node.address])


def test_concurrent_transactions_from_one_account_get_distinct_nonces(e2e):
    chain = e2e.coordinator()
    nodes = [e2e.wallet(i) for i in range(3, 9)]
    for n in nodes:
        n.stake(1100 * E)
    errors: list[BaseException] = []

    def slash(n: Wallet):
        try:
            chain.propose_slash(n.address, E, ev())
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=slash, args=(n,)) for n in nodes for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert chain.slash_count() == 12


def test_two_wallet_objects_for_one_key_do_not_collide(e2e):
    a, b = e2e.wallet(3), e2e.wallet(3)
    errors: list[BaseException] = []

    def run(w: Wallet):
        try:
            for _ in range(4):
                w.stake(E)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=run, args=(w,)) for w in (a, b)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors
    assert a.stake_of() == 8 * E


def test_deploy_script_refuses_other_chain_ids(tmp_path):
    out = tmp_path / "other.json"
    node = HardhatNode({"CAIRN_CHAIN_ID": "1337"})
    try:
        r = node.run_script("scripts/deploy.ts", {**E2E_ENV, "CAIRN_DEPLOYMENT_OUT": str(out)})
        assert r.returncode != 0
        assert "Refusing to deploy to chain id 1337" in (r.stdout + r.stderr)
        assert not out.exists()
        r = node.run_script(
            "scripts/deploy.ts",
            {**E2E_ENV, "CAIRN_DEPLOYMENT_OUT": str(out), "ALLOW_NON_LOCAL": "1"},
        )
        assert r.returncode != 0 and "you must name who holds each power" in r.stdout + r.stderr
        who = {
            "CAIRN_WITNESSES": ",".join(HARDHAT_ACCOUNTS[i].address for i in (10, 11, 12)),
            "CAIRN_GUARDIAN": HARDHAT_ACCOUNTS[13].address,
            "CAIRN_ARBITER": HARDHAT_ACCOUNTS[14].address,
            "CAIRN_ADMIN": HARDHAT_ACCOUNTS[15].address,
        }
        common = {**E2E_ENV, **who, "CAIRN_DEPLOYMENT_OUT": str(out), "ALLOW_NON_LOCAL": "1", "CAIRN_FALLBACK_DELAY": "0"}
        for bad in (
            # too short for anyone to object, and too long for the closing delay to cover
            {"CAIRN_WITNESS_THRESHOLD": "2", "CAIRN_FALLBACK_DELAY": "60", "CAIRN_CLOSE_DELAY": "600"},
            {"CAIRN_WITNESS_THRESHOLD": "2", "CAIRN_FALLBACK_DELAY": "259200", "CAIRN_CLOSE_DELAY": "600"},
            {"CAIRN_WITNESS_THRESHOLD": "0"},
            {"CAIRN_WITNESS_THRESHOLD": "2", "CAIRN_TIMELOCK": "60"},
            {"CAIRN_WITNESS_THRESHOLD": "2", "CAIRN_GUARDIAN": HARDHAT_ACCOUNTS[14].address},
        ):
            assert node.run_script("scripts/deploy.ts", {**common, **bad}).returncode != 0
            assert not out.exists()
        r = node.run_script("scripts/deploy.ts", {**common, "CAIRN_WITNESS_THRESHOLD": "2"})
        assert r.returncode == 0, r.stdout + r.stderr
        dep = Deployment.load(out)
        assert dep.chain_id == 1337 and dep.witness_gate and dep.job_authority == dep.witness_gate
    finally:
        node.stop()
    assert node.proc.poll() is not None


def test_deploy_script_validates_delays(e2e, tmp_path):
    r = e2e.node.run_script(
        "scripts/deploy.ts",
        {
            **E2E_ENV,
            "CAIRN_CLOSE_DELAY": "9",
            "CAIRN_CHALLENGE_PERIOD": "5",
            "CAIRN_DEPLOYMENT_OUT": str(tmp_path / "x.json"),
        },
    )
    assert r.returncode != 0  # closeDelay must be >= 2 * challengePeriod
    assert not (tmp_path / "x.json").exists()


# ------------------------------------------------------------------ differential: memory vs contracts


def test_in_memory_chain_matches_the_contracts(e2e):
    """Random operations applied to both chains under one clock. Outcomes (success or the exact
    custom error) and observable state must agree after every step."""
    rng = random.Random(20240607)
    d = e2e.deployment
    chain = e2e.coordinator()
    w3 = chain.w3
    cs = w3.to_checksum_address
    start = int(w3.eth.get_block("latest")["timestamp"])
    mem = InMemoryChain(
        coordinator=d.coordinator,
        treasury=d.treasury,
        admin=d.treasury,
        min_stake=1000 * E,
        unbonding_period=10,
        slash_delay=3,
        fee_bps=200,
        challenge_period=3,
        arbiter_timeout=6,
        close_delay=6,
        start_time=start,
    )
    wallets = {i: e2e.wallet(i) for i in range(9)}
    sponsor_addr = addr(SPONSOR)
    node_idx = [3, 4, 5]
    mem.fund(addr(ADMIN), wallets[ADMIN].balance())  # the treasury holds the rest of the supply
    mem.fund(sponsor_addr, 10_000_000 * E)
    for i in node_idx:
        mem.fund(addr(i), 100_000 * E)
    # approvals up front, so no hidden approve transaction is mined at the wrong timestamp
    wallets[SPONSOR].approve(d.job_escrow, 10**30)
    for i in node_idx:
        wallets[i].approve(d.stake_registry, 10**30)

    vt = start + 100

    def sync(step_seconds: int) -> None:
        nonlocal vt
        vt += max(1, step_seconds)
        e2e.rpc("evm_setNextBlockTimestamp", [vt])
        mem.set_time(vt)

    def outcome(fn):
        try:
            return ("ok", fn())
        except ChainRevert as e:
            return ("revert", e.error)

    jobs: dict[int, dict] = {}
    pending_slashes: list[int] = []
    seen: dict[str, int] = {}
    trees: dict[tuple[int, str], tuple[dict, dict]] = {}
    reg = chain._link.registry

    def state():
        out = []
        for who in (mem, chain):
            row = []
            for j in sorted(jobs):
                row.append((who.get_job(j), who.pending_root(j)))
            for i in node_idx:
                row.append((who.stake_of(addr(i)), who.is_active_node(addr(i))))
            out.append(row)
        out[0].append([mem.balance_of(addr(i)) for i in (0, SPONSOR, *node_idx)])
        out[1].append([wallets[i].balance() for i in (0, SPONSOR, *node_idx)])
        out[0].append(
            [mem.reserved(addr(i)) for i in node_idx]
            + [mem.unbonding_of(addr(i)) for i in node_idx]
        )
        out[1].append(
            [reg.functions.reserved(cs(addr(i))).call() for i in node_idx]
            + [tuple(reg.functions.unbondingOf(cs(addr(i))).call()) for i in node_idx]
        )
        return out

    def both(name: str, mem_fn, chain_fn, step_seconds: int = 1):
        sync(step_seconds)
        a, b = outcome(mem_fn), outcome(chain_fn)
        assert (a[0], a[1] if a[0] == "revert" else None) == (
            b[0],
            b[1] if b[0] == "revert" else None,
        ), f"{name}: memory={a} chain={b}"
        key = f"{name}:{a[0]}"
        seen[key] = seen.get(key, 0) + 1
        m, c = state()
        assert m == c, f"state diverged after {name}"
        return a

    next_job = 1
    for _ in range(140):
        r = rng.random()
        jid = rng.choice(list(jobs)) if jobs else None
        step = rng.choice([1, 1, 1, 2, 3, 4, 7])
        if r < 0.07 or jid is None:
            if len(jobs) < 3:
                reward = rng.randint(1, 5) * E + rng.randint(0, 99)
                rounds = rng.randint(1, 6)
                a = both(
                    "create",
                    lambda: mem.create_job(sponsor_addr, SPEC, reward, rounds, d.coordinator),
                    lambda: wallets[SPONSOR].create_job(SPEC, reward, rounds, d.coordinator),
                    step,
                )
                assert a[1] == next_job
                jobs[next_job] = {"reward": reward, "rounds": rounds, "done": 0, "earn": {}}
                next_job += 1
        elif r < 0.17:
            j = jobs[jid]
            if j["done"] < j["rounds"]:
                j["done"] += 1
                k = rng.randint(1, 3)
                for i in node_idx[:k]:
                    j["earn"][addr(i)] = j["earn"].get(addr(i), 0) + j["reward"] // k
        elif r < 0.32:
            j = jobs[jid]
            dishonest = rng.random() < 0.15
            leaves = {a: (v * 2 + 1 if dishonest else v) for a, v in j["earn"].items()}
            if leaves:
                root, proofs = merkle.build(jid, leaves)
                total = sum(j["earn"].values())
                a = both(
                    "propose",
                    lambda: mem.propose_root(jid, root, total, j["done"]),
                    lambda: chain.propose_root(jid, root, total, j["done"]),
                    step,
                )
                if a[0] == "ok":
                    trees[(jid, root)] = (leaves, proofs)
        elif r < 0.38:
            both(
                "challenge",
                lambda: mem.challenge_root(jid, sender=sponsor_addr),
                lambda: wallets[SPONSOR].challenge_root(jid),
                step,
            )
        elif r < 0.43:
            acc = rng.random() < 0.5
            both(
                "resolve",
                lambda: mem.resolve_challenge(jid, acc, sender=d.treasury),
                lambda: wallets[ADMIN].resolve_challenge(jid, acc),
                step,
            )
        elif r < 0.55:
            both(
                "finalize",
                lambda: mem.finalize_root(jid),
                lambda: wallets[SPONSOR].finalize_root(jid),
                step,
            )
        elif r < 0.70:
            t = trees.get((jid, mem.get_job(jid).final_root))
            if t:
                leaves, proofs = t
                acct = rng.choice(list(leaves))
                amt = leaves[acct] + (1 if rng.random() < 0.1 else 0)
                both(
                    "claim",
                    lambda: mem.claim(jid, acct, amt, proofs[acct]),
                    lambda: wallets[SPONSOR].claim(jid, acct, amt, proofs[acct]),
                    step,
                )
        elif r < 0.75:
            both(
                "requestClose",
                lambda: mem.request_close(jid, sender=sponsor_addr),
                lambda: wallets[SPONSOR].request_close(jid),
                step,
            )
        elif r < 0.80:
            both("close", lambda: mem.close(jid), lambda: wallets[SPONSOR].close(jid), step)
        elif r < 0.85:
            i, amt = rng.choice(node_idx), rng.randint(1, 800) * E
            both("stake", lambda: mem.stake(addr(i), amt), lambda: wallets[i].stake(amt), step)
        elif r < 0.88:
            i, amt = rng.choice(node_idx), rng.randint(1, 600) * E
            both(
                "unstake",
                lambda: mem.request_unstake(addr(i), amt),
                lambda: wallets[i].request_unstake(amt),
                step,
            )
        elif r < 0.91:
            i = rng.choice(node_idx)
            both("withdraw", lambda: mem.withdraw(addr(i)), lambda: wallets[i].withdraw(), step)
        elif r < 0.95:
            i, amt, evidence = rng.choice(node_idx), rng.randint(1, 900) * E, ev()
            a = both(
                "slash",
                lambda: mem.propose_slash(addr(i), amt, evidence, strict=True),
                lambda: chain.propose_slash(addr(i), amt, evidence, strict=True),
                step,
            )
            if a[0] == "ok":
                assert mem.slash_count() == chain.slash_count()
                pending_slashes.append(mem.slash_count())
        elif pending_slashes:
            sid = rng.choice(pending_slashes)
            if rng.random() < 0.7:
                both(
                    "execute",
                    lambda: mem.execute_slash(sid),
                    lambda: wallets[3].execute_slash(sid),
                    step,
                )
            else:
                both(
                    "veto",
                    lambda: mem.veto_slash(sid, sender=d.treasury),
                    lambda: wallets[ADMIN].veto_slash(sid),
                    step,
                )
        else:
            sync(rng.choice([5, 10, 20]))

    for k in ("create:ok", "propose:ok", "finalize:ok", "claim:ok", "stake:ok", "slash:ok"):
        assert seen.get(k, 0) > 0, f"never exercised {k}: {seen}"
    assert any(k.endswith(":revert") for k in seen)
    print("differential coverage:", seen)


def test_node_helper_stops_only_its_own_process_tree():
    node = HardhatNode()
    assert node.proc.poll() is None
    node.stop()
    assert node.proc.poll() is not None
