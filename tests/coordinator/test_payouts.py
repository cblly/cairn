from __future__ import annotations

import asyncio
import json

import cairn_coord_support as S
from conftest import open_env

from cairn import fairpay
from cairn.chain import merkle
from cairn.chain.errors import ChainConnectionError

JOB = 1


async def run_job(env, rounds=2, n=3):
    spec, nodes, tasks, stop = await S.start_private(env, n, rounds=rounds, group_size=3)
    try:
        job = await S.wait_rounds(env, rounds)

        async def done():
            return (await S.job_status(env.api, JOB))["status"] == "completed"

        await S.wait_for(done)
    finally:
        await S.finish(tasks, stop)
    return spec, nodes, job


async def cycle(env):
    await asyncio.to_thread(env.app.state.payouts.cycle)


async def claims(env, addr):
    r = await env.api.get(f"/v1/payouts/{addr}")
    assert r.status_code == 200
    return r.json()


async def test_proofs_follow_the_final_root_not_the_pending_one(tmp_path):
    async with open_env(tmp_path / "d", payout_interval_s=3600) as env:
        spec, nodes, job = await run_job(env)
        slot = spec.reward_per_round // 3
        assert job["paid_total"] == str(slot * 3 * 2)
        chain, a = env.chain, nodes[0].addr
        c = (await claims(env, a))[0]
        assert c["allocated"] == str(slot * 2) and c["cumulative_amount"] == "0" and c["proof"] == []

        # only round one's earnings are known when root A is proposed
        rt = env.app.state.runtime
        real = rt.sync_pay
        rt.sync_pay = lambda job_id: (fairpay.replay(spec, rt.history(job_id)[:1], True), 1)
        await cycle(env)
        pa = chain.pending_root(JOB)
        assert pa is not None and pa.cumulative_total == slot * 3 and pa.rounds_completed == 1
        rt.sync_pay = real
        await cycle(env)
        assert chain.pending_root(JOB).root == pa.root  # one at a time
        chain.advance(10)
        await cycle(env)  # finalizes A, proposes B
        onchain, pb = chain.get_job(JOB), chain.pending_root(JOB)
        assert onchain.final_root == pa.root and pb is not None and pb.root != pa.root
        assert pb.cumulative_total == slot * 6

        c = (await claims(env, a))[0]
        assert c["allocated"] == str(slot * 2) and c["cumulative_amount"] == str(slot)
        assert merkle.verify(onchain.final_root, JOB, a, slot, c["proof"])
        assert not merkle.verify(pb.root, JOB, a, slot, c["proof"])
        chain.claim(JOB, a, slot, c["proof"])
        assert (await claims(env, a))[0]["claimed"] == str(slot)

        chain.advance(10)
        await cycle(env)
        final = chain.get_job(JOB)
        assert final.final_root == pb.root and final.final_total == slot * 6
        c = (await claims(env, a))[0]
        assert c["cumulative_amount"] == str(slot * 2)
        assert merkle.verify(final.final_root, JOB, a, slot * 2, c["proof"])
        chain.claim(JOB, a, slot * 2, c["proof"])
        assert chain.claimed(JOB, a) == slot * 2
        rows = rt.store.all("SELECT earnings, status FROM roots ORDER BY created_at")
        assert len(rows) == 2 and {r["status"] for r in rows} == {"final"}
        assert sum(json.loads(rows[0]["earnings"]).values()) == slot * 3  # leaf set kept


async def test_earnings_left_over_after_close_requested_are_still_paid(tmp_path):
    async with open_env(tmp_path / "d", payout_interval_s=3600) as env:
        spec, nodes, job = await run_job(env, rounds=1, n=3)
        sponsor = env.chain.get_job(JOB).sponsor
        env.chain.request_close(JOB, sender=sponsor)
        await cycle(env)
        assert env.chain.pending_root(JOB) is not None
        env.chain.advance(10)
        await cycle(env)
        assert env.chain.get_job(JOB).final_total == spec.reward_per_round // 3 * 3


async def test_never_allocates_more_than_reward_times_rounds(tmp_path):
    async with open_env(tmp_path / "d", payout_interval_s=3600) as env:
        spec, nodes, job = await run_job(env, rounds=2, n=3)
        rt = env.app.state.runtime
        total = sum(int(r["amount"]) for r in rt.store.all("SELECT amount FROM earnings"))
        row = rt.job_row(JOB)
        assert total <= spec.reward_per_round * row["rounds_completed"] and total == int(row["paid_total"])
        # tampering with the books changes nothing: pay is recomputed from the round history
        rt.store.run("UPDATE earnings SET amount=? WHERE rowid=1", (str(spec.reward_per_round * 5),))
        await cycle(env)
        assert env.chain.pending_root(JOB).cumulative_total == total


async def test_chain_errors_tolerated_and_nothing_double_proposed(tmp_path):
    async with open_env(tmp_path / "d", payout_interval_s=3600) as env:
        spec, nodes, job = await run_job(env, rounds=1, n=3)
        chain = env.chain
        real = chain.propose_root
        calls = {"n": 0}

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ChainConnectionError("rpc down")
            if calls["n"] == 2:
                real(*a, **k)
                raise ChainConnectionError("timeout after send")
            return real(*a, **k)

        chain.propose_root = flaky
        rt = env.app.state.runtime
        await cycle(env)
        assert chain.pending_root(JOB) is None
        assert [r["status"] for r in rt.store.all("SELECT status FROM roots")] == ["proposing"]
        await cycle(env)  # accepted on chain, reply lost
        assert chain.pending_root(JOB) is not None
        await cycle(env)  # reconciled: promoted, no second proposal
        rows = rt.store.all("SELECT status, root FROM roots")
        assert [r["status"] for r in rows] == ["proposed"] and rows[0]["root"] == chain.pending_root(JOB).root
        assert calls["n"] == 2
        chain.advance(10)
        await cycle(env)
        assert chain.get_job(JOB).final_total == spec.reward_per_round // 3 * 3
        assert [r["status"] for r in rt.store.all("SELECT status FROM roots")] == ["final"]
        await cycle(env)
        assert chain.pending_root(JOB) is None and len(rt.store.all("SELECT 1 FROM roots")) == 1


async def test_slash_proposal_retried_after_chain_error(tmp_path):
    async with open_env(tmp_path / "d", payout_interval_s=3600) as env:
        rt = env.app.state.runtime
        victim = S.new_wallet()
        S.stake_tokens(env.chain, victim.address)
        rt.store.run(
            "INSERT INTO slashes(evidence, job_id, round_id, node, amount, status, created_at, record)"
            " VALUES('0x" + "ab" * 32 + "',1,'1-1',?,?,'pending',0,'{}')",
            (victim.address.lower(), str(env.chain.min_stake())),
        )
        real = env.chain.propose_slash

        def down(*a, **k):
            raise ChainConnectionError("down")

        env.chain.propose_slash = down
        await cycle(env)
        assert rt.store.one("SELECT status FROM slashes")["status"] == "pending"
        env.chain.propose_slash = real
        await cycle(env)
        await cycle(env)
        assert rt.store.one("SELECT status FROM slashes")["status"] == "proposed"
        assert env.chain.slash_count() == 1
