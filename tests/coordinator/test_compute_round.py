from __future__ import annotations

import asyncio
import json

import cairn_coord_support as S

from cairn.protocol import JobMode

JOB = 1


async def start_compute(env, *, rounds=1, n=6, policy=None, **kw):
    val = S.blobs(300, 1)
    shards = [S.blobs(100, 50 + i) for i in range(n)]
    spec = S.make_spec(JobMode.COMPUTE, val, shards, rounds=rounds, min_nodes=n, max_nodes=n, **kw)
    sponsor = S.new_wallet()
    assert await S.open_job(env.api, env.chain, sponsor, spec, val, shards) == JOB
    stop = asyncio.Event()
    nodes = []
    for _ in range(n):
        w = S.new_wallet()
        env.stake(w)
        nodes.append(S.SimNode(env.api, w, JOB, spec, policy=policy))
    return spec, nodes, [asyncio.create_task(x.run(stop)) for x in nodes], stop


async def test_cheater_is_audited_slashed_and_unpaid(env):
    cheater = {}

    def policy(node, task):
        if task.kind == "compute" and task.round_id.endswith("-1"):
            cheater.setdefault("addr", node.addr)
            return "cheat" if cheater["addr"] == node.addr else "ok"
        return "ok"

    spec, nodes, tasks, stop = await start_compute(env, policy=policy)
    try:
        # while the round is running, nothing about audits is visible
        live = await S.wait_for(lambda: _live(env))
        assert live["groups"] == [] and live["phase"] == "compute"
        job = await S.wait_rounds(env, 1)
    finally:
        await S.finish(tasks, stop)
    rnd = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()[0]
    assert rnd["phase"] == "done" and len(rnd["groups"]) == 6
    bad = [g for g in rnd["groups"] if not g["accepted"]]
    assert [g["members"] for g in bad] == [[cheater["addr"]]] and bad[0]["audited"]
    assert "audit mismatch" in bad[0]["reason"]
    slot = spec.reward_per_round // 6
    assert job["paid_total"] == str(slot * 5)
    n = (await env.api.get(f"/v1/nodes/{cheater['addr']}")).json()
    assert n["earned_total"] == "0" and n["rounds_rejected"] == 1
    # slash proposed on chain with a stored, hash-addressed evidence record
    assert env.chain.slash_count() == 1
    sl = env.chain.get_slash(1)
    assert sl["node"] == cheater["addr"] and sl["amount"] == env.chain.min_stake()
    rt = env.app.state.runtime
    row = rt.store.one("SELECT * FROM slashes")
    assert row["status"] == "proposed" and row["evidence"] == sl["evidence"]
    import hashlib
    assert "0x" + hashlib.sha256(row["record"].encode()).hexdigest() == row["evidence"]
    rec = json.loads(row["record"])
    assert rec["node"] == cheater["addr"] and rec["job_id"] == JOB and rec["relative_error"] > 0.01
    assert rt.evidence_path(row["evidence"]).exists()
    assert not any(x.errors for x in nodes), [x.errors for x in nodes]


async def _live(env):
    rows = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()
    return rows[0] if rows and rows[0]["phase"] == "compute" else None


async def test_outlier_is_force_audited_even_at_low_audit_rate(env):
    bad = {}

    def policy(node, task):
        if task.kind == "compute" and task.round_id.endswith("-1"):
            bad.setdefault("addr", node.addr)
            return "huge" if bad["addr"] == node.addr else "ok"
        return "ok"

    spec, nodes, tasks, stop = await start_compute(env, n=8, policy=policy, audit_rate=0.1)
    try:
        await S.wait_rounds(env, 1)
    finally:
        await S.finish(tasks, stop)
    rnd = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()[0]
    g = [g for g in rnd["groups"] if bad["addr"] in g["members"]][0]
    assert not g["accepted"] and g["audited"]
    assert env.chain.slash_count() == 1 and env.chain.get_slash(1)["node"] == bad["addr"]
    # only ceil(0.1*8)=1 random audit plus the forced one: most honest nodes were never audited
    assert sum(1 for x in rnd["groups"] if x["audited"]) <= 3


async def test_honest_round_passes_audits_and_model_improves(env):
    spec, nodes, tasks, stop = await start_compute(env, rounds=2)
    try:
        job = await S.wait_rounds(env, 2)
    finally:
        await S.finish(tasks, stop)
    assert env.chain.slash_count() == 0
    assert job["latest_val_accuracy"] > 0.9
    rnd = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()[0]
    assert all(g["accepted"] and g["audited"] for g in rnd["groups"])
    assert job["paid_total"] == str(spec.reward_per_round // 6 * 6 * 2)


async def test_shard_download_only_for_the_assigned_node(env):
    spec, nodes, tasks, stop = await start_compute(env)
    try:
        await S.wait_for(lambda: _live(env))
        stranger = S.new_wallet()
        env.stake(stranger)
        await env.api.call(stranger, "POST", "/v1/nodes/register", json_body={})
        r = await env.api.call(stranger, "GET", f"/v1/jobs/{JOB}/shards/0")
        assert r.status_code == 403
        r = await env.api.call(None, "GET", f"/v1/jobs/{JOB}/shards/0")
        assert r.status_code == 401
        await S.wait_rounds(env, 1)
    finally:
        await S.finish(tasks, stop)
