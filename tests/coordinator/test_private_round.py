from __future__ import annotations

import cairn_coord_support as S
import numpy as np
import pytest

from cairn.protocol import MIN_GROUP_SIZE, JobMode

JOB = 1
start_private = S.start_private
finish = S.finish
wait_rounds = S.wait_rounds


async def test_full_private_job_pays_and_improves_model(env):
    spec, nodes, tasks, stop = await start_private(env, 7, rounds=2)  # 7 -> groups of 4 and 3 (remainder merged)
    try:
        job = await wait_rounds(env, 2)
        await S.wait_for(lambda: S.job_status(env.api, JOB))
        async def completed():
            return (await S.job_status(env.api, JOB))["status"] == "completed"
        await S.wait_for(completed)
    finally:
        await finish(tasks, stop)
    assert job["model_version"] == 2 and job["rounds_completed"] == 2
    rounds = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()
    assert len(rounds) == 2 and all(r["phase"] == "done" for r in rounds)
    sizes = sorted(len(g["members"]) for g in rounds[0]["groups"])
    assert sizes == [3, 4] and min(sizes) >= MIN_GROUP_SIZE
    assert all(g["accepted"] and not g["audited"] for g in rounds[0]["groups"])
    # model got better on validation data
    assert rounds[0]["val_loss"] < 0.69 and job["latest_val_accuracy"] > 0.9
    # rewards: slot = pool // 7, every survivor paid each round, remainder stays in escrow
    slot = spec.reward_per_round // 7
    paid = job["paid_total"]
    assert paid == str(slot * 7 * 2)
    assert int(paid) <= spec.reward_per_round * 2
    for n in nodes:
        r = await env.api.get(f"/v1/nodes/{n.addr}")
        assert r.json()["earned_total"] == str(slot * 2)
        assert r.json()["reputation"] > 0.5 and r.json()["rounds_accepted"] == 2
    stats = (await env.api.get("/v1/stats")).json()
    assert stats["rewards_allocated"] == paid and stats["rounds_completed"] == 2
    assert not any(n.errors for n in nodes), [n.errors for n in nodes]


@pytest.mark.parametrize("phase", ["keys", "shares", "masked", "unmask"])
async def test_one_dropout_in_each_phase(env, phase):
    dropper = {}

    def policy(node, task):
        if task.kind == phase and task.round_id.endswith("-1"):
            dropper.setdefault("addr", node.addr)
            return "drop" if dropper["addr"] == node.addr else "ok"
        return "ok"

    spec, nodes, tasks, stop = await start_private(env, 6, rounds=1, group_size=6, policy=policy)
    try:
        job = await wait_rounds(env, 1)
    finally:
        await finish(tasks, stop)
    assert job["rounds_completed"] == 1
    slot = spec.reward_per_round // 6  # six were assigned
    d = (await env.api.get(f"/v1/nodes/{dropper['addr']}")).json()
    if phase == "unmask":
        # its masked vector is already inside the sum, so the work is paid
        assert job["paid_total"] == str(slot * 6) and d["earned_total"] == str(slot)
    else:
        assert job["paid_total"] == str(slot * 5)
        assert d["earned_total"] == "0" and d["rounds_dropped"] == 1 and d["reputation"] < 0.5
    first = [r for r in (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json() if r["id"].endswith("-1")][0]
    assert first["groups"][0]["accepted"] is True


async def test_group_failure_is_isolated(env):
    """A group of three losing one node falls below its threshold; the other group still counts."""
    state = {"group": None, "addr": None}

    def policy(node, task):
        if task.kind == "masked" and task.round_id.endswith("-1"):
            if state["group"] is None:
                state["group"], state["addr"] = task.group_id, node.addr
            if task.group_id == state["group"] and state["addr"] == node.addr:
                return "drop"
        return "ok"

    spec, nodes, tasks, stop = await start_private(env, 6, rounds=1, policy=policy)
    try:
        job = await wait_rounds(env, 1)
    finally:
        await finish(tasks, stop)
    rounds = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()
    first = [r for r in rounds if r["id"].endswith("-1")][0]
    assert first["phase"] == "done"
    outcomes = sorted(g["accepted"] for g in first["groups"])
    assert outcomes == [False, True]
    bad = [g for g in first["groups"] if not g["accepted"]][0]
    assert "threshold" in bad["reason"]
    slot = spec.reward_per_round // 6
    # the two who delivered are paid the base part of their slot; the one who left gets nothing
    bonus = slot * spec.contribution_pct // 100
    assert job["paid_total"] == str(slot * 3 + (slot - bonus) * 2)
    assert bad["fault"] == "dropout" and state["addr"] not in bad["survivors"] and len(bad["survivors"]) == 2


async def test_poisoned_group_is_rejected(env):
    state = {"addr": None}

    def policy(node, task):
        if task.kind == "masked" and task.round_id.endswith("-1"):
            state["addr"] = state["addr"] or node.addr
            return "poison" if state["addr"] == node.addr else "ok"
        return "ok"

    spec, nodes, tasks, stop = await start_private(env, 6, rounds=1, policy=policy)
    try:
        job = await wait_rounds(env, 1)
    finally:
        await finish(tasks, stop)
    first = [r for r in (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json() if r["id"].endswith("-1")][0]
    rejected = [g for g in first["groups"] if not g["accepted"]]
    assert len(rejected) == 1 and "validation loss" in rejected[0]["reason"]
    assert state["addr"] in rejected[0]["members"]
    slot = spec.reward_per_round // 6
    # one round cannot tell the three apart, so they share the blame; nobody loses everything
    assert slot * 3 < int(job["paid_total"]) < slot * 5
    p = (await env.api.get(f"/v1/nodes/{state['addr']}")).json()
    assert 0 < int(p["earned_total"]) < slot * 2 // 3 and p["rounds_rejected"] == 1 and p["reputation"] < 0.5
    # the poisoned vector never entered the model
    model = np.frombuffer((await env.api.get(f"/v1/jobs/{JOB}/model")).content, "<f4")
    assert float(np.abs(model).max()) < 10


async def test_all_groups_fail_round_is_retried(env):

    def policy(node, task):
        if task.kind == "keys" and task.round_id.endswith("-1"):
            return "drop"  # nobody answers in the first attempt
        return "ok"

    spec, nodes, tasks, stop = await start_private(env, 6, rounds=1, policy=policy)
    try:
        job = await wait_rounds(env, 1)
    finally:
        await finish(tasks, stop)
    rounds = (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()
    assert [r["phase"] for r in rounds][-1] == "failed"
    assert rounds[0]["phase"] == "done" and rounds[0]["index"] == 0
    assert job["paid_total"] == str(spec.reward_per_round // 6 * 6)


async def test_membership_phase_and_duplicates(env):
    from cairn.privacy.secagg import SecAggClient

    spec, nodes, tasks, stop = await start_private(env, 6, rounds=1, policy=lambda n, t: "drop")
    try:
        async def live():
            return (await env.api.get(f"/v1/jobs/{JOB}/rounds")).json()
        rounds = await S.wait_for(live)
        rid = rounds[0]["id"]
        outsider = S.new_wallet()
        env.stake(outsider)
        await env.api.call(outsider, "POST", "/v1/nodes/register", json_body={})
        c = SecAggClient(outsider.address.lower(), rid, 0, lambda m: "0x")
        r = await env.api.call(outsider, "POST", f"/v1/rounds/{rid}/keys", json_body=c.advertise())
        assert r.status_code == 403
        # wrong phase
        r = await env.api.call(outsider, "POST", f"/v1/rounds/{rid}/masked", body=b"\0" * 40)
        assert r.status_code in (403, 409)
        # a stranger cannot make the server buffer a big masked upload
        sent = {"n": 0}

        async def big():
            for _ in range(100):
                sent["n"] += 10_000
                yield b"q" * 10_000

        h = S.headers(outsider, env.api.audience, "POST", f"/v1/rounds/{rid}/masked", b"")
        r = await env.client.post(f"/v1/rounds/{rid}/masked", content=big(), headers=h)
        assert r.status_code == 403 and sent["n"] <= 20_000
        # unknown round
        r = await env.api.call(outsider, "POST", "/v1/rounds/999-9/keys", json_body=c.advertise())
        assert r.status_code == 404
    finally:
        await finish(tasks, stop)


async def test_duplicates_idempotent_or_conflict(env):

    def policy(node, task):
        return "ok"

    spec, nodes, tasks, stop = await start_private(env, 6, rounds=1, group_size=6)
    try:
        await wait_rounds(env, 1)
    finally:
        await finish(tasks, stop)
    # after the round everything is closed: resubmission is refused, not applied
    r = await env.api.call(nodes[0].wallet, "POST", "/v1/rounds/1-1/keys", json_body={})
    assert r.status_code == 409


async def test_duplicate_submission_semantics_live(env):
    """Identical resubmission is a no-op (200); a different payload for the same slot is 409."""
    from cairn.privacy.secagg import SecAggClient

    val = S.blobs(300, 1)
    spec = S.make_spec(JobMode.PRIVATE, val, rounds=1, min_nodes=3, max_nodes=3, group_size=3)
    assert await S.open_job(env.api, env.chain, S.new_wallet(), spec, val) == JOB
    wallets = [S.new_wallet() for _ in range(3)]
    for w in wallets:
        env.stake(w)
        await env.api.call(w, "POST", "/v1/nodes/register", json_body={})
        await env.api.call(w, "POST", f"/v1/jobs/{JOB}/join")
    tasks = []
    for w in wallets:
        t = await S.wait_for(lambda w=w: poll(env, w))
        tasks.append(t)
    rid = tasks[0].round_id
    c0 = SecAggClient(wallets[0].address.lower(), rid, tasks[0].group_id,
                      lambda m: S.Account.sign_message(S.encode_defunct(text=m), wallets[0].key).signature.hex())
    adv = c0.advertise()
    assert (await env.api.call(wallets[0], "POST", f"/v1/rounds/{rid}/keys", json_body=adv)).status_code == 200
    assert (await env.api.call(wallets[0], "POST", f"/v1/rounds/{rid}/keys", json_body=adv)).status_code == 200
    c0b = SecAggClient(wallets[0].address.lower(), rid, tasks[0].group_id,
                       lambda m: S.Account.sign_message(S.encode_defunct(text=m), wallets[0].key).signature.hex())
    r = await env.api.call(wallets[0], "POST", f"/v1/rounds/{rid}/keys", json_body=c0b.advertise())
    assert r.status_code == 409
    # an advert for someone else's address is refused
    other = SecAggClient(wallets[1].address.lower(), rid, tasks[0].group_id,
                         lambda m: S.Account.sign_message(S.encode_defunct(text=m), wallets[1].key).signature.hex())
    r = await env.api.call(wallets[0], "POST", f"/v1/rounds/{rid}/keys", json_body=other.advertise())
    assert r.status_code in (400, 409)


async def poll(env, w):
    from cairn.protocol import Task
    r = await env.api.call(w, "GET", "/v1/tasks/next", query={"job_id": JOB})
    t = Task.model_validate(r.json())
    return t if t.kind == "keys" else None


async def test_inactive_stake_cannot_join(env):
    val = S.blobs(300, 1)
    spec = S.make_spec(JobMode.PRIVATE, val, min_nodes=3, max_nodes=3, group_size=3)
    assert await S.open_job(env.api, env.chain, S.new_wallet(), spec, val) == JOB
    w = S.new_wallet()
    env.stake(w)
    assert (await env.api.call(w, "POST", "/v1/nodes/register", json_body={})).status_code == 200
    env.chain.request_unstake(w.address, env.chain.stake_of(w.address))
    assert (await env.api.call(w, "POST", f"/v1/jobs/{JOB}/join")).status_code == 403
    nobody = S.new_wallet()
    assert (await env.api.call(nobody, "POST", f"/v1/jobs/{JOB}/join")).status_code == 403
