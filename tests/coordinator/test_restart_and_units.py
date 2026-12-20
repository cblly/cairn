from __future__ import annotations

import asyncio
import random

import cairn_coord_support as S
import numpy as np
import pytest
from conftest import make_chain, open_env

from cairn.audit import relative_error
from cairn.coordinator import rewards
from cairn.coordinator.engine import audit_candidates, choose_audits, make_groups
from cairn.protocol import MIN_GROUP_SIZE

JOB = 1


async def test_restart_loses_at_most_the_inflight_round(tmp_path):
    chain = make_chain()
    data = tmp_path / "d"
    async with open_env(data, chain) as env1:
        spec, nodes, tasks, stop = await S.start_private(env1, 3, rounds=2, group_size=3)
        try:
            job1 = await S.wait_rounds(env1, 1)
        finally:
            await S.finish(tasks, stop)
        rt = env1.app.state.runtime
        # leave an in-flight round behind, as a crash would
        rt.store.run(
            "INSERT INTO rounds(id, job_id, idx, phase, participants, groups, started_at)"
            " VALUES('1-99',1,1,'masked',3,'[]',0)"
        )
        paid1, ver1 = job1["paid_total"], job1["model_version"]
        node_before = (await env1.api.get(f"/v1/nodes/{nodes[0].addr}")).json()
    async with open_env(data, chain) as env2:
        job = (await env2.api.get(f"/v1/jobs/{JOB}")).json()
        assert job["rounds_completed"] >= 1 and job["status"] in ("open", "completed")
        assert int(job["paid_total"]) >= int(paid1) and job["model_version"] >= ver1
        rounds = (await env2.api.get(f"/v1/jobs/{JOB}/rounds")).json()
        assert next(r for r in rounds if r["id"] == "1-99")["phase"] == "failed"
        n = (await env2.api.get(f"/v1/nodes/{nodes[0].addr}")).json()
        assert int(n["earned_total"]) >= int(node_before["earned_total"])
        assert n["rounds_accepted"] >= node_before["rounds_accepted"]
        assert (await env2.api.get(f"/v1/jobs/{JOB}/model?version={ver1}")).content
        if job["status"] == "open":
            stop = asyncio.Event()
            sims = [S.SimNode(env2.api, nd.wallet, JOB, spec, data=nd.data) for nd in nodes]
            ts = [asyncio.create_task(s.run(stop)) for s in sims]
            try:
                done = await S.wait_rounds(env2, 2)
            finally:
                await S.finish(ts, stop)
            assert done["rounds_completed"] == 2
        job = (await env2.api.get(f"/v1/jobs/{JOB}")).json()
        slot = spec.reward_per_round // 3
        assert job["paid_total"] == str(slot * 3 * 2)  # no double counting across the restart
        total = sum(int(r["amount"]) for r in env2.app.state.runtime.store.all("SELECT amount FROM earnings"))
        assert total == slot * 6


def test_allocate_and_economics():
    assert rewards.allocate(100, 7, ["a", "b", "a"]) == {"a": 14, "b": 14}
    assert rewards.allocate(10, 3, []) == {}
    assert sum(rewards.allocate(10**18 + 7, 7, list("abcdefg")).values()) <= 10**18 + 7
    with pytest.raises(ValueError):
        rewards.allocate(10, 2, ["a", "b", "c"])
    assert rewards.slot_value(5, 0) == 0
    # audit_rate*slash > (1-audit_rate)*reward, strict and exact
    assert rewards.cheating_unprofitable(0.5, 11, 10)
    assert not rewards.cheating_unprofitable(0.5, 10, 10)
    assert not rewards.cheating_unprofitable(0.0, 10**30, 0)


@pytest.mark.parametrize("n", range(3, 40))
@pytest.mark.parametrize("size", [3, 4, 5, 8])
def test_groups_never_below_minimum(n, size):
    groups = make_groups([f"n{i}" for i in range(n)], size, random.Random(n))
    assert all(len(g) >= MIN_GROUP_SIZE for g in groups)
    assert sorted(x for g in groups for x in g) == sorted(f"n{i}" for i in range(n))


def test_groups_too_small_refused_and_shuffled():
    with pytest.raises(ValueError):
        make_groups(["a", "b"], 3)
    nodes = [f"n{i}" for i in range(12)]
    outs = {tuple(map(tuple, make_groups(nodes, 4))) for _ in range(5)}
    assert len(outs) > 1


def test_audit_selection():
    rng = np.random.default_rng(0)
    ups = {f"n{i}": rng.normal(0, 0.1, 50).astype(np.float32) for i in range(8)}
    ups["bad"] = (ups["n0"] * 500).astype(np.float32)
    ups["nan"] = np.full(50, np.nan, np.float32)
    assert {"bad", "nan"} <= audit_candidates(ups)
    assert "n1" not in audit_candidates(ups)
    sel = choose_audits(list(ups), 0.1, set())
    assert len(sel) == 1
    assert choose_audits(list(ups), 0.0, {"x"}) == {"x"}
    assert len(choose_audits(list(ups), 1.0, set())) == len(ups)
    a = np.ones(10, np.float32)
    assert relative_error(a, a) == 0 and relative_error(a * 1.5, a) == pytest.approx(0.5)
    assert relative_error(np.full(10, np.nan, np.float32), a) == float("inf")
