"""Lobby timing. The other tests use fast settings, which once hid a stall in the defaults."""

import asyncio
from types import SimpleNamespace

import pytest

from cairn.coordinator.engine import JobRunner
from cairn.coordinator.settings import Settings
from cairn.protocol import JobMode


@pytest.mark.parametrize("wait,poll", [(0.3, 0.3), (0.5, 0.1), (0.1, 0.5)])
async def test_lobby_wait_finishes_whatever_the_chain_poll_interval(tmp_path, wait, poll):
    async def chain_call(fn, *a):
        return fn(*a)

    runner = object.__new__(JobRunner)
    runner.job_id = 1
    runner.spec = SimpleNamespace(min_nodes=3, max_nodes=10, accepts_donations=False, mode=JobMode.PRIVATE)
    runner.lobby = {}
    runner.suspects = set
    runner.rt = SimpleNamespace(
        settings=Settings.for_tests(tmp_path, lobby_wait_s=wait, chain_poll_s=poll),
        chain_call=chain_call,
        accused=set,
        chain=SimpleNamespace(is_active_node=lambda a: True),
    )
    assert await asyncio.wait_for(runner._gather(), 5) is None  # empty lobby: go re-check the chain
    for a in "abc":
        runner.join(a)
    assert sorted(await asyncio.wait_for(runner._gather(), 5)) == ["a", "b", "c"]
