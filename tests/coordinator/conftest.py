from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import cairn_coord_support as S
from cairn_coord_support import stake_tokens

from cairn.coordinator.app import create_app
from cairn.coordinator.settings import Settings


def make_chain(**kw):
    from cairn.chain.memory import InMemoryChain

    kw.setdefault("min_stake", 1000 * 10**18)
    return InMemoryChain(**kw)


@dataclass
class Env:
    app: Any
    chain: Any
    api: S.Api
    settings: Settings
    client: httpx.AsyncClient

    def stake(self, wallet, amount: int | None = None) -> None:
        stake_tokens(self.chain, wallet.address, amount)


@asynccontextmanager
async def open_env(data_dir, chain=None, **settings_kw):
    chain = chain or make_chain()
    settings = Settings.for_tests(data_dir, **settings_kw)
    app = create_app(chain, settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            yield Env(app, chain, S.Api(c, chain.coordinator_address), settings, c)


@pytest.fixture
async def env(tmp_path):
    async with open_env(tmp_path / "data") as e:
        yield e
