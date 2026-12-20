from __future__ import annotations

import time

import cairn_coord_support as S
import httpx
from conftest import make_chain

from cairn.coordinator.app import create_app
from cairn.coordinator.settings import Settings


async def test_info_is_public(env):
    r = await env.api.get("/v1/info")
    assert r.status_code == 200
    assert r.json()["coordinator"] == env.chain.coordinator_address
    assert r.json()["min_stake"] == str(env.chain.min_stake())


async def test_unsigned_request_rejected(env):
    r = await env.api.call(None, "POST", "/v1/nodes/register", json_body={})
    assert r.status_code == 401


async def test_signed_ok_and_replay_rejected(env):
    w = S.new_wallet()
    env.stake(w)
    h = S.headers(w, env.api.audience, "POST", "/v1/nodes/register", b"{}", nonce="n-0123456789")
    r1 = await env.client.post("/v1/nodes/register", content=b"{}", headers=h)
    assert r1.status_code == 200
    r2 = await env.client.post("/v1/nodes/register", content=b"{}", headers=h)
    assert r2.status_code == 401 and "nonce" in r2.json()["detail"]


async def test_bad_signatures(env):
    w, other = S.new_wallet(), S.new_wallet()
    env.stake(w)
    body = b"{}"
    # signed by somebody else
    h = S.headers(other, env.api.audience, "POST", "/v1/nodes/register", body)
    h["X-Cairn-Address"] = w.address.lower()
    assert (await env.client.post("/v1/nodes/register", content=body, headers=h)).status_code == 401
    # body tampered after signing
    h = S.headers(w, env.api.audience, "POST", "/v1/nodes/register", body)
    assert (await env.client.post("/v1/nodes/register", content=b'{"device":"cuda"}', headers=h)).status_code == 401
    # wrong audience (another coordinator)
    h = S.headers(w, "0x" + "11" * 20, "POST", "/v1/nodes/register", body)
    assert (await env.client.post("/v1/nodes/register", content=body, headers=h)).status_code == 401
    # wrong path
    h = S.headers(w, env.api.audience, "POST", "/v1/nodes/other", body)
    assert (await env.client.post("/v1/nodes/register", content=body, headers=h)).status_code == 401
    # garbage
    h = S.headers(w, env.api.audience, "POST", "/v1/nodes/register", body)
    h["X-Cairn-Signature"] = "0xdeadbeef"
    assert (await env.client.post("/v1/nodes/register", content=body, headers=h)).status_code == 401
    h = S.headers(w, env.api.audience, "POST", "/v1/nodes/register", body, nonce="short")
    assert (await env.client.post("/v1/nodes/register", content=body, headers=h)).status_code == 401


async def test_clock_window(env):
    w = S.new_wallet()
    env.stake(w)
    for skew in (-500, 500):
        r = await env.api.call(w, "POST", "/v1/nodes/register", json_body={}, ts=int(time.time()) + skew)
        assert r.status_code == 401, skew
    r = await env.api.call(w, "POST", "/v1/nodes/register", json_body={}, ts=int(time.time()) - 100)
    assert r.status_code == 200


async def test_register_needs_stake(env):
    w = S.new_wallet()
    r = await env.api.call(w, "POST", "/v1/nodes/register", json_body={})
    assert r.status_code == 403
    env.stake(w)
    r = await env.api.call(w, "POST", "/v1/nodes/register", json_body={"device": "cpu"})
    assert r.status_code == 200 and r.json()["address"] == w.address.lower()


async def test_body_size_limit_before_buffering(tmp_path):
    chain = make_chain()
    settings = Settings.for_tests(tmp_path / "d", max_json_body=2048)
    app = create_app(chain, settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            w = S.new_wallet()
            big = b"x" * 10_000
            # declared length
            h = S.headers(w, chain.coordinator_address, "POST", "/v1/nodes/register", big)
            assert (await c.post("/v1/nodes/register", content=big, headers=h)).status_code == 413

            # streamed without a content-length: must be cut off while reading
            consumed = 0

            async def gen():
                nonlocal consumed
                for _ in range(1000):
                    consumed += 1000
                    yield b"y" * 1000

            h = S.headers(w, chain.coordinator_address, "POST", "/v1/nodes/register", b"")
            r = await c.post("/v1/nodes/register", content=gen(), headers=h)
            assert r.status_code == 413
            assert consumed < 100_000


async def test_nonce_survives_restart(tmp_path):
    chain = make_chain()
    w = S.new_wallet()
    S.stake_tokens(chain, w.address)
    body = b"{}"
    h = S.headers(w, chain.coordinator_address, "POST", "/v1/nodes/register", body, nonce="persist-nonce-1")
    for expected in (200, 401):
        app = create_app(chain, Settings.for_tests(tmp_path / "d"))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
                assert (await c.post("/v1/nodes/register", content=body, headers=h)).status_code == expected


async def test_rate_limit(tmp_path):
    chain = make_chain()
    app = create_app(chain, Settings.for_tests(tmp_path / "d", rate_limit_requests=5))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            h = {}
            codes = []
            for _ in range(8):
                codes.append((await c.post("/v1/nodes/register", content=b"{}", headers=h)).status_code)
            assert 429 in codes and codes[0] == 401


def test_settings_env_override(tmp_path):
    s = Settings.from_env(
        {"CAIRN_PORT": "9001", "CAIRN_LOBBY_WAIT_S": "0.5", "CAIRN_CORS_ORIGINS": "http://a, http://b",
         "CAIRN_DATA_DIR": str(tmp_path)}
    )
    assert s.port == 9001 and s.lobby_wait_s == 0.5 and s.cors_origins == ["http://a", "http://b"]
    assert s.data_dir == tmp_path
