from __future__ import annotations

import cairn_coord_support as S

from cairn.ml.data import to_npz_bytes
from cairn.protocol import JobMode


def body(spec, jid=1):
    return {"onchain_job_id": jid, "spec": spec.model_dump(mode="json")}


async def test_create_job_checks_chain(env):
    val = S.blobs(100, 1)
    spec = S.make_spec(JobMode.PRIVATE, val, min_nodes=3, max_nodes=3)
    sponsor, other = S.new_wallet(), S.new_wallet()
    jid = S.create_onchain(env.chain, sponsor.address, spec)
    post = lambda w, b: env.api.call(w, "POST", "/v1/jobs", json_body=b)

    assert (await post(sponsor, body(spec, 99))).status_code == 404  # unknown on chain
    assert (await post(other, body(spec, jid))).status_code == 403  # not the sponsor
    changed = S.make_spec(JobMode.PRIVATE, val, min_nodes=3, max_nodes=3, name="other")
    assert (await post(sponsor, body(changed, jid))).status_code == 400  # spec hash
    for kw in ({"reward": spec.reward_per_round + 1}, {"rounds": spec.rounds + 1},
               {"coordinator": "0x" + "22" * 20}, {"spec_hash": "0x" + "ab" * 32}):
        j2 = S.create_onchain(env.chain, sponsor.address, spec, **kw)
        assert (await post(sponsor, body(spec, j2))).status_code == 400, kw
    r = await post(sponsor, body(spec, jid))
    assert r.status_code == 200 and r.json()["status"] == "awaiting_data" and r.json()["id"] == jid
    assert (await post(sponsor, body(spec, jid))).status_code == 409  # duplicate
    # closing jobs are refused
    j3 = S.create_onchain(env.chain, sponsor.address, spec)
    env.chain.request_close(j3, sender=sponsor.address)
    assert (await post(sponsor, body(spec, j3))).status_code == 409
    # bad payload
    assert (await post(sponsor, {"onchain_job_id": 1, "spec": {"name": "x"}})).status_code == 422


async def test_compute_job_must_make_cheating_unprofitable(env):
    val = S.blobs(100, 1)
    shards = [S.blobs(50, i) for i in range(6)]
    sponsor = S.new_wallet()
    # reward 6e18/6 = 1e18 per node; slash 1000e18; audit_rate 0.0005 -> 0.5e18 < 0.9995e18
    weak = S.make_spec(JobMode.COMPUTE, val, shards, audit_rate=0.0005)
    jid = S.create_onchain(env.chain, sponsor.address, weak)
    r = await env.api.call(sponsor, "POST", "/v1/jobs", json_body=body(weak, jid))
    assert r.status_code == 400 and "profitable" in r.json()["detail"]
    strong = S.make_spec(JobMode.COMPUTE, val, shards, audit_rate=0.2)
    jid = S.create_onchain(env.chain, sponsor.address, strong)
    assert (await env.api.call(sponsor, "POST", "/v1/jobs", json_body=body(strong, jid))).status_code == 200
    # fewer shards than min_nodes can never run
    few = S.make_spec(JobMode.COMPUTE, val, shards[:3], audit_rate=0.2)
    jid = S.create_onchain(env.chain, sponsor.address, few)
    assert (await env.api.call(sponsor, "POST", "/v1/jobs", json_body=body(few, jid))).status_code == 400


async def test_uploads_are_hash_checked_and_job_opens_when_complete(env):
    val = S.blobs(100, 1)
    shards = [S.blobs(50, 10 + i) for i in range(6)]
    spec = S.make_spec(JobMode.COMPUTE, val, shards, audit_rate=0.5)
    sponsor, other = S.new_wallet(), S.new_wallet()
    jid = S.create_onchain(env.chain, sponsor.address, spec)
    await env.api.call(sponsor, "POST", "/v1/jobs", json_body=body(spec, jid))
    put = lambda w, path, b: env.api.call(w, "PUT", f"/v1/jobs/{jid}/{path}", body=b)
    # wrong sponsor
    assert (await put(other, "validation", to_npz_bytes(val))).status_code == 403
    # wrong bytes
    assert (await put(sponsor, "validation", to_npz_bytes(S.blobs(100, 2)))).status_code == 400
    assert (await put(sponsor, "validation", b"not an npz")).status_code == 400
    assert (await put(sponsor, "shards/99", to_npz_bytes(shards[0]))).status_code == 404
    assert (await put(sponsor, "shards/1", to_npz_bytes(shards[0]))).status_code == 400  # shard 0 into slot 1
    assert (await put(sponsor, "validation", to_npz_bytes(val))).json()["status"] == "awaiting_data"
    for i, s in enumerate(shards[:-1]):
        assert (await put(sponsor, f"shards/{i}", to_npz_bytes(s))).json()["status"] == "awaiting_data"
    # idempotent resubmission
    assert (await put(sponsor, "shards/0", to_npz_bytes(shards[0]))).status_code == 200
    r = await put(sponsor, "shards/5", to_npz_bytes(shards[5]))
    assert r.json()["status"] == "open"
    # joining before opening was impossible; now registered nodes may join
    w = S.new_wallet()
    env.stake(w)
    await env.api.call(w, "POST", "/v1/nodes/register", json_body={})
    assert (await env.api.call(w, "POST", f"/v1/jobs/{jid}/join")).status_code == 200
    assert (await env.api.get(f"/v1/jobs/{jid}")).json()["waiting_nodes"] == 1
    # model 0 is served
    m = await env.api.get(f"/v1/jobs/{jid}/model")
    assert m.status_code == 200 and m.headers["x-model-version"] == "0" and len(m.content) == 4 * 10
    assert (await env.api.get(f"/v1/jobs/{jid}/model?version=7")).status_code == 404


async def test_join_requires_open_job_and_registration(env):
    val = S.blobs(100, 1)
    spec = S.make_spec(JobMode.PRIVATE, val, min_nodes=3, max_nodes=3)
    sponsor = S.new_wallet()
    jid = S.create_onchain(env.chain, sponsor.address, spec)
    await env.api.call(sponsor, "POST", "/v1/jobs", json_body=body(spec, jid))
    w = S.new_wallet()
    env.stake(w)
    assert (await env.api.call(w, "POST", f"/v1/jobs/{jid}/join")).status_code == 403  # not registered
    await env.api.call(w, "POST", "/v1/nodes/register", json_body={})
    assert (await env.api.call(w, "POST", f"/v1/jobs/{jid}/join")).status_code == 409  # awaiting data
    assert (await env.api.call(w, "POST", "/v1/jobs/77/join")).status_code == 404


async def test_public_listings(env):
    r = await env.api.get("/v1/jobs")
    assert r.json() == []
    assert (await env.api.get("/v1/jobs/5")).status_code == 404
    assert (await env.api.get("/v1/nodes/0x123")).status_code == 400
    assert (await env.api.get("/v1/nodes/0x" + "ab" * 20)).status_code == 404
    st = (await env.api.get("/v1/stats")).json()
    assert st["jobs_total"] == 0 and st["nodes_total"] == 0
    assert (await env.api.get("/v1/payouts/0x" + "ab" * 20)).json() == []


class _Counting:
    """Async body that records how much the server pulled from it."""

    def __init__(self):
        self.sent = 0

    async def __aiter__(self):
        for _ in range(200):
            self.sent += 10_000
            yield b"z" * 10_000


async def test_strangers_rejected_before_body_is_read(env):
    val = S.blobs(100, 1)
    spec = S.make_spec(JobMode.PRIVATE, val, min_nodes=3, max_nodes=3)
    sponsor, stranger = S.new_wallet(), S.new_wallet()
    jid = S.create_onchain(env.chain, sponsor.address, spec)
    await env.api.call(sponsor, "POST", "/v1/jobs", json_body=body(spec, jid))
    gen = _Counting()
    h = S.headers(stranger, env.api.audience, "PUT", f"/v1/jobs/{jid}/validation", b"")
    r = await env.client.put(f"/v1/jobs/{jid}/validation", content=gen, headers=h)
    assert r.status_code == 403 and gen.sent <= 20_000
    # a forged claim of the sponsor's address still fails once the signature is checked
    h = S.headers(stranger, env.api.audience, "PUT", f"/v1/jobs/{jid}/validation", b"abc")
    h["X-Cairn-Address"] = sponsor.address.lower()
    r = await env.client.put(f"/v1/jobs/{jid}/validation", content=b"abc", headers=h)
    assert r.status_code == 401
