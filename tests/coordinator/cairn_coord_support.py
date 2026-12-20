"""Helpers for the coordinator tests: signing client, chain setup, simulated nodes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.ml.data import Dataset, to_npz_bytes
from cairn.ml.training import train_compute
from cairn.privacy.secagg import SecAggClient
from cairn.protocol import (
    DPConfig,
    JobMode,
    JobSpec,
    ModelSpec,
    SharesRequest,
    Task,
    TrainConfig,
    auth_message,
)

MODEL = ModelSpec(arch="logreg", input_shape=[4], num_classes=2)
TRAIN = TrainConfig(learning_rate=0.5, local_steps=15, batch_size=32, sample_rate=0.2)


def new_wallet():
    return Account.create()


def blobs(n: int, seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(np.int64)
    x = rng.normal(0, 0.7, (n, 4)).astype(np.float32)
    x[:, 0] += np.where(y == 1, 1.5, -1.5)
    return Dataset(x=x, y=y)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_spec(
    mode: JobMode,
    val: Dataset,
    shards: list[Dataset] | None = None,
    **kw: Any,
) -> JobSpec:
    base: dict[str, Any] = dict(
        name="t",
        mode=mode,
        model=MODEL,
        train=TRAIN,
        rounds=2,
        reward_per_round=6_000_000_000_000_000_007,  # not divisible by participants on purpose
        min_nodes=6,
        max_nodes=6,
        group_size=3,
        validation_sha256=sha(to_npz_bytes(val)),
    )
    if mode is JobMode.PRIVATE:
        base["dp"] = DPConfig(noise_multiplier=1.0, clip_norm=1.0, delta=1e-5)
    else:
        base["shard_sha256s"] = [sha(to_npz_bytes(s)) for s in shards or []]
        base["audit_rate"] = 1.0
    base.update(kw)
    return JobSpec(**base)


def headers(wallet, audience: str, method: str, target: str, body: bytes, *, ts=None, nonce=None):
    ts = str(int(time.time()) if ts is None else ts)
    nonce = nonce or secrets.token_hex(12)
    msg = auth_message(audience, method, target, ts, nonce, body)
    sig = Account.sign_message(encode_defunct(text=msg), wallet.key).signature.hex()
    return {
        "X-Cairn-Address": wallet.address.lower(),
        "X-Cairn-Timestamp": ts,
        "X-Cairn-Nonce": nonce,
        "X-Cairn-Signature": sig,
    }


class Api:
    def __init__(self, client: httpx.AsyncClient, audience: str) -> None:
        self.client = client
        self.audience = audience

    async def call(self, wallet, method, path, *, json_body=None, body: bytes | None = None,
                   query: dict | None = None, **hk) -> httpx.Response:
        if json_body is not None:
            body = json.dumps(json_body).encode() if not hasattr(json_body, "model_dump_json") \
                else json_body.model_dump_json().encode()
        body = body or b""
        target = path + (("?" + "&".join(f"{k}={v}" for k, v in query.items())) if query else "")
        h = headers(wallet, self.audience, method, target, body, **hk) if wallet else {}
        return await self.client.request(method, target, content=body, headers=h)

    async def get(self, path, **kw) -> httpx.Response:
        return await self.client.get(path, **kw)


def stake_tokens(chain, address: str, amount: int | None = None) -> None:
    amount = amount or chain.min_stake() * 2
    chain.fund(address, amount)
    chain.stake(address, amount)


def create_onchain(chain, sponsor: str, spec: JobSpec, **kw) -> int:
    """Escrow the job's budget on the in-memory chain, returning the job id."""
    total = spec.reward_per_round * spec.rounds * 2  # budget plus plenty for the fee
    chain.fund(sponsor, total)
    return chain.create_job(
        sponsor, kw.get("spec_hash", spec.spec_hash()), kw.get("reward", spec.reward_per_round),
        kw.get("rounds", spec.rounds), kw.get("coordinator", chain.coordinator_address),
    )


async def open_job(api: Api, chain, sponsor, spec: JobSpec, val: Dataset,
                   shards: list[Dataset] | None = None) -> int:
    job_id = create_onchain(chain, sponsor.address, spec)
    r = await api.call(sponsor, "POST", "/v1/jobs",
                       json_body={"onchain_job_id": job_id, "spec": spec.model_dump(mode="json")})
    assert r.status_code == 200, r.text
    r = await api.call(sponsor, "PUT", f"/v1/jobs/{job_id}/validation", body=to_npz_bytes(val))
    assert r.status_code == 200, r.text
    for i, s in enumerate(shards or []):
        r = await api.call(sponsor, "PUT", f"/v1/jobs/{job_id}/shards/{i}", body=to_npz_bytes(s))
        assert r.status_code == 200, r.text
    return job_id


@dataclass
class SimNode:
    api: Api
    wallet: Any
    job_id: int
    spec: JobSpec
    data: Dataset | None = None
    policy: Callable[[SimNode, Task], str] | None = None  # -> ok | drop | poison | cheat
    seen_tasks: list[str] = field(default_factory=list)
    errors: list[tuple[str, int, str]] = field(default_factory=list)
    skip: set[str] = field(default_factory=set)
    clients: dict[str, SecAggClient] = field(default_factory=dict)
    group_of: dict[str, int] = field(default_factory=dict)
    rounds_done: int = 0
    kept: dict[str, list[bytes]] = field(default_factory=dict)

    @property
    def addr(self) -> str:
        return self.wallet.address.lower()

    def _sign(self, msg: str) -> str:
        return Account.sign_message(encode_defunct(text=msg), self.wallet.key).signature.hex()

    async def _post(self, path: str, **kw) -> int:
        r = await self.api.call(self.wallet, "POST", path, **kw)
        if r.status_code != 200:
            self.errors.append((path, r.status_code, r.text))
        return r.status_code

    async def _model(self, version: int) -> np.ndarray:
        r = await self.api.get(f"/v1/jobs/{self.job_id}/model?version={version}")
        assert r.status_code == 200
        return np.frombuffer(r.content, "<f4").astype(np.float32)

    async def run(self, stop: asyncio.Event) -> None:
        r = await self.api.call(self.wallet, "POST", "/v1/nodes/register", json_body={})
        assert r.status_code == 200, r.text
        r = await self.api.call(self.wallet, "POST", f"/v1/jobs/{self.job_id}/join")
        assert r.status_code == 200, r.text
        while not stop.is_set():
            r = await self.api.call(self.wallet, "GET", "/v1/tasks/next", query={"job_id": self.job_id})
            if r.status_code != 200:
                self.errors.append(("tasks", r.status_code, r.text))
                await asyncio.sleep(0.05)
                continue
            task = Task.model_validate(r.json())
            if task.kind == "job_done":
                return
            if task.kind == "wait" or task.round_id in self.skip:
                await asyncio.sleep(task.retry_after)
                continue
            action = self.policy(self, task) if self.policy else "ok"
            if action == "drop":
                self.skip.add(task.round_id)
                continue
            self.seen_tasks.append(task.kind)
            await self._handle(task, action)
            await asyncio.sleep(0.01)

    def _honest_delta(self, params: np.ndarray, seed: int) -> np.ndarray:
        assert self.data is not None
        return train_compute(self.spec.model, params, self.data, self.spec.train, seed)

    async def _handle(self, task: Task, action: str) -> None:
        rid, gid = task.round_id, task.group_id
        if task.kind == "keys":
            c = SecAggClient(self.addr, rid, gid, self._sign)
            self.clients[rid] = c
            self.group_of[rid] = gid
            await self._post(f"/v1/rounds/{rid}/keys", json_body=c.advertise())
        elif task.kind == "shares":
            c = self.clients[rid]
            shares = c.make_shares(task.adverts)
            await self._post(f"/v1/rounds/{rid}/shares", json_body=SharesRequest(shares=shares))
        elif task.kind == "masked":
            c = self.clients[rid]
            params = await self._model(task.model_version)
            delta = self._honest_delta(params, int(self.addr[-4:], 16))
            if action == "poison":  # push hard the wrong way
                delta = (-100.0 * delta).astype(np.float32)
            masked = c.mask(delta, task.incoming_shares)
            await self._post(f"/v1/rounds/{rid}/masked", body=masked.astype("<u4").tobytes())
        elif task.kind == "unmask":
            c = self.clients[rid]
            await self._post(f"/v1/rounds/{rid}/unmask", json_body=c.unmask(task.survivors))
        elif task.kind == "compute":
            r = await self.api.call(self.wallet, "GET", f"/v1/jobs/{self.job_id}/shards/{task.shard_index}")
            assert r.status_code == 200, r.text
            from cairn.ml.data import from_npz_bytes
            shard = from_npz_bytes(r.content, self.spec.model)
            params = await self._model(task.model_version)
            kept: list[bytes] = []
            delta = train_compute(self.spec.model, params, shard, self.spec.train, task.seed,
                                  keep=lambda c: kept.append(c.astype("<f4").tobytes()))
            if action == "cheat":
                delta = (delta * -0.5).astype(np.float32)
            elif action == "huge":
                delta = (delta * 1000 + 5).astype(np.float32)
            raw = delta.astype("<f4").tobytes()
            kept[-1] = raw
            self.kept[rid] = kept
            chain = "".join(sha(k) for k in kept)
            await self._post(
                f"/v1/rounds/{rid}/compute?shard={task.shard_index}&seed={task.seed}&version={task.model_version}&chain={chain}",
                body=raw)
            self.rounds_done += 1
        elif task.kind == "reveal":
            kept = self.kept[rid]
            parts = [c for i in task.segments for c in (kept[i - 1] if i else bytes(len(kept[0])), kept[i])]
            await self._post(f"/v1/rounds/{rid}/checkpoints", body=b"".join(parts))


async def wait_for(pred: Callable[[], Any], timeout: float = 30.0, step: float = 0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if asyncio.iscoroutine(v):
            v = await v
        if v:
            return v
        await asyncio.sleep(step)
    raise AssertionError("timed out waiting for condition")


async def job_status(api: Api, job_id: int) -> dict:
    return (await api.get(f"/v1/jobs/{job_id}")).json()


async def start_private(env, n_nodes, *, min_nodes=None, rounds=2, policy=None, **spec_kw):
    JOB_ID = 1
    val = blobs(300, 1)
    spec = make_spec(JobMode.PRIVATE, val, rounds=rounds, min_nodes=min_nodes or n_nodes,
                       max_nodes=n_nodes, **spec_kw)
    sponsor = new_wallet()
    assert await open_job(env.api, env.chain, sponsor, spec, val) == JOB_ID
    stop = asyncio.Event()
    nodes = []
    for i in range(n_nodes):
        w = new_wallet()
        env.stake(w)
        nodes.append(SimNode(env.api, w, JOB_ID, spec, data=blobs(120, 100 + i), policy=policy))
    tasks = [asyncio.create_task(n.run(stop)) for n in nodes]
    return spec, nodes, tasks, stop


async def finish(tasks, stop):
    stop.set()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def wait_rounds(env, rounds_completed, timeout=60, job_id=1):
    async def ok():
        j = await job_status(env.api, job_id)
        return j["rounds_completed"] >= rounds_completed and j
    return await wait_for(ok, timeout)


