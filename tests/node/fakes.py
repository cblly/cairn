"""A scriptable, possibly malicious coordinator served through httpx.MockTransport."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import httpx
from eth_account.messages import encode_defunct
import numpy as np
from eth_account import Account

from cairn.chain.base import OnchainJob
from cairn.ml.data import Dataset, to_npz_bytes
from cairn.ml.models import init_params, num_params
from cairn.node.client import CoordinatorClient
from cairn.receipts import receipt_text
from cairn.protocol import (
    DPConfig, InfoResponse, JobMode, JobSpec, JobStatus, JobView, ModelSpec, NodeView, Task, TrainConfig,
)

COORD_KEY = b"\x07" * 32
COORD = Account.from_key(COORD_KEY).address.lower()
SPONSOR = "0x" + "5b" * 20
MODEL = ModelSpec(arch="logreg", input_shape=[4], num_classes=2)


def make_data(n=64, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(np.int64)
    x = (rng.normal(size=(n, 4)) + y[:, None] * 2).astype(np.float32)
    return Dataset(x=x, y=y)


SHARD = to_npz_bytes(make_data(32, 1))


def compute_spec(shard_hash: str | None = None) -> JobSpec:
    return JobSpec(
        name="t", mode=JobMode.COMPUTE, model=MODEL,
        train=TrainConfig(learning_rate=0.1, local_steps=2, batch_size=8),
        rounds=3, reward_per_round=10**18, min_nodes=1, max_nodes=3,
        validation_sha256="a" * 64, shard_sha256s=[shard_hash or hashlib.sha256(SHARD).hexdigest()],
    )


def private_spec(noise=1.0, sample_rate=0.2, delta=1e-5) -> JobSpec:
    return JobSpec(
        name="p", mode=JobMode.PRIVATE, model=MODEL,
        train=TrainConfig(learning_rate=0.1, local_steps=3, batch_size=8, sample_rate=sample_rate),
        dp=DPConfig(noise_multiplier=noise, clip_norm=1.0, delta=delta),
        rounds=3, reward_per_round=10**18, min_nodes=3, max_nodes=6, group_size=3,
        validation_sha256="a" * 64,
    )


class FakeChain:
    chain_id = 31337
    coordinator_address = COORD
    job_authority = COORD

    def __init__(self, spec: JobSpec, coordinator: str = COORD):
        self.spec = spec
        self.coordinator = coordinator
        self.spec_hash_override: str | None = None

    def get_job(self, job_id):
        return OnchainJob(job_id, SPONSOR, self.coordinator, self.spec_hash_override or self.spec.spec_hash(),
                          self.spec.reward_per_round, self.spec.rounds, False, False, "0x" + "0" * 64, 0)


@dataclass
class FakeCoordinator:
    spec: JobSpec
    info_address: str = COORD
    tasks: list[Task] = field(default_factory=list)
    model: bytes | None = None
    shard: bytes = SHARD
    receipt_key: bytes = COORD_KEY
    spec_after_first_task: JobSpec | None = None
    log: list[tuple[str, str]] = field(default_factory=list)
    posts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if self.model is None:
            self.model = init_params(self.spec.model, 0).astype("<f4").tobytes()
        self._served_task = False

    def _job_view(self, spec):
        return JobView(id=1, sponsor=SPONSOR, spec=spec, status=JobStatus.OPEN, rounds_completed=0,
                       model_version=0, paid_total=0, latest_val_loss=None, latest_val_accuracy=None,
                       waiting_nodes=0, created_at=time.time())

    def handler(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        self.log.append((req.method, path))

        def j(model):
            return httpx.Response(200, content=model.model_dump_json().encode(),
                                  headers={"content-type": "application/json"})

        if path == "/v1/info":
            return j(InfoResponse(coordinator=self.info_address, chain_id=31337, token=None,
                                  stake_registry=None, job_escrow=None, min_stake=0,
                                  job_authority=self.info_address))
        if path == "/v1/jobs/1":
            spec = self.spec_after_first_task if (self._served_task and self.spec_after_first_task) else self.spec
            return j(self._job_view(spec))
        if path == "/v1/nodes/register":
            a = req.headers["x-cairn-address"]
            return j(NodeView(address=a, device="cpu", stake=0, reputation=1.0, rounds_accepted=0,
                              rounds_rejected=0, rounds_dropped=0, earned_total=0, last_seen=0))
        if path.endswith("/join"):
            return httpx.Response(200, json={"ok": True})
        if path == "/v1/tasks/next":
            if self.tasks:
                self._served_task = True
                return j(self.tasks.pop(0))
            return j(Task(kind="job_done"))
        if path.endswith("/model"):
            return httpx.Response(200, content=self.model, headers={"X-Model-Version": req.url.params.get("version", "0")})
        if "/shards/" in path:
            return httpx.Response(200, content=self.shard)
        if req.method == "POST":
            self.posts[path] = self.posts.get(path, 0) + 1
            kind, rid = path.rsplit("/", 1)[1], path.split("/")[3]
            digest = hashlib.sha256(req.content).hexdigest()
            text = receipt_text(COORD, rid, req.headers["x-cairn-address"], kind, digest)
            sig = Account.sign_message(encode_defunct(text=text), self.receipt_key).signature.hex()
            return httpx.Response(200, json={"ok": True, "receipt": "0x" + sig.removeprefix("0x")})
        return httpx.Response(404, json={"detail": "nope"})

    def client(self) -> CoordinatorClient:
        return CoordinatorClient("http://fake", transport=httpx.MockTransport(self.handler))


def new_account():
    return Account.create()


def compute_task(rid="r1", **kw) -> Task:
    d = dict(kind="compute", job_id=1, round_id=rid, model_version=0, shard_index=0, seed=7)
    d.update(kw)
    return Task(**d)


__all__ = ["COORD", "FakeChain", "FakeCoordinator", "compute_spec", "private_spec", "make_data",
           "compute_task", "new_account", "num_params"]
