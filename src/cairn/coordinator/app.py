"""FastAPI application factory for the Cairn coordinator."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import sqlite3
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import TypeVar

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ValidationError

from cairn.chain.base import ChainClient
from cairn.chain.witness import root_digest, signer_of, slash_digest
from cairn.ml.data import DataError, from_npz_bytes
from cairn.ml.models import num_base_params, num_params
from cairn.protocol import (
    Ack,
    Complaint,
    CreateJobRequest,
    InfoResponse,
    JobMode,
    JobStatus,
    JobView,
    KeyAdvert,
    NodeView,
    PayoutClaim,
    RegisterNodeRequest,
    RootRequest,
    RoundView,
    SharesRequest,
    SlashRequest,
    StatsResponse,
    Task,
    UnmaskReveal,
    WitnessSignature,
    WitnessWork,
)

from . import rewards
from cairn.donation import valid_pledge
from cairn.receipts import receipt_text

from .auth import NonceStore, RateLimiter, path_and_query, read_body, verify_signed
from .engine import JobRunner
from .payouts import PayoutService
from .runtime import Reject, Runtime, atomic_write
from .settings import Settings
from .transfers import add_transfer_routes

log = logging.getLogger("cairn.coordinator")
M = TypeVar("M", bound=BaseModel)
_HEX_ADDR_LEN = 42


def create_app(chain: ChainClient, settings: Settings) -> FastAPI:
    rt = Runtime(chain, settings)
    chain_client = chain
    nonces = NonceStore(rt.nonce_store, settings.auth_window_s)
    limiter = RateLimiter(settings.rate_limit_requests, settings.rate_limit_window_s)
    payouts = PayoutService(rt)

    def start_runner(job_id: int) -> None:
        if job_id in rt.runners:
            return
        runner = JobRunner(rt, job_id)
        rt.runners[job_id] = runner
        runner.start()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        n = rt.recover_after_restart()
        if n:
            log.info("marked %d in-flight round(s) failed after restart", n)
        for row in rt.store.all("SELECT * FROM jobs WHERE status IN ('awaiting_data','open')"):
            spec = rt.spec_of(row)
            if row["status"] == JobStatus.AWAITING_DATA.value and rt.data_complete(row["id"], spec):
                rt.set_status(row["id"], JobStatus.OPEN)
            if rt.job_row(row["id"])["status"] == JobStatus.OPEN.value:
                rt.ensure_initial_model(row["id"], spec)
                start_runner(row["id"])
        payouts.start()
        try:
            yield
        finally:
            await payouts.stop()
            for runner in list(rt.runners.values()):
                await runner.stop()
            rt.runners.clear()
            rt.store.close()
            rt.nonce_store.close()

    app = FastAPI(title="Cairn coordinator", version="0.1.0", lifespan=lifespan)
    app.state.runtime = rt
    app.state.payouts = payouts
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "PUT"],
            allow_headers=["*"],
            expose_headers=["X-Model-Version"],
        )

    @app.exception_handler(Reject)
    async def _reject(_: Request, exc: Reject) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status)

    # ------------------------------------------------------------------ helpers

    def throttle(request: Request) -> None:
        host = request.client.host if request.client else "unknown"
        if not limiter.allow("ip:" + host):
            raise HTTPException(429, "rate limit exceeded")

    async def signed(
        request: Request, limit: int | None = None, claimed_ok: Callable[[str], bool] | None = None
    ) -> tuple[str, bytes]:
        throttle(request)
        if claimed_ok is not None:
            # The claimed address is unauthenticated: this only stops strangers from making us
            # buffer large bodies. The signature is still verified after reading.
            claimed = (request.headers.get("x-cairn-address") or "").lower()
            if claimed and not claimed_ok(claimed):
                raise HTTPException(403, "not permitted to upload here")
        body = await read_body(request, settings.max_json_body if limit is None else limit)
        address = verify_signed(request, body, rt.audience, nonces, settings.auth_window_s)
        if not limiter.allow("addr:" + address):
            raise HTTPException(429, "rate limit exceeded")
        return address, body

    def parse(model: type[M], body: bytes) -> M:
        try:
            return model.model_validate_json(body)
        except ValidationError as exc:
            msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise HTTPException(422, msg or "invalid body") from None

    async def on_chain(fn, *args):
        try:
            return await rt.chain_call(fn, *args)
        except Exception as exc:
            log.warning("chain call failed: %s", exc)
            raise HTTPException(503, "chain unavailable") from None

    def get_job(job_id: int):
        row = rt.job_row(job_id)
        if row is None:
            raise HTTPException(404, "no such job")
        return row

    def registered(address: str) -> None:
        row = rt.node_row(address)
        if row is None:
            raise HTTPException(403, "register this node first")
        if row["banned"]:
            raise HTTPException(403, "this node sent made-up results and is no longer accepted")
        rt.touch(address)

    def staked(address: str) -> None:
        """For what donors may not do, as their identities cost nothing."""
        registered(address)
        if rt.donors([address]):
            raise HTTPException(403, "this needs a node with a stake")

    def sponsor_of(row, address: str) -> None:
        if row["sponsor"] != address:
            raise HTTPException(403, "only the job's sponsor may do this")

    def parse_address(address: str) -> str:
        if len(address) != _HEX_ADDR_LEN or not address.lower().startswith("0x"):
            raise HTTPException(400, "bad address")
        try:
            int(address, 16)
        except ValueError:
            raise HTTPException(400, "bad address") from None
        return address.lower()

    def find_round(round_id: str):
        try:
            job_id = int(round_id.split("-", 1)[0])
        except ValueError:
            raise HTTPException(404, "no such round") from None
        runner = rt.runners.get(job_id)
        rnd = runner.round if runner else None
        if rnd is not None and rnd.id == round_id:
            return rnd
        if rt.store.one("SELECT 1 FROM rounds WHERE id=?", (round_id,)):
            raise HTTPException(409, "round is finished")
        raise HTTPException(404, "no such round")

    # ------------------------------------------------------------------ public info

    @app.get("/v1/info", response_model=InfoResponse)
    async def info() -> InfoResponse:
        min_stake = await on_chain(chain.min_stake)
        return InfoResponse(
            coordinator=chain.coordinator_address,
            chain_id=chain.chain_id,
            token=chain.token_address,
            stake_registry=chain.stake_registry_address,
            job_escrow=chain.job_escrow_address,
            job_authority=chain.job_authority,
            witness_gate=chain.witness_gate_address,
            witnesses=await on_chain(chain.witnesses),
            witness_threshold=await on_chain(chain.witness_threshold),
            min_stake=min_stake,
        )

    @app.get("/v1/stats", response_model=StatsResponse)
    async def stats() -> StatsResponse:
        s = rt.store
        online = s.one(
            "SELECT COUNT(*) n FROM nodes WHERE last_seen>=?", (time.time() - settings.online_window_s,)
        )["n"]
        jobs = s.all("SELECT status, rounds_completed, paid_total FROM jobs")
        return StatsResponse(
            nodes_online=online,
            nodes_total=s.one("SELECT COUNT(*) n FROM nodes")["n"],
            jobs_open=sum(1 for j in jobs if j["status"] == JobStatus.OPEN.value),
            jobs_total=len(jobs),
            rounds_completed=sum(j["rounds_completed"] for j in jobs),
            rewards_allocated=sum(int(j["paid_total"]) for j in jobs),
        )

    # ------------------------------------------------------------------ jobs

    @app.get("/v1/jobs", response_model=list[JobView])
    async def list_jobs() -> list[JobView]:
        return [rt.job_view(r) for r in rt.store.all("SELECT * FROM jobs ORDER BY id DESC")]

    @app.get("/v1/jobs/{job_id}", response_model=JobView)
    async def job_detail(job_id: int) -> JobView:
        return rt.job_view(get_job(job_id))

    @app.post("/v1/jobs", response_model=JobView)
    async def create_job(request: Request) -> JobView:
        sponsor, body = await signed(request)
        req = parse(CreateJobRequest, body)
        spec = req.spec
        onchain = await on_chain(chain.get_job, req.onchain_job_id)
        if onchain is None:
            raise HTTPException(404, "no such job on chain")
        if onchain.sponsor.lower() != sponsor:
            raise HTTPException(403, "signer is not the on-chain sponsor")
        if onchain.coordinator.lower() != chain.job_authority.lower():
            raise HTTPException(400, "job is assigned to a different coordinator")
        if onchain.spec_hash.lower() != spec.spec_hash():
            raise HTTPException(400, "spec hash does not match the on-chain commitment")
        if onchain.reward_per_round != spec.reward_per_round:
            raise HTTPException(400, "reward_per_round does not match the escrow")
        if onchain.rounds != spec.rounds:
            raise HTTPException(400, "rounds does not match the escrow")
        if onchain.closing or onchain.closed:
            raise HTTPException(409, "job is closing or closed on chain")
        try:
            n_params = num_params(spec.model)
        except Exception:
            raise HTTPException(400, "unsupported model spec") from None
        if n_params > settings.max_params:
            raise HTTPException(400, f"model has {n_params} parameters; limit is {settings.max_params}")
        if num_base_params(spec.model) * 4 > settings.max_base_bytes:
            raise HTTPException(400, f"base model exceeds the limit of {settings.max_base_bytes} bytes")
        if spec.mode is JobMode.COMPUTE:
            if len(spec.shard_sha256s) > settings.max_shards:
                raise HTTPException(400, "too many shards")
            if len(spec.shard_sha256s) < spec.min_nodes:
                raise HTTPException(400, "compute jobs need at least min_nodes shards")
            min_stake = int(await on_chain(chain.min_stake))
            reward = spec.reward_per_round // spec.min_nodes
            if not rewards.cheating_unprofitable(spec.audit_rate, min_stake, reward):
                raise HTTPException(
                    400,
                    "cheating would be profitable: need audit_rate * slash > (1 - audit_rate) * reward "
                    f"with slash={min_stake}, reward={reward}",
                )
        try:
            rt.store.run(
                "INSERT INTO jobs(id, sponsor, spec, status, created_at) VALUES(?,?,?,?,?)",
                (
                    onchain.job_id,
                    sponsor,
                    spec.model_dump_json(),
                    JobStatus.AWAITING_DATA.value,
                    time.time(),
                ),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "job already registered") from None
        return rt.job_view(get_job(onchain.job_id))

    def open_if_complete(job_id: int, spec) -> bool:
        return rt.data_complete(job_id, spec) and bool(
            rt.store.run("UPDATE jobs SET status='open' WHERE id=? AND status='awaiting_data'", (job_id,))
        )

    @app.put("/v1/jobs/{job_id}/base", response_model=JobView)
    async def put_base(job_id: int, request: Request) -> JobView:
        """Frozen pretrained weights. Too large for memory, so hashed while streaming to disk."""
        row = get_job(job_id)
        spec = rt.spec_of(row)
        want = num_base_params(spec.model) * 4
        if spec.model.base_sha256 is None:
            raise HTTPException(404, "this job has no base model")
        throttle(request)
        if (request.headers.get("x-cairn-address") or "").lower() != row["sponsor"]:
            raise HTTPException(403, "only the job's sponsor may do this")
        path = rt.base_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"base.upload-{secrets.token_hex(8)}")
        digest, size = hashlib.sha256(), 0
        try:
            with open(tmp, "wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > want:
                        raise HTTPException(413, f"base model must be exactly {want} bytes")
                    digest.update(chunk)
                    await asyncio.to_thread(fh.write, chunk)
            sponsor_of(row, verify_signed(request, digest.hexdigest(), rt.audience, nonces, settings.auth_window_s))
            if size != want or digest.hexdigest() != spec.model.base_sha256:
                raise HTTPException(400, "base model does not match the committed hash")
            if not np.isfinite(np.memmap(tmp, dtype="<f4", mode="r")).all():
                raise HTTPException(400, "base model contains NaN or infinity")
            if not path.exists():
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        if open_if_complete(job_id, spec):
            await asyncio.to_thread(rt.ensure_initial_model, job_id, spec)
            start_runner(job_id)
        return rt.job_view(get_job(job_id))

    @app.get("/v1/jobs/{job_id}/base")
    async def get_base(job_id: int, request: Request) -> Response:
        address, _ = await signed(request)
        if address not in await on_chain(chain.witnesses):
            registered(address)
        get_job(job_id)
        if not rt.base_path(job_id).exists():
            raise HTTPException(404, "this job has no base model")
        return FileResponse(rt.base_path(job_id), media_type="application/octet-stream")

    async def accept_data(job_id: int, request: Request, expected_sha: str, path, kind: str) -> JobView:
        row = get_job(job_id)
        sponsor, body = await signed(
            request, settings.max_upload_bytes, lambda a: a == row["sponsor"]
        )
        sponsor_of(row, sponsor)
        if row["status"] in (JobStatus.COMPLETED.value, JobStatus.CANCELLED.value):
            raise HTTPException(409, "job is finished")
        spec = rt.spec_of(row)
        if hashlib.sha256(body).hexdigest() != expected_sha:
            raise HTTPException(400, f"{kind} does not match the committed hash")
        try:
            await asyncio.to_thread(from_npz_bytes, body, spec.model)
        except (DataError, ValueError) as exc:
            raise HTTPException(400, f"invalid {kind}: {exc}") from None
        if not path.exists():
            await asyncio.to_thread(atomic_write, path, body)
        if open_if_complete(job_id, spec):
            await asyncio.to_thread(rt.ensure_initial_model, job_id, spec)
            start_runner(job_id)
        return rt.job_view(get_job(job_id))

    @app.put("/v1/jobs/{job_id}/validation", response_model=JobView)
    async def put_validation(job_id: int, request: Request) -> JobView:
        spec = rt.spec_of(get_job(job_id))
        return await accept_data(
            job_id, request, spec.validation_sha256, rt.validation_path(job_id), "validation data"
        )

    @app.put("/v1/jobs/{job_id}/shards/{index}", response_model=JobView)
    async def put_shard(job_id: int, index: int, request: Request) -> JobView:
        spec = rt.spec_of(get_job(job_id))
        if not 0 <= index < len(spec.shard_sha256s):
            raise HTTPException(404, "no such shard")
        return await accept_data(
            job_id, request, spec.shard_sha256s[index], rt.shard_path(job_id, index), "shard"
        )

    @app.get("/v1/jobs/{job_id}/shards/{index}")
    async def get_shard(job_id: int, index: int, request: Request) -> Response:
        address, _ = await signed(request)
        registered(address)
        row = get_job(job_id)
        spec = rt.spec_of(row)
        if spec.mode is not JobMode.COMPUTE or not 0 <= index < len(spec.shard_sha256s):
            raise HTTPException(404, "no such shard")
        runner = rt.runners.get(job_id)
        rnd = runner.round if runner else None
        if rnd is None or rnd.assign.get(address, (None,))[0] != index:
            raise HTTPException(403, "this shard is not assigned to you in the current round")
        try:
            data = await asyncio.to_thread(rt.shard_path(job_id, index).read_bytes)
        except FileNotFoundError:
            raise HTTPException(404, "shard missing") from None
        return Response(data, media_type="application/octet-stream")

    @app.get("/v1/jobs/{job_id}/model")
    async def get_model(job_id: int, version: int | None = Query(default=None, ge=0)) -> Response:
        row = get_job(job_id)
        v = row["model_version"] if version is None else version
        data = await asyncio.to_thread(rt.load_model_bytes, job_id, v)
        if data is None:
            raise HTTPException(404, "no such model version")
        return Response(
            data, media_type="application/octet-stream", headers={"X-Model-Version": str(v)}
        )

    @app.get("/v1/jobs/{job_id}/rounds", response_model=list[RoundView])
    async def job_rounds(job_id: int) -> list[RoundView]:
        get_job(job_id)
        rows = rt.store.all(
            "SELECT * FROM rounds WHERE job_id=? ORDER BY started_at DESC, rowid DESC LIMIT 500", (job_id,)
        )
        return [rt.round_view(r) for r in rows]

    # ------------------------------------------------------------------ nodes

    def _node_views(rows) -> list[NodeView]:
        return [rt.node_view(r, chain.stake_of(r["address"])) for r in rows]

    @app.get("/v1/nodes", response_model=list[NodeView])
    async def list_nodes() -> list[NodeView]:
        rows = rt.store.all("SELECT * FROM nodes ORDER BY last_seen DESC LIMIT 500")
        return await on_chain(_node_views, rows)

    @app.get("/v1/nodes/{address}", response_model=NodeView)
    async def node_detail(address: str) -> NodeView:
        row = rt.node_row(parse_address(address))
        if row is None:
            raise HTTPException(404, "no such node")
        return (await on_chain(_node_views, [row]))[0]

    @app.post("/v1/nodes/register", response_model=NodeView)
    async def register(request: Request) -> NodeView:
        address, body = await signed(request)
        req = parse(RegisterNodeRequest, body) if body.strip() else RegisterNodeRequest()
        known = rt.node_row(address)
        pledge = req.pledge or (known["pledge"] if known else "")
        if pledge:
            if not valid_pledge(rt.audience, address, pledge):
                raise HTTPException(400, "the donor pledge is not signed by this address")
            if known and not known["pledge"]:
                raise HTTPException(409, "this address works for pay; donate from another one")
            if known is None and rt.store.one("SELECT COUNT(*) n FROM nodes WHERE pledge<>''")["n"] >= settings.max_donors:
                raise HTTPException(429, "this coordinator takes no more donors at the moment")
            if known and known["banned"]:
                raise HTTPException(403, "this node sent made-up results and is no longer accepted")
        elif not await on_chain(chain.is_active_node, address):
            raise HTTPException(403, "no active stake")
        now = time.time()
        rt.store.run(
            "INSERT INTO nodes(address, device, agent_version, registered_at, last_seen, pledge) VALUES(?,?,?,?,?,?)"
            " ON CONFLICT(address) DO UPDATE SET device=excluded.device,"
            " agent_version=excluded.agent_version, last_seen=excluded.last_seen",
            (address, req.device, req.agent_version, now, now, pledge),
        )
        return (await on_chain(_node_views, [rt.node_row(address)]))[0]

    @app.get("/v1/nodes/{address}/pledge")
    async def node_pledge(address: str) -> dict[str, str]:
        """Proof that a node marked as a donor agreed to that."""
        row = rt.node_row(parse_address(address))
        if row is None or not row["pledge"]:
            raise HTTPException(404, "this node has not pledged its work")
        return {"pledge": row["pledge"]}

    # ------------------------------------------------------------------ lobby and tasks

    @app.post("/v1/jobs/{job_id}/join", response_model=Ack)
    async def join(job_id: int, request: Request) -> Ack:
        address, _ = await signed(request)
        registered(address)
        row = get_job(job_id)
        if row["status"] != JobStatus.OPEN.value:
            raise HTTPException(409, f"job is {row['status']}")
        if rt.donors([address]):
            if not rt.spec_of(row).accepts_donations:
                raise HTTPException(403, "this job does not take donated compute")
        elif not await on_chain(chain.is_active_node, address):
            raise HTTPException(403, "no active stake")
        runner = rt.runners.get(job_id)
        if runner is None:
            raise HTTPException(409, "job is not running")
        runner.join(address)
        return Ack()

    @app.get("/v1/tasks/next", response_model=Task)
    async def next_task(request: Request, job_id: int = Query(ge=0)) -> Task:
        address, _ = await signed(request)
        registered(address)
        row = get_job(job_id)
        retry = settings.poll_retry_after_s
        if row["status"] in (JobStatus.COMPLETED.value, JobStatus.CANCELLED.value):
            return Task(kind="job_done", job_id=job_id, retry_after=retry)
        wait = Task(kind="wait", job_id=job_id, retry_after=retry)
        runner = rt.runners.get(job_id)
        if row["status"] != JobStatus.OPEN.value or runner is None:
            return wait
        rnd = runner.round
        if rnd is not None and address in rnd.group_of:
            return rnd.task_for(address, retry)
        if rt.donors([address]) and not rt.spec_of(row).accepts_donations:
            raise HTTPException(403, "this job does not take donated compute")
        runner.join(address)  # an idle, polling node is available for the next round
        if address in runner.benched:
            wait.note = (
                "left out of this job for now: groups with this node in them keep being rejected. "
                "Check that your data matches the job's features and labels"
            )
        return wait

    # ------------------------------------------------------------------ round submissions

    async def receipt(round_id: str, node: str, kind: str, body: bytes) -> Ack:
        """Signed proof that we have this upload, so that we cannot deny it later."""
        digest = hashlib.sha256(body).hexdigest()
        text = receipt_text(rt.audience, round_id, node, kind, digest)
        return Ack(receipt=await asyncio.to_thread(chain_client.sign_text, text))

    async def round_post(request: Request, round_id: str, raw_size: bool = False):
        rnd = find_round(round_id)
        limit = rnd.num_params * 4 if raw_size else settings.max_json_body
        member = (lambda a: a in rnd.group_of) if raw_size else None
        address, body = await signed(request, limit, member)
        registered(address)
        return rnd, address, body

    @app.post("/v1/rounds/{round_id}/keys", response_model=Ack)
    async def post_keys(round_id: str, request: Request) -> Ack:
        rnd, address, body = await round_post(request, round_id)
        rnd.submit_keys(address, parse(KeyAdvert, body))
        return Ack()

    @app.post("/v1/rounds/{round_id}/shares", response_model=Ack)
    async def post_shares(round_id: str, request: Request) -> Ack:
        rnd, address, body = await round_post(request, round_id)
        rnd.submit_shares(address, parse(SharesRequest, body))
        return Ack()

    @app.post("/v1/rounds/{round_id}/masked", response_model=Ack)
    async def post_masked(round_id: str, request: Request) -> Ack:
        rnd, address, body = await round_post(request, round_id, raw_size=True)
        if rnd.spec.mode is not JobMode.PRIVATE:
            raise HTTPException(409, "not a private round")
        rnd.submit_masked(address, body)
        return await receipt(round_id, address, "masked", body)

    @app.post("/v1/rounds/{round_id}/unmask", response_model=Ack)
    async def post_unmask(round_id: str, request: Request) -> Ack:
        rnd, address, body = await round_post(request, round_id)
        rnd.submit_unmask(address, parse(UnmaskReveal, body))
        return await receipt(round_id, address, "unmask", body)

    @app.post("/v1/rounds/{round_id}/compute", response_model=Ack)
    async def post_compute(
        round_id: str,
        request: Request,
        shard: int = Query(ge=0),
        seed: int = Query(ge=0),
        version: int = Query(ge=0),
        chain: str = Query(pattern=r"^([0-9a-f]{64})+$", max_length=64 * 256),
    ) -> Ack:
        rnd, address, body = await round_post(request, round_id, raw_size=True)
        if rnd.spec.mode is not JobMode.COMPUTE:
            raise HTTPException(409, "not a compute round")
        proof = {
            "path": path_and_query(request),
            "timestamp": request.headers["x-cairn-timestamp"],
            "nonce": request.headers["x-cairn-nonce"],
            "signature": request.headers["x-cairn-signature"],
        }
        hashes = [chain[i : i + 64] for i in range(0, len(chain), 64)]
        rnd.submit_compute(address, body, (shard, seed, version), hashes, proof)
        return await receipt(round_id, address, "compute", body)

    @app.post("/v1/rounds/{round_id}/checkpoints", response_model=Ack)
    async def post_checkpoints(round_id: str, request: Request) -> Ack:
        rnd = find_round(round_id)
        throttle(request)
        asked = rnd.asked.get((request.headers.get("x-cairn-address") or "").lower())
        if asked is None:
            raise HTTPException(403, "you were not asked for checkpoints")
        address, body = await signed(request, rnd.num_params * 8 * len(asked))
        registered(address)
        await asyncio.to_thread(rnd.submit_checkpoints, address, body)
        return Ack()

    @app.post("/v1/jobs/{job_id}/complaints", response_model=Ack)
    async def complain(job_id: int, request: Request) -> Ack:
        """A node shows its receipts for a round that does not credit it."""
        address, body = await signed(request)
        c = parse(Complaint, body)
        get_job(job_id)
        if c.node != address:
            raise HTTPException(403, "you can only complain for yourself")
        why = await asyncio.to_thread(rt.uphold, job_id, c)
        if why:
            raise HTTPException(400, why)
        await asyncio.to_thread(rt.sync_pay, job_id)
        return Ack()

    @app.get("/v1/jobs/{job_id}/corrections", response_model=list[Complaint])
    async def corrections(job_id: int) -> list[Complaint]:
        get_job(job_id)
        return rt.corrections(job_id)

    add_transfer_routes(
        app, rt, signed=signed, registered=staked, parse=parse, throttle=throttle, address_of=parse_address,
        verify=lambda request, digest: verify_signed(request, digest, rt.audience, nonces, settings.auth_window_s),
    )

    # ------------------------------------------------------------------ witnesses

    @app.get("/v1/jobs/{job_id}/history", response_model=list[RoundView])
    async def job_history(job_id: int, after: int = Query(default=0, ge=0)) -> list[RoundView]:
        """Finished rounds, oldest first, 200 at a time. Anyone can recompute all pay from it."""
        get_job(job_id)
        return await asyncio.to_thread(rt.history, job_id, after, 200)

    async def witness(request: Request, limit: int | None = None) -> tuple[str, bytes]:
        address, body = await signed(request, limit)
        if address not in await on_chain(chain.witnesses):
            raise HTTPException(403, "not a witness")
        return address, body

    def send_file(path) -> Response:
        if not path.exists():
            raise HTTPException(404, "not available")
        return FileResponse(path, media_type="application/octet-stream")

    @app.get("/v1/witness/work", response_model=WitnessWork)
    async def witness_work(request: Request) -> WitnessWork:
        address, _ = await witness(request)
        mine = {
            (r["kind"], r["key"])
            for r in rt.store.all("SELECT kind, key FROM witness_sigs WHERE signer=?", (address,))
        }
        roots = rt.store.all("SELECT * FROM roots WHERE status='collecting'")
        slashes = rt.store.all("SELECT * FROM slashes WHERE status='pending'")
        return WitnessWork(
            roots=[
                RootRequest(
                    job_id=r["job_id"], root=r["root"], cumulative_total=int(r["cumulative_total"]),
                    rounds_completed=r["rounds_completed"], history_len=r["history_len"], finished=bool(r["finished"]),
                    corrections=r["corrections"],
                )
                for r in roots
                if ("root", f"{r['job_id']}:{r['root']}") not in mine
            ],
            slashes=[
                SlashRequest(evidence=s["evidence"], node=s["node"], amount=int(s["amount"]), record=s["record"])
                for s in slashes
                if ("slash", s["evidence"]) not in mine and int(s["amount"]) > 0
            ],
        )

    @app.post("/v1/witness/signatures", response_model=Ack)
    async def witness_sign(request: Request) -> Ack:
        address, body = await witness(request)
        sig = parse(WitnessSignature, body)
        gate = chain.witness_gate_address or ""
        if sig.kind == "root":
            job, _, root = sig.key.partition(":")
            r = rt.store.one(
                "SELECT * FROM roots WHERE job_id=? AND root=?", (int(job) if job.isdigit() else -1, root)
            )
            if r is None:
                raise HTTPException(404, "no such request")
            digest = root_digest(chain.chain_id, gate, r["job_id"], root, int(r["cumulative_total"]), r["rounds_completed"])
        else:
            s = rt.store.one("SELECT * FROM slashes WHERE evidence=?", (sig.key,))
            if s is None:
                raise HTTPException(404, "no such request")
            digest = slash_digest(chain.chain_id, gate, s["node"], int(s["amount"]), sig.key)
        if signer_of(digest, sig.signature) != address:
            raise HTTPException(400, "signature does not match this request")
        rt.store.run(
            "INSERT OR REPLACE INTO witness_sigs(kind, key, signer, signature) VALUES(?,?,?,?)",
            (sig.kind, sig.key, address, sig.signature),
        )
        return Ack()

    @app.get("/v1/witness/jobs/{job_id}/validation")
    async def witness_validation(job_id: int, request: Request) -> Response:
        await witness(request)
        return send_file(rt.validation_path(job_id))

    @app.get("/v1/witness/jobs/{job_id}/shards/{index}")
    async def witness_shard(job_id: int, index: int, request: Request) -> Response:
        await witness(request)
        return send_file(rt.shard_path(job_id, index))

    @app.get("/v1/witness/jobs/{job_id}/deltas/{round_id}/{group_id}")
    async def witness_delta(job_id: int, round_id: str, group_id: int, request: Request) -> Response:
        await witness(request)
        if rt.store.one("SELECT 1 FROM rounds WHERE id=? AND job_id=?", (round_id, job_id)) is None:
            raise HTTPException(404, "no such round")
        return send_file(rt.delta_path(job_id, round_id, group_id))

    @app.get("/v1/witness/evidence/{evidence}")
    async def witness_evidence(evidence: str, request: Request) -> Response:
        await witness(request)
        if rt.store.one("SELECT 1 FROM slashes WHERE evidence=?", (evidence,)) is None:
            raise HTTPException(404, "no such evidence")
        return send_file(rt.evidence_path(evidence))

    # ------------------------------------------------------------------ payouts

    @app.get("/v1/payouts/{address}", response_model=list[PayoutClaim])
    async def payouts_of(address: str) -> list[PayoutClaim]:
        return await asyncio.to_thread(payouts.claims_for, parse_address(address))

    return app


__all__ = ["create_app"]
