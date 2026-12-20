"""Round engine: lobby, grouping, phases, scoring, model update, retries."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import secrets
import time
from dataclasses import dataclass, field

import numpy as np

from cairn import audit
from cairn.ml.data import Dataset, from_npz_bytes
from cairn.ml.models import init_params, num_params
from cairn.ml.training import evaluate, segment_bounds
from cairn.donation import check_rate
from cairn.lazy import COPIES
from cairn.privacy.secagg import SecAggError, recover_sum, verify_advert
from cairn.protocol import (
    MIN_GROUP_SIZE,
    EncryptedShare,
    GroupResult,
    JobMode,
    JobSpec,
    JobStatus,
    KeyAdvert,
    RoundPhase,
    RoundView,
    SharesRequest,
    Signal,
    Task,
    UnmaskReveal,
    secagg_threshold,
)
from cairn.scoring import class_gradients, round_signal

from .runtime import Reject, Runtime, atomic_write

log = logging.getLogger("cairn.coordinator.engine")

_RNG = random.SystemRandom()  # every selection that matters uses the OS CSPRNG


# --------------------------------------------------------------------------- pure helpers


def make_groups(
    nodes: list[str], group_size: int, rng: random.Random | None = None, suspects: set[str] = frozenset()  # type: ignore[assignment]
) -> list[list[str]]:
    """Shuffle with a CSPRNG and split into groups of ``group_size``.

    Remainders are merged into existing groups (or form their own group when they are big
    enough), so no group is ever smaller than MIN_GROUP_SIZE. Nodes suspected of sending harmful
    updates share groups, so that they spoil as few others as possible.
    """
    rng = rng or _RNG
    if len(nodes) < MIN_GROUP_SIZE:
        raise ValueError("not enough nodes to form a group")
    size = max(group_size, MIN_GROUP_SIZE)
    shuffled = list(nodes)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda n: n not in suspects)  # stable: both parts stay shuffled
    k = len(shuffled) // size
    groups = [shuffled[i * size : (i + 1) * size] for i in range(k)]
    rest = shuffled[k * size :]
    if len(rest) >= MIN_GROUP_SIZE:
        groups.append(rest)
    else:
        for i, node in enumerate(rest):
            groups[i % len(groups)].append(node)
    assert all(len(g) >= MIN_GROUP_SIZE for g in groups)
    assert sorted(x for g in groups for x in g) == sorted(nodes)
    return groups


def audit_candidates(updates: dict[str, np.ndarray]) -> set[str]:
    """Updates whose norm or distance from the coordinate-wise median is an outlier,
    and every non-finite update."""
    out = {a for a, u in updates.items() if not np.isfinite(u).all()}
    finite = {a: u for a, u in updates.items() if a not in out}
    if len(finite) < 3:
        return out
    addrs = list(finite)
    mat = np.stack([finite[a].astype(np.float64) for a in addrs])
    median = np.median(mat, axis=0)
    for score in (np.linalg.norm(mat, axis=1), np.linalg.norm(mat - median, axis=1)):
        med = float(np.median(score))
        mad = float(np.median(np.abs(score - med)))
        limit = med + 6 * 1.4826 * mad + 0.5 * med + 1e-12
        for a, s in zip(addrs, score, strict=True):
            if s > limit:
                out.add(a)
    return out


def choose_audits(
    addrs: list[str], audit_rate: float, forced: set[str], rng: random.Random | None = None
) -> set[str]:
    """Secret audit set: a random ceil(rate*n) subset (so each update is audited with
    probability at least audit_rate) plus every forced candidate."""
    rng = rng or _RNG
    chosen = set(forced)
    if audit_rate > 0 and addrs:
        k = min(len(addrs), max(1, math.ceil(audit_rate * len(addrs) - 1e-9)))
        chosen |= set(rng.sample(sorted(addrs), k))
    return chosen


def zero_hash(size: int) -> str:
    """Hash of the checkpoint before any training: no change at all."""
    return hashlib.sha256(bytes(size)).hexdigest()


# --------------------------------------------------------------------------- round state


@dataclass
class Group:
    id: int
    members: list[str]
    adverts: dict[str, KeyAdvert] = field(default_factory=dict)
    shares: dict[str, list[EncryptedShare]] = field(default_factory=dict)
    masked: dict[str, bytes] = field(default_factory=dict)  # dropped as soon as summed
    masked_digest: dict[str, str] = field(default_factory=dict)
    reveals: dict[str, UnmaskReveal] = field(default_factory=dict)
    u1: list[str] | None = None
    u2: list[str] | None = None
    u3: list[str] | None = None
    failed: str | None = None

    def fail(self, reason: str) -> None:
        if self.failed is None:
            self.failed = reason

    def threshold(self) -> int:
        return secagg_threshold(len(self.u1 or self.members))

    def dropped(self) -> set[str]:
        out = {m for m in self.members if m not in self.adverts}
        if self.u1 is not None:
            out |= {a for a in self.u1 if a not in self.shares}
        if self.u2 is not None:
            out |= {a for a in self.u2 if a not in self.masked_digest}
        if self.u3 is not None:
            out |= {a for a in self.u3 if a not in self.reveals}
        return out


class Round:
    def __init__(
        self,
        rt: Runtime,
        job_id: int,
        spec: JobSpec,
        idx: int,
        seq: int,
        base_version: int,
        participants: list[str],
        num_params: int,
        suspects: set[str] = frozenset(),  # type: ignore[assignment]
    ) -> None:
        self.rt = rt
        self.id = f"{job_id}-{seq}"
        self.job_id = job_id
        self.spec = spec
        self.idx = idx
        self.base_version = base_version
        self.participants = list(participants)
        self.num_params = num_params
        self.donors = set(rt.donors(participants)) if spec.accepts_donations else set()
        self.started_at = time.time()
        self.phase = RoundPhase.COMPUTE if spec.mode is JobMode.COMPUTE else RoundPhase.KEYS
        self.deadline: float | None = None
        self.accepting = False
        self.event = asyncio.Event()
        self.groups: dict[int, Group] = {}
        self.group_of: dict[str, int] = {}
        # compute mode
        self.assign: dict[str, tuple[int, int]] = {}  # address -> (shard_index, seed)
        self.updates: dict[str, bytes] = {}
        self.update_digest: dict[str, str] = {}
        self.update_proof: dict[str, dict] = {}  # the signed request that delivered each update
        self.chains: dict[str, list[str]] = {}  # checkpoint hashes each node committed to
        self.asked: dict[str, list[int]] = {}  # audited nodes and their segments
        self.shown: dict[str, bytes] = {}  # two checkpoints per asked segment
        if spec.mode is JobMode.PRIVATE:
            for gid, members in enumerate(make_groups(participants, spec.group_size, suspects=suspects)):
                self.groups[gid] = Group(gid, members)
                for m in members:
                    self.group_of[m] = gid
        else:
            shards = _RNG.sample(range(len(spec.shard_sha256s)), len(participants))
            for gid, (addr, shard) in enumerate(zip(participants, shards, strict=True)):
                self.assign[addr] = (shard, secrets.randbelow(2**31))
                self.group_of[addr] = gid
                self.groups[gid] = Group(gid, [addr])

    # ---------------------------------------------------------------- phase control

    def begin(self, phase: RoundPhase, seconds: float) -> None:
        self.phase = phase
        self.deadline = time.time() + seconds
        self.event.clear()
        self.accepting = True
        self.rt.store.run(
            "UPDATE rounds SET phase=?, deadline=? WHERE id=?", (phase.value, self.deadline, self.id)
        )
        self._check_complete()

    def end_phase(self) -> None:
        self.accepting = False

    def alive(self) -> list[Group]:
        return [g for g in self.groups.values() if g.failed is None]

    def _check_complete(self) -> None:
        if self._complete():
            self.event.set()

    def _complete(self) -> bool:
        p = self.phase
        if p is RoundPhase.COMPUTE:
            return all(a in self.updates for a in self.participants)
        if p is RoundPhase.REVEAL:
            return all(a in self.shown for a in self.asked)
        alive = self.alive()
        if p is RoundPhase.KEYS:
            return all(m in g.adverts for g in alive for m in g.members)
        if p is RoundPhase.SHARES:
            return all(a in g.shares for g in alive for a in g.u1 or [])
        if p is RoundPhase.MASKED:
            return all(a in g.masked_digest for g in alive for a in g.u2 or [])
        if p is RoundPhase.UNMASK:
            return all(a in g.reveals for g in alive for a in g.u3 or [])
        return True

    def only_donors_missing(self) -> bool:
        """Donors may stop at any time, as their owner's computer comes first. Paid nodes should not wait long."""
        need, have = (self.asked, self.shown) if self.phase is RoundPhase.REVEAL else (self.participants, self.updates)
        paid = [a for a in need if a not in self.donors]
        return bool(self.donors) and bool(paid) and all(a in have for a in paid)

    def _group(self, addr: str, phase: RoundPhase) -> Group:
        gid = self.group_of.get(addr)
        if gid is None:
            raise Reject(403, "not a participant in this round")
        if self.phase is not phase or not self.accepting or (
            self.deadline is not None and time.time() > self.deadline + 0.5
        ):
            raise Reject(409, f"round is not accepting {phase.value} submissions")
        g = self.groups[gid]
        if g.failed is not None:
            raise Reject(409, "your group has failed this round")
        return g

    # ---------------------------------------------------------------- submissions (private)

    def submit_keys(self, addr: str, advert: KeyAdvert) -> None:
        g = self._group(addr, RoundPhase.KEYS)
        if advert.address != addr:
            raise Reject(400, "advert address does not match the signer")
        if not verify_advert(advert, self.id, g.id):
            raise Reject(400, "invalid key advert")
        old = g.adverts.get(addr)
        if old is not None:
            if old == advert:
                return
            raise Reject(409, "different key advert already submitted")
        g.adverts[addr] = advert
        self._check_complete()

    def submit_shares(self, addr: str, req: SharesRequest) -> None:
        g = self._group(addr, RoundPhase.SHARES)
        if addr not in (g.u1 or []):
            raise Reject(403, "no key advert was accepted from you")
        expected = set(g.u1 or []) - {addr}
        got = [s.recipient for s in req.shares]
        if any(s.sender != addr for s in req.shares):
            raise Reject(400, "shares must be sent by the signer")
        if len(set(got)) != len(got) or set(got) != expected:
            raise Reject(400, "shares must cover every other advertised peer exactly once")
        old = g.shares.get(addr)
        if old is not None:
            if sorted(old, key=lambda s: s.recipient) == sorted(req.shares, key=lambda s: s.recipient):
                return
            raise Reject(409, "different shares already submitted")
        g.shares[addr] = list(req.shares)
        self._check_complete()

    def submit_masked(self, addr: str, raw: bytes) -> None:
        g = self._group(addr, RoundPhase.MASKED)
        if addr not in (g.u2 or []):
            raise Reject(403, "you did not complete the shares phase")
        if len(raw) != self.num_params * 4:
            raise Reject(400, f"masked vector must be {self.num_params * 4} bytes")
        digest = hashlib.sha256(raw).hexdigest()
        old = g.masked_digest.get(addr)
        if old is not None:
            if old == digest:
                return
            raise Reject(409, "different masked vector already submitted")
        g.masked[addr] = raw
        g.masked_digest[addr] = digest
        self._check_complete()

    def submit_unmask(self, addr: str, reveal: UnmaskReveal) -> None:
        g = self._group(addr, RoundPhase.UNMASK)
        if addr not in (g.u3 or []):
            raise Reject(403, "your masked vector was not part of this sum")
        if reveal.address != addr:
            raise Reject(400, "reveal address does not match the signer")
        u2, u3 = set(g.u2 or []), set(g.u3 or [])
        if not set(reveal.self_mask_shares) <= u3:
            raise Reject(400, "self-mask shares may only be revealed for peers that submitted")
        if not set(reveal.mask_key_shares) <= (u2 - u3):
            raise Reject(400, "mask-key shares may only be revealed for peers that dropped")
        old = g.reveals.get(addr)
        if old is not None:
            if old == reveal:
                return
            raise Reject(409, "different reveal already submitted")
        g.reveals[addr] = reveal
        self._check_complete()

    # ---------------------------------------------------------------- submission (compute)

    def submit_compute(
        self, addr: str, raw: bytes, claim: tuple[int, int, int], chain: list[str], proof: dict
    ) -> None:
        """`claim` is the (shard, seed, model version) the node signed for. Together with `proof`
        it lets witnesses see what the node itself said it did, not just what we say. `chain` is the
        hash of every checkpoint on the way, the last being the update itself."""
        self._group(addr, RoundPhase.COMPUTE)
        if claim != (*self.assign[addr], self.base_version):
            raise Reject(409, "shard, seed or version is not what you were assigned")
        if len(raw) != self.num_params * 4:
            raise Reject(400, f"update must be {self.num_params * 4} bytes")
        digest = hashlib.sha256(raw).hexdigest()
        if len(chain) != len(segment_bounds(self.spec.train.local_steps)) or chain[-1] != digest:
            raise Reject(400, "checkpoint hashes do not fit this job and update")
        old = self.update_digest.get(addr)
        if old is not None:
            if old == digest and self.chains[addr] == chain:
                return
            raise Reject(409, "different update already submitted")
        self.updates[addr] = raw
        self.chains[addr] = chain
        self.update_digest[addr] = digest
        self.update_proof[addr] = proof
        self._check_complete()

    def submit_checkpoints(self, addr: str, raw: bytes) -> None:
        self._group(addr, RoundPhase.REVEAL)
        asked = self.asked.get(addr)
        if asked is None:
            raise Reject(403, "you were not asked for checkpoints")
        size = self.num_params * 4
        if len(raw) != 2 * size * len(asked):
            raise Reject(400, "expected two checkpoints per segment")
        hashes = [zero_hash(size), *self.chains[addr]]
        for n, i in enumerate(asked):
            for part, want in enumerate(hashes[i : i + 2]):
                at = (2 * n + part) * size
                if hashlib.sha256(raw[at : at + size]).hexdigest() != want:
                    raise Reject(400, f"checkpoint {i + part} is not the one you committed to")
        self.shown[addr] = raw
        self._check_complete()

    # ---------------------------------------------------------------- group closing

    def close_keys(self) -> None:
        for g in self.alive():
            g.u1 = [m for m in g.members if m in g.adverts]
            if len(g.u1) < MIN_GROUP_SIZE:
                g.fail("too few key adverts")

    def close_shares(self) -> None:
        for g in self.alive():
            g.u2 = [a for a in g.u1 or [] if a in g.shares]
            if len(g.u2) < g.threshold():
                g.fail("shares below threshold")

    def close_masked(self) -> None:
        for g in self.alive():
            g.u3 = [a for a in g.u2 or [] if a in g.masked_digest]
            if len(g.u3) < g.threshold():
                g.fail("masked updates below threshold")
                g.masked.clear()

    def close_unmask(self) -> None:
        for g in self.alive():
            if len(g.reveals) < g.threshold():
                g.fail("unmask reveals below threshold")
                g.masked.clear()

    # ---------------------------------------------------------------- polling

    def task_for(self, addr: str, retry_after: float) -> Task:
        wait = Task(kind="wait", retry_after=retry_after, job_id=self.job_id, round_id=self.id)
        gid = self.group_of.get(addr)
        if gid is None or not self.accepting:
            return wait
        g = self.groups[gid]
        base = dict(
            retry_after=retry_after,
            job_id=self.job_id,
            round_id=self.id,
            group_id=g.id,
            model_version=self.base_version,
            deadline=self.deadline,
        )
        if g.failed is not None:
            return wait
        p = self.phase
        if p is RoundPhase.COMPUTE:
            if addr in self.updates:
                return wait
            shard, seed = self.assign[addr]
            return Task(kind="compute", shard_index=shard, seed=seed, **base)
        if p is RoundPhase.REVEAL:
            if addr not in self.asked or addr in self.shown:
                return wait
            return Task(kind="reveal", segments=self.asked[addr], **base)
        if p is RoundPhase.KEYS and addr not in g.adverts:
            return Task(kind="keys", **base)
        if p is RoundPhase.SHARES and addr in (g.u1 or []) and addr not in g.shares:
            return Task(kind="shares", adverts=[g.adverts[a] for a in g.u1 or []], **base)
        if p is RoundPhase.MASKED and addr in (g.u2 or []) and addr not in g.masked_digest:
            incoming = [
                s for sender in g.u2 or [] if sender != addr for s in g.shares[sender] if s.recipient == addr
            ]
            return Task(kind="masked", incoming_shares=incoming, **base)
        if p is RoundPhase.UNMASK and addr in (g.u3 or []) and addr not in g.reveals:
            return Task(kind="unmask", survivors=list(g.u3 or []), **base)
        return wait

    def view(self) -> RoundView:
        # Nothing about audits or per-group outcomes is exposed before the round ends.
        return RoundView(
            id=self.id,
            job_id=self.job_id,
            index=self.idx,
            phase=self.phase,
            participants=len(self.participants),
            deadline=self.deadline,
            groups=[],
            val_loss=None,
            val_accuracy=None,
            started_at=self.started_at,
            finished_at=None,
        )


# --------------------------------------------------------------------------- job runner


@dataclass
class Outcome:
    results: list[GroupResult]
    paid: list[str]
    dropped: set[str]
    rejected: set[str]
    new_params: np.ndarray | None
    slashes: list[dict] = field(default_factory=list)
    signal: Signal | None = None
    note: str = ""


class JobRunner:
    def __init__(self, rt: Runtime, job_id: int) -> None:
        self.rt = rt
        self.job_id = job_id
        row = rt.job_row(job_id)
        assert row is not None
        self.spec: JobSpec = rt.spec_of(row)
        self.lobby: dict[str, float] = {}
        self.round: Round | None = None
        self.task: asyncio.Task | None = None
        self._val: Dataset | None = None
        self._params: np.ndarray | None = None
        self._version = -1
        self._base_loss: tuple[int, float] | None = None
        self.num_params = 0
        self.benched: set[str] = set()  # suspected of harmful updates and left out

    # ---------------------------------------------------------------- lobby

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self.run(), name=f"job-{self.job_id}")

    async def stop(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass

    def live_lobby(self) -> list[str]:
        cutoff = time.time() - self.rt.settings.join_ttl_s
        for a in [a for a, t in self.lobby.items() if t < cutoff]:
            del self.lobby[a]
        return list(self.lobby)

    def waiting(self) -> int:
        return len(self.live_lobby())

    def join(self, addr: str) -> None:
        self.lobby[addr] = time.time()

    def refresh(self, addr: str) -> None:
        if addr in self.lobby:
            self.lobby[addr] = time.time()

    def in_round(self, addr: str) -> bool:
        r = self.round
        return r is not None and addr in r.group_of

    # ---------------------------------------------------------------- main loop

    async def _load(self) -> bool:
        rt = self.rt
        row = rt.job_row(self.job_id)
        assert row is not None
        raw = await asyncio.to_thread(rt.validation_path(self.job_id).read_bytes)
        self._val = await asyncio.to_thread(from_npz_bytes, raw, self.spec.model)
        self.num_params = num_params(self.spec.model)
        version = row["model_version"]
        data = rt.load_model_bytes(self.job_id, version)
        if data is None:
            if version != 0:
                log.error("job %s: model version %s missing on disk, cancelling", self.job_id, version)
                rt.set_status(self.job_id, JobStatus.CANCELLED)
                return False
            params = init_params(self.spec.model, self.spec.init_seed)
            rt.save_model(self.job_id, 0, params)
        else:
            params = np.frombuffer(data, "<f4").astype(np.float32)
            if params.shape[0] != self.num_params:
                log.error("job %s: stored model has wrong size, cancelling", self.job_id)
                rt.set_status(self.job_id, JobStatus.CANCELLED)
                return False
        self._params, self._version = params, version
        return True

    async def run(self) -> None:
        rt = self.rt
        st = rt.settings
        try:
            if not await self._load():
                return
            while True:
                row = rt.job_row(self.job_id)
                if row is None or row["status"] != JobStatus.OPEN.value:
                    return
                if row["rounds_completed"] >= self.spec.rounds:
                    rt.set_status(self.job_id, JobStatus.COMPLETED)
                    return
                try:
                    oc = await rt.chain_call(rt.chain.get_job, self.job_id)
                except Exception as exc:
                    log.warning("job %s: chain unavailable: %s", self.job_id, exc)
                    await asyncio.sleep(st.chain_retry_s)
                    continue
                if oc is None or oc.closing or oc.closed:
                    log.info("job %s: closing on chain, stopping rounds", self.job_id)
                    rt.set_status(self.job_id, JobStatus.CANCELLED)
                    return
                participants = await self._gather()
                if participants is None:
                    continue
                completed = await self._run_round(participants)
                if completed:
                    continue
                row = rt.job_row(self.job_id)
                failures = row["consecutive_failures"] if row else 0
                if failures >= st.max_consecutive_failures:
                    log.error("job %s: %s consecutive failed rounds, cancelling", self.job_id, failures)
                    rt.set_status(self.job_id, JobStatus.CANCELLED)
                    return
                backoff = min(st.retry_backoff_max_s, st.retry_backoff_base_s * 2 ** max(0, failures - 1))
                await asyncio.sleep(backoff)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("job %s runner crashed", self.job_id)
            await asyncio.sleep(self.rt.settings.chain_retry_s)
            # A bug must not silently stall the job forever: restart the loop.
            self.task = asyncio.get_running_loop().create_task(self.run(), name=f"job-{self.job_id}")

    async def _gather(self) -> list[str] | None:
        """Wait for a lobby, then pick participants. None means: re-check job/chain state."""
        st = self.rt.settings
        reached: float | None = None
        deadline = time.monotonic() + st.chain_poll_s
        # Once enough nodes are here, see the lobby wait through even past the chain poll deadline:
        # otherwise lobby_wait_s >= chain_poll_s would restart the wait forever.
        while reached is not None or time.monotonic() < deadline:
            live = self.live_lobby()
            if len(live) >= self.spec.min_nodes:
                reached = reached if reached is not None else time.monotonic()
                # donors do not cut the wait short: a paid node may be about to arrive
                paid = len(live) - (len(self.rt.donors(live)) if self.spec.accepts_donations else 0)
                if paid >= self.spec.max_nodes or time.monotonic() - reached >= st.lobby_wait_s:
                    break
            else:
                reached = None
            await asyncio.sleep(st.lobby_poll_s)
        else:
            return None
        live = self.live_lobby()
        # Leave out nodes that keep sinking their groups, unless the job cannot go on without them.
        bad = self.suspects() & set(live)
        self.benched = bad if bad and len(live) - len(bad) >= self.spec.min_nodes else set()
        accused = self.rt.accused()
        live = [a for a in live if a not in self.benched and a not in accused]
        if len(live) < self.spec.min_nodes:
            await asyncio.sleep(st.lobby_poll_s)
            return None
        _RNG.shuffle(live)
        cap = self.spec.max_nodes
        if self.spec.mode is JobMode.COMPUTE:
            cap = min(cap, len(self.spec.shard_sha256s))
        donors = self.rt.donors(live) if self.spec.accepts_donations else {}
        picked = [a for a in live if a not in donors][:cap]
        try:
            active = await asyncio.gather(
                *(self.rt.chain_call(self.rt.chain.is_active_node, a) for a in picked)
            )
        except Exception as exc:
            log.warning("job %s: stake check failed: %s", self.job_id, exc)
            await asyncio.sleep(st.chain_retry_s)
            return None
        keep = [a for a, ok in zip(picked, active, strict=True) if ok]
        for a, ok in zip(picked, active, strict=True):
            if not ok:
                self.lobby.pop(a, None)
        keep += [a for a in live if a in donors][: cap - len(keep)]  # only places nobody is paid for
        if len(keep) < self.spec.min_nodes:
            return None
        for a in keep:
            self.lobby.pop(a, None)
        return keep

    def suspects(self) -> set[str]:
        if self.spec.mode is not JobMode.PRIVATE:
            return set()
        return self.rt.sync_pay(self.job_id)[0].suspects()

    # ---------------------------------------------------------------- one round

    async def _run_round(self, participants: list[str]) -> bool:
        rt = self.rt
        spec = self.spec
        now = time.time()
        suspects = self.suspects()
        with rt.store.tx() as c:
            row = c.execute("SELECT rounds_completed, model_version, round_seq FROM jobs WHERE id=?", (self.job_id,)).fetchone()
            seq = row["round_seq"] + 1
            c.execute("UPDATE jobs SET round_seq=? WHERE id=?", (seq, self.job_id))
            rnd = Round(rt, self.job_id, spec, row["rounds_completed"], seq, row["model_version"], participants, self.num_params, suspects)
            c.execute(
                "INSERT INTO rounds(id, job_id, idx, phase, participants, deadline, groups, started_at)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (rnd.id, self.job_id, rnd.idx, rnd.phase.value, len(participants), None, "[]", now),
            )
        self.round = rnd
        outcome: Outcome | None = None
        try:
            if spec.mode is JobMode.PRIVATE:
                outcome = await self._private_round(rnd)
            else:
                outcome = await self._compute_round(rnd)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("job %s round %s failed", self.job_id, rnd.id)
            outcome = Outcome([], [], set(), set(), None, note=f"internal error: {type(exc).__name__}")
        finally:
            rnd.accepting = False
        try:
            completed = await self._finish(rnd, outcome)
        finally:
            self.round = None
        # Everyone who answered stays in the lobby for the next round.
        dropped = outcome.dropped
        for a in participants:
            if a not in dropped:
                self.lobby[a] = time.time()
        return completed

    async def _phase(self, rnd: Round, phase: RoundPhase, seconds: float) -> None:
        rnd.begin(phase, seconds)
        end = time.monotonic() + seconds
        paid_done = False
        while not rnd.event.is_set() and (left := end - time.monotonic()) > 0:
            if not paid_done and rnd.only_donors_missing():
                paid_done = True
                end = min(end, time.monotonic() + self.rt.settings.donor_grace_s)
                continue
            try:
                await asyncio.wait_for(rnd.event.wait(), timeout=min(left, 0.25) if rnd.donors else left)
            except TimeoutError:
                pass
        rnd.end_phase()

    def _current_params(self) -> tuple[np.ndarray, int]:
        assert self._params is not None
        return self._params, self._version

    async def _base_eval_loss(self) -> float:
        params, version = self._current_params()
        if self._base_loss is None or self._base_loss[0] != version:
            res = await asyncio.to_thread(self._evaluate, params)
            self._base_loss = (version, float(res.loss))
        return self._base_loss[1]

    def _evaluate(self, params: np.ndarray):
        assert self._val is not None
        return evaluate(self.spec.model, params, self._val, base=self.rt.base_of(self.job_id, self.spec),
                        device=self.rt.settings.audit_device)

    async def _private_round(self, rnd: Round) -> Outcome:
        st = self.rt.settings
        await self._phase(rnd, RoundPhase.KEYS, st.phase_keys_s)
        rnd.close_keys()
        if rnd.alive():
            await self._phase(rnd, RoundPhase.SHARES, st.phase_shares_s)
            rnd.close_shares()
        if rnd.alive():
            await self._phase(rnd, RoundPhase.MASKED, st.phase_masked_s)
            rnd.close_masked()
        if rnd.alive():
            await self._phase(rnd, RoundPhase.UNMASK, st.phase_unmask_s)
            rnd.close_unmask()

        spec = self.spec
        params, _ = self._current_params()
        base_loss = await self._base_eval_loss()
        results: list[GroupResult] = []
        paid: list[str] = []
        rejected: set[str] = set()
        dropped: set[str] = set()
        deltas: list[tuple[int, np.ndarray]] = []
        for g in rnd.groups.values():
            dropped |= g.dropped()
            if g.failed is not None:
                g.masked.clear()
                # whoever delivered a masked update, and the unmask shares if we got that far, did their part
                at_unmask = g.failed.startswith("unmask")
                done = [a for a in g.members if a in g.masked_digest and (a in g.reveals or not at_unmask)]
                results.append(GroupResult(group_id=g.id, members=g.members, accepted=False, reason=g.failed,
                                           survivors=done, fault="dropout"))
                continue
            u3 = list(g.u3 or [])
            try:
                total = await asyncio.to_thread(self._recover, rnd, g)
            except SecAggError as exc:
                results.append(
                    # someone sent a bad share; we cannot tell who, which is what the blame model is for
                    GroupResult(group_id=g.id, members=g.members, accepted=False, reason=f"secagg: {exc}",
                                survivors=u3, fault="harm")
                )
                continue
            finally:
                g.masked.clear()  # individual masked vectors are never kept past the sum
            mean = (total / len(u3)).astype(np.float32)
            await asyncio.to_thread(atomic_write, self.rt.delta_path(self.job_id, rnd.id, g.id), mean.astype("<f4").tobytes())
            if not np.isfinite(mean).all():
                rejected |= set(u3)
                results.append(GroupResult(group_id=g.id, members=g.members, accepted=False, reason="non-finite update",
                                           survivors=u3, fault="harm"))
                continue
            res = await asyncio.to_thread(self._evaluate, params + mean)
            loss = float(res.loss)
            if not math.isfinite(loss) or loss > base_loss + spec.max_val_loss_increase:
                rejected |= set(u3)
                results.append(
                    GroupResult(
                        group_id=g.id, members=g.members, accepted=False, val_loss=loss if math.isfinite(loss) else None,
                        survivors=u3, fault="harm",
                        reason=f"validation loss {loss:.4f} exceeds base {base_loss:.4f} + {spec.max_val_loss_increase}",
                    )
                )
                continue
            results.append(GroupResult(group_id=g.id, members=g.members, accepted=True, val_loss=loss, survivors=u3))
            paid.extend(u3)
            deltas.append((len(u3), mean))
        signal = await asyncio.to_thread(self._signal, params, [d for _, d in deltas]) if len(deltas) > 1 else None
        new_params = None
        if deltas:
            weight = sum(w for w, _ in deltas)
            agg = sum(w * d.astype(np.float64) for w, d in deltas) / weight
            new_params = (params + agg.astype(np.float32)).astype(np.float32)
        return Outcome(results, paid, dropped, rejected, new_params, signal=signal)

    def _signal(self, params: np.ndarray, deltas: list[np.ndarray]) -> Signal | None:
        assert self._val is not None
        models = [params]
        for v in range(self._version - 1, max(self._version - COPIES, 0) - 1, -1):
            raw = self.rt.load_model_bytes(self.job_id, v)
            if raw is None:
                break
            models.append(np.frombuffer(raw, "<f4").astype(np.float32))
        past = [a - b for a, b in zip(models, models[1:], strict=False)]
        grads = class_gradients(self.spec, params, self._val, self.rt.base_of(self.job_id, self.spec),
                                self.rt.settings.audit_device)
        return round_signal(grads, deltas, past)

    def _recover(self, rnd: Round, g: Group) -> np.ndarray:
        masked = {a: np.frombuffer(g.masked[a], dtype="<u4") for a in g.u3 or []}
        adverts = [g.adverts[a] for a in g.u1 or []]
        total = recover_sum(masked, adverts, list(g.u2 or []), list(g.reveals.values()), rnd.id, g.id)
        return np.asarray(total, dtype=np.float32)

    async def _compute_round(self, rnd: Round) -> Outcome:
        rt = self.rt
        spec = self.spec
        await self._phase(rnd, RoundPhase.COMPUTE, rt.settings.phase_compute_s)
        params, version = self._current_params()
        submitted = [a for a in rnd.participants if a in rnd.updates]
        dropped = {a for a in rnd.participants if a not in rnd.updates}
        updates = {a: np.frombuffer(rnd.updates[a], dtype="<f4") for a in submitted}

        forced = await asyncio.to_thread(audit_candidates, updates) if updates else set()
        donors = rt.donors([a for a in submitted if a in rnd.donors])
        audits = choose_audits([a for a in submitted if a not in donors], spec.audit_rate, forced)
        audits |= {a for a, clean in donors.items() if _RNG.random() < check_rate(clean, spec.audit_rate)}
        # Segments are picked only now that every node is committed to its checkpoints.
        count = len(segment_bounds(spec.train.local_steps))
        rnd.asked = {
            a: sorted(_RNG.sample(range(count), min(count, max(spec.audit_segments, 8 if a in forced else 0))))
            for a in audits
        }
        if count == 1:  # the only checkpoints are the start and the update itself
            zero = bytes(rnd.num_params * 4)
            rnd.shown = {a: zero + rnd.updates[a] for a in audits}
        elif audits:
            await self._phase(rnd, RoundPhase.REVEAL, rt.settings.phase_reveal_s)
        results: dict[str, GroupResult] = {}
        accepted: list[str] = []
        rejected: set[str] = set()
        slashes: list[dict] = []
        for a in submitted:
            gid = rnd.group_of[a]
            if a not in audits:
                results[a] = GroupResult(group_id=gid, members=[a], accepted=True, survivors=[a])
                accepted.append(a)
                continue
            shard, seed = rnd.assign[a]
            shown = rnd.shown.get(a)
            v = await asyncio.to_thread(self._audit, params, shard, seed, updates[a], rnd.asked[a], shown)
            if a in donors:
                rt.judge_donor(a, "reject" if shown is None and v.kind == "pass" else v.kind)
            if shown is not None and (v.kind == "pass" or (v.kind == "unclear" and a not in forced)):
                why = "" if v.kind == "pass" else "audit inconclusive: this job amplifies rounding too much to replay"
                results[a] = GroupResult(group_id=gid, members=[a], accepted=True, audited=True, survivors=[a], reason=why)
                accepted.append(a)
                continue
            rejected.add(a)
            if shown is None:
                why = "did not show the checkpoints it committed to"
            else:
                why = f"audit mismatch in segment {v.segment}: relative error {v.error:.3g} > {v.tolerance:.3g}"
            results[a] = GroupResult(group_id=gid, members=[a], accepted=False, audited=True, fault="harm", reason=why)
            if v.kind == "slash" and a not in donors:
                slashes.append(await self._evidence(rnd, a, shard, seed, version, rnd.updates[a], v))
        for a in dropped:
            results[a] = GroupResult(group_id=rnd.group_of[a], members=[a], accepted=False, reason="no submission",
                                     fault="dropout")
        ordered = [results[a] for a in rnd.participants]
        for a in rnd.donors:
            results[a].donated = True
        new_params = None
        if accepted:
            mean = np.mean([updates[a].astype(np.float64) for a in accepted], axis=0)
            new_params = (params + mean.astype(np.float32)).astype(np.float32)
        rnd.updates.clear()  # raw updates are not needed once audited
        rnd.shown.clear()
        return Outcome(ordered, accepted, dropped, rejected, new_params, slashes)

    def _audit(
        self, params: np.ndarray, shard: int, seed: int, update: np.ndarray, asked: list[int], shown: bytes | None
    ) -> audit.Verdict:
        data = from_npz_bytes(self.rt.shard_path(self.job_id, shard).read_bytes(), self.spec.model)
        auditor = audit.Auditor(self.spec, params, data, seed, self.rt.base_of(self.job_id, self.spec),
                                self.rt.settings.audit_device)
        if shown is None:
            return auditor.whole(update)
        pairs = np.frombuffer(shown, "<f4").astype(np.float32).reshape(len(asked), 2, -1)
        return auditor.segments([(i, *pair) for i, pair in zip(asked, pairs, strict=True)])

    async def _evidence(
        self, rnd: Round, addr: str, shard: int, seed: int, version: int, raw: bytes, v: audit.Verdict
    ) -> dict:
        rt = self.rt
        try:
            min_stake = int(await rt.chain_call(rt.chain.min_stake))
            stake = int(await rt.chain_call(rt.chain.stake_of, addr))
        except Exception as exc:
            raise RuntimeError(f"cannot size slash: {exc}") from exc
        amount = min(min_stake, stake)
        record = {
            "version": 3,
            "segment": v.segment,
            "job_id": self.job_id,
            "round_id": rnd.id,
            "node": addr,
            "spec_hash": self.spec.spec_hash(),
            "base_model_version": version,
            "shard_index": shard,
            "shard_sha256": self.spec.shard_sha256s[shard],
            "seed": seed,
            "update_sha256": hashlib.sha256(raw).hexdigest(),
            "relative_error": v.error if math.isfinite(v.error) else "inf",
            "tolerance": v.tolerance,
            "request": rnd.update_proof[addr],
            "slash_amount": str(amount),
            "created_at": time.time(),
        }
        blob = json.dumps(record, sort_keys=True, separators=(",", ":"))
        h = "0x" + hashlib.sha256(blob.encode()).hexdigest()
        if v.segment is not None:  # the two checkpoints of the failed segment, otherwise the update
            at = rnd.asked[addr].index(v.segment) * 2 * len(raw)
            raw = rnd.shown[addr][at : at + 2 * len(raw)]
        await asyncio.to_thread(atomic_write, rt.evidence_path(h), raw)
        return {"hash": h, "node": addr, "amount": amount, "record": blob}

    # ---------------------------------------------------------------- persistence

    async def _finish(self, rnd: Round, out: Outcome) -> bool:
        rt = self.rt
        spec = self.spec
        completed = bool(out.paid) and out.new_params is not None
        phase = RoundPhase.DONE if completed else RoundPhase.FAILED
        val_loss = val_acc = None
        new_version = self._version
        if completed:
            assert out.new_params is not None
            res = await asyncio.to_thread(self._evaluate, out.new_params)
            val_loss, val_acc = float(res.loss), float(res.accuracy)
            new_version = self._version + 1
            await asyncio.to_thread(rt.save_model, self.job_id, new_version, out.new_params)
        groups_json = json.dumps([r.model_dump(mode="json") for r in out.results])
        now = time.time()
        with rt.store.tx() as c:
            c.execute(
                "UPDATE rounds SET phase=?, participants=?, deadline=NULL, groups=?, val_loss=?, val_acc=?,"
                " finished_at=?, deltas=?, signal=? WHERE id=?",
                (phase.value, len(rnd.participants), groups_json, val_loss, val_acc, now,
                 int(spec.mode is JobMode.PRIVATE), out.signal.model_dump_json() if out.signal else None, rnd.id),
            )
            if completed:
                c.execute(
                    "UPDATE jobs SET rounds_completed=rounds_completed+1, model_version=?, val_loss=?,"
                    " val_acc=?, consecutive_failures=0 WHERE id=?",
                    (new_version, val_loss, val_acc, self.job_id),
                )
            else:
                c.execute("UPDATE jobs SET consecutive_failures=consecutive_failures+1 WHERE id=?", (self.job_id,))
            accepted = set(out.paid)
            for a in rnd.participants:
                if a in accepted:
                    _reputation(c, a, "accepted")
                elif a in out.rejected:
                    _reputation(c, a, "rejected")
                elif a in out.dropped:
                    _reputation(c, a, "dropped")
            for s in out.slashes:
                c.execute(
                    "INSERT OR IGNORE INTO slashes(evidence, job_id, round_id, node, amount, status, created_at, record)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (s["hash"], self.job_id, rnd.id, s["node"], str(s["amount"]), "pending", now, s["record"]),
                )
        if completed:
            self._params, self._version = out.new_params, new_version
            row = rt.job_row(self.job_id)
            if row and row["rounds_completed"] >= spec.rounds:
                rt.set_status(self.job_id, JobStatus.COMPLETED)
        await asyncio.to_thread(rt.sync_pay, self.job_id)
        for s in out.slashes:
            await asyncio.to_thread(self.rt.submit_slash, s["hash"])
        return completed


def _reputation(c, address: str, outcome: str) -> None:
    n = c.execute("SELECT reputation FROM nodes WHERE address=?", (address,)).fetchone()
    if n is None:
        return
    rep = n["reputation"]
    if outcome == "accepted":
        rep = rep + 0.1 * (1 - rep)
        col = "accepted"
    elif outcome == "rejected":
        rep = rep * 0.7
        col = "rejected"
    else:
        rep = rep * 0.9
        col = "dropped"
    c.execute(f"UPDATE nodes SET reputation=?, {col}={col}+1 WHERE address=?", (min(1.0, max(0.0, rep)), address))
