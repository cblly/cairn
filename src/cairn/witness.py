"""An independent witness: recomputes what the coordinator claims, and signs only if it agrees.

A payout root or a slash needs signatures from several witnesses, run by different people. Each
witness checks, from the coordinator's data but with its own computation:

* the round history only ever grows; nothing already checked is rewritten;
* private rounds: every group decision, contribution score and new model follows from the group
  updates and the sponsor's validation data;
* everyone paid has a deposit on chain;
* the payout root is exactly what `cairn.fairpay` gives for that history;
* a slash is backed by the node's own signed upload, and replaying its task really gives
  something else.

It cannot see who truly dropped out, or whether a group's update really is the sum of what its
members sent: secure aggregation hides that from everyone but the coordinator.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from eth_account import Account
from eth_account.messages import encode_defunct
from eth_account.signers.local import LocalAccount
from platformdirs import user_cache_dir

from cairn import audit, fairpay
from cairn.lazy import COPIES
from cairn.chain import merkle
from cairn.chain import witness as signing
from cairn.chain.base import ChainClient
from cairn.ml.data import Dataset, from_npz_bytes
from cairn.ml.models import num_base_params, num_params
from cairn.ml.training import evaluate, segment_bounds
from cairn.node.client import CoordinatorClient
from cairn.node.errors import CairnError, CoordinatorError
from cairn.protocol import (
    MIN_GROUP_SIZE,
    Complaint,
    GroupResult,
    JobMode,
    JobSpec,
    JobStatus,
    RootRequest,
    RoundPhase,
    RoundView,
    SlashRequest,
    WitnessSignature,
    auth_message_for_digest,
)
from cairn.donation import valid_pledge
from cairn.receipts import why_not_owed
from cairn.scoring import class_gradients, round_signal, same_signal

log = logging.getLogger("cairn.witness")
_LOSS_SLACK = 1e-3  # two machines may round a loss differently
_MAX_DATA = 512 << 20
COMPLAINT_GRACE_S = 600  # for the coordinator to notice a complaint made on chain


class Refusal(CairnError):
    """The coordinator's claim does not hold up."""


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise Refusal(why)


def _round_hash(r: RoundView) -> str:
    return hashlib.sha256(r.model_dump_json().encode()).hexdigest()


@dataclass
class _Job:
    spec: JobSpec
    hashes: list[str] = field(default_factory=list)  # every round checked so far
    rounds: list[RoundView] = field(default_factory=list)
    broken: str = ""  # once a job's history is wrong, nothing more is signed for it
    finished_at: int | None = None  # history length when the job was signed off as ended
    validation: Dataset | None = None
    base: np.ndarray | None = None
    model: tuple[int, np.ndarray] | None = None


class Witness:
    def __init__(self, coordinator_url: str, account: LocalAccount, chain: ChainClient, coordinator: str,
                 state_path: str | Path, *, client: CoordinatorClient | None = None,
                 cache_dir: str | Path | None = None, device: str = "cpu",
                 object_root: Callable[[int, str], Any] | None = None) -> None:
        self.account = account
        self.address = account.address.lower()
        self.chain = chain
        self.coordinator = coordinator.lower()
        self.client = client or CoordinatorClient(coordinator_url, account, audience=self.coordinator)
        self.state_path = Path(state_path)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(user_cache_dir("cairn")) / "bases"
        self.device = device
        self.jobs: dict[int, _Job] = {}
        self.refused: dict[str, str] = {}
        self.signed: list[str] = []
        self.approved: set[str] = set()
        self.objected: set[str] = set()
        self.object = object_root or chain.object_root  # needs this witness's own key and gas
        self._deposits: set[str] = set()
        self._donors: set[str] = set()
        self._saved: dict[str, Any] = {}
        if self.state_path.exists():
            self._saved = json.loads(self.state_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ loop

    def run(self, stop: threading.Event, interval: float = 10.0) -> None:
        gate = self.chain.witness_gate_address
        if gate is None or self.address not in self.chain.witnesses():
            raise CairnError(f"{self.address} is not a witness of this deployment")
        while not stop.is_set():
            try:
                self.step()
            except CairnError as e:
                log.warning("%s", e)
            except Exception:  # keep serving other jobs; nothing was signed
                log.exception("witness step failed")
            stop.wait(interval)

    def step(self) -> None:
        """Check new rounds of every job, then look at what is waiting for a signature."""
        for j in self.client.jobs():
            if j.status is not JobStatus.AWAITING_DATA:
                self._guard(f"job {j.id}", lambda j=j: self.follow(j.id))
        work = self.client.witness_work()
        gate = self.chain.witness_gate_address or ""
        for r in work.roots:
            key = f"{r.job_id}:{r.root}"
            if self._guard(f"payout {key}", lambda r=r: self.check_root(r)):
                digest = signing.root_digest(
                    self.chain.chain_id, gate, r.job_id, r.root, r.cumulative_total, r.rounds_completed)
                self.approved.add(key)
                self._sign("root", key, digest)
        for s in work.slashes:
            if self._guard(f"slash {s.evidence}", lambda s=s: self.check_slash(s)):
                self._sign("slash", s.evidence, signing.slash_digest(self.chain.chain_id, gate, s.node, s.amount, s.evidence))
        self.watch_queue()

    def _guard(self, what: str, check) -> bool:
        try:
            check()
        except Refusal as e:
            if self.refused.get(what) != str(e):
                self.refused[what] = str(e)
                log.error("REFUSED %s: %s", what, e)
            return False
        except CoordinatorError as e:
            log.warning("%s: %s", what, e)
            return False
        self.refused.pop(what, None)
        return True

    def _sign(self, kind: str, key: str, digest: bytes) -> None:
        self.client.witness_sign(WitnessSignature(kind=kind, key=key, signature=signing.sign(digest, self.account)))  # type: ignore[arg-type]
        self.signed.append(key)
        log.info("signed %s %s", kind, key)

    def _save(self) -> None:
        for job_id, j in self.jobs.items():
            self._saved[str(job_id)] = {"hashes": j.hashes, "broken": j.broken, "finished_at": j.finished_at}
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._saved), encoding="utf-8")
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------ jobs and rounds

    def _job(self, job_id: int) -> _Job:
        if job_id not in self.jobs:
            spec = self.client.job(job_id).spec
            onchain = self.chain.get_job(job_id)
            _require(onchain is not None, "job does not exist on chain")
            assert onchain is not None
            _require(onchain.spec_hash.lower() == spec.spec_hash(), "job spec differs from the on-chain commitment")
            _require(
                (onchain.reward_per_round, onchain.rounds) == (spec.reward_per_round, spec.rounds),
                "job budget differs from the escrow",
            )
            saved = self._saved.get(str(job_id), {})
            job = _Job(spec, broken=saved.get("broken", ""), finished_at=saved.get("finished_at"))
            # after a restart, what was checked before must still be there, unchanged
            hashes = saved.get("hashes", [])
            while len(job.rounds) < len(hashes):
                page = self.client.history(job_id, len(job.rounds))
                _require(bool(page), "checked rounds have disappeared from the history")
                job.rounds += page[: len(hashes) - len(job.rounds)]
            job.hashes = [_round_hash(r) for r in job.rounds]
            _require(job.hashes == hashes, "the coordinator rewrote rounds that were already checked")
            self.jobs[job_id] = job
        return self.jobs[job_id]

    def follow(self, job_id: int) -> None:
        job = self._job(job_id)
        _require(not job.broken, job.broken)
        while page := self.client.history(job_id, len(job.rounds)):
            for r in page:
                try:
                    self.check_round(job_id, job, r)
                except Refusal as e:
                    job.broken = f"round {r.id}: {e}"
                    self._save()
                    raise Refusal(job.broken) from e
                job.rounds.append(r)
                job.hashes.append(_round_hash(r))
            self._save()

    def check_round(self, job_id: int, job: _Job, r: RoundView) -> None:
        spec = job.spec
        done = [x for x in job.rounds if x.phase is RoundPhase.DONE]
        _require(r.job_id == job_id and r.index == len(done), "round is out of sequence")
        _require(r.id not in {x.id for x in job.rounds}, "round appears twice")
        members = [m for g in r.groups for m in g.members]
        _require(len(set(members)) == len(members), "a node appears twice in one round")
        _require(spec.min_nodes <= r.participants <= spec.max_nodes, "wrong number of participants")
        for g in r.groups:
            _require(set(g.survivors) <= set(g.members) and len(set(g.survivors)) == len(g.survivors),
                     "a group credits nodes that are not in it")
            _require(bool(g.accepted) == (g.fault == ""), "a group's verdict contradicts itself")
        if r.phase is RoundPhase.DONE:
            _require(len(members) == r.participants, "participants and group members differ")
            _require(any(g.accepted and g.survivors for g in r.groups), "a round counts without any accepted work")
        for who in {m for g in r.groups if g.donated for m in g.members} - self._donors:
            # otherwise a coordinator could call a paid node a donor and keep its pay from it
            _require(spec.accepts_donations, "this job does not take donated compute")
            _require(valid_pledge(self.coordinator, who, self.client.pledge(who)), f"{who} never agreed to work for free")
            self._donors.add(who)
        for who in {m for g in r.groups if not g.donated for m in g.survivors} - self._deposits:
            _require(self.chain.deposit_of(who) > 0, f"{who} is credited but has no deposit on chain")
            self._deposits.add(who)
        if spec.mode is JobMode.PRIVATE:
            _require(all(len(g.members) >= MIN_GROUP_SIZE for g in r.groups), "a group is too small to hide its members")
            if r.groups:
                self._check_private(job_id, job, r)
        else:
            _require(all(len(g.members) == 1 for g in r.groups), "compute results must be per node")

    def _params(self, job_id: int, job: _Job, version: int) -> np.ndarray:
        if job.model is None or job.model[0] != version:
            size = num_params(job.spec.model) * 4
            raw, got = self.client.model_bytes(job_id, size, version)
            _require(got == version and len(raw) == size, "wrong model returned")
            job.model = (version, np.frombuffer(raw, "<f4").astype(np.float32))
        return job.model[1]

    def _past(self, job_id: int, version: int) -> np.ndarray:
        size = num_params(self.jobs[job_id].spec.model) * 4
        raw, got = self.client.model_bytes(job_id, size, version)
        _require(got == version and len(raw) == size, "wrong model returned")
        return np.frombuffer(raw, "<f4").astype(np.float32)

    def _base(self, job_id: int, job: _Job) -> np.ndarray | None:
        sha = job.spec.model.base_sha256
        if sha is not None and job.base is None:
            size = num_base_params(job.spec.model) * 4
            job.base = np.memmap(self.client.fetch_base(job_id, sha, size, self.cache_dir), dtype="<f4", mode="r")
        return job.base

    def _loss(self, job_id: int, job: _Job, params: np.ndarray) -> float:
        if job.validation is None:
            raw = self.client.witness_file(f"jobs/{job_id}/validation", _MAX_DATA)
            _require(hashlib.sha256(raw).hexdigest() == job.spec.validation_sha256, "validation data was swapped")
            job.validation = from_npz_bytes(raw, job.spec.model)
        return float(evaluate(job.spec.model, params, job.validation, base=self._base(job_id, job), device=self.device).loss)

    def _check_private(self, job_id: int, job: _Job, r: RoundView) -> None:
        spec = job.spec
        base = self._params(job_id, job, r.index)
        size = num_params(spec.model) * 4
        accepted: list[tuple[GroupResult, np.ndarray]] = []
        judged = [g for g in r.groups if g.accepted or (g.fault == "harm" and not g.reason.startswith("secagg"))]
        base_loss = self._loss(job_id, job, base) if judged else 0.0
        for g in judged:
            raw = self.client.witness_file(f"jobs/{job_id}/deltas/{r.id}/{g.group_id}", size)
            _require(len(raw) == size, "group update has the wrong size")
            delta = np.frombuffer(raw, "<f4").astype(np.float32)
            loss = self._loss(job_id, job, base + delta) if np.isfinite(delta).all() else math.inf
            over = loss - base_loss - spec.max_val_loss_increase
            if not math.isfinite(loss) or abs(over) > _LOSS_SLACK * (1 + abs(base_loss)):
                fine = math.isfinite(loss) and over < 0
                _require(fine == g.accepted,
                         f"group {g.group_id} was {'accepted' if g.accepted else 'rejected'}, but its validation loss "
                         f"is {loss:.4f} against a base of {base_loss:.4f}")
            if g.accepted:
                accepted.append((g, delta))
        mine = None
        if len(accepted) > 1:
            models = [base] + [self._past(job_id, v) for v in range(r.index - 1, max(r.index - COPIES, 0) - 1, -1)]
            past = [a - b for a, b in zip(models, models[1:], strict=False)]
            assert job.validation is not None
            grads = class_gradients(spec, base, job.validation, self._base(job_id, job), self.device)
            mine = round_signal(grads, [d for _, d in accepted], past)
        _require(same_signal(mine, r.signal, len(accepted)), "the contribution measurements do not follow from the updates")
        if r.phase is RoundPhase.DONE:
            weight = sum(len(g.survivors) for g, _ in accepted)
            step = sum(len(g.survivors) * d.astype(np.float64) for g, d in accepted) / weight
            want = base + np.asarray(step, dtype=np.float32)
            new = self._params(job_id, job, r.index + 1)
            gap = float(np.linalg.norm(new.astype(np.float64) - want))
            _require(gap <= 1e-4 * (1 + float(np.linalg.norm(want))), "the new model is not the average of the accepted groups")

    # ------------------------------------------------------------------ what gets signed

    def check_root(self, r: RootRequest) -> None:
        job = self._job(r.job_id)
        _require(not job.broken, job.broken)
        if r.history_len > len(job.rounds):
            self.follow(r.job_id)  # a round ended since we last looked
        _require(r.history_len <= len(job.rounds), "payout covers rounds that have not been checked yet")
        if job.finished_at is not None:
            _require(r.finished and r.history_len == job.finished_at, "the job was already signed off as ended")
        if r.finished:
            status = self.client.job(r.job_id).status
            _require(status in (JobStatus.COMPLETED, JobStatus.CANCELLED), "job is settled as ended but still running")
            _require(r.history_len == len(job.rounds), "final settlement leaves out rounds")
        fixed = self._corrections(r, job)
        ledger = fairpay.replay(job.spec, job.rounds[: r.history_len], r.finished, fixed)
        _require(ledger.completed == r.rounds_completed, "wrong number of completed rounds")
        root, _ = merkle.build(r.job_id, ledger.earned)
        _require(sum(ledger.earned.values()) == r.cumulative_total and root.lower() == r.root,
                 "payout amounts do not follow from the round history")
        if r.finished and job.finished_at is None:
            job.finished_at = r.history_len
            self._save()

    def _corrections(self, r: RootRequest, job: _Job) -> list[Complaint]:
        """The complaints this payout honours. Each must be proven, and no proven one may be missing."""
        rounds = {x.id: x for x in job.rounds[: r.history_len]}
        listed = self.client.corrections(r.job_id)
        _require(len(listed) >= r.corrections, "corrections are missing")
        listed = listed[: r.corrections]
        for c in listed:
            _require(c.round_id in rounds, "a correction names an unknown round")
            why = why_not_owed(job.spec, rounds[c.round_id], c, self.coordinator)
            _require(not why, f"a correction for {c.node} is not proven: {why}")
        done = {(c.round_id, c.node) for c in listed}
        for x in self.chain.complaints(r.job_id):
            try:
                c = Complaint.model_validate_json(x.data)
            except ValueError:
                continue
            if c.round_id in rounds and not why_not_owed(job.spec, rounds[c.round_id], c, self.coordinator):
                late = self.chain.now() - x.at > COMPLAINT_GRACE_S
                _require((c.round_id, c.node) in done or not late,
                         f"{c.node} proved on chain that it delivered in round {c.round_id}, and this payout ignores it")
        return listed

    def watch_queue(self) -> None:
        """Payouts that would go ahead unsigned. Object to any we have checked and refuse, and to any
        we could not check in good time: it then simply needs signatures like every other."""
        if not self.chain.fallback_delay():
            return
        for job_id in range(1, self.chain.job_count() + 1):
            q = self.chain.queued_root(job_id)
            key = f"{job_id}:{q.root}" if q else ""
            if q is None or q.objected or key in self.approved or key in self.objected:
                continue
            refused = self.refused.get(f"payout {key}")
            if refused is None and self.chain.now() < q.releasable_at - self.chain.fallback_delay() // 2:
                continue
            log.error("objecting on chain to unsigned payout %s: %s", key, refused or "it could not be checked")
            self.object(job_id, q.root)
            self.objected.add(key)

    def check_slash(self, s: SlashRequest) -> None:
        _require("0x" + hashlib.sha256(s.record.encode()).hexdigest() == s.evidence, "record does not match its hash")
        try:
            rec = json.loads(s.record)
            job_id, round_id, req = int(rec["job_id"]), str(rec["round_id"]), rec["request"]
            shard, seed, version = int(rec["shard_index"]), int(rec["seed"]), int(rec["base_model_version"])
            update_sha = str(rec["update_sha256"])
            path, ts, nonce, sig = (str(req[k]) for k in ("path", "timestamp", "nonce", "signature"))
        except (KeyError, TypeError, ValueError) as e:
            raise Refusal(f"malformed evidence: {e}") from e
        _require(rec.get("node") == s.node, "evidence names another node")
        _require(0 < s.amount <= self.chain.min_stake(), "slash exceeds one minimum stake")
        job = self._job(job_id)
        _require(job.spec.mode is JobMode.COMPUTE and round_id.startswith(f"{job_id}-"), "not a compute round of this job")
        # The node signed the task it was given and the hash of its answer. Without that, the
        # coordinator could invent either one.
        want = f"/v1/rounds/{round_id}/compute?shard={shard}&seed={seed}&version={version}&chain="
        _require(path.startswith(want), "the node's signed request was for a different task")
        text = path[len(want):]
        hashes = [text[k : k + 64] for k in range(0, len(text), 64)]
        _require(len(hashes) == len(segment_bounds(job.spec.train.local_steps)) and hashes[-1] == update_sha,
                 "the committed checkpoints do not fit the job and update")
        msg = auth_message_for_digest(self.coordinator, "POST", path, ts, nonce, update_sha)
        try:
            signer = Account.recover_message(encode_defunct(text=msg), signature=sig).lower()
        except Exception as e:
            raise Refusal("the node's signature is malformed") from e
        _require(signer == s.node, "the node did not sign this upload")
        size, segment = num_params(job.spec.model) * 4, rec.get("segment")
        raw = self.client.witness_file(f"evidence/{s.evidence}", 2 * size)
        if segment is None:
            parts, expect = [raw], [update_sha]
        else:
            _require(isinstance(segment, int) and 0 <= segment < len(hashes), "no such segment")
            start = hashlib.sha256(bytes(size)).hexdigest()
            parts, expect = [raw[:size], raw[size:]], [start, *hashes][segment : segment + 2]
        _require([hashlib.sha256(p).hexdigest() for p in parts] == expect, "stored evidence is not what the node committed to")
        _require(0 <= shard < len(job.spec.shard_sha256s), "no such shard")
        data = self.client.witness_file(f"jobs/{job_id}/shards/{shard}", _MAX_DATA)
        _require(hashlib.sha256(data).hexdigest() == job.spec.shard_sha256s[shard], "shard was swapped")
        auditor = audit.Auditor(job.spec, self._params(job_id, job, version), from_npz_bytes(data, job.spec.model), seed,
                                self._base(job_id, job), self.device)
        arrays = [np.frombuffer(p, "<f4").astype(np.float32) for p in parts]
        verdict = auditor.whole(arrays[0]) if segment is None else auditor.segment(segment, *arrays)
        _require(verdict.kind == "slash",
                 f"replaying the task does not prove cheating (error {verdict.error:.3g}, {verdict.kind})")
