"""NodeAgent: polls the coordinator for tasks and drives both training modes.

The coordinator is treated as untrusted. The agent
  * pins the coordinator address (given by the caller, or taken once from /v1/info),
  * verifies the job's spec hash against the on-chain job and keeps ONE immutable copy,
  * bounds model size and shard size before allocating,
  * checks shard hashes,
  * refuses private jobs whose DP is weaker than the owner's limits,
  * charges the privacy ledger BEFORE training and stops when the budget is gone,
  * never trains twice for one round id, never reveals both share kinds for a peer.
Raw data is never logged or sent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from eth_account import Account
from platformdirs import user_cache_dir
from eth_account.messages import encode_defunct
from eth_account.signers.local import LocalAccount

from cairn.chain.base import ChainClient
from cairn.ml import data as mldata
from cairn.ml import models as mlmodels
from cairn.ml import training as mltrain
from cairn.node.client import CoordinatorClient
from cairn.node.errors import CairnError, CoordinatorError, FatalNodeError, NoReceipt, SecurityViolation
from cairn.privacy.accountant import PrivacyLedger
from cairn.privacy.secagg import SecAggClient, verify_advert
from cairn.protocol import (
    MIN_GROUP_SIZE,
    Complaint,
    JobMode,
    JobSpec,
    KeyAdvert,
    Receipt,
    RegisterNodeRequest,
    SharesRequest,
    Task,
    secagg_threshold,
)
from cairn.donation import pledge_text
from cairn.node.polite import Interrupted, Manners
from cairn.receipts import why_not_owed

log = logging.getLogger("cairn.node")

AGENT_VERSION = "cairn-node/0.1"

# One privacy budget per node (not per dataset content: editing a row must not reset it).
NODE_LEDGER_KEY = "node"


@dataclass(frozen=True)
class DPLimits:
    """The data owner's floor for privacy. Jobs weaker than this are refused."""

    min_noise_multiplier: float = 0.5
    max_sample_rate: float = 0.5
    max_delta: float = 1e-3


@dataclass(frozen=True)
class NodeLimits:
    max_params: int = 20_000_000  # float32 -> 80 MB at most
    max_shard_bytes: int = 64 * 1024 * 1024
    max_base_bytes: int = 4 * 1024 * 1024 * 1024
    max_poll_seconds: float = 10.0


@dataclass
class NodeStats:
    rounds_trained: int = 0
    rounds_refused: int = 0
    epsilon_charged: float = 0.0
    errors: int = 0
    events: list[str] = field(default_factory=list)


class NodeAgent:
    def __init__(
        self,
        coordinator_url: str,
        account: LocalAccount,
        job_id: int,
        dataset: mldata.Dataset | None = None,
        ledger: PrivacyLedger | None = None,
        device: str = "cpu",
        *,
        expected_coordinator: str | None = None,
        chain: ChainClient | None = None,
        allow_unverified_spec: bool = False,
        dp_limits: DPLimits | None = None,
        limits: NodeLimits | None = None,
        client: CoordinatorClient | None = None,
        join_interval: float = 3.0,
        cache_dir: str | Path | None = None,
        receipts_path: str | Path | None = None,
        donate: bool = False,
        manners: Manners | None = None,
    ):
        self.url = coordinator_url
        self.account = account
        self.address = account.address.lower()
        self.job_id = job_id
        self.dataset = dataset
        self.ledger = ledger
        self.device = device
        self.chain = chain
        self.dp_limits = dp_limits or DPLimits()
        self.limits = limits or NodeLimits()
        self.join_interval = join_interval
        self.cache_dir = Path(cache_dir) if cache_dir else Path(user_cache_dir("cairn")) / "bases"
        self._expected = expected_coordinator.lower() if expected_coordinator else None
        self._allow_unverified = allow_unverified_spec
        self._client_override = client
        self.client: CoordinatorClient | None = None
        self.coordinator: str | None = None  # pinned address
        self._spec: JobSpec | None = None  # the one immutable spec
        self._spec_hash: str | None = None
        self._shards: dict[int, mldata.Dataset] = {}
        self._seen: set[tuple[str, str]] = set()  # (round_id, phase) already handled
        self._secagg: dict[str, tuple[SecAggClient, KeyAdvert]] = {}
        self._group: dict[str, int] = {}
        self._inflight: dict[str, Future] = {}
        self._sent_masked: set[str] = set()
        self._base_weights: np.ndarray | None = None
        self._last_note = ""
        self._checkpoints: tuple[str | None, list[bytes]] = (None, [])
        self.receipts: dict[str, list[Receipt]] = {}  # of rounds not settled yet
        self._receipts_path = Path(receipts_path) if receipts_path else None
        self._last_check = 0.0
        if self._receipts_path and self._receipts_path.exists():
            saved = json.loads(self._receipts_path.read_text(encoding="utf-8"))
            self.receipts = {k: [Receipt.model_validate(r) for r in v] for k, v in saved.items()}
        self._receipt_lock = threading.Lock()
        self.denied: set[str] = set()
        self.donate, self.manners = donate, manners
        self._was_blocked = ""
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cairn-train")
        self._stop: threading.Event | None = None
        self._last_join = 0.0
        self._join_refused = False
        self._checked_rounds: set[str] = set()
        self.stats = NodeStats()
        self.stop_reason: str | None = None

    # ------------------------------------------------------------------ helpers

    def _note(self, msg: str) -> None:
        log.info(msg)
        self.stats.events.append(msg)

    def sign_text(self, text: str) -> str:
        sig = Account.sign_message(encode_defunct(text=text), self.account.key).signature.hex()
        return sig if sig.startswith("0x") else "0x" + sig

    # ------------------------------------------------------------------ startup checks

    def startup(self) -> None:
        """Pin the coordinator, verify the job, register. Raises on anything suspicious."""
        probe = self._client_override or CoordinatorClient(self.url)
        info = probe.info()
        if self._expected is None:
            if self.chain is not None:
                self._expected = self.chain.coordinator_address.lower()
            else:
                self._expected = info.coordinator  # trust on first use, then pinned
                self._note(f"pinned coordinator {self._expected} (first use)")
        if info.coordinator != self._expected:
            raise SecurityViolation(
                f"coordinator reports address {info.coordinator} but {self._expected} was expected"
            )
        if self.chain is not None and info.chain_id != self.chain.chain_id:
            raise SecurityViolation(f"coordinator chain id {info.chain_id} != ours {self.chain.chain_id}")
        self.coordinator = self._expected
        if self._client_override is not None:
            self.client = self._client_override
            self.client.account = self.account
            self.client.audience = self.coordinator
        else:
            probe.close()
            self.client = CoordinatorClient(self.url, self.account, audience=self.coordinator)
        self._load_job()
        try:
            pledge = self.sign_text(pledge_text(self.coordinator, self.address)) if self.donate else ""
            self.client.register(RegisterNodeRequest(device=self.device, agent_version=AGENT_VERSION, pledge=pledge))
        except CoordinatorError as e:
            if e.status == 403:
                hint = "" if self.donate else ". Stake tokens first with `cairn node stake`."
                raise FatalNodeError(f"not registered: {e.detail}{hint}") from e
            raise
        self._base()  # a long download belongs before the first round, not inside its deadline

    def _load_job(self) -> None:
        job = self.client.job(self.job_id)  # type: ignore[union-attr]
        if job.id != self.job_id:
            raise SecurityViolation(f"asked for job {self.job_id}, coordinator sent job {job.id}")
        spec = JobSpec.model_validate_json(job.spec.model_dump_json())  # deep, independent copy
        h = spec.spec_hash()
        if self.chain is not None:
            onchain = self.chain.get_job(self.job_id)
            if onchain is None:
                raise SecurityViolation(f"job {self.job_id} does not exist on-chain")
            if onchain.spec_hash.lower() != h:
                raise SecurityViolation(
                    f"job {self.job_id}: spec hash {h} does not match the on-chain commitment {onchain.spec_hash}"
                )
            if (
                onchain.coordinator.lower() != self.chain.job_authority.lower()
                or self.chain.coordinator_address.lower() != self.coordinator
            ):
                raise SecurityViolation("the on-chain coordinator of this job is not the one this deployment trusts")
            if job.sponsor != onchain.sponsor.lower():
                raise SecurityViolation("job sponsor differs from the on-chain sponsor")
        elif not self._allow_unverified:
            raise FatalNodeError(
                "no chain connection to verify the job's spec hash; pass a chain "
                "(or allow_unverified_spec=True for local experiments only)"
            )
        self._check_spec(spec)
        self._spec, self._spec_hash = spec, h

    def _check_spec(self, spec: JobSpec) -> None:
        # size before anything is allocated
        n = mlmodels.num_params(spec.model)
        if n > self.limits.max_params:
            raise SecurityViolation(f"model has {n} parameters, over the local limit {self.limits.max_params}")
        if self.donate and not spec.accepts_donations:
            raise FatalNodeError("this job does not take donated compute")
        base_bytes = mlmodels.num_base_params(spec.model) * 4
        if base_bytes > self.limits.max_base_bytes:
            raise SecurityViolation(
                f"the job's base model is {base_bytes >> 20} MB, over your limit of {self.limits.max_base_bytes >> 20} MB")
        if spec.mode is JobMode.PRIVATE:
            if self.dataset is None:
                raise FatalNodeError("this is a private job: provide your own dataset (--data)")
            if spec.dp is None:
                raise SecurityViolation("private job without DP settings")
            lim = self.dp_limits
            if spec.dp.noise_multiplier < lim.min_noise_multiplier:
                raise SecurityViolation(
                    f"job noise multiplier {spec.dp.noise_multiplier} is below your minimum "
                    f"{lim.min_noise_multiplier}"
                )
            if spec.train.sample_rate > lim.max_sample_rate:
                raise SecurityViolation(
                    f"job sample rate {spec.train.sample_rate} exceeds your maximum {lim.max_sample_rate}"
                )
            if spec.dp.delta > lim.max_delta:
                raise SecurityViolation(f"job delta {spec.dp.delta} exceeds your maximum {lim.max_delta}")
            if self.ledger is None:
                raise FatalNodeError("private jobs need a privacy ledger; refusing to train without one")
            ledger_delta = getattr(self.ledger, "delta", None)
            if ledger_delta is not None and spec.dp.delta > ledger_delta:
                raise SecurityViolation(
                    f"job delta {spec.dp.delta} is weaker than your ledger delta {ledger_delta}"
                )
            self._check_dataset(spec)
        elif spec.min_nodes < 1:
            raise SecurityViolation("bad job")

    def _check_dataset(self, spec: JobSpec) -> None:
        ds = self.dataset
        assert ds is not None
        if list(ds.x.shape[1:]) != list(spec.model.input_shape):
            raise FatalNodeError(
                f"your data has feature shape {tuple(ds.x.shape[1:])} but the job expects "
                f"{tuple(spec.model.input_shape)}"
            )
        if len(ds.y) == 0 or int(ds.y.min()) < 0 or int(ds.y.max()) >= spec.model.num_classes:
            raise FatalNodeError("your labels do not fit the job's number of classes")
        if len(ds.y) * spec.train.sample_rate < 1:
            raise FatalNodeError("your dataset is too small for this job's sample rate")

    # ------------------------------------------------------------------ main loop

    def run(self, stop_event: threading.Event | None = None) -> str:
        """Blocks until the job is done, the budget is exhausted, or `stop_event` is set.
        Returns the reason it stopped."""
        stop = stop_event or threading.Event()
        self._stop = stop
        backoff = 1.0
        try:
            if self.client is None:
                self.startup()
            while not stop.is_set():
                delay = 0.5
                if self._must_wait():
                    stop.wait(2.0)
                    continue
                try:
                    task = self.client.next_task(self.job_id)  # type: ignore[union-attr]
                    backoff = 1.0
                    delay = min(max(task.retry_after, 0.05), self.limits.max_poll_seconds)
                    if self._handle(task):
                        break
                except SecurityViolation:
                    raise
                except CoordinatorError as e:
                    if e.status in (401, 403, 404):
                        raise FatalNodeError(str(e)) from e
                    self.stats.errors += 1
                    log.warning("task poll failed: %s", e)
                    delay = backoff = min(backoff * 2, 30.0)
                except CairnError as e:
                    self.stats.errors += 1
                    log.warning("%s", e)
                    delay = backoff = min(backoff * 2, 30.0)
                if self.stop_reason:
                    break
                stop.wait(delay * (0.9 + 0.2 * random.random()))
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._reap()
            try:
                if self.client is not None and self.receipts:
                    self.check_credit()
            except CairnError as e:
                log.warning("could not check whether our work was credited: %s", e)
            if self.client is not None and self._client_override is None:
                self.client.close()
        if self.stop_reason is None:
            self.stop_reason = "stopped"
        return self.stop_reason

    def _must_wait(self) -> bool:
        """The computer is needed for something else. Not asking for work also takes us off the waiting list."""
        if self.manners is None or self._inflight:
            return False
        why = self.manners.blocked()
        if why != self._was_blocked:
            self._was_blocked = why
            self._note(f"pausing: {why}" if why else "carrying on")
        return bool(why)

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()

    # ------------------------------------------------------------------ task dispatch

    def _handle(self, task: Task) -> bool:
        """Returns True when the job is finished."""
        self._reap()
        if task.kind == "job_done":
            self.stop_reason = "job_done"
            return True
        if task.job_id is not None and task.job_id != self.job_id:
            raise SecurityViolation(f"task for job {task.job_id}, but this node works on job {self.job_id}")
        if task.note and task.note != self._last_note:
            self._last_note = task.note
            self._note(f"coordinator: {task.note}")
        if task.kind == "wait":
            self._heartbeat()
            return False
        if not task.round_id or len(task.round_id) > 128:
            raise SecurityViolation("task without a usable round id")
        rid = task.round_id
        self._verify_spec_unchanged(rid)
        key = (rid, task.kind)
        if key in self._seen:
            return False  # already acted on this phase; never redo (one key set, one training)
        if task.kind in ("unmask", "reveal") and rid in self._inflight:
            # Our upload may start the next phase before its own reply has reached us. Ask again shortly.
            return False
        if task.kind == "keys":
            self._seen.add(key)
            self._do_keys(task)
        elif task.kind == "shares":
            self._seen.add(key)
            self._do_shares(task)
        elif task.kind == "masked":
            self._seen.add(key)
            self._inflight[rid] = self._pool.submit(self._do_masked, task)
        elif task.kind == "unmask":
            self._seen.add(key)
            self._do_unmask(task)
        elif task.kind == "reveal":
            self._seen.add(key)
            self._inflight[rid + "/reveal"] = self._pool.submit(self._do_reveal, task)
        elif task.kind == "compute":
            self._seen.add(key)
            self._inflight[rid] = self._pool.submit(self._do_compute, task)
        return False

    def _reap(self) -> None:
        for rid, fut in list(self._inflight.items()):
            if not fut.done():
                continue
            del self._inflight[rid]
            try:
                fut.result()
            except _BudgetStop as e:
                self.stop_reason = "budget_exhausted"
                self._note(f"privacy budget exhausted: {e}")
            except Interrupted as e:
                self._note(f"gave up round {rid}: {e}")
            except NoReceipt as e:
                self.stop_reason = f"fatal: {e}"
                self._note(str(e))
            except SecurityViolation as e:
                self.stats.rounds_refused += 1
                self._note(f"refused round {rid}: {e}")
            except FatalNodeError as e:
                self.stop_reason = f"fatal: {e}"
                self._note(str(e))
            except Exception as e:  # noqa: BLE001 - a failed round must not kill the node
                self.stats.errors += 1
                log.warning("round %s failed: %s: %s", rid, e.__class__.__name__, e)

    # ------------------------------------------------------------------ receipts

    def _keep_receipt(self, rid: str | None, r: Receipt) -> None:
        with self._receipt_lock:
            self.receipts.setdefault(str(rid), []).append(r)
            self._save_receipts()

    def _save_receipts(self) -> None:
        if self._receipts_path is None:
            return
        self._receipts_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._receipts_path.with_name(self._receipts_path.name + ".tmp")
        tmp.write_text(json.dumps({k: [r.model_dump(mode="json") for r in v] for k, v in self.receipts.items()}), encoding="utf-8")
        os.replace(tmp, self._receipts_path)

    def check_credit(self) -> None:
        """Compare finished rounds with our receipts, and complain where our work is denied."""
        spec, mine = self._spec, f"{self.job_id}-"
        if spec is None or not any(k.startswith(mine) for k in self.receipts):
            return
        finished = {r.id: r for r in self.client.rounds(self.job_id) if r.finished_at is not None}  # type: ignore[union-attr]
        for rid in [k for k in self.receipts if k in finished]:
            c = Complaint(round_id=rid, node=self.address, receipts=self.receipts[rid])
            if not why_not_owed(spec, finished[rid], c, str(self.coordinator)):
                try:
                    self.client.complain(self.job_id, c)  # type: ignore[union-attr]
                    self._note(f"round {rid} did not credit our work; our receipts proved it and the pay was corrected")
                except CoordinatorError as e:
                    if rid not in self.denied:
                        self._note(f"the coordinator denies our work in round {rid} and rejects our receipts ({e.detail}). "
                                   f"Put the proof on chain with `cairn node dispute --job {self.job_id}`")
                    self.denied.add(rid)
                    continue
            with self._receipt_lock:
                del self.receipts[rid]
                self._save_receipts()

    def _heartbeat(self) -> None:
        import time

        if time.monotonic() - self._last_check > 5 * self.join_interval:
            self._last_check = time.monotonic()
            self.check_credit()

        now = time.monotonic()
        if now - self._last_join < self.join_interval:
            return
        self._last_join = now
        try:
            self.client.join(self.job_id)  # type: ignore[union-attr]
            self._join_refused = False
        except CoordinatorError as e:
            if e.status == 403 and not self._join_refused:
                self._join_refused = True
                self._note(f"the coordinator will not give this node work: {e.detail}. Your stake may be "
                           "below the minimum or held by a pending slash; check `cairn wallet balance`")
            log.debug("join: %s", e)

    def _verify_spec_unchanged(self, rid: str) -> None:
        if rid in self._checked_rounds:
            return
        job = self.client.job(self.job_id)  # type: ignore[union-attr]
        if job.spec.spec_hash() != self._spec_hash:
            raise SecurityViolation("the coordinator changed the job spec after we verified it")
        self._checked_rounds.add(rid)

    # ------------------------------------------------------------------ private mode

    def _do_keys(self, task: Task) -> None:
        spec = self._spec
        assert spec is not None
        if spec.mode is not JobMode.PRIVATE or task.group_id is None:
            raise SecurityViolation("keys task for a job that is not private")
        sa = SecAggClient(self.address, task.round_id, task.group_id, self.sign_text)
        advert = sa.advertise()
        self._secagg[task.round_id] = (sa, advert)  # type: ignore[index]
        self._group[task.round_id] = task.group_id  # type: ignore[index]
        self.client.post_keys(task.round_id, advert)  # type: ignore[union-attr,arg-type]

    def _do_shares(self, task: Task) -> None:
        rid = task.round_id
        entry = self._secagg.get(rid)  # type: ignore[arg-type]
        if entry is None or task.adverts is None or task.group_id != self._group.get(rid):  # type: ignore[arg-type]
            self._refuse(rid, "shares phase without matching keys phase")
            return
        sa, mine = entry
        adverts = task.adverts
        addrs = [a.address for a in adverts]
        if len(set(addrs)) != len(addrs):
            self._refuse(rid, "duplicate addresses among the group's adverts")
            return
        if len(adverts) < MIN_GROUP_SIZE:
            self._refuse(rid, f"group of {len(adverts)} is below the minimum {MIN_GROUP_SIZE}")
            return
        own = [a for a in adverts if a.address == self.address]
        if len(own) != 1 or own[0].enc_pk != mine.enc_pk or own[0].mask_pk != mine.mask_pk:
            self._refuse(rid, "our own key advert is missing or altered")
            return
        for a in adverts:
            if not verify_advert(a, rid, task.group_id):  # type: ignore[arg-type]
                self._refuse(rid, f"bad signature on the key advert of {a.address}")
                return
        shares = sa.make_shares(adverts)
        self.client.post_shares(rid, SharesRequest(shares=shares))  # type: ignore[union-attr,arg-type]

    def _do_masked(self, task: Task) -> None:
        rid = task.round_id
        assert rid is not None
        spec = self._spec
        assert spec is not None and spec.dp is not None and self.dataset is not None
        entry = self._secagg.get(rid)
        if entry is None or task.incoming_shares is None or task.model_version is None:
            raise SecurityViolation("masked phase without a completed shares phase")
        sa, _ = entry
        incoming = task.incoming_shares
        senders = [s.sender for s in incoming]
        if len(set(senders)) != len(senders) or any(s.recipient != self.address for s in incoming):
            raise SecurityViolation("malformed share set")
        mask_set = len(senders) + 1
        need = secagg_threshold(mask_set)
        if mask_set < MIN_GROUP_SIZE or mask_set < need:
            raise SecurityViolation(f"only {mask_set} nodes in the mask set; refusing to take part")
        params = self._fetch_model(task.model_version)
        # budget is charged BEFORE any training happens
        try:
            eps = self.ledger.charge(  # type: ignore[union-attr]
                NODE_LEDGER_KEY, spec.train.sample_rate, spec.dp.noise_multiplier, spec.train.local_steps
            )
        except Exception as e:
            if e.__class__.__name__ == "BudgetExceeded":
                raise _BudgetStop(str(e)) from e
            raise
        self.stats.epsilon_charged = float(eps) if isinstance(eps, int | float) else self.stats.epsilon_charged
        delta = self._private_delta(spec, params)
        masked = sa.mask(np.asarray(delta, dtype=np.float32), incoming)
        self._keep_receipt(rid, self.client.post_masked(rid, np.asarray(masked, dtype="<u4").tobytes()))  # type: ignore[union-attr]
        self._sent_masked.add(rid)
        self.stats.rounds_trained += 1
        self._note(f"round {rid}: trained privately, update masked and sent")

    def _do_unmask(self, task: Task) -> None:
        rid = task.round_id
        entry = self._secagg.get(rid)  # type: ignore[arg-type]
        if entry is None or task.survivors is None or rid not in self._sent_masked:
            self._refuse(rid, "unmask requested for a round we did not take part in")
            return
        survivors = list(task.survivors)
        if len(set(survivors)) != len(survivors):
            self._refuse(rid, "duplicate survivors")
            return
        if len(survivors) < MIN_GROUP_SIZE:
            self._refuse(rid, "too few survivors to unmask safely")
            return
        sa, _ = entry
        reveal = sa.unmask(survivors)
        overlap = set(reveal.self_mask_shares) & set(reveal.mask_key_shares)
        if overlap:  # defence in depth: never reveal both kinds for one peer
            raise SecurityViolation("refusing to reveal both share kinds for a peer")
        self._keep_receipt(rid, self.client.post_unmask(rid, reveal))  # type: ignore[union-attr,arg-type]

    def _refuse(self, rid: str | None, why: str) -> None:
        self.stats.rounds_refused += 1
        self._note(f"refused round {rid}: {why}")

    # ------------------------------------------------------------------ compute mode

    def _do_compute(self, task: Task) -> None:
        spec = self._spec
        assert spec is not None
        if spec.mode is not JobMode.COMPUTE or task.shard_index is None or task.seed is None:
            raise SecurityViolation("compute task for a job that is not in compute mode")
        if task.model_version is None:
            raise SecurityViolation("compute task without a model version")
        idx = task.shard_index
        if not 0 <= idx < len(spec.shard_sha256s):
            raise SecurityViolation(f"shard index {idx} outside the job's {len(spec.shard_sha256s)} shards")
        shard = self._get_shard(idx)
        params = self._fetch_model(task.model_version)
        kept: list[bytes] = []

        def keep(c: np.ndarray) -> None:
            kept.append(c.astype("<f4").tobytes())
            if self.manners is not None:
                self.manners.breathe()

        if self.manners is not None:
            self.manners.begin()
        delta = self._compute_delta(spec, params, shard, int(task.seed), keep)
        hashes = [hashlib.sha256(c).hexdigest() for c in kept]
        r = self.client.post_compute(task.round_id, np.asarray(delta, dtype="<f4").tobytes(),  # type: ignore[union-attr,arg-type]
                                     shard=idx, seed=int(task.seed), version=task.model_version, chain=hashes)
        self._keep_receipt(task.round_id, r)  # type: ignore[arg-type]
        self._checkpoints = (task.round_id, kept)
        self.stats.rounds_trained += 1
        self._note(f"round {task.round_id}: trained on shard {idx}, update sent")

    def _private_delta(self, spec: JobSpec, params: np.ndarray) -> np.ndarray:
        assert self.dataset is not None and spec.dp is not None
        return mltrain.train_private(spec.model, params, self.dataset, spec.train, spec.dp, self.device,
                                     base=self._base())

    def _compute_delta(
        self, spec: JobSpec, params: np.ndarray, shard: mldata.Dataset, seed: int, keep: Callable[[np.ndarray], None]
    ) -> np.ndarray:
        # GPU results differ a little from the auditor's CPU replay; cairn.audit allows for that.
        return mltrain.train_compute(spec.model, params, shard, spec.train, seed, self.device, base=self._base(),
                                     keep=keep)

    def _do_reveal(self, task: Task) -> None:
        """Show the checkpoints around the segments picked for audit."""
        rid, kept = self._checkpoints
        if task.round_id != rid or not task.segments or not all(0 <= i < len(kept) for i in task.segments):
            self._refuse(task.round_id, "asked for checkpoints we never made")
            return
        start = bytes(len(kept[0]))
        parts = [c for i in task.segments for c in (kept[i - 1] if i else start, kept[i])]
        self.client.post_checkpoints(rid, b"".join(parts))  # type: ignore[union-attr]

    def _base(self) -> np.ndarray | None:
        assert self._spec is not None
        m = self._spec.model
        if m.base_sha256 is None:
            return None
        if self._base_weights is None:
            size = mlmodels.num_base_params(m) * 4
            path = self.client.fetch_base(self.job_id, m.base_sha256, size, self.cache_dir)  # type: ignore[union-attr]
            self._base_weights = np.memmap(path, dtype="<f4", mode="r")
        return self._base_weights

    def _get_shard(self, idx: int) -> mldata.Dataset:
        if idx in self._shards:
            return self._shards[idx]
        assert self._spec is not None
        raw = self.client.shard_bytes(self.job_id, idx, self.limits.max_shard_bytes)  # type: ignore[union-attr]
        if hashlib.sha256(raw).hexdigest() != self._spec.shard_sha256s[idx]:
            raise SecurityViolation(f"shard {idx} does not match its committed hash")
        ds = mldata.from_npz_bytes(raw, self._spec.model)
        self._shards[idx] = ds
        return ds

    # ------------------------------------------------------------------ model

    def _fetch_model(self, version: int) -> np.ndarray:
        assert self._spec is not None
        expected = mlmodels.num_params(self._spec.model) * 4
        raw, got = self.client.model_bytes(self.job_id, expected, version)  # type: ignore[union-attr]
        if got != version:
            raise SecurityViolation(f"asked for model version {version}, received {got}")
        if len(raw) != expected:
            raise SecurityViolation(f"model is {len(raw)} bytes, the architecture needs exactly {expected}")
        params = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if not np.all(np.isfinite(params)):
            raise SecurityViolation("model contains non-finite values")
        return params


class _BudgetStop(Exception):
    pass


def limit_threads(n: int | None) -> None:
    """Cap CPU threads used by torch/numpy so a node does not take over someone's computer."""
    if not n:
        return
    import os

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    import torch

    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialised; fine
