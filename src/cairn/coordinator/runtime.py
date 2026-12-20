"""Shared services for the coordinator: storage, files, chain access, views."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from cairn.chain.base import ChainClient
from cairn.chain.errors import ChainRevert
from cairn.protocol import (
    Complaint,
    GroupResult,
    JobSpec,
    JobStatus,
    JobView,
    NodeView,
    RoundPhase,
    RoundView,
    Signal,
)

from cairn.fairpay import PayLedger
from cairn.receipts import why_not_owed

from .db import MAIN_SCHEMA, NONCE_SCHEMA, Store
from .settings import Settings

log = logging.getLogger("cairn.coordinator")
T = TypeVar("T")

TERMINAL_PHASES = (RoundPhase.DONE.value, RoundPhase.FAILED.value)


class Reject(Exception):
    """A request the coordinator refuses, with the HTTP status to answer with."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Runtime:
    def __init__(self, chain: ChainClient, settings: Settings) -> None:
        self.chain = chain
        self.settings = settings
        self.data_dir = Path(settings.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.data_dir / "coordinator-v4.db", MAIN_SCHEMA, "FULL")
        self.nonce_store = Store(self.data_dir / "nonces.db", NONCE_SCHEMA, "NORMAL")
        self.runners: dict[int, Any] = {}
        self._specs: dict[int, JobSpec] = {}
        self._seen: dict[str, float] = {}
        self._bases: dict[int, np.ndarray] = {}
        self._ledgers: dict[int, tuple[PayLedger, int]] = {}  # with the last round row it includes
        self._ledger_lock = threading.RLock()
        self.audience = chain.coordinator_address.lower()

    # ------------------------------------------------------------------ chain

    async def chain_call(self, fn: Callable[..., T], *args: Any) -> T:
        return await asyncio.to_thread(fn, *args)

    # ------------------------------------------------------------------ files

    def job_dir(self, job_id: int) -> Path:
        return self.data_dir / "jobs" / str(int(job_id))

    def validation_path(self, job_id: int) -> Path:
        return self.job_dir(job_id) / "validation.npz"

    def shard_path(self, job_id: int, index: int) -> Path:
        return self.job_dir(job_id) / "shards" / f"{int(index)}.npz"

    def model_path(self, job_id: int, version: int) -> Path:
        return self.job_dir(job_id) / "models" / f"{int(version)}.f32"

    def base_path(self, job_id: int) -> Path:
        return self.job_dir(job_id) / "base.f32"

    def base_of(self, job_id: int, spec: JobSpec) -> np.ndarray | None:
        """Frozen pretrained weights, memory-mapped; None for jobs that train the whole model."""
        if spec.model.base_sha256 is None:
            return None
        if job_id not in self._bases:
            self._bases[job_id] = np.memmap(self.base_path(job_id), dtype="<f4", mode="r")
        return self._bases[job_id]

    def delta_path(self, job_id: int, round_id: str, group_id: int) -> Path:
        """Group means, kept until witnesses have checked the round. They are sums over a group of
        updates that already carry their own privacy noise."""
        return self.job_dir(job_id) / "deltas" / f"{round_id}-{int(group_id)}.f32"

    def evidence_path(self, evidence_hash: str) -> Path:
        return self.data_dir / "evidence" / (evidence_hash.removeprefix("0x") + ".f32")

    def save_model(self, job_id: int, version: int, params: np.ndarray) -> None:
        atomic_write(self.model_path(job_id, version), np.asarray(params, "<f4").tobytes())
        self._prune(job_id, version)

    def _prune(self, job_id: int, version: int) -> None:
        """Drop old models and group means, but nothing a witness may still have to check."""
        keep_from = version - self.settings.keep_model_versions
        if self.chain.witness_threshold():
            row = self.store.one(
                "SELECT MAX(rounds_completed) n FROM roots WHERE job_id=? AND status IN ('proposed','final')",
                (job_id,),
            )
            keep_from = min(keep_from, int(row["n"] or 0))
        for v in range(keep_from - 1, -1, -1):
            path = self.model_path(job_id, v)
            if not path.exists():
                break
            path.unlink(missing_ok=True)
        for row in self.store.all("SELECT id FROM rounds WHERE job_id=? AND idx<? AND deltas=1", (job_id, keep_from)):
            for path in self.delta_path(job_id, row["id"], 0).parent.glob(f"{row['id']}-*.f32"):
                path.unlink(missing_ok=True)
            self.store.run("UPDATE rounds SET deltas=0 WHERE id=?", (row["id"],))

    def ensure_initial_model(self, job_id: int, spec: JobSpec) -> None:
        """Version 0 exists as soon as a job opens, so nodes can always fetch the base model."""
        if self.model_path(job_id, 0).exists():
            return
        from cairn.ml.models import init_params

        self.save_model(job_id, 0, init_params(spec.model, spec.init_seed))

    def load_model_bytes(self, job_id: int, version: int) -> bytes | None:
        try:
            return self.model_path(job_id, version).read_bytes()
        except FileNotFoundError:
            return None

    def data_complete(self, job_id: int, spec: JobSpec) -> bool:
        if not self.validation_path(job_id).exists():
            return False
        if spec.model.base_sha256 and not self.base_path(job_id).exists():
            return False
        return all(self.shard_path(job_id, i).exists() for i in range(len(spec.shard_sha256s)))

    # ------------------------------------------------------------------ jobs

    def job_row(self, job_id: int) -> sqlite3.Row | None:
        return self.store.one("SELECT * FROM jobs WHERE id=?", (job_id,))

    def spec_of(self, row: sqlite3.Row) -> JobSpec:
        spec = self._specs.get(row["id"])
        if spec is None:
            spec = JobSpec.model_validate_json(row["spec"])
            self._specs[row["id"]] = spec
        return spec

    def set_status(self, job_id: int, status: JobStatus) -> None:
        self.store.run("UPDATE jobs SET status=? WHERE id=?", (status.value, job_id))

    def job_view(self, row: sqlite3.Row) -> JobView:
        runner = self.runners.get(row["id"])
        return JobView(
            id=row["id"],
            sponsor=row["sponsor"],
            spec=self.spec_of(row),
            status=JobStatus(row["status"]),
            rounds_completed=row["rounds_completed"],
            model_version=row["model_version"],
            paid_total=int(row["paid_total"]),
            latest_val_loss=row["val_loss"],
            latest_val_accuracy=row["val_acc"],
            waiting_nodes=runner.waiting() if runner else 0,
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------ nodes

    def node_row(self, address: str) -> sqlite3.Row | None:
        return self.store.one("SELECT * FROM nodes WHERE address=?", (address,))

    def donors(self, addresses: list[str]) -> dict[str, int]:
        """Those of the addresses that give their work for free, with their clean results so far."""
        rows = (self.node_row(a) for a in addresses)
        return {r["address"]: r["clean"] for r in rows if r is not None and r["pledge"] and not r["banned"]}

    def judge_donor(self, address: str, verdict: str) -> None:
        """After a check: a clean result counts, a doubtful one starts over, a fake one is the last."""
        self.store.run(
            {"pass": "UPDATE nodes SET clean=clean+1 WHERE address=?",
             "slash": "UPDATE nodes SET clean=0, banned=1 WHERE address=?"}.get(
                 verdict, "UPDATE nodes SET clean=0 WHERE address=?"), (address,))

    def touch(self, address: str) -> None:
        """Record liveness, writing to disk at most every few seconds per node."""
        now = time.time()
        if now - self._seen.get(address, 0.0) < 5.0:
            return
        self._seen[address] = now
        self.store.run("UPDATE nodes SET last_seen=? WHERE address=?", (now, address))

    def node_view(self, row: sqlite3.Row, stake: int) -> NodeView:
        return NodeView(
            address=row["address"],
            device=row["device"],
            stake=stake,
            reputation=row["reputation"],
            rounds_accepted=row["accepted"],
            rounds_rejected=row["rejected"],
            rounds_dropped=row["dropped"],
            earned_total=int(row["earned_total"]),
            last_seen=row["last_seen"],
            donor=bool(row["pledge"]),
        )

    # ------------------------------------------------------------------ rounds

    def round_view(self, row: sqlite3.Row) -> RoundView:
        groups = [GroupResult.model_validate(g) for g in json.loads(row["groups"])]
        return RoundView(
            id=row["id"],
            job_id=row["job_id"],
            index=row["idx"],
            phase=RoundPhase(row["phase"]),
            participants=row["participants"],
            deadline=row["deadline"],
            groups=groups,
            val_loss=row["val_loss"],
            val_accuracy=row["val_acc"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            signal=Signal.model_validate_json(row["signal"]) if row["signal"] else None,
        )

    # ------------------------------------------------------------------ pay

    def history(self, job_id: int, after: int = 0, limit: int = -1) -> list[RoundView]:
        """Finished rounds, oldest first: the public record that pay is computed from."""
        rows = self.store.all(
            "SELECT * FROM rounds WHERE job_id=? AND phase IN (?,?) ORDER BY rowid LIMIT ? OFFSET ?",
            (job_id, *TERMINAL_PHASES, limit, after),
        )
        return [self.round_view(r) for r in rows]

    def corrections(self, job_id: int) -> list[Complaint]:
        rows = self.store.all("SELECT complaint FROM corrections WHERE job_id=? ORDER BY id", (job_id,))
        return [Complaint.model_validate_json(r["complaint"]) for r in rows]

    def round_by_id(self, job_id: int, round_id: str) -> RoundView | None:
        row = self.store.one("SELECT * FROM rounds WHERE id=? AND job_id=? AND phase IN (?,?)",
                             (round_id, job_id, *TERMINAL_PHASES))
        return None if row is None else self.round_view(row)

    def uphold(self, job_id: int, c: Complaint) -> str:
        """Record a complaint if its receipts prove it. Returns the reason if they do not."""
        row, r = self.job_row(job_id), self.round_by_id(job_id, c.round_id)
        if row is None or r is None:
            return "no such finished round"
        why = why_not_owed(self.spec_of(row), r, c, self.audience)
        if not why:
            self.store.run("INSERT OR IGNORE INTO corrections(job_id, round_id, node, complaint) VALUES(?,?,?,?)",
                           (job_id, c.round_id, c.node, c.model_dump_json()))
        return why

    def import_complaints(self, job_id: int) -> None:
        """Complaints made on chain count even if this coordinator never answered the node."""
        for x in self.chain.complaints(job_id):
            try:
                c = Complaint.model_validate_json(x.data)
            except ValueError:
                continue
            self.uphold(job_id, c)

    def sync_pay(self, job_id: int) -> tuple[PayLedger, int]:
        """Bring the job's ledger and the earnings table up to date with its history. Earnings are a
        function of the history, so doing this twice, or after a crash, changes nothing."""
        with self._ledger_lock:
            row = self.job_row(job_id)
            assert row is not None
            spec = self.spec_of(row)
            ledger, n = self._ledgers.get(job_id) or (PayLedger(spec), 0)
            # status first: once a job has ended it gets no more rounds
            ended = row["status"] in (JobStatus.COMPLETED.value, JobStatus.CANCELLED.value)
            for r in self.history(job_id, after=n):
                ledger.add(r)
                n += 1
            if ended:
                ledger.finish()
            fixed = self.corrections(job_id)
            for c in fixed[len(ledger._corrected):]:
                r = self.round_by_id(job_id, c.round_id)
                assert r is not None
                ledger.correct(r, c)
            self._ledgers[job_id] = (ledger, n)
            with self.store.tx() as c:
                for who, amount in ledger.earned.items():
                    c.execute(
                        "INSERT INTO earnings(job_id, account, amount) VALUES(?,?,?)"
                        " ON CONFLICT(job_id, account) DO UPDATE SET amount=excluded.amount",
                        (job_id, who, str(amount)),
                    )
                    total = sum(
                        int(e["amount"]) for e in c.execute("SELECT amount FROM earnings WHERE account=?", (who,))
                    )
                    c.execute("UPDATE nodes SET earned_total=? WHERE address=?", (str(total), who))
                c.execute("UPDATE jobs SET paid_total=? WHERE id=?", (str(sum(ledger.earned.values())), job_id))
            return ledger, n

    # ------------------------------------------------------------------ witnesses

    def signatures(self, kind: str, key: str) -> list[str]:
        """Signatures by current witnesses, in the order the gate contract wants."""
        current = set(self.chain.witnesses())
        rows = self.store.all("SELECT signer, signature FROM witness_sigs WHERE kind=? AND key=?", (kind, key))
        good = sorted((r for r in rows if r["signer"] in current), key=lambda r: int(r["signer"], 16))
        return [r["signature"] for r in good]

    def recover_after_restart(self) -> int:
        """Rounds that were in flight when the process stopped are failed; nothing else is lost."""
        n = self.store.run(
            "UPDATE rounds SET phase=?, finished_at=? WHERE phase NOT IN (?,?)",
            (RoundPhase.FAILED.value, time.time(), *TERMINAL_PHASES),
        )
        return n

    # ------------------------------------------------------------------ slashing

    def submit_slash(self, evidence_hash: str) -> bool:
        """Send one pending slash proposal; leaves it pending (to retry) on any chain error."""
        row = self.store.one("SELECT * FROM slashes WHERE evidence=?", (evidence_hash,))
        if row is None or row["status"] != "pending":
            return False
        amount = int(row["amount"])
        if amount <= 0:
            self.store.run("UPDATE slashes SET status='skipped' WHERE evidence=?", (evidence_hash,))
            return False
        try:
            signatures = self.signatures("slash", evidence_hash)
            if len(signatures) < self.chain.witness_threshold():
                return False  # witnesses have not confirmed it yet
            tx = self.chain.propose_slash(row["node"], amount, evidence_hash, signatures=signatures)
        except ChainRevert as exc:
            if exc.error == "NothingToSlash":  # everything it has is already claimed by earlier slashes
                self.store.run("UPDATE slashes SET status='skipped' WHERE evidence=?", (evidence_hash,))
            else:
                log.warning("slash proposal for %s refused by the chain: %s", row["node"], exc)
            return False
        except Exception as exc:
            log.warning("slash proposal for %s failed, will retry: %s", row["node"], exc)
            return False
        self.store.run(
            "UPDATE slashes SET status='proposed', tx=? WHERE evidence=?", (str(tx), evidence_hash)
        )
        return True

    def accused(self) -> set[str]:
        """Nodes caught cheating whose slash is not on chain yet (there, `is_active_node` covers it).
        Bounded in time, so an accusation the witnesses refuse does not shut a node out for good."""
        rows = self.store.all(
            "SELECT DISTINCT node FROM slashes WHERE status='pending' AND created_at>?", (time.time() - 3600,)
        )
        return {r["node"] for r in rows}

    def retry_pending_slashes(self) -> None:
        for row in self.store.all("SELECT evidence FROM slashes WHERE status='pending'"):
            self.submit_slash(row["evidence"])
