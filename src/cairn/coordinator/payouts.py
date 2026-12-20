"""Payout loop: Merkle roots of cumulative earnings, propose, finalize, reconcile with the chain.

Crash safety: a proposal is written to the database as ``proposing`` (with its full leaf set)
in the same transaction that snapshots the earnings, *before* the chain call. Whatever the
chain says afterwards decides the row's fate on the next cycle, so a crash at any point
neither loses a root's leaves nor proposes the same earnings twice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from cairn.chain import merkle
from cairn.protocol import PayoutClaim

from .runtime import Runtime

log = logging.getLogger("cairn.coordinator.payouts")
ZERO_ROOT = "0x" + "00" * 32


def _norm(root: str) -> str:
    return root.lower() if root.startswith("0x") else "0x" + root.lower()


class PayoutService:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self.task: asyncio.Task | None = None
        self._proof_cache: dict[tuple[int, str], tuple[str, dict[str, list[str]]]] = {}

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self._loop(), name="payouts")

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.to_thread(self.cycle)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("payout cycle failed")
            await asyncio.sleep(self.rt.settings.payout_interval_s)

    # ------------------------------------------------------------------ one cycle (thread)

    def cycle(self) -> None:
        rt = self.rt
        try:
            rt.retry_pending_slashes()
        except Exception:
            log.exception("slash retry failed")
        for row in rt.store.all("SELECT id FROM jobs"):
            try:
                self.cycle_job(int(row["id"]))
            except Exception as exc:
                log.warning("payout cycle for job %s: %s", row["id"], exc)

    def cycle_job(self, job_id: int) -> None:
        rt = self.rt
        chain = rt.chain
        job = rt.job_row(job_id)
        if job is None:
            return
        onchain = chain.get_job(job_id)
        if onchain is None:
            return
        pending = chain.pending_root(job_id)
        self._reconcile(job_id, onchain.final_root, pending.root if pending else None)
        rt.import_complaints(job_id)
        if pending is not None:
            if chain.now() < pending.finalizable_at:
                return
            chain.finalize_root(job_id)
            onchain = chain.get_job(job_id)
            pending = chain.pending_root(job_id)
            if onchain is None:
                return
            self._reconcile(job_id, onchain.final_root, pending.root if pending else None)
            if pending is not None:
                return
        if onchain.closed:
            return
        self._collect(job_id, onchain.final_total)
        self._propose(job_id)
        self._fallback(job_id)

    def _reconcile(self, job_id: int, final_root: str, pending_root: str | None) -> None:
        rt = self.rt
        final_root = _norm(final_root)
        pending_root = _norm(pending_root) if pending_root else None
        with rt.store.tx() as c:
            rows = c.execute(
                "SELECT root, status FROM roots WHERE job_id=? AND status IN ('proposing','proposed')",
                (job_id,),
            ).fetchall()
            for r in rows:
                root = _norm(r["root"])
                if final_root != ZERO_ROOT and root == final_root:
                    new = "final"
                elif pending_root is not None and root == pending_root:
                    new = "proposed"
                elif r["status"] == "proposing":
                    c.execute("DELETE FROM roots WHERE job_id=? AND root=?", (job_id, r["root"]))
                    continue
                else:
                    new = "rejected"
                c.execute("UPDATE roots SET status=? WHERE job_id=? AND root=?", (new, job_id, r["root"]))
            if final_root != ZERO_ROOT:
                c.execute(
                    "UPDATE roots SET status='final' WHERE job_id=? AND root=? AND status!='final'",
                    (job_id, final_root),
                )

    def _collect(self, job_id: int, final_total: int) -> None:
        """Put the newest earnings up for witness signatures, unless a root is already waiting."""
        rt = self.rt
        ledger, history_len = rt.sync_pay(job_id)
        with rt.store.tx() as c:
            waiting = c.execute(
                "SELECT root, history_len, finished, corrections, created_at FROM roots WHERE job_id=? AND status='collecting'",
                (job_id,),
            ).fetchone()
            if waiting is not None:
                newer = waiting["history_len"] != history_len or waiting["finished"] != int(ledger.finished)
                newer = newer or waiting["corrections"] != len(ledger._corrected)
                signed = c.execute(
                    "SELECT COUNT(*) n FROM witness_sigs WHERE kind='root' AND key=?", (f"{job_id}:{waiting['root']}",)
                ).fetchone()["n"]
                # give up sooner on a root nobody signed than on one that only lacks a signature
                patience = rt.settings.witness_wait_s * (10 if signed else 1)
                queued = rt.chain.queued_root(job_id)
                if queued and queued.root == _norm(waiting["root"]) and not queued.objected:
                    return  # let the public wait run its course
                if not newer or time.time() - waiting["created_at"] < patience:
                    return
                c.execute("DELETE FROM roots WHERE job_id=? AND root=?", (job_id, waiting["root"]))
            earnings = dict(ledger.earned)
            total = sum(earnings.values())
            rounds_completed = ledger.completed
            spec = rt.spec_of(rt.job_row(job_id))
            if total <= final_total:
                return
            if total > spec.reward_per_round * rounds_completed:
                log.error("job %s: allocations %s exceed reward_per_round*rounds; not proposing", job_id, total)
                return
            root, _ = merkle.build(job_id, earnings)
            root = _norm(root)
            existing = c.execute(
                "SELECT status FROM roots WHERE job_id=? AND root=?", (job_id, root)
            ).fetchone()
            if existing is not None:
                if existing["status"] in ("rejected",):
                    log.warning("job %s: root %s was rejected before; waiting for new earnings", job_id, root)
                return
            c.execute(
                "INSERT INTO roots(job_id, root, cumulative_total, rounds_completed, earnings, status, created_at,"
                " history_len, finished, corrections) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (job_id, root, str(total), rounds_completed, json.dumps(earnings, sort_keys=True), "collecting", time.time(),
                 history_len, int(ledger.finished), len(ledger._corrected)),
            )

    def _propose(self, job_id: int) -> None:
        """Send the waiting root on chain once enough witnesses have signed it."""
        rt = self.rt
        row = rt.store.one("SELECT * FROM roots WHERE job_id=? AND status='collecting'", (job_id,))
        if row is None:
            return
        root, total, rounds_completed = row["root"], int(row["cumulative_total"]), int(row["rounds_completed"])
        signatures = rt.signatures("root", f"{job_id}:{root}")
        if len(signatures) < rt.chain.witness_threshold():
            return
        rt.store.run("UPDATE roots SET status='proposing' WHERE job_id=? AND root=?", (job_id, root))
        tx = rt.chain.propose_root(job_id, root, total, rounds_completed, signatures=signatures)
        rt.store.run(
            "UPDATE roots SET status='proposed', tx=? WHERE job_id=? AND root=? AND status='proposing'",
            (str(tx), job_id, root),
        )

    def _fallback(self, job_id: int) -> None:
        """Too few witnesses answered for too long: announce the payout on chain and, if none of them
        objects within the gate's delay, send it without signatures."""
        rt, chain = self.rt, self.rt.chain
        row = rt.store.one("SELECT * FROM roots WHERE job_id=? AND status='collecting'", (job_id,))
        if row is None or not chain.witness_threshold() or not chain.fallback_delay():
            return
        if time.time() - row["created_at"] < rt.settings.fallback_after_s:
            return
        root, total, rounds_completed = _norm(row["root"]), int(row["cumulative_total"]), int(row["rounds_completed"])
        queued = chain.queued_root(job_id)
        if queued is None or (queued.root, queued.cumulative_total, queued.rounds_completed) != (root, total, rounds_completed):
            log.warning("job %s: too few witnesses; announcing payout %s without signatures", job_id, root)
            chain.queue_root(job_id, root, total, rounds_completed)
        elif not queued.objected and chain.now() >= queued.releasable_at:
            rt.store.run("UPDATE roots SET status='proposing' WHERE job_id=? AND root=?", (job_id, row["root"]))
            tx = chain.release_root(job_id)
            rt.store.run("UPDATE roots SET status='proposed', tx=? WHERE job_id=? AND root=?", (str(tx), job_id, row["root"]))

    # ------------------------------------------------------------------ claims for the API

    def claims_for(self, address: str) -> list[PayoutClaim]:
        rt = self.rt
        out: list[PayoutClaim] = []
        # taken from the ledgers, so that nodes whose pay is still entirely held see that too
        for j in rt.store.all("SELECT id FROM jobs ORDER BY id"):
            job_id = int(j["id"])
            ledger, _ = rt.sync_pay(job_id) if job_id not in rt._ledgers else rt._ledgers[job_id]
            allocated, held = ledger.earned.get(address, 0), ledger.held.get(address, 0)
            if not allocated and not held:
                continue
            cumulative, proof = 0, []
            try:
                onchain = rt.chain.get_job(job_id)
                claimed = int(rt.chain.claimed(job_id, address)) if onchain else 0
            except Exception as exc:
                log.warning("claims lookup for job %s failed: %s", job_id, exc)
                onchain, claimed = None, 0
            if onchain is not None and _norm(onchain.final_root) != ZERO_ROOT:
                cumulative, proof = self._final_proof(job_id, _norm(onchain.final_root), address)
            out.append(
                PayoutClaim(
                    job_id=job_id,
                    account=address,
                    allocated=allocated,
                    cumulative_amount=cumulative,
                    proof=proof,
                    claimed=claimed,
                    held=held,
                )
            )
        return out

    def _final_proof(self, job_id: int, root: str, address: str) -> tuple[int, list[str]]:
        row = self.rt.store.one(
            "SELECT earnings FROM roots WHERE job_id=? AND root=?", (job_id, root)
        )
        if row is None:
            return 0, []
        cached = self._proof_cache.get((job_id, root))
        earnings = {a: int(v) for a, v in json.loads(row["earnings"]).items()}
        if cached is None:
            rebuilt, proofs = merkle.build(job_id, earnings)
            if _norm(rebuilt) != root:  # stored leaves must reproduce the on-chain root
                log.error("job %s: stored leaves do not rebuild root %s", job_id, root)
                return 0, []
            if len(self._proof_cache) > 256:
                self._proof_cache.clear()
            cached = self._proof_cache[(job_id, root)] = (root, proofs)
        amount = earnings.get(address)
        if amount is None:
            return 0, []
        return amount, list(cached[1][address])
