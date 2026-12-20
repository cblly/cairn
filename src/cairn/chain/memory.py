"""In-memory chain with the same rules as the Solidity contracts.

For unit tests and the no-blockchain demo mode. It implements ``ChainClient`` (what the coordinator
uses) plus the sponsor / node / arbiter / guardian operations, and raises ``ChainRevert`` carrying the
same custom error names the contracts use. Checks run in the contracts' order and every operation is
all-or-nothing.

Differences from a real chain, on purpose: no gas, no allowances (a sender's balance is all that is
checked), tokens can be created with ``fund`` and the three contracts share one token. Time is real
wall-clock time unless ``start_time`` is given, in which case it only moves with ``advance``.

Thread-safe: every public operation takes one lock.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, replace

from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.chain import merkle, witness
from cairn.chain.base import OnchainComplaint, OnchainJob, PendingRoot, QueuedRoot
from cairn.chain.errors import ChainRevert

ZERO_ADDRESS = "0x" + "00" * 20
ZERO_ROOT = "0x" + "00" * 32
ALREADY_DONE = (
    ZERO_ROOT  # returned instead of a tx hash when a retried slash had already been proposed
)
MAX_FEE_BPS = 1000
BPS = 10_000
UINT256 = 1 << 256
UINT32 = 1 << 32

# Hardhat's first three accounts, so memory-mode and local-chain runs use the same identities.
DEFAULT_ADMIN = "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266"
DEFAULT_COORDINATOR = "0x70997970c51812dc3a010c7d01b50e0d17dc79c8"
TOKEN_ADDRESS = "0x5fbdb2315678afecb367f032d93f642f64180aa3"
STAKE_REGISTRY_ADDRESS = "0xe7f1725e7734ce288f8367e1bb143e90bb3f0512"
WITNESS_GATE_ADDRESS = "0xcf7ed3acca5a467e9e704c703e8d87f634fb0fc9"
JOB_ESCROW_ADDRESS = "0x9fe46736679d2d9a65f0992f2272de9f3c7fa6e0"


def _a(address: str) -> str:
    if not isinstance(address, str) or len(address) != 42 or not address.lower().startswith("0x"):
        raise ValueError(f"not an address: {address!r}")
    int(address, 16)
    return address.lower()


@dataclass
class _Job:
    sponsor: str
    coordinator: str
    spec_hash: str
    reward_per_round: int
    rounds: int
    fee_deposit: int
    final_rounds: int = 0
    closed: bool = False
    close_requested_at: int = 0
    final_root: str = ZERO_ROOT
    final_total: int = 0
    fee_paid: int = 0
    claimed_total: int = 0


@dataclass
class _Pending:
    root: str
    cumulative_total: int
    rounds_completed: int
    proposed_at: int
    finalizable_at: int
    challenged: bool = False
    ever_challenged: bool = False  # stays True after an arbiter accepts
    before_close: bool = False  # proposed before the sponsor asked to close


@dataclass
class _Slash:
    node: str
    amount: int
    executable_at: int
    evidence: str
    status: str = "pending"  # pending | executed | vetoed


@dataclass
class _Unbonding:
    amount: int = 0
    release_at: int = 0


@dataclass
class Event:
    name: str
    args: dict


class InMemoryChain:
    """See the module docstring. Addresses are accepted in any case and stored lower-case."""

    def __init__(
        self,
        *,
        coordinator: str = DEFAULT_COORDINATOR,
        treasury: str = DEFAULT_ADMIN,
        admin: str = DEFAULT_ADMIN,
        min_stake: int = 1000 * 10**18,
        unbonding_period: int = 20,
        slash_delay: int = 5,
        fee_bps: int = 200,
        challenge_period: int = 5,
        arbiter_timeout: int = 10,
        close_delay: int = 10,
        start_time: int | None = None,
        chain_id: int = 31337,
        witnesses: list[str] | None = None,
        witness_threshold: int = 0,
        fallback_delay: int = 0,
        coordinator_key: str | None = None,
    ) -> None:
        if fee_bps > MAX_FEE_BPS:
            raise ChainRevert("FeeTooHigh")
        if unbonding_period <= slash_delay:
            raise ChainRevert("InvalidPeriods")
        if challenge_period == 0 or arbiter_timeout == 0 or close_delay < 2 * challenge_period:
            raise ChainRevert("InvalidPeriods")
        if min_stake <= 0:
            raise ChainRevert("ZeroAmount")
        self.chain_id = chain_id
        self.coordinator_address = _a(coordinator)
        self.token_address: str | None = TOKEN_ADDRESS
        self.stake_registry_address: str | None = STAKE_REGISTRY_ADDRESS
        self.job_escrow_address: str | None = JOB_ESCROW_ADDRESS
        self._witnesses = [_a(w) for w in witnesses or []]
        self._witness_threshold = witness_threshold
        if witness_threshold and (
            witness_threshold < 2
            or witness_threshold > len(self._witnesses)
            or witness_threshold * 2 <= len(self._witnesses)
            or len(set(self._witnesses)) != len(self._witnesses)
            or self.coordinator_address in self._witnesses
        ):
            raise ChainRevert("InvalidWitnessSet")
        self.job_authority = self.coordinator_address
        self.witness_gate_address: str | None = WITNESS_GATE_ADDRESS if witness_threshold else None
        self._used_digests: set[bytes] = set()
        self._fallback_delay = fallback_delay if witness_threshold else 0
        self._queued: dict[int, QueuedRoot] = {}
        self._objected: set[bytes] = set()
        self._complaints: dict[int, list[OnchainComplaint]] = {}
        self._coordinator_key = coordinator_key
        self.treasury = _a(treasury)
        self.admin = _a(admin)
        self.fee_bps = fee_bps
        self.challenge_period = challenge_period
        self.arbiter_timeout = arbiter_timeout
        self.close_delay = close_delay
        self.unbonding_period = unbonding_period
        self.slash_delay = slash_delay
        self._min_stake = min_stake
        self.slashers: set[str] = {self.coordinator_address}
        self.arbiters: set[str] = {self.admin}
        self.guardians: set[str] = {self.admin}

        self._lock = threading.RLock()
        self._frozen_start = start_time
        self._offset = 0
        self._balances: dict[str, int] = {}
        self._stake: dict[str, int] = {}
        self._unbonding: dict[str, _Unbonding] = {}
        self._reserved: dict[str, int] = {}
        self._slashes: dict[int, _Slash] = {}
        self._evidence: dict[str, int] = {}
        self._jobs: dict[int, _Job] = {}
        self._pending: dict[int, _Pending] = {}
        self._claimed: dict[tuple[int, str], int] = {}
        self._tx = 0
        self.events: list[Event] = []

    # ------------------------------------------------------------------ clock

    def now(self) -> int:
        with self._lock:
            return self._now()

    def _now(self) -> int:
        base = int(time.time()) if self._frozen_start is None else self._frozen_start
        return base + self._offset

    def advance(self, seconds: int) -> int:
        """Moves the clock forward. Returns the new time."""
        if seconds < 0:
            raise ValueError("time only moves forward")
        with self._lock:
            self._offset += int(seconds)
            return self._now()

    def set_time(self, timestamp: int) -> int:
        with self._lock:
            if timestamp < self._now():
                raise ValueError("time only moves forward")
            self._offset += int(timestamp) - self._now()
            return self._now()

    # ------------------------------------------------------------------ token

    def fund(self, address: str, amount: int) -> None:
        """Creates tokens out of thin air. Test and demo setup only."""
        if amount < 0:
            raise ValueError("negative amount")
        with self._lock:
            a = _a(address)
            self._balances[a] = self._balances.get(a, 0) + amount

    def balance_of(self, address: str) -> int:
        with self._lock:
            return self._balances.get(_a(address), 0)

    def transfer(self, sender: str, to: str, amount: int) -> str:
        with self._lock:
            self._move(_a(sender), _a(to), amount)
            return self._emit("Transfer", sender=_a(sender), to=_a(to), amount=amount)

    def total_held(self) -> int:
        """Everything in every balance, including what the contracts hold."""
        with self._lock:
            return sum(self._balances.values())

    def _move(self, src: str, dst: str, amount: int) -> None:
        have = self._balances.get(src, 0)
        if have < amount:
            raise ChainRevert("ERC20InsufficientBalance", (src, have, amount))
        self._balances[src] = have - amount
        self._balances[dst] = self._balances.get(dst, 0) + amount

    def _emit(self, name: str, **args) -> str:
        self._tx += 1
        self.events.append(Event(name, args))
        return "0x" + hashlib.sha256(f"memtx-{self._tx}".encode()).hexdigest()

    # ------------------------------------------------------------------ stake registry views

    def min_stake(self) -> int:
        return self._min_stake

    def stake_of(self, address: str) -> int:
        with self._lock:
            return self._stake.get(_a(address), 0)

    def is_active_node(self, address: str) -> bool:
        with self._lock:
            a = _a(address)
            return self._stake.get(a, 0) >= self._min_stake + self._reserved.get(a, 0)

    def unbonding_of(self, address: str) -> tuple[int, int]:
        """``(amount, release_at)``."""
        with self._lock:
            u = self._unbonding.get(_a(address), _Unbonding())
            return u.amount, u.release_at

    def deposit_of(self, address: str) -> int:
        with self._lock:
            a = _a(address)
            return self._stake.get(a, 0) + self._unbonding.get(a, _Unbonding()).amount

    # ------------------------------------------------------------------ witness gate

    def witnesses(self) -> list[str]:
        return list(self._witnesses)

    def witness_threshold(self) -> int:
        return self._witness_threshold

    def _check_witnesses(self, digest: bytes, signatures: list[str]) -> None:
        """Same rules and order as WitnessGate._authorise. The caller marks the digest used on success."""
        if digest in self._used_digests:
            raise ChainRevert("AlreadyUsed")
        if len(signatures) < self._witness_threshold:
            raise ChainRevert("NotEnoughSignatures", (len(signatures), self._witness_threshold))
        last = 0
        for s in signatures:
            who = witness.signer_of(digest, s)
            if who is None:
                raise ChainRevert("ECDSAInvalidSignature")
            if int(who, 16) <= last:
                raise ChainRevert("SignersNotAscending")
            if who not in self._witnesses:
                raise ChainRevert("NotWitness", (who,))
            last = int(who, 16)

    def sign_text(self, text: str) -> str:
        if self._coordinator_key is None:
            if self.coordinator_address != DEFAULT_COORDINATOR:
                raise ValueError("this chain was made without the coordinator's key")
            from cairn.chain.web3_client import hardhat_account

            self._coordinator_key = "0x" + bytes(hardhat_account(1).key).hex()
        msg = encode_defunct(text=text)
        return "0x" + bytes(Account.sign_message(msg, self._coordinator_key).signature).hex()

    def fallback_delay(self) -> int:
        return self._fallback_delay

    def _queued_digest(self, job_id: int, q: QueuedRoot) -> bytes:
        return witness.root_digest(
            self.chain_id, WITNESS_GATE_ADDRESS, job_id, q.root, q.cumulative_total, q.rounds_completed
        )

    def queued_root(self, job_id: int) -> QueuedRoot | None:
        with self._lock:
            q = self._queued.get(job_id)
            return q and replace(q, objected=self._queued_digest(job_id, q) in self._objected)

    def queue_root(self, job_id: int, root: str, cumulative_total: int, rounds_completed: int) -> str:
        with self._lock:
            if self._fallback_delay == 0:
                raise ChainRevert("FallbackDisabled")
            q = QueuedRoot(root.lower(), cumulative_total, rounds_completed, self._now() + self._fallback_delay, False)
            digest = self._queued_digest(job_id, q)
            if digest in self._used_digests:
                raise ChainRevert("AlreadyUsed")
            if digest in self._objected:
                raise ChainRevert("RootHasObjection")
            self._queued[job_id] = q
            return self._emit("RootQueued", job_id=job_id, root=q.root)

    def object_root(self, job_id: int, root: str, *, sender: str | None = None) -> str:
        """`sender` defaults to the first witness, as this chain has no signing accounts of its own."""
        with self._lock:
            who = _a(sender) if sender else (self._witnesses[0] if self._witnesses else "")
            if who not in self._witnesses:
                raise ChainRevert("NotWitness", (who,))
            q = self._queued.get(job_id)
            if q is None or q.root != root.lower():
                raise ChainRevert("NothingQueued")
            self._objected.add(self._queued_digest(job_id, q))
            return self._emit("RootObjected", job_id=job_id, root=q.root, witness=who)

    def release_root(self, job_id: int) -> str:
        with self._lock:
            q = self._queued.get(job_id)
            if q is None:
                raise ChainRevert("NothingQueued")
            if self._now() < q.releasable_at:
                raise ChainRevert("NotReleasable", (q.releasable_at,))
            digest = self._queued_digest(job_id, q)
            if digest in self._used_digests:
                raise ChainRevert("AlreadyUsed")
            if digest in self._objected:
                raise ChainRevert("RootHasObjection")
            tx = self._propose_root(job_id, q.root, q.cumulative_total, q.rounds_completed, self.coordinator_address)
            self._used_digests.add(digest)
            del self._queued[job_id]
            return tx

    def complain(self, job_id: int, data: bytes, *, sender: str) -> str:
        with self._lock:
            if not data or len(data) > 8192:
                raise ChainRevert("InvalidComplaint")
            self._complaints.setdefault(job_id, []).append(OnchainComplaint(_a(sender), self._now(), bytes(data)))
            return self._emit("Complaint", job_id=job_id, node=_a(sender))

    def complaints(self, job_id: int) -> list[OnchainComplaint]:
        with self._lock:
            return list(self._complaints.get(job_id, []))

    def reserved(self, address: str) -> int:
        with self._lock:
            return self._reserved.get(_a(address), 0)

    def withdrawable(self, address: str) -> int:
        with self._lock:
            return self._withdrawable(_a(address))

    def _withdrawable(self, node: str) -> int:
        u = self._unbonding.get(node)
        if u is None or u.amount == 0 or self._now() < u.release_at:
            return 0
        total = self._stake.get(node, 0) + u.amount
        res = self._reserved.get(node, 0)
        if total <= res:
            return 0
        return min(total - res, u.amount)

    def slash_count(self) -> int:
        return len(self._slashes)

    def get_slash(self, slash_id: int) -> dict | None:
        with self._lock:
            s = self._slashes.get(slash_id)
            if s is None:
                return None
            return {
                "node": s.node,
                "amount": s.amount,
                "executable_at": s.executable_at,
                "evidence": s.evidence,
                "status": s.status,
            }

    # ------------------------------------------------------------------ stake registry actions

    def stake(self, sender: str, amount: int) -> str:
        with self._lock:
            s = _a(sender)
            if amount == 0:
                raise ChainRevert("ZeroAmount")
            self._move(s, STAKE_REGISTRY_ADDRESS, amount)
            self._stake[s] = self._stake.get(s, 0) + amount
            return self._emit("Staked", node=s, amount=amount, new_stake=self._stake[s])

    def request_unstake(self, sender: str, amount: int) -> str:
        with self._lock:
            s = _a(sender)
            if amount == 0:
                raise ChainRevert("ZeroAmount")
            bonded = self._stake.get(s, 0)
            if amount > bonded:
                raise ChainRevert("InsufficientStake")
            u = self._unbonding.setdefault(s, _Unbonding())
            self._stake[s] = bonded - amount
            u.amount += amount
            u.release_at = self._now() + self.unbonding_period
            return self._emit("UnstakeRequested", node=s, amount=amount, release_at=u.release_at)

    def withdraw(self, sender: str) -> str:
        with self._lock:
            s = _a(sender)
            u = self._unbonding.get(s)
            if u is None or u.amount == 0:
                raise ChainRevert("NothingToWithdraw")
            if self._now() < u.release_at:
                raise ChainRevert("StillUnbonding", (u.release_at,))
            amount = self._withdrawable(s)
            if amount == 0:
                raise ChainRevert("NothingToWithdraw")
            u.amount -= amount
            self._move(STAKE_REGISTRY_ADDRESS, s, amount)
            return self._emit("Withdrawn", node=s, amount=amount, unbonding_left=u.amount)

    def propose_slash(
        self,
        address: str,
        amount: int,
        evidence_hash: str,
        *,
        signatures: list[str] = (),  # type: ignore[assignment]
        sender: str | None = None,
        strict: bool = False,
    ) -> str:
        """Reserve up to ``amount`` of the node's deposit. Returns a tx hash; the id is ``slash_count()``.

        Evidence hashes are single-use (also after a veto). A repeat is treated as already done and
        returns ``ALREADY_DONE`` without slashing again, so the coordinator can retry after a lost
        reply; ``strict=True`` raises ``DuplicateEvidence`` like the contract does."""
        with self._lock:
            who = _a(sender) if sender else self.coordinator_address
            if who not in self.slashers:
                raise ChainRevert("AccessControlUnauthorizedAccount", (who, "SLASHER_ROLE"))
            node = _a(address)
            ev = evidence_hash.lower()
            if ev == ZERO_ROOT:
                raise ChainRevert("ZeroEvidence")
            if ev in self._evidence:
                if strict:
                    raise ChainRevert("DuplicateEvidence", (self._evidence[ev],))
                return ALREADY_DONE
            digest = b""
            if self._witness_threshold:
                digest = witness.slash_digest(self.chain_id, WITNESS_GATE_ADDRESS, node, amount, ev)
                self._check_witnesses(digest, list(signatures))
            if amount == 0:
                raise ChainRevert("ZeroAmount")
            u = self._unbonding.get(node, _Unbonding())
            total = self._stake.get(node, 0) + u.amount
            res = self._reserved.get(node, 0)
            if total <= res:
                raise ChainRevert("NothingToSlash")
            amount = min(amount, total - res)
            slash_id = len(self._slashes) + 1
            executable_at = self._now() + self.slash_delay
            self._slashes[slash_id] = _Slash(node, amount, executable_at, ev)
            self._evidence[ev] = slash_id
            if digest:
                self._used_digests.add(digest)
            self._reserved[node] = res + amount
            return self._emit(
                "SlashProposed",
                id=slash_id,
                node=node,
                amount=amount,
                evidence=evidence_hash,
                executable_at=executable_at,
            )

    def execute_slash(self, slash_id: int) -> str:
        with self._lock:
            s = self._slashes.get(slash_id)
            if s is None:
                raise ChainRevert("UnknownSlash")
            if s.status != "pending":
                raise ChainRevert("SlashNotPending")
            if self._now() < s.executable_at:
                raise ChainRevert("SlashNotReady", (s.executable_at,))
            s.status = "executed"
            self._reserved[s.node] -= s.amount
            bonded = self._stake.get(s.node, 0)
            from_stake = min(s.amount, bonded)
            from_unbonding = s.amount - from_stake
            self._stake[s.node] = bonded - from_stake
            if from_unbonding:
                self._unbonding[s.node].amount -= from_unbonding
            self._move(STAKE_REGISTRY_ADDRESS, self.treasury, s.amount)
            return self._emit(
                "SlashExecuted",
                id=slash_id,
                node=s.node,
                amount=s.amount,
                from_stake=from_stake,
                from_unbonding=from_unbonding,
            )

    def veto_slash(self, slash_id: int, *, sender: str | None = None) -> str:
        with self._lock:
            who = _a(sender) if sender else self.admin
            if who not in self.guardians:
                raise ChainRevert("AccessControlUnauthorizedAccount", (who, "GUARDIAN_ROLE"))
            s = self._slashes.get(slash_id)
            if s is None:
                raise ChainRevert("UnknownSlash")
            if s.status != "pending":
                raise ChainRevert("SlashNotPending")
            s.status = "vetoed"
            self._reserved[s.node] -= s.amount
            return self._emit("SlashVetoed", id=slash_id, node=s.node, amount=s.amount)

    # ------------------------------------------------------------------ job escrow views

    def _job(self, job_id: int) -> _Job:
        j = self._jobs.get(job_id)
        if j is None:
            raise ChainRevert("UnknownJob")
        return j

    def job_count(self) -> int:
        return len(self._jobs)

    def get_job(self, job_id: int) -> OnchainJob | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            return OnchainJob(
                job_id=job_id,
                sponsor=j.sponsor,
                coordinator=j.coordinator,
                spec_hash=j.spec_hash,
                reward_per_round=j.reward_per_round,
                rounds=j.rounds,
                closing=j.close_requested_at != 0,
                closed=j.closed,
                final_root=j.final_root,
                final_total=j.final_total,
            )

    def pending_root(self, job_id: int) -> PendingRoot | None:
        with self._lock:
            p = self._pending.get(job_id)
            if p is None:
                return None
            return PendingRoot(
                p.root, p.cumulative_total, p.rounds_completed, p.finalizable_at, p.challenged
            )

    def claimed(self, job_id: int, account: str) -> int:
        with self._lock:
            return self._claimed.get((job_id, _a(account)), 0)

    def outstanding(self, job_id: int) -> int:
        """Tokens the escrow still owes on account of this job."""
        with self._lock:
            j = self._job(job_id)
            if j.closed:
                return j.final_total - j.claimed_total
            return j.reward_per_round * j.rounds + j.fee_deposit - j.fee_paid - j.claimed_total

    def fee_paid(self, job_id: int) -> int:
        with self._lock:
            return self._job(job_id).fee_paid

    def fee_deposit(self, job_id: int) -> int:
        with self._lock:
            return self._job(job_id).fee_deposit

    def claimed_total(self, job_id: int) -> int:
        with self._lock:
            return self._job(job_id).claimed_total

    # ------------------------------------------------------------------ job escrow actions

    def create_job(
        self, sponsor: str, spec_hash: str, reward_per_round: int, rounds: int, coordinator: str
    ) -> int:
        with self._lock:
            s = _a(sponsor)
            if reward_per_round == 0 or rounds == 0:
                raise ChainRevert("ZeroAmount")
            if _a(coordinator) == ZERO_ADDRESS:
                raise ChainRevert("ZeroAddress")
            if not 0 <= rounds < UINT32 or not 0 <= reward_per_round < UINT256:
                raise ChainRevert("Panic", detail="argument out of range")
            budget = reward_per_round * rounds
            if budget >= UINT256:
                raise ChainRevert("Panic", detail="arithmetic overflow")
            fee_deposit = budget * self.fee_bps // BPS
            self._move(s, JOB_ESCROW_ADDRESS, budget + fee_deposit)
            job_id = len(self._jobs) + 1
            self._jobs[job_id] = _Job(
                s, _a(coordinator), spec_hash, reward_per_round, rounds, fee_deposit
            )
            self._emit("JobCreated", job_id=job_id, sponsor=s, fee_deposit=fee_deposit)
            return job_id

    def propose_root(
        self,
        job_id: int,
        root: str,
        cumulative_total: int,
        rounds_completed: int,
        *,
        signatures: list[str] = (),  # type: ignore[assignment]
        sender: str | None = None,
    ) -> str:
        with self._lock:
            who = _a(sender) if sender else self.coordinator_address
            digest = b""
            if self._witness_threshold:
                digest = witness.root_digest(
                    self.chain_id, WITNESS_GATE_ADDRESS, job_id, root, cumulative_total, rounds_completed
                )
                self._check_witnesses(digest, list(signatures))
            tx = self._propose_root(job_id, root, cumulative_total, rounds_completed, who)
            if digest:
                self._used_digests.add(digest)
            return tx

    def _propose_root(self, job_id: int, root: str, cumulative_total: int, rounds_completed: int, who: str) -> str:
        with self._lock:
            j = self._job(job_id)
            if who != j.coordinator:
                raise ChainRevert("NotCoordinator")
            if j.closed:
                raise ChainRevert("JobIsClosed")
            if job_id in self._pending:
                raise ChainRevert("RootAlreadyPending")
            now = self._now()
            if (
                j.close_requested_at
                and now + self.challenge_period > j.close_requested_at + self.close_delay
            ):
                raise ChainRevert("ProposalWindowClosed")
            if root.lower() == ZERO_ROOT or cumulative_total <= j.final_total:
                raise ChainRevert("TotalNotIncreasing")
            if rounds_completed < j.final_rounds or rounds_completed > j.rounds:
                raise ChainRevert("RoundsOutOfRange")
            if cumulative_total > j.reward_per_round * rounds_completed:
                raise ChainRevert("TotalExceedsRounds")
            self._pending[job_id] = _Pending(
                root.lower(), cumulative_total, rounds_completed, now, now + self.challenge_period,
                before_close=not j.close_requested_at,
            )
            return self._emit(
                "RootProposed", job_id=job_id, root=root.lower(), total=cumulative_total
            )

    def challenge_root(self, job_id: int, *, sender: str) -> str:
        with self._lock:
            j = self._job(job_id)
            if _a(sender) != j.sponsor:
                raise ChainRevert("NotSponsor")
            p = self._pending.get(job_id)
            if p is None:
                raise ChainRevert("NoPendingRoot")
            if p.challenged:
                raise ChainRevert("AlreadyChallenged")
            now = self._now()
            if now >= p.finalizable_at:
                raise ChainRevert("ChallengeWindowOver")
            p.challenged = True
            p.ever_challenged = True
            p.finalizable_at = now + self.arbiter_timeout
            return self._emit("RootChallenged", job_id=job_id, finalizable_at=p.finalizable_at)

    def resolve_challenge(self, job_id: int, accept: bool, *, sender: str | None = None) -> str:
        with self._lock:
            who = _a(sender) if sender else self.admin
            if who not in self.arbiters:
                raise ChainRevert("AccessControlUnauthorizedAccount", (who, "ARBITER_ROLE"))
            j = self._job(job_id)
            p = self._pending.get(job_id)
            if p is None:
                raise ChainRevert("NoPendingRoot")
            if not p.challenged:
                raise ChainRevert("NotChallenged")
            if accept:
                p.challenged = False
                p.finalizable_at = self._now()
            else:
                self._restart_close_clock(job_id, j, p)
                del self._pending[job_id]
            return self._emit("ChallengeResolved", job_id=job_id, accepted=accept)

    def finalize_root(self, job_id: int) -> str:
        with self._lock:
            j = self._job(job_id)
            p = self._pending.get(job_id)
            if p is None:
                raise ChainRevert("NoPendingRoot")
            if self._now() < p.finalizable_at:
                raise ChainRevert("NotFinalizable", (p.finalizable_at,))
            fee_target = p.cumulative_total * self.fee_bps // BPS
            fee = fee_target - j.fee_paid
            j.final_root = p.root
            j.final_total = p.cumulative_total
            j.final_rounds = p.rounds_completed
            j.fee_paid = fee_target
            self._restart_close_clock(job_id, j, p)
            del self._pending[job_id]
            if fee:
                self._move(JOB_ESCROW_ADDRESS, self.treasury, fee)
            return self._emit("RootFinalized", job_id=job_id, total=j.final_total, fee=fee)

    def _restart_close_clock(self, job_id: int, j: _Job, p: _Pending) -> None:
        """A root pending (or ever challenged) when the sponsor asked to close must not eat the
        coordinator's chance to propose later earnings; see JobEscrow._restartCloseClock."""
        if j.close_requested_at and (p.before_close or p.ever_challenged):
            j.close_requested_at = self._now()
            self._emit(
                "CloseClockRestarted",
                job_id=job_id,
                closable_at=j.close_requested_at + self.close_delay,
            )

    def claim(
        self,
        job_id: int,
        account: str,
        cumulative_amount: int,
        proof: list[str],
        *,
        sender: str | None = None,
    ) -> str:
        """Anyone may call; the tokens go to ``account``. ``sender`` is accepted for symmetry only."""
        with self._lock:
            j = self._job(job_id)
            acct = _a(account)
            if j.final_root == ZERO_ROOT:
                raise ChainRevert("NoFinalRoot")
            if not merkle.verify(j.final_root, job_id, acct, cumulative_amount, proof):
                raise ChainRevert("InvalidProof")
            already = self._claimed.get((job_id, acct), 0)
            if cumulative_amount <= already:
                raise ChainRevert("NothingToClaim")
            amount = cumulative_amount - already
            if j.claimed_total + amount > j.final_total:
                raise ChainRevert("ExceedsFinalTotal")
            self._claimed[(job_id, acct)] = cumulative_amount
            j.claimed_total += amount
            self._move(JOB_ESCROW_ADDRESS, acct, amount)
            return self._emit(
                "Claimed", job_id=job_id, account=acct, amount=amount, cumulative=cumulative_amount
            )

    def request_close(self, job_id: int, *, sender: str) -> str:
        with self._lock:
            j = self._job(job_id)
            if _a(sender) != j.sponsor:
                raise ChainRevert("NotSponsor")
            if j.closed:
                raise ChainRevert("JobIsClosed")
            if j.close_requested_at:
                raise ChainRevert("CloseAlreadyRequested")
            j.close_requested_at = self._now()
            return self._emit(
                "CloseRequested", job_id=job_id, closable_at=j.close_requested_at + self.close_delay
            )

    def close(self, job_id: int) -> str:
        with self._lock:
            j = self._job(job_id)
            if j.closed:
                raise ChainRevert("JobIsClosed")
            if not j.close_requested_at:
                raise ChainRevert("CloseNotRequested")
            closable_at = j.close_requested_at + self.close_delay
            if self._now() < closable_at:
                raise ChainRevert("CloseNotReady", (closable_at,))
            if job_id in self._pending:
                raise ChainRevert("RootStillPending")
            refund = j.reward_per_round * j.rounds - j.final_total
            fee_refund = j.fee_deposit - j.fee_paid
            j.closed = True
            j.fee_paid = j.fee_deposit
            if refund + fee_refund:
                self._move(JOB_ESCROW_ADDRESS, j.sponsor, refund + fee_refund)
            return self._emit("JobClosed", job_id=job_id, refund=refund, fee_refund=fee_refund)

    # ------------------------------------------------------------------ wallets

    def wallet(self, address: str) -> MemoryWallet:
        """A handle that acts as ``address``, with the same methods as ``web3_client.Wallet``."""
        return MemoryWallet(self, _a(address))


class MemoryWallet:
    """Same surface as ``cairn.chain.web3_client.Wallet``, backed by an ``InMemoryChain``."""

    def __init__(self, chain: InMemoryChain, address: str) -> None:
        self.chain = chain
        self.address = address

    def balance(self) -> int:
        return self.chain.balance_of(self.address)

    def stake(self, amount: int) -> str:
        return self.chain.stake(self.address, amount)

    def request_unstake(self, amount: int) -> str:
        return self.chain.request_unstake(self.address, amount)

    def withdraw(self) -> str:
        return self.chain.withdraw(self.address)

    def create_job(
        self, spec_hash: str, reward_per_round: int, rounds: int, coordinator: str
    ) -> int:
        return self.chain.create_job(self.address, spec_hash, reward_per_round, rounds, coordinator)

    def challenge_root(self, job_id: int) -> str:
        return self.chain.challenge_root(job_id, sender=self.address)

    def claim(self, job_id: int, account: str, cumulative_amount: int, proof: list[str]) -> str:
        return self.chain.claim(job_id, account, cumulative_amount, proof, sender=self.address)

    def request_close(self, job_id: int) -> str:
        return self.chain.request_close(job_id, sender=self.address)

    def close(self, job_id: int) -> str:
        return self.chain.close(job_id)

    def finalize_root(self, job_id: int) -> str:
        return self.chain.finalize_root(job_id)

    def execute_slash(self, slash_id: int) -> str:
        return self.chain.execute_slash(slash_id)

    def resolve_challenge(self, job_id: int, accept: bool) -> str:
        return self.chain.resolve_challenge(job_id, accept, sender=self.address)

    def veto_slash(self, slash_id: int) -> str:
        return self.chain.veto_slash(slash_id, sender=self.address)
