"""Chain interface used by the coordinator. Implementations: InMemoryChain, Web3Chain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class OnchainJob:
    job_id: int
    sponsor: str
    coordinator: str
    spec_hash: str  # 0x + 64 hex
    reward_per_round: int
    rounds: int
    closing: bool  # sponsor has asked to close; stop starting rounds
    closed: bool
    final_root: str  # 0x00..00 if none
    final_total: int


@dataclass(frozen=True)
class PendingRoot:
    root: str
    cumulative_total: int
    rounds_completed: int
    finalizable_at: int  # unix seconds
    challenged: bool


@dataclass(frozen=True)
class QueuedRoot:
    """An unsigned root waiting in public because witnesses did not answer."""

    root: str
    cumulative_total: int
    rounds_completed: int
    releasable_at: int
    objected: bool


@dataclass(frozen=True)
class OnchainComplaint:
    node: str
    at: int
    data: bytes


class ChainClient(Protocol):
    """Synchronous; the coordinator calls it from a worker thread. Addresses lower-case."""

    chain_id: int
    coordinator_address: str
    token_address: str | None
    stake_registry_address: str | None
    job_escrow_address: str | None
    job_authority: str  # what a job's on-chain coordinator must be: the witness gate, if there is one
    witness_gate_address: str | None

    def min_stake(self) -> int: ...
    def stake_of(self, address: str) -> int: ...
    def is_active_node(self, address: str) -> bool: ...
    def now(self) -> int: ...
    def get_job(self, job_id: int) -> OnchainJob | None: ...
    def pending_root(self, job_id: int) -> PendingRoot | None: ...
    def deposit_of(self, address: str) -> int: ...  # stake plus unbonding
    def witnesses(self) -> list[str]: ...
    def witness_threshold(self) -> int: ...  # 0: no witnesses, local experiments only
    def propose_root(
        self, job_id: int, root: str, cumulative_total: int, rounds_completed: int, *, signatures: list[str] = ...
    ) -> str: ...
    def sign_text(self, text: str) -> str: ...  # with the coordinator's key, for receipts
    def fallback_delay(self) -> int: ...  # 0: no way around the witnesses
    def job_count(self) -> int: ...
    def queued_root(self, job_id: int) -> QueuedRoot | None: ...
    def queue_root(self, job_id: int, root: str, cumulative_total: int, rounds_completed: int) -> str: ...
    def object_root(self, job_id: int, root: str) -> str: ...  # signed by this client's own key
    def release_root(self, job_id: int) -> str: ...
    def complaints(self, job_id: int) -> list[OnchainComplaint]: ...
    def finalize_root(self, job_id: int) -> str: ...
    def claimed(self, job_id: int, account: str) -> int: ...
    def propose_slash(
        self, address: str, amount: int, evidence_hash: str, *, signatures: list[str] = ...
    ) -> str: ...
