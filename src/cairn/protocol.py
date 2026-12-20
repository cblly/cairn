"""Shared wire protocol. Single source of truth for every Cairn component.

Token amounts are integers in wei (18 decimals), serialised as decimal strings so
JavaScript clients do not lose precision. Addresses are lower-case 0x hex on the wire.
Parameter vectors travel as raw little-endian bytes: float32 for weights and deltas,
uint32 for masked vectors.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, model_validator

PROTOCOL_VERSION = "4"
MIN_GROUP_SIZE = 3  # below this, secure aggregation hides too little; nodes refuse to take part
FIXED_POINT_SCALE = 1 << 20  # secagg fixed-point scale, arithmetic is mod 2**32


def _addr(v: object) -> str:
    if not isinstance(v, str) or len(v) != 42 or not v.lower().startswith("0x"):
        raise ValueError("not an address")
    int(v, 16)
    return v.lower()


Address = Annotated[str, BeforeValidator(_addr)]
Wei = Annotated[int, Field(ge=0), PlainSerializer(str, return_type=str, when_used="json")]
Hex32 = Annotated[str, Field(pattern=r"^0x[0-9a-f]{64}$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- job specification


class JobMode(StrEnum):
    PRIVATE = "private"  # node trains on its OWN data: DP-SGD + secure aggregation
    COMPUTE = "compute"  # node trains on sponsor-supplied, de-identified shards: audited by replay


class ModelSpec(Wire):
    """Only built-in architectures. Nodes never execute sponsor-supplied code."""

    arch: Literal["logreg", "mlp", "cnn", "transformer"]
    input_shape: list[Annotated[int, Field(ge=1, le=100_000)]] = Field(min_length=1, max_length=3)
    num_classes: int = Field(ge=2, le=1000)
    hidden: list[Annotated[int, Field(ge=1, le=4096)]] = Field(default_factory=list, max_length=8)
    # transformer only; input_shape is [sequence length] and x holds token ids
    objective: Literal["classify", "lm"] = "classify"  # lm: predict each next token, labels unused
    vocab_size: int = Field(default=0, ge=0, le=1_000_000)
    d_model: int = Field(default=0, ge=0, le=4096)
    n_layers: int = Field(default=0, ge=0, le=96)
    n_heads: int = Field(default=0, ge=0, le=64)
    lora_rank: int = Field(default=0, ge=0, le=256)  # > 0: train adapters on a frozen base model
    base_sha256: Sha256 | None = None  # the frozen base weights, float32 little-endian

    @model_validator(mode="after")
    def _transformer(self) -> ModelSpec:
        if self.arch != "transformer":
            if self.objective != "classify" or self.lora_rank or self.base_sha256 or any(
                (self.vocab_size, self.d_model, self.n_layers, self.n_heads)
            ):
                raise ValueError("transformer settings on another architecture")
            return self
        if len(self.input_shape) != 1 or not 2 <= self.input_shape[0] <= 8192:
            raise ValueError("transformer input_shape must be [sequence length], 2 to 8192")
        if self.vocab_size < 2 or not self.d_model or not self.n_layers or not self.n_heads:
            raise ValueError("transformer needs vocab_size, d_model, n_layers and n_heads")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.hidden:
            raise ValueError("hidden is not used by transformer")
        if bool(self.lora_rank) != bool(self.base_sha256):
            raise ValueError("lora_rank and base_sha256 go together")
        return self


class DPConfig(Wire):
    """Record-level DP-SGD, applied on the node before anything leaves it."""

    noise_multiplier: float = Field(gt=0.3, le=100)
    clip_norm: float = Field(gt=0, le=1000)
    delta: float = Field(gt=0, lt=1e-3)


class TrainConfig(Wire):
    learning_rate: float = Field(gt=0, le=10)
    local_steps: int = Field(ge=1, le=10_000)
    batch_size: int = Field(ge=1, le=65_536)  # compute mode: exact; private mode: unused
    sample_rate: float = Field(default=0.05, gt=0, le=1)  # private mode: Poisson sampling rate


class JobSpec(Wire):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=4000)
    mode: JobMode
    model: ModelSpec
    train: TrainConfig
    dp: DPConfig | None = None  # required in private mode
    rounds: int = Field(ge=1, le=10_000)
    reward_per_round: Wei  # whole pool for one round, shared by its accepted nodes
    min_nodes: int = Field(ge=1, le=10_000)
    max_nodes: int = Field(ge=1, le=10_000)
    group_size: int = Field(default=4, ge=MIN_GROUP_SIZE, le=64)  # private mode
    audit_rate: float = Field(default=0.2, ge=0, le=1)  # compute mode
    audit_segments: int = Field(default=3, ge=1, le=64)  # compute mode: stretches replayed per audited update
    max_val_loss_increase: float = Field(default=0.5, ge=0)  # group rejected if it worsens more
    contribution_pct: int = Field(default=40, ge=0, le=80)  # private mode: pay held back for lazy-node checks
    accepts_donations: bool = False  # compute mode: anyone may help for free, and so may download shards
    init_seed: int = Field(default=0, ge=0, lt=2**31)
    validation_sha256: Sha256
    shard_sha256s: list[Sha256] = Field(default_factory=list, max_length=100_000)  # compute mode

    @model_validator(mode="after")
    def _check(self) -> JobSpec:
        if self.max_nodes < self.min_nodes:
            raise ValueError("max_nodes < min_nodes")
        if self.mode is JobMode.PRIVATE:
            if self.dp is None:
                raise ValueError("private jobs require dp")
            if self.min_nodes < max(MIN_GROUP_SIZE, self.group_size):
                raise ValueError("private jobs need min_nodes >= group_size")
            if self.shard_sha256s:
                raise ValueError("private jobs have no shards")
            if self.accepts_donations:
                raise ValueError("private jobs cannot take donated compute")
        elif not self.shard_sha256s:
            raise ValueError("compute jobs need at least one shard")
        return self

    def spec_hash(self) -> str:
        """Canonical hash committed on-chain by the sponsor."""
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return "0x" + hashlib.sha256(blob.encode()).hexdigest()


class JobStatus(StrEnum):
    AWAITING_DATA = "awaiting_data"
    OPEN = "open"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class CreateJobRequest(Wire):
    onchain_job_id: int = Field(ge=0)
    spec: JobSpec


class JobView(Wire):
    id: int  # equals the on-chain job id
    sponsor: Address
    spec: JobSpec
    status: JobStatus
    rounds_completed: int
    model_version: int
    paid_total: Wei  # cumulative rewards allocated off-chain so far
    latest_val_loss: float | None
    latest_val_accuracy: float | None
    waiting_nodes: int
    created_at: float


# ---------------------------------------------------------------- nodes


class RegisterNodeRequest(Wire):
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    agent_version: str = Field(default="", max_length=64)
    pledge: str = Field(default="", max_length=200)  # donors only, see cairn.donation


class NodeView(Wire):
    address: Address
    device: str
    stake: Wei
    reputation: float  # 0..1
    rounds_accepted: int
    rounds_rejected: int
    rounds_dropped: int
    earned_total: Wei
    last_seen: float
    donor: bool = False


# ---------------------------------------------------------------- rounds


class RoundPhase(StrEnum):
    COMPUTE = "compute"  # compute mode only
    REVEAL = "reveal"  # compute mode: audited nodes show the checkpoints they committed to
    KEYS = "keys"
    SHARES = "shares"
    MASKED = "masked"
    UNMASK = "unmask"
    DONE = "done"
    FAILED = "failed"


class GroupResult(Wire):
    group_id: int
    members: list[Address]  # compute mode: one member per group
    accepted: bool
    reason: str = ""
    val_loss: float | None = None
    audited: bool = False
    # What pay is computed from (see cairn.fairpay). Members whose update is in the group's sum;
    # for a group lost to dropouts, those who delivered everything asked of them.
    survivors: list[Address] = Field(default_factory=list)
    fault: Literal["", "harm", "dropout", "invalid"] = ""
    donated: bool = False  # this node pledged its work and is not paid


class Signal(Wire):
    """How group updates relate to class gradients and earlier updates; see cairn.scoring."""

    classes: int = Field(ge=1, le=64)
    size: int = Field(ge=1)
    data: str = Field(max_length=2_000_000)  # base64 float32


class RoundView(Wire):
    id: str
    job_id: int
    index: int  # 0-based successful-round slot being filled
    phase: RoundPhase
    participants: int
    deadline: float | None
    groups: list[GroupResult]
    val_loss: float | None
    val_accuracy: float | None
    started_at: float
    finished_at: float | None
    signal: Signal | None = None  # private mode, of the accepted groups in order


# ---------------------------------------------------------------- secure aggregation messages


class KeyAdvert(Wire):
    """Ephemeral X25519 keys, signed (EIP-191) by the node's wallet."""

    address: Address
    enc_pk: str  # hex; encrypts shares between peers
    mask_pk: str  # hex; derives pairwise masks
    signature: str  # hex, over key_advert_message(...)


def key_advert_message(round_id: str, group_id: int, address: str, enc_pk: str, mask_pk: str) -> str:
    return f"cairn-secagg-v1|{round_id}|{group_id}|{address.lower()}|{enc_pk}|{mask_pk}"


class EncryptedShare(Wire):
    sender: Address
    recipient: Address
    ciphertext: str  # base64, AEAD; plaintext = Shamir shares of (mask_sk, self_mask_seed)


class SharesRequest(Wire):
    shares: list[EncryptedShare]


class UnmaskReveal(Wire):
    """Exactly one kind of share per peer; a node MUST refuse to reveal both."""

    address: Address
    self_mask_shares: dict[str, str]  # peer that submitted -> hex share of its self-mask seed
    mask_key_shares: dict[str, str]  # peer that dropped -> hex share of its mask secret key


def secagg_threshold(n: int) -> int:
    """More than 2n/3, so a lying server needs over n/3 colluding nodes to see one update."""
    return (2 * n) // 3 + 1


# ---------------------------------------------------------------- task polling


class Task(Wire):
    """Reply of GET /v1/tasks/next. Fields beyond `kind` are set only where relevant."""

    kind: Literal["wait", "compute", "keys", "shares", "masked", "unmask", "reveal", "job_done"]
    retry_after: float = 1.0
    note: str = Field(default="", max_length=500)  # for the node's owner
    job_id: int | None = None
    round_id: str | None = None
    group_id: int | None = None
    model_version: int | None = None
    deadline: float | None = None
    # compute
    shard_index: int | None = None
    seed: int | None = None
    # shares: all valid adverts in the group (including the node's own)
    adverts: list[KeyAdvert] | None = None
    # masked: shares addressed to this node; its senders + itself are the mask set (U2)
    incoming_shares: list[EncryptedShare] | None = None
    # unmask: members of U2 whose masked vector arrived (U3)
    survivors: list[Address] | None = None
    # reveal: numbers of the segments whose two checkpoints are asked for
    segments: list[int] | None = None


class Ack(Wire):
    ok: bool = True
    receipt: str = ""  # the coordinator's signature, see cairn.receipts


class Receipt(Wire):
    kind: Literal["compute", "masked", "unmask"]
    digest: Sha256  # of the uploaded bytes
    signature: str = Field(max_length=200)


class Complaint(Wire):
    """A node's proof that it delivered in a round that does not credit it."""

    round_id: str = Field(max_length=128)
    node: Address
    receipts: list[Receipt] = Field(min_length=1, max_length=3)


# ---------------------------------------------------------------- payouts and info


class PayoutClaim(Wire):
    """Everything needed to call JobEscrow.claim(jobId, account, cumulativeAmount, proof)."""

    job_id: int
    account: Address
    allocated: Wei  # earned off-chain, including what no root covers yet
    cumulative_amount: Wei  # covered by the latest FINAL on-chain root; 0 if none
    proof: list[Hex32]
    claimed: Wei
    held: Wei = 0  # still being decided, see cairn.fairpay; never counted as allocated


class InfoResponse(Wire):
    protocol_version: str = PROTOCOL_VERSION
    coordinator: Address  # also the `audience` in request signatures
    chain_id: int
    token: Address | None
    stake_registry: Address | None
    job_escrow: Address | None
    job_authority: Address  # what a job must name as its on-chain coordinator
    witness_gate: Address | None = None
    witnesses: list[Address] = Field(default_factory=list)
    witness_threshold: int = 0
    min_stake: Wei


class RootRequest(Wire):
    """A payout root waiting for witness signatures. `history_len` finished rounds produce it."""

    job_id: int
    root: Hex32
    cumulative_total: Wei
    rounds_completed: int
    history_len: int
    finished: bool  # the job has ended, so held pay is settled
    corrections: int = 0  # how many upheld complaints it includes


class SlashRequest(Wire):
    evidence: Hex32  # sha256 of `record`
    node: Address
    amount: Wei
    record: str  # JSON, see cairn.coordinator.engine


class WitnessWork(Wire):
    roots: list[RootRequest]
    slashes: list[SlashRequest]


class WitnessSignature(Wire):
    kind: Literal["root", "slash"]
    key: str = Field(max_length=200)  # "{job_id}:{root}" or the evidence hash
    signature: str = Field(pattern=r"^0x[0-9a-fA-F]{130}$")


class TransferKey(Wire):
    """A node's public key for receiving files, signed by its wallet. See cairn.transfer."""

    address: Address
    public_key: str = Field(max_length=2000)  # base64: ML-KEM-768 then X25519
    created_at: int = Field(ge=0)
    signature: str = Field(max_length=200)


class TransferManifest(Wire):
    """What the relay sees of an encrypted file: who, when, how big. Name and content are sealed."""

    sender: Address
    recipient: Address
    key_id: Sha256
    created_at: int = Field(ge=0)
    wrapped: str = Field(max_length=8000)  # base64 HPKE: file key, name, real size, hash
    size: int = Field(ge=16)  # of the ciphertext, padded
    sha256: Sha256  # of the ciphertext
    signature: str = Field(max_length=200)


class TransferView(Wire):
    id: Sha256
    manifest: TransferManifest
    ready: bool


class StatsResponse(Wire):
    nodes_online: int
    nodes_total: int
    jobs_open: int
    jobs_total: int
    rounds_completed: int
    rewards_allocated: Wei


# ---------------------------------------------------------------- request authentication
# Headers: X-Cairn-Address, X-Cairn-Timestamp (unix seconds), X-Cairn-Nonce, X-Cairn-Signature


def auth_message(
    audience: str, method: str, path_and_query: str, timestamp: str, nonce: str, body: bytes
) -> str:
    return auth_message_for_digest(
        audience, method, path_and_query, timestamp, nonce, hashlib.sha256(body).hexdigest()
    )


def auth_message_for_digest(
    audience: str, method: str, path_and_query: str, timestamp: str, nonce: str, digest: str
) -> str:
    """For bodies too large to hold in memory, and for checking a stored request later."""
    return "\n".join(
        ["cairn-v1", audience.lower(), method.upper(), path_and_query, timestamp, nonce, digest]
    )
