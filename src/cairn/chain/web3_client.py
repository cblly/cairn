"""web3.py backends: ``Web3Chain`` (coordinator side, implements ``ChainClient``) and ``Wallet``
(sponsor / node side).

Both talk to the contracts in ``contracts/`` through the ABIs shipped in ``cairn/chain/abi``.
Transactions are sent one at a time per account (nonce under a lock, re-read from the node's
pending count), gas is estimated first so reverts surface as ``ChainRevert`` with the decoded
custom error, and every receipt is checked.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from eth_abi import decode as abi_decode
from eth_account import Account
from eth_account.messages import encode_defunct
from eth_account.signers.local import LocalAccount
from eth_utils import keccak
from web3 import Web3
from web3.logs import DISCARD

from cairn.chain.base import OnchainComplaint, OnchainJob, PendingRoot, QueuedRoot
from cairn.chain.errors import ChainConnectionError, ChainRevert, NotConfigured, TransactionFailed

ZERO_ROOT = "0x" + "00" * 32
ALREADY_DONE = ZERO_ROOT
_MNEMONIC = "test test test test test test test test test test test junk"

__all__ = [
    "HARDHAT_ACCOUNTS",
    "Deployment",
    "Wallet",
    "Web3Chain",
    "hardhat_account",
    "load_abi",
]


# ---------------------------------------------------------------------------- helpers


def load_abi(name: str) -> list[dict]:
    """ABI of ``CairnToken``, ``StakeRegistry`` or ``JobEscrow`` as shipped in the package."""
    raw = (resources.files("cairn.chain") / "abi" / f"{name}.json").read_text(encoding="utf-8")
    return json.loads(raw)


def hardhat_account(index: int) -> LocalAccount:
    """Hardhat's well-known development account ``index`` (0 = deployer, 1 = coordinator, 2 = sponsor,
    3+ = nodes). Public keys from a public mnemonic: never put value behind them."""
    Account.enable_unaudited_hdwallet_features()
    return Account.from_mnemonic(_MNEMONIC, account_path=f"m/44'/60'/0'/0/{index}")


class _Accounts:
    def __getitem__(self, index: int) -> LocalAccount:
        return hardhat_account(index)


HARDHAT_ACCOUNTS = _Accounts()


@dataclass(frozen=True)
class Deployment:
    chain_id: int
    rpc_url: str
    token: str
    stake_registry: str
    job_escrow: str
    coordinator: str
    treasury: str
    witness_gate: str | None = None
    start_block: int = 0

    @property
    def job_authority(self) -> str:
        """The address jobs must name as their on-chain coordinator."""
        return self.witness_gate or self.coordinator

    @classmethod
    def load(cls, path: str | Path) -> Deployment:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            return cls(
                chain_id=int(data["chainId"]),
                rpc_url=str(data["rpcUrl"]),
                token=data["token"].lower(),
                stake_registry=data["stakeRegistry"].lower(),
                job_escrow=data["jobEscrow"].lower(),
                coordinator=data["coordinator"].lower(),
                treasury=data["treasury"].lower(),
                witness_gate=(data.get("witnessGate") or "").lower() or None,
                start_block=int(data.get("startBlock", 0)),
            )
        except KeyError as e:
            raise NotConfigured(f"deployment file {path} lacks {e}") from e


def _hexstr(b: bytes | Any) -> str:
    return "0x" + bytes(b).hex()


def _b32(h: str) -> bytes:
    if not isinstance(h, str) or not h.lower().startswith("0x"):
        raise ValueError(f"not a 0x hex string: {h!r}")
    b = bytes.fromhex(h[2:])
    if len(b) != 32:
        raise ValueError(f"expected 32 bytes, got {len(b)}")
    return b


_ERROR_SELECTORS: dict[bytes, tuple[str, list[str]]] = {}


def _error_table() -> dict[bytes, tuple[str, list[str]]]:
    if not _ERROR_SELECTORS:
        for contract in ("CairnToken", "StakeRegistry", "JobEscrow", "WitnessGate"):
            for entry in load_abi(contract):
                if entry.get("type") != "error":
                    continue
                types = [i["type"] for i in entry.get("inputs", [])]
                sig = f"{entry['name']}({','.join(types)})"
                _ERROR_SELECTORS[keccak(text=sig)[:4]] = (entry["name"], types)
        _ERROR_SELECTORS[keccak(text="Error(string)")[:4]] = ("Error", ["string"])
        _ERROR_SELECTORS[keccak(text="Panic(uint256)")[:4]] = ("Panic", ["uint256"])
    return _ERROR_SELECTORS


def decode_revert_data(data: bytes) -> ChainRevert:
    """Turns raw revert data into a ``ChainRevert``."""
    if len(data) < 4:
        return ChainRevert("Unknown", detail="empty revert data")
    name_types = _error_table().get(data[:4])
    if name_types is None:
        return ChainRevert("Unknown", detail=f"selector 0x{data[:4].hex()}")
    name, types = name_types
    try:
        values = abi_decode(types, data[4:]) if types else ()
    except Exception:
        return ChainRevert(name, detail="undecodable arguments")
    shown = tuple(_hexstr(v) if isinstance(v, (bytes, bytearray)) else v for v in values)
    return ChainRevert(name, shown)


def _find_hex(*candidates: Any) -> bytes | None:
    for c in candidates:
        if isinstance(c, dict):
            c = c.get("data")
        if isinstance(c, str):
            s = c.strip()
            i = s.find("0x")
            if i >= 0:
                tail = s[i + 2 :]
                hexpart = ""
                for ch in tail:
                    if ch in "0123456789abcdefABCDEF":
                        hexpart += ch
                    else:
                        break
                if len(hexpart) >= 8 and len(hexpart) % 2 == 0:
                    return bytes.fromhex(hexpart)
    return None


def _as_revert(exc: Exception) -> ChainRevert | None:
    """Best-effort conversion of a web3/RPC exception into ``ChainRevert``; None if it is no revert."""
    from web3.exceptions import ContractLogicError

    text = str(exc)
    data = _find_hex(
        getattr(exc, "data", None),
        *(a for a in getattr(exc, "args", ()) if isinstance(a, (str, dict))),
    )
    if data is not None:
        rv = decode_revert_data(data)
        if rv.error != "Unknown" or isinstance(exc, ContractLogicError) or "revert" in text.lower():
            return rv
    if (
        isinstance(exc, ContractLogicError)
        or "revert" in text.lower()
        or "execution reverted" in text.lower()
    ):
        msg = getattr(exc, "message", None) or text
        return ChainRevert(
            "Error" if "reverted with reason string" in msg else "Unknown", detail=msg[:300]
        )
    return None


_NONCE_LOCKS: dict[tuple[str, str], threading.RLock] = {}
_NONCE_LOCKS_GUARD = threading.Lock()


def _lock_for(rpc_url: str, address: str) -> threading.RLock:
    """One re-entrant lock per (node, account), shared by every object using that key in this process."""
    with _NONCE_LOCKS_GUARD:
        return _NONCE_LOCKS.setdefault((rpc_url, address.lower()), threading.RLock())


class _Link:
    """Connection + contract handles + transaction sending, shared by Web3Chain and Wallet."""

    def __init__(
        self,
        deployment: Deployment,
        account: LocalAccount | None,
        *,
        rpc_url: str | None = None,
        w3: Web3 | None = None,
        timeout: float = 60.0,
        gas_margin: float = 1.25,
    ) -> None:
        self.deployment = deployment
        self.account = account
        self.rpc_url = rpc_url or deployment.rpc_url
        self.timeout = timeout
        self.gas_margin = gas_margin
        self.w3 = w3 or Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": 30}))
        try:
            actual = self.w3.eth.chain_id
        except Exception as e:
            raise ChainConnectionError(f"cannot reach {self.rpc_url}: {e}") from e
        if actual != deployment.chain_id:
            raise ChainConnectionError(
                f"node at {self.rpc_url} is chain {actual}, deployment says {deployment.chain_id}"
            )
        cs = Web3.to_checksum_address
        self.token = self.w3.eth.contract(
            address=cs(deployment.token), abi=load_abi("CairnToken"), decode_tuples=True
        )
        self.registry = self.w3.eth.contract(
            address=cs(deployment.stake_registry), abi=load_abi("StakeRegistry"), decode_tuples=True
        )
        self.escrow = self.w3.eth.contract(
            address=cs(deployment.job_escrow), abi=load_abi("JobEscrow"), decode_tuples=True
        )
        self.gate = (
            self.w3.eth.contract(
                address=cs(deployment.witness_gate), abi=load_abi("WitnessGate"), decode_tuples=True
            )
            if deployment.witness_gate
            else None
        )

    def account_lock(self) -> threading.RLock:
        """Hold this around multi-transaction sequences (approve then spend) so two threads cannot interleave."""
        if self.account is None:
            raise NotConfigured("this operation needs a private key")
        return _lock_for(self.rpc_url, self.account.address)

    # -- reads
    def call(self, fn) -> Any:
        try:
            return fn.call()
        except ChainRevert:
            raise
        except Exception as e:
            rv = _as_revert(e)
            if rv is not None:
                raise rv from e
            raise ChainConnectionError(f"call failed: {e}") from e

    # -- writes
    def send(self, fn, *, account: LocalAccount | None = None) -> tuple[str, Any]:
        """Signs and sends ``fn``; returns ``(tx_hash, receipt)``. Raises ChainRevert / TransactionFailed."""
        acct = account or self.account
        if acct is None:
            raise NotConfigured("this operation needs a private key")
        lock = _lock_for(self.rpc_url, acct.address)
        with lock:
            try:
                # "pending": estimates must see chain time as it will be in the next block, not the stale latest block
                gas = fn.estimate_gas({"from": acct.address}, block_identifier="pending")
            except Exception as e:
                rv = _as_revert(e)
                if rv is not None:
                    raise rv from e
                raise ChainConnectionError(f"gas estimation failed: {e}") from e
            last: Exception | None = None
            for attempt in range(3):
                nonce = self.w3.eth.get_transaction_count(acct.address, "pending")
                try:
                    tx = fn.build_transaction(
                        {
                            "from": acct.address,
                            "nonce": nonce,
                            "chainId": self.deployment.chain_id,
                            "gas": int(gas * self.gas_margin) + 1,
                        }
                    )
                    signed = acct.sign_transaction(tx)
                    tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
                    break
                except Exception as e:
                    rv = _as_revert(e)
                    if rv is not None:
                        raise rv from e
                    msg = str(e).lower()
                    if "nonce" in msg or "already known" in msg or "replacement" in msg:
                        last = e
                        continue
                    raise ChainConnectionError(f"sending transaction failed: {e}") from e
            else:
                raise ChainConnectionError(f"could not get a usable nonce: {last}")
            h = _hexstr(tx_hash)
            try:
                receipt = self.w3.eth.wait_for_transaction_receipt(
                    tx_hash, timeout=self.timeout, poll_latency=0.05
                )
            except Exception as e:
                raise TransactionFailed(f"no receipt for {h} within {self.timeout}s: {e}", h) from e
            if receipt["status"] != 1:
                rv = self._replay_revert(tx, receipt)
                if rv is not None:
                    rv.tx_hash = h
                    raise rv
                raise TransactionFailed(f"transaction {h} failed (status 0)", h)
            return h, receipt

    def _replay_revert(self, tx: dict, receipt) -> ChainRevert | None:
        try:
            self.w3.eth.call(
                {k: v for k, v in tx.items() if k in ("from", "to", "data", "value")},
                receipt["blockNumber"] - 1,
            )
        except Exception as e:
            return _as_revert(e)
        return None

    # -- dev-node helpers
    def chain_now(self) -> int:
        try:
            return int(self.w3.eth.get_block("pending")["timestamp"])
        except Exception:
            return int(self.w3.eth.get_block("latest")["timestamp"])


def _struct(result: Any, names: list[str]) -> dict[str, Any]:
    if hasattr(result, "_asdict"):
        return dict(result._asdict())
    if isinstance(result, dict):
        return dict(result)
    return dict(zip(names, result, strict=True))


_JOB_FIELDS = [
    "sponsor",
    "coordinator",
    "specHash",
    "rewardPerRound",
    "rounds",
    "finalRounds",
    "closed",
    "closeRequestedAt",
    "finalRoot",
    "finalTotal",
    "feeDeposit",
    "feePaid",
    "claimedTotal",
]
_PENDING_FIELDS = [
    "exists",
    "challenged",
    "root",
    "cumulativeTotal",
    "roundsCompleted",
    "proposedAt",
    "finalizableAt",
    "everChallenged",
    "beforeClose",
]


# ---------------------------------------------------------------------------- coordinator


class Web3Chain:
    """``ChainClient`` backed by a real (or local Hardhat) node.

    ``coordinator_address`` is the address of the signing key when one is given (it must be the job
    coordinator and hold ``SLASHER_ROLE`` for ``propose_root`` / ``propose_slash`` to succeed);
    without a key the chain is read-only apart from ``finalize_root`` which also needs a key for gas.
    """

    def __init__(
        self,
        deployment: Deployment,
        private_key: str | None = None,
        *,
        rpc_url: str | None = None,
        w3: Web3 | None = None,
        timeout: float = 60.0,
    ) -> None:
        account = Account.from_key(private_key) if private_key else None
        self._link = _Link(deployment, account, rpc_url=rpc_url, w3=w3, timeout=timeout)
        self.deployment = deployment
        self.chain_id = deployment.chain_id
        self.coordinator_address = (account.address if account else deployment.coordinator).lower()
        self.token_address: str | None = deployment.token
        self.stake_registry_address: str | None = deployment.stake_registry
        self.job_escrow_address: str | None = deployment.job_escrow
        self.witness_gate_address: str | None = deployment.witness_gate
        self.job_authority = deployment.job_authority if deployment.witness_gate else self.coordinator_address
        self._min_stake: int | None = None

    @classmethod
    def from_deployment(
        cls,
        path: str | Path,
        private_key: str | None = None,
        *,
        rpc_url: str | None = None,
        timeout: float = 60.0,
    ) -> Web3Chain:
        return cls(Deployment.load(path), private_key, rpc_url=rpc_url, timeout=timeout)

    @property
    def w3(self) -> Web3:
        return self._link.w3

    # -- ChainClient
    def min_stake(self) -> int:
        if self._min_stake is None:
            self._min_stake = int(self._link.call(self._link.registry.functions.minStake()))
        return self._min_stake

    def stake_of(self, address: str) -> int:
        return int(
            self._link.call(
                self._link.registry.functions.stakeOf(Web3.to_checksum_address(address))
            )
        )

    def is_active_node(self, address: str) -> bool:
        return bool(
            self._link.call(
                self._link.registry.functions.isActive(Web3.to_checksum_address(address))
            )
        )

    def now(self) -> int:
        """Chain time. On Hardhat the pending block follows the wall clock, so waiting for a delay
        works without mining extra blocks; elsewhere this falls back to the latest block."""
        return self._link.chain_now()

    def get_job(self, job_id: int) -> OnchainJob | None:
        if job_id < 1 or job_id > int(self._link.call(self._link.escrow.functions.jobCount())):
            return None
        j = _struct(self._link.call(self._link.escrow.functions.getJob(job_id)), _JOB_FIELDS)
        return OnchainJob(
            job_id=job_id,
            sponsor=j["sponsor"].lower(),
            coordinator=j["coordinator"].lower(),
            spec_hash=_hexstr(j["specHash"]),
            reward_per_round=int(j["rewardPerRound"]),
            rounds=int(j["rounds"]),
            closing=int(j["closeRequestedAt"]) != 0,
            closed=bool(j["closed"]),
            final_root=_hexstr(j["finalRoot"]),
            final_total=int(j["finalTotal"]),
        )

    def pending_root(self, job_id: int) -> PendingRoot | None:
        if self.get_job(job_id) is None:
            return None
        p = _struct(
            self._link.call(self._link.escrow.functions.getPendingRoot(job_id)), _PENDING_FIELDS
        )
        if not p["exists"]:
            return None
        return PendingRoot(
            root=_hexstr(p["root"]),
            cumulative_total=int(p["cumulativeTotal"]),
            rounds_completed=int(p["roundsCompleted"]),
            finalizable_at=int(p["finalizableAt"]),
            challenged=bool(p["challenged"]),
        )

    def deposit_of(self, address: str) -> int:
        amount, _ = self._link.call(
            self._link.registry.functions.unbondingOf(Web3.to_checksum_address(address))
        )
        return self.stake_of(address) + int(amount)

    def witnesses(self) -> list[str]:
        if self._link.gate is None:
            return []
        return [w.lower() for w in self._link.call(self._link.gate.functions.witnesses())]

    def witness_threshold(self) -> int:
        return 0 if self._link.gate is None else int(self._link.call(self._link.gate.functions.threshold()))

    def propose_root(
        self,
        job_id: int,
        root: str,
        cumulative_total: int,
        rounds_completed: int,
        *,
        signatures: list[str] = (),  # type: ignore[assignment]
    ) -> str:
        args = (job_id, _b32(root), cumulative_total, rounds_completed)
        if self._link.gate is not None:
            fn = self._link.gate.functions.proposeRoot(*args, [bytes.fromhex(s[2:]) for s in signatures])
        else:
            fn = self._link.escrow.functions.proposeRoot(*args)
        return self._link.send(fn)[0]

    def finalize_root(self, job_id: int) -> str:
        return self._link.send(self._link.escrow.functions.finalizeRoot(job_id))[0]

    def claimed(self, job_id: int, account: str) -> int:
        return int(
            self._link.call(
                self._link.escrow.functions.claimed(job_id, Web3.to_checksum_address(account))
            )
        )

    def propose_slash(
        self,
        address: str,
        amount: int,
        evidence_hash: str,
        *,
        signatures: list[str] = (),  # type: ignore[assignment]
        strict: bool = False,
    ) -> str:
        """Proposes a slash. Evidence hashes are single-use on chain; a repeat means an earlier attempt
        already went through, so it returns ``ALREADY_DONE`` (all-zero hash) instead of raising, which
        makes retries after a lost reply safe. ``strict=True`` raises ``DuplicateEvidence`` instead."""
        args = (Web3.to_checksum_address(address), amount, _b32(evidence_hash))
        if self._link.gate is not None:
            fn = self._link.gate.functions.proposeSlash(*args, [bytes.fromhex(s[2:]) for s in signatures])
        else:
            fn = self._link.registry.functions.proposeSlash(*args)
        try:
            return self._link.send(fn)[0]
        except ChainRevert as e:
            # a replayed approval means the same: the first attempt went through
            if e.error in ("DuplicateEvidence", "AlreadyUsed") and not strict:
                return ALREADY_DONE
            raise

    # -- receipts, offline witnesses, complaints
    def sign_text(self, text: str) -> str:
        if self._link.account is None:
            raise NotConfigured("this operation needs a private key")
        return _hexstr(self._link.account.sign_message(encode_defunct(text=text)).signature)

    def _gate(self):
        if self._link.gate is None:
            raise NotConfigured("this deployment has no witness gate")
        return self._link.gate.functions

    def fallback_delay(self) -> int:
        return 0 if self._link.gate is None else int(self._link.call(self._link.gate.functions.fallbackDelay()))

    def queued_root(self, job_id: int) -> QueuedRoot | None:
        if self._link.gate is None:
            return None
        q = _struct(
            self._link.call(self._gate().queuedRoot(job_id)),
            ["root", "cumulativeTotal", "roundsCompleted", "releasableAt", "objected"],
        )
        if int(q["releasableAt"]) == 0:
            return None
        return QueuedRoot(_hexstr(q["root"]), int(q["cumulativeTotal"]), int(q["roundsCompleted"]),
                          int(q["releasableAt"]), bool(q["objected"]))

    def queue_root(self, job_id: int, root: str, cumulative_total: int, rounds_completed: int) -> str:
        return self._link.send(self._gate().queueRoot(job_id, _b32(root), cumulative_total, rounds_completed))[0]

    def object_root(self, job_id: int, root: str) -> str:
        return self._link.send(self._gate().objectRoot(job_id, _b32(root)))[0]

    def release_root(self, job_id: int) -> str:
        return self._link.send(self._gate().releaseRoot(job_id))[0]

    def complain(self, job_id: int, data: bytes) -> str:
        return self._link.send(self._gate().complain(job_id, data))[0]

    def complaints(self, job_id: int) -> list[OnchainComplaint]:
        if self._link.gate is None:
            return []
        out, step = [], 5000  # public nodes limit how many blocks one query may span
        event = self._link.gate.events.Complaint()
        last = int(self._link.w3.eth.block_number)
        for start in range(self.deployment.start_block, last + 1, step):
            try:
                logs = event.get_logs(from_block=start, to_block=min(start + step - 1, last),
                                      argument_filters={"jobId": job_id})
            except Exception as e:
                raise ChainConnectionError(f"reading complaints failed: {e}") from e
            out += [OnchainComplaint(e["args"]["node"].lower(), int(e["args"]["at"]), bytes(e["args"]["data"])) for e in logs]
        return out

    # -- extras
    def slash_count(self) -> int:
        return int(self._link.call(self._link.registry.functions.slashCount()))

    def execute_slash(self, slash_id: int) -> str:
        return self._link.send(self._link.registry.functions.executeSlash(slash_id))[0]

    def job_count(self) -> int:
        return int(self._link.call(self._link.escrow.functions.jobCount()))

    def advance_time(self, seconds: int) -> None:
        """Dev nodes only (Hardhat / Anvil): jump the clock forward and mine a block."""
        self._link.w3.provider.make_request("evm_increaseTime", [int(seconds)])
        self._link.w3.provider.make_request("evm_mine", [])


# ---------------------------------------------------------------------------- sponsors and nodes


class Wallet:
    """Everything a sponsor or node does on chain, signed with its own key.

    Write methods return the transaction hash (``create_job`` returns the new job id) and raise
    ``ChainRevert`` / ``TransactionFailed`` on failure. Amounts are in token wei.
    """

    def __init__(
        self,
        deployment: Deployment,
        private_key: str,
        *,
        rpc_url: str | None = None,
        w3: Web3 | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.account: LocalAccount = Account.from_key(private_key)
        self.address: str = self.account.address.lower()
        self.deployment = deployment
        self._link = _Link(deployment, self.account, rpc_url=rpc_url, w3=w3, timeout=timeout)
        self._fee_bps: int | None = None

    @classmethod
    def from_deployment(
        cls,
        path: str | Path,
        private_key: str,
        *,
        rpc_url: str | None = None,
        timeout: float = 60.0,
    ) -> Wallet:
        return cls(Deployment.load(path), private_key, rpc_url=rpc_url, timeout=timeout)

    # -- reads
    def balance(self) -> int:
        """Token balance."""
        return int(
            self._link.call(
                self._link.token.functions.balanceOf(Web3.to_checksum_address(self.address))
            )
        )

    def eth_balance(self) -> int:
        return int(self._link.w3.eth.get_balance(Web3.to_checksum_address(self.address)))

    def stake_of(self) -> int:
        return int(
            self._link.call(
                self._link.registry.functions.stakeOf(Web3.to_checksum_address(self.address))
            )
        )

    def unbonding(self) -> tuple[int, int]:
        """``(amount, release_at)`` of the queued unstake."""
        amount, release_at = self._link.call(
            self._link.registry.functions.unbondingOf(Web3.to_checksum_address(self.address))
        )
        return int(amount), int(release_at)

    def fee_bps(self) -> int:
        if self._fee_bps is None:
            self._fee_bps = int(self._link.call(self._link.escrow.functions.feeBps()))
        return self._fee_bps

    def job_cost(self, reward_per_round: int, rounds: int) -> int:
        """What ``create_job`` will pull: budget plus the protocol fee on it."""
        budget = reward_per_round * rounds
        return budget + budget * self.fee_bps() // 10_000

    # -- token
    def approve(self, spender: str, amount: int) -> str | None:
        """Raises the allowance to at least ``amount``; returns None if it already suffices."""
        owner = Web3.to_checksum_address(self.address)
        sp = Web3.to_checksum_address(spender)
        if int(self._link.call(self._link.token.functions.allowance(owner, sp))) >= amount:
            return None
        return self._link.send(self._link.token.functions.approve(sp, amount))[0]

    def transfer(self, to: str, amount: int) -> str:
        return self._link.send(
            self._link.token.functions.transfer(Web3.to_checksum_address(to), amount)
        )[0]

    # -- nodes
    def stake(self, amount: int) -> str:
        with self._link.account_lock():
            self.approve(self.deployment.stake_registry, amount)
            return self._link.send(self._link.registry.functions.stake(amount))[0]

    def request_unstake(self, amount: int) -> str:
        return self._link.send(self._link.registry.functions.requestUnstake(amount))[0]

    def withdraw(self) -> str:
        return self._link.send(self._link.registry.functions.withdraw())[0]

    def execute_slash(self, slash_id: int) -> str:
        return self._link.send(self._link.registry.functions.executeSlash(slash_id))[0]

    def veto_slash(self, slash_id: int) -> str:
        """Guardian only."""
        return self._link.send(self._link.registry.functions.vetoSlash(slash_id))[0]

    # -- sponsors
    def create_job(
        self, spec_hash: str, reward_per_round: int, rounds: int, coordinator: str
    ) -> int:
        """Approves the escrow if needed, creates the job and returns its id."""
        fn = self._link.escrow.functions.createJob(
            _b32(spec_hash), reward_per_round, rounds, Web3.to_checksum_address(coordinator)
        )
        with self._link.account_lock():
            self.approve(self.deployment.job_escrow, self.job_cost(reward_per_round, rounds))
            _, receipt = self._link.send(fn)
        events = self._link.escrow.events.JobCreated().process_receipt(receipt, errors=DISCARD)
        if not events:
            raise TransactionFailed("job creation mined but emitted no JobCreated event")
        return int(events[0]["args"]["jobId"])

    def challenge_root(self, job_id: int) -> str:
        return self._link.send(self._link.escrow.functions.challengeRoot(job_id))[0]

    def request_close(self, job_id: int) -> str:
        return self._link.send(self._link.escrow.functions.requestClose(job_id))[0]

    def close(self, job_id: int) -> str:
        return self._link.send(self._link.escrow.functions.close(job_id))[0]

    # -- anyone
    def finalize_root(self, job_id: int) -> str:
        return self._link.send(self._link.escrow.functions.finalizeRoot(job_id))[0]

    def claim(self, job_id: int, account: str, cumulative_amount: int, proof: list[str]) -> str:
        """Pays ``account`` (not necessarily the sender) what the final root says it has earned."""
        fn = self._link.escrow.functions.claim(
            job_id, Web3.to_checksum_address(account), cumulative_amount, [_b32(p) for p in proof]
        )
        return self._link.send(fn)[0]

    def claimed(self, job_id: int, account: str | None = None) -> int:
        who = Web3.to_checksum_address(account or self.address)
        return int(self._link.call(self._link.escrow.functions.claimed(job_id, who)))

    # -- arbiter
    def resolve_challenge(self, job_id: int, accept: bool) -> str:
        """Arbiter only."""
        return self._link.send(self._link.escrow.functions.resolveChallenge(job_id, accept))[0]
