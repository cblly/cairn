"""Digests witnesses sign, identical to ``WitnessGate.rootDigest`` / ``slashDigest``."""

from __future__ import annotations

from eth_abi import encode
from eth_account import Account
from eth_account.messages import encode_defunct
from eth_account.signers.local import LocalAccount
from eth_utils import keccak

_ROOT_TAG = keccak(text="CairnRoot(v1)")
_SLASH_TAG = keccak(text="CairnSlash(v1)")


def _b32(h: str) -> bytes:
    b = bytes.fromhex(h.removeprefix("0x"))
    if len(b) != 32:
        raise ValueError("expected 32 bytes")
    return b


def root_digest(chain_id: int, gate: str, job_id: int, root: str, total: int, rounds: int) -> bytes:
    return keccak(
        encode(
            ["bytes32", "uint256", "address", "uint256", "bytes32", "uint256", "uint32"],
            [_ROOT_TAG, chain_id, gate, job_id, _b32(root), total, rounds],
        )
    )


def slash_digest(chain_id: int, gate: str, node: str, amount: int, evidence: str) -> bytes:
    return keccak(
        encode(
            ["bytes32", "uint256", "address", "address", "uint256", "bytes32"],
            [_SLASH_TAG, chain_id, gate, node, amount, _b32(evidence)],
        )
    )


def sign(digest: bytes, account: LocalAccount) -> str:
    return "0x" + bytes(account.sign_message(encode_defunct(primitive=digest)).signature).hex()


def signer_of(digest: bytes, signature: str) -> str | None:
    """Lower-case address that signed, or None for anything malformed."""
    try:
        return Account.recover_message(encode_defunct(primitive=digest), signature=signature).lower()
    except Exception:
        return None
