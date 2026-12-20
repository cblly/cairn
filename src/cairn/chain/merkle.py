"""Merkle trees for payout roots, byte-compatible with OpenZeppelin's ``StandardMerkleTree``.

Leaf for ``(job_id, account, cumulative_amount)``::

    keccak256(bytes.concat(keccak256(abi.encode(uint256 jobId, address account, uint256 amount))))

Inner nodes hash the two children in sorted order (what ``MerkleProof.verify`` expects). The tree
is the same array-backed complete binary tree OpenZeppelin builds, with leaves sorted by hash, so
roots and proofs match ``@openzeppelin/merkle-tree`` exactly.
"""

from __future__ import annotations

from eth_utils import keccak

ZERO_ROOT = "0x" + "00" * 32
_MAX_UINT256 = (1 << 256) - 1


def _addr_bytes(account: str) -> bytes:
    if not isinstance(account, str) or len(account) != 42 or not account.lower().startswith("0x"):
        raise ValueError(f"not an address: {account!r}")
    return bytes.fromhex(account[2:])


def _hex(b: bytes) -> str:
    return "0x" + b.hex()


def _unhex(h: str) -> bytes:
    if not isinstance(h, str) or not h.lower().startswith("0x"):
        raise ValueError(f"not a 0x hex string: {h!r}")
    b = bytes.fromhex(h[2:])
    if len(b) != 32:
        raise ValueError(f"expected 32 bytes, got {len(b)}")
    return b


def leaf_hash(job_id: int, account: str, cumulative_amount: int) -> bytes:
    """The leaf for one account. Matches ``JobEscrow.leafHash``."""
    if not 0 <= job_id <= _MAX_UINT256 or not 0 <= cumulative_amount <= _MAX_UINT256:
        raise ValueError("job_id and amount must fit in uint256")
    encoded = (
        job_id.to_bytes(32, "big")
        + b"\x00" * 12
        + _addr_bytes(account)
        + cumulative_amount.to_bytes(32, "big")
    )
    return keccak(keccak(encoded))


def _pair(a: bytes, b: bytes) -> bytes:
    return keccak(a + b) if a <= b else keccak(b + a)


def _make_tree(leaves: list[bytes]) -> list[bytes]:
    n = len(leaves)
    tree: list[bytes] = [b""] * (2 * n - 1)
    for i, leaf in enumerate(leaves):
        tree[len(tree) - 1 - i] = leaf
    for i in range(len(tree) - 1 - n, -1, -1):
        tree[i] = _pair(tree[2 * i + 1], tree[2 * i + 2])
    return tree


def _proof(tree: list[bytes], index: int) -> list[bytes]:
    proof: list[bytes] = []
    while index > 0:
        sibling = index - 1 if index % 2 == 0 else index + 1
        proof.append(tree[sibling])
        index = (index - 1) // 2
    return proof


def build(job_id: int, earnings: dict[str, int]) -> tuple[str, dict[str, list[str]]]:
    """Build the tree for cumulative earnings.

    Returns ``(root, proofs)`` with ``0x`` hex strings; ``proofs`` is keyed by lower-case address.
    Accounts earning zero are left out (a zero claim reverts on-chain, so there is nothing to
    prove). An empty tree has root ``ZERO_ROOT`` and no proofs; the contract never accepts that root.
    Raises ``ValueError`` on negative amounts or on two keys that are the same address.
    """
    normalised: dict[str, int] = {}
    for account, amount in earnings.items():
        key = account.lower()
        _addr_bytes(key)
        if key in normalised:
            raise ValueError(f"duplicate account {key}")
        if amount < 0:
            raise ValueError(f"negative amount for {key}")
        if amount:
            normalised[key] = int(amount)
    if not normalised:
        return ZERO_ROOT, {}

    entries = sorted(
        ((leaf_hash(job_id, a, v), a) for a, v in normalised.items()), key=lambda e: e[0]
    )
    tree = _make_tree([h for h, _ in entries])
    proofs: dict[str, list[str]] = {}
    for i, (_, account) in enumerate(entries):
        proofs[account] = [_hex(p) for p in _proof(tree, len(tree) - 1 - i)]
    return _hex(tree[0]), proofs


def verify(root: str, job_id: int, account: str, cumulative_amount: int, proof: list[str]) -> bool:
    """True if ``proof`` shows the leaf is in ``root``. Mirrors ``MerkleProof.verify``."""
    try:
        node = leaf_hash(job_id, account, cumulative_amount)
        for sibling in proof:
            node = _pair(node, _unhex(sibling))
        return node == _unhex(root)
    except ValueError:
        return False
