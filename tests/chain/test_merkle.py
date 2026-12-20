import json
import random
from pathlib import Path

import pytest

from cairn.chain import merkle

VECTORS = json.loads((Path(__file__).parent / "vectors" / "merkle_vectors.json").read_text())


def addr(i: int) -> str:
    return "0x" + f"{i:040x}"


@pytest.mark.parametrize("case", VECTORS, ids=[c["name"] for c in VECTORS])
def test_matches_openzeppelin_reference(case):
    """Vectors were produced by @openzeppelin/merkle-tree (scripts/gen-merkle-vectors.ts)."""
    job_id = int(case["job_id"])
    earnings = {a: int(v) for a, v in case["earnings"].items()}
    root, proofs = merkle.build(job_id, earnings)
    assert root == case["root"]
    assert set(proofs) == {a.lower() for a in earnings}
    for account, proof in case["proofs"].items():
        assert proofs[account] == proof
        assert merkle.verify(case["root"], job_id, account, int(case["earnings"][account]), proof)


def test_leaf_hash_known_value():
    case = next(c for c in VECTORS if c["name"] == "n1")
    ((account, amount),) = case["earnings"].items()
    # a single-leaf tree has the leaf as its root
    assert merkle.leaf_hash(int(case["job_id"]), account, int(amount)).hex() == case["root"][2:]


def test_empty_and_zero_amounts():
    assert merkle.build(1, {}) == (merkle.ZERO_ROOT, {})
    assert merkle.build(1, {addr(1): 0}) == (merkle.ZERO_ROOT, {})
    root, proofs = merkle.build(1, {addr(1): 0, addr(2): 5})
    assert list(proofs) == [addr(2)]
    assert proofs[addr(2)] == []
    assert merkle.verify(root, 1, addr(2), 5, [])


def test_input_validation():
    with pytest.raises(ValueError):
        merkle.build(1, {addr(1): -1})
    with pytest.raises(ValueError):
        merkle.build(
            1,
            {
                "0xABCDEF0000000000000000000000000000000001": 1,
                "0xabcdef0000000000000000000000000000000001": 2,
            },
        )
    with pytest.raises(ValueError):
        merkle.build(1, {"not-an-address": 1})
    with pytest.raises(ValueError):
        merkle.build(1, {addr(1): 2**256})
    assert merkle.verify("0x" + "00" * 32, 1, addr(1), 1, ["0xzz"]) is False
    assert merkle.verify("nonsense", 1, addr(1), 1, []) is False


def test_case_insensitive_accounts():
    mixed = "0xAbCdEf0000000000000000000000000000000001"
    root, proofs = merkle.build(3, {mixed: 7, addr(2): 9})
    assert merkle.verify(root, 3, mixed, 7, proofs[mixed.lower()])
    assert merkle.verify(root, 3, mixed.lower(), 7, proofs[mixed.lower()])


@pytest.mark.parametrize("seed", range(5))
def test_random_trees_verify_and_resist_tampering(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 40)
    job_id = rng.randint(1, 10**6)
    earnings = {addr(rng.randrange(1, 2**64)): rng.randint(1, 10**24) for _ in range(n)}
    root, proofs = merkle.build(job_id, earnings)
    for account, amount in earnings.items():
        proof = proofs[account]
        assert merkle.verify(root, job_id, account, amount, proof)
        assert not merkle.verify(root, job_id, account, amount + 1, proof)
        assert not merkle.verify(root, job_id + 1, account, amount, proof)
        other = addr(rng.randrange(2**64, 2**65))
        assert not merkle.verify(root, job_id, other, amount, proof)
        if proof:
            bad = list(proof)
            bad[0] = "0x" + "11" * 32
            assert not merkle.verify(root, job_id, account, amount, bad)
            assert not merkle.verify(root, job_id, account, amount, proof[:-1])


def test_order_independent():
    e = {addr(i): i * 10 for i in range(1, 12)}
    a = merkle.build(5, e)
    b = merkle.build(5, dict(reversed(list(e.items()))))
    assert a == b


def test_root_changes_with_job_id():
    e = {addr(1): 10, addr(2): 20}
    assert merkle.build(1, e)[0] != merkle.build(2, e)[0]
