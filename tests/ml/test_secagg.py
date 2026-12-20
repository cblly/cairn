import base64
import itertools
import math

import numpy as np
import pytest
from eth_account import Account
from eth_account.messages import encode_defunct
from scipy import stats

from cairn.privacy import secagg
from cairn.privacy.secagg import (
    PRIME,
    SecAggClient,
    SecAggError,
    decode_fixed,
    encode_fixed,
    recover_sum,
    shamir_combine,
    shamir_split,
    verify_advert,
)
from cairn.protocol import (
    FIXED_POINT_SCALE,
    MIN_GROUP_SIZE,
    EncryptedShare,
    KeyAdvert,
    UnmaskReveal,
    key_advert_message,
    secagg_threshold,
)

ACCOUNTS = [Account.create() for _ in range(8)]
RID, GID = "round-1", 0


def signer(acct):
    return lambda m: Account.sign_message(encode_defunct(text=m), acct.key).signature.hex()


def new_client(i, rid=RID, gid=GID):
    a = ACCOUNTS[i]
    return SecAggClient(a.address.lower(), rid, gid, signer(a))


class Group:
    """Drives one honest round in-process. U2 = who delivered shares, U3 = who uploaded."""

    def __init__(self, n, d=6, u2=None, seed=0, scale=1.0):
        self.n, self.d = n, d
        self.clients = [new_client(i) for i in range(n)]
        self.adverts = [c.advertise() for c in self.clients]
        self.shares = [c.make_shares(self.adverts) for c in self.clients]
        r = np.random.default_rng(seed)
        self.deltas = [(r.normal(size=d) * scale).astype(np.float32) for _ in range(n)]
        self.u2 = list(range(n)) if u2 is None else list(u2)
        self.masked = {}
        for i in self.u2:
            inc = [s for j in self.u2 if j != i for s in self.shares[j] if s.recipient == self.addr(i)]
            self.masked[i] = self.clients[i].mask(self.deltas[i], inc)

    def addr(self, i):
        return self.clients[i].address

    def run(self, u3):
        surv = [self.addr(i) for i in u3]
        reveals = [self.clients[i].unmask(surv) for i in u3]
        out = recover_sum(
            {self.addr(i): self.masked[i] for i in u3},
            self.adverts,
            [self.addr(i) for i in self.u2],
            reveals,
            RID,
            GID,
        )
        return out, reveals

    def expected(self, u3):
        return np.sum([self.deltas[i].astype(np.float64) for i in u3], axis=0)


def subsets(items, min_size):
    for k in range(min_size, len(items) + 1):
        yield from itertools.combinations(items, k)


# ------------------------------------------------------------------ correctness


@pytest.mark.parametrize("n", [3, 4, 5])
def test_all_survivor_patterns(n):
    t = secagg_threshold(n)
    count = 0
    for u3 in subsets(range(n), t):
        g = Group(n, seed=n * 100 + count)
        out, reveals = g.run(u3)
        assert np.allclose(out, g.expected(u3), atol=1e-5), (n, u3)
        count += 1
    assert count >= 1


@pytest.mark.parametrize("n", [3, 4])
def test_all_dropout_patterns_including_before_sharing(n):
    t = secagg_threshold(n)
    for u2 in subsets(range(n), t):
        for u3 in subsets(u2, t):
            g = Group(n, u2=u2, seed=hash((u2, u3)) % 1000)
            out, _ = g.run(u3)
            assert np.allclose(out, g.expected(u3), atol=1e-5), (n, u2, u3)


def test_n5_with_a_node_missing_before_sharing():
    for u2 in [(0, 1, 2, 3), (1, 2, 3, 4)]:
        for u3 in subsets(u2, 4):
            g = Group(5, u2=u2)
            out, _ = g.run(u3)
            assert np.allclose(out, g.expected(u3), atol=1e-5)


def test_larger_group_and_long_vector():
    g = Group(8, d=5000, seed=3)
    out, _ = g.run([0, 1, 2, 3, 5, 6, 7])
    assert np.allclose(out, g.expected([0, 1, 2, 3, 5, 6, 7]), atol=1e-5)


def test_reveals_never_contain_both_kinds_and_cover_everything():
    for u3 in [(0, 1, 2, 3, 4), (0, 1, 2, 3), (1, 2, 3, 4)]:
        g = Group(5)
        _, reveals = g.run(u3)
        for rv in reveals:
            assert set(rv.self_mask_shares).isdisjoint(rv.mask_key_shares)
            assert set(rv.self_mask_shares) == {g.addr(i) for i in u3}
            assert set(rv.mask_key_shares) == {g.addr(i) for i in range(5)} - {g.addr(i) for i in u3}
            assert rv.address in rv.self_mask_shares  # includes its own self-mask share


def test_sums_of_extreme_values_do_not_overflow():
    for n in (3, 7, 33, 64):
        b = secagg.clip_bound(n)
        top = np.full(4, 1e9, dtype=np.float32)  # clipped to +bound
        bot = -top
        tot = np.zeros(4, dtype=np.uint32)
        for _ in range(n):
            tot += encode_fixed(top, n)
        assert np.allclose(decode_fixed(tot), n * b, rtol=1e-3)
        tot = np.zeros(4, dtype=np.uint32)
        for _ in range(n):
            tot += encode_fixed(bot, n)
        assert np.allclose(decode_fixed(tot), -n * b, rtol=1e-3)
        assert n * b < 2048


def test_fixed_point_roundtrip_negative_and_precision():
    v = np.array([0.0, -0.0, 1.0, -1.0, 3.14159, -2.71828, 1e-6, -1e-6, 500.0, -500.0], np.float32)
    enc = encode_fixed(v, 4)
    assert enc.dtype == np.uint32
    assert enc[3] == (1 << 32) - FIXED_POINT_SCALE  # -1.0 in two's complement
    dec = decode_fixed(enc)
    assert np.allclose(dec, np.clip(v, -secagg.clip_bound(4), secagg.clip_bound(4)), atol=1 / FIXED_POINT_SCALE)


def test_encode_rejects_nonfinite_and_bad_shape():
    for bad in (np.array([1.0, np.nan]), np.array([np.inf]), np.zeros((2, 2)), np.zeros(0)):
        with pytest.raises(SecAggError):
            encode_fixed(bad, 4)


def test_group_with_clipped_deltas_end_to_end():
    g = Group(4, scale=1e6)  # absurdly large deltas get clipped, never wrap
    out, _ = g.run([0, 1, 2, 3])
    assert np.all(np.abs(out) <= 4 * secagg.clip_bound(4) * (1 + 1e-6))
    # direct check: every coordinate equals the sum of clipped inputs
    b = secagg.clip_bound(4)
    assert np.allclose(out, sum(np.clip(d.astype(np.float64), -b, b) for d in g.deltas), atol=1e-4)


# ------------------------------------------------------------------- shamir


def test_shamir_roundtrip_and_threshold():
    secret = int.from_bytes(bytes(range(32)), "big")
    shares = shamir_split(secret, 4, range(1, 8))
    assert shamir_combine({x: shares[x] for x in (1, 3, 5, 7)}, 4) == secret
    assert shamir_combine({x: shares[x] for x in (2, 3, 4, 6, 7)}, 4) == secret  # extras consistent
    with pytest.raises(SecAggError):
        shamir_combine({x: shares[x] for x in (1, 2, 3)}, 4)
    bad = {x: shares[x] for x in (1, 2, 3, 4, 5)}
    bad[5] = (bad[5] + 1) % PRIME
    with pytest.raises(SecAggError, match="inconsistent"):
        shamir_combine(bad, 4)
    # t-1 shares reveal nothing: any secret is consistent with them (here: another valid secret)
    few = {x: shares[x] for x in (1, 2, 3)}
    alt = shamir_combine({**few, 0 + 4: 12345}, 4)
    assert alt != secret
    assert PRIME.bit_length() == 521


# ------------------------------------------------------------ adverts and client checks


def test_verify_advert():
    c = new_client(0)
    a = c.advertise()
    assert verify_advert(a, RID, GID)
    assert not verify_advert(a, "other-round", GID)
    assert not verify_advert(a, RID, GID + 1)
    assert not verify_advert(a.model_copy(update={"enc_pk": new_client(1).advertise().enc_pk}), RID, GID)
    assert not verify_advert(a.model_copy(update={"address": ACCOUNTS[1].address.lower()}), RID, GID)
    assert not verify_advert(a.model_copy(update={"signature": "00" * 65}), RID, GID)
    assert not verify_advert(a.model_copy(update={"signature": "zz"}), RID, GID)
    assert not verify_advert(a.model_copy(update={"mask_pk": "ab" * 31}), RID, GID)
    assert c.advertise() == a  # stable


def forged_advert(i, enc_pk, mask_pk, rid=RID, gid=GID):
    acct = ACCOUNTS[i]
    sig = signer(acct)(key_advert_message(rid, gid, acct.address.lower(), enc_pk, mask_pk))
    return KeyAdvert(address=acct.address.lower(), enc_pk=enc_pk, mask_pk=mask_pk, signature=sig)


def test_client_rejects_small_group():
    cs = [new_client(i) for i in range(MIN_GROUP_SIZE - 1)]
    adv = [c.advertise() for c in cs]
    with pytest.raises(SecAggError, match="below the minimum"):
        cs[0].make_shares(adv)


def test_client_rejects_bad_adverts():
    cs = [new_client(i) for i in range(4)]
    adv = [c.advertise() for c in cs]
    with pytest.raises(SecAggError, match="own advert"):
        cs[0].make_shares(adv[1:])
    with pytest.raises(SecAggError, match="duplicate"):
        cs[0].make_shares(adv + [adv[1]])
    tampered = adv[1].model_copy(update={"mask_pk": adv[2].mask_pk})
    with pytest.raises(SecAggError, match="invalid advert"):
        cs[0].make_shares([adv[0], tampered, adv[2], adv[3]])
    # advert replayed from another round
    other = new_client(1, rid="round-0").advertise()
    with pytest.raises(SecAggError, match="invalid advert"):
        cs[0].make_shares([adv[0], other, adv[2], adv[3]])
    # someone else's advert claiming to be us (our slot replaced by a different key)
    imposter = forged_advert(0, adv[1].enc_pk, adv[1].mask_pk)
    with pytest.raises(SecAggError):
        cs[0].make_shares([imposter, adv[1], adv[2], adv[3]])
    # signed but a reused key across two members
    shared_key = forged_advert(2, adv[1].enc_pk, adv[2].mask_pk)
    with pytest.raises(SecAggError, match="repeated"):
        cs[0].make_shares([adv[0], adv[1], shared_key, adv[3]])
    # signed low-order point: valid signature, useless key; the exchange must be refused
    zero = forged_advert(2, "00" * 32, adv[2].mask_pk)
    with pytest.raises(SecAggError):
        cs[0].make_shares([adv[0], adv[1], zero, adv[3]])


def test_client_computes_threshold_itself():
    n = 6
    g = Group(n)
    t = secagg_threshold(n)
    assert t == 5
    # a server that pretends only 3 nodes survived cannot get this client to reveal anything
    with pytest.raises(SecAggError, match="below the threshold"):
        g.clients[0].unmask([g.addr(0), g.addr(1), g.addr(2)])
    # and recover_sum refuses the same
    with pytest.raises(SecAggError, match="below the threshold"):
        recover_sum({g.addr(i): g.masked[i] for i in range(3)}, g.adverts, [g.addr(i) for i in range(n)], [], RID, GID)


def test_client_refuses_when_too_few_shared_secrets():
    n = 6
    cs = [new_client(i) for i in range(n)]
    adv = [c.advertise() for c in cs]
    shares = [c.make_shares(adv) for c in cs]
    inc = [s for j in (1, 2) for s in shares[j] if s.recipient == cs[0].address]  # only 3 in U2, t=5
    with pytest.raises(SecAggError, match="needed to recover"):
        cs[0].mask(np.zeros(3, np.float32), inc)


def test_mask_input_validation():
    c = new_client(0)
    # a client that has not made shares cannot mask
    with pytest.raises(SecAggError, match="make_shares"):
        c.mask(np.zeros(3, np.float32), [])


def test_mask_rejects_bad_delta():
    for bad in (np.array([np.nan, 1.0], np.float32), np.zeros(0, np.float32), np.zeros((2, 2), np.float32)):
        cs = [new_client(i) for i in range(3)]
        adv = [c.advertise() for c in cs]
        sh = [c.make_shares(adv) for c in cs]
        inc = [s for j in (1, 2) for s in sh[j] if s.recipient == cs[0].address]
        with pytest.raises(SecAggError):
            cs[0].mask(bad, inc)


def test_mask_is_single_use():
    cs = [new_client(i) for i in range(3)]
    adv = [c.advertise() for c in cs]
    sh = [c.make_shares(adv) for c in cs]
    inc = [s for j in (1, 2) for s in sh[j] if s.recipient == cs[0].address]
    cs[0].mask(np.ones(4, np.float32), inc)
    with pytest.raises(SecAggError, match="single-use"):
        cs[0].mask(np.zeros(4, np.float32), inc)


def test_make_shares_cannot_be_redone_for_another_group():
    cs = [new_client(i) for i in range(5)]
    adv = [c.advertise() for c in cs]
    first = cs[0].make_shares(adv)
    assert cs[0].make_shares(adv) == first  # identical set: cached, no fresh polynomial
    others = [new_client(i).advertise() for i in range(1, 5)]
    with pytest.raises(SecAggError):
        cs[0].make_shares([cs[0].advertise(), *others[:3]])


def test_tampered_and_misdirected_shares():
    n = 4
    cs = [new_client(i) for i in range(n)]
    adv = [c.advertise() for c in cs]
    sh = [c.make_shares(adv) for c in cs]
    inc0 = [s for j in (1, 2, 3) for s in sh[j] if s.recipient == cs[0].address]

    # flipped ciphertext bit
    blob = bytearray(base64.b64decode(inc0[0].ciphertext))
    blob[20] ^= 1
    bad = inc0[0].model_copy(update={"ciphertext": base64.b64encode(bytes(blob)).decode()})
    with pytest.raises(SecAggError, match="authentication"):
        cs[0].mask(np.zeros(3, np.float32), [bad, *inc0[1:]])
    # share meant for node 1 handed to node 0
    to1 = [s for s in sh[2] if s.recipient == cs[1].address][0]
    with pytest.raises(SecAggError, match="someone else"):
        cs[0].mask(np.zeros(3, np.float32), [to1, *inc0[1:]])
    # relabelled: node 2's share to node 0 passed off as coming from node 3 -> auth failure
    relabel = inc0[1].model_copy(update={"sender": cs[3].address})
    with pytest.raises(SecAggError):
        cs[0].mask(np.zeros(3, np.float32), [inc0[0], relabel, inc0[2]])
    # duplicates, unknown sender, garbage
    with pytest.raises(SecAggError, match="duplicate"):
        cs[0].mask(np.zeros(3, np.float32), [inc0[0], inc0[0], inc0[1]])
    stranger = EncryptedShare(sender=ACCOUNTS[7].address.lower(), recipient=cs[0].address, ciphertext="AAAA")
    with pytest.raises(SecAggError, match="unknown sender"):
        cs[0].mask(np.zeros(3, np.float32), [stranger, *inc0])
    junk = inc0[0].model_copy(update={"ciphertext": "!!!notbase64"})
    with pytest.raises(SecAggError):
        cs[0].mask(np.zeros(3, np.float32), [junk, *inc0[1:]])
    # a share from a different round is rejected
    cs2 = [new_client(i, rid="round-2") for i in range(n)]
    adv2 = [c.advertise() for c in cs2]
    sh2 = [c.make_shares(adv2) for c in cs2]
    replay = [s for s in sh2[1] if s.recipient == cs[0].address][0]
    with pytest.raises(SecAggError, match="authentication"):
        cs[0].mask(np.zeros(3, np.float32), [replay, *inc0[1:]])
    # the genuine shares still work afterwards (failed attempts leave no half-state)
    assert cs[0].mask(np.zeros(3, np.float32), inc0).dtype == np.uint32


# ----------------------------------------------------------------- unmask discipline


def test_unmask_refusals():
    g = Group(5)
    c = g.clients[0]
    a = [g.addr(i) for i in range(5)]
    with pytest.raises(SecAggError, match="outside"):
        c.unmask([*a[:4], ACCOUNTS[7].address.lower()])
    with pytest.raises(SecAggError, match="duplicate"):
        c.unmask([a[0], a[0], a[1], a[2], a[3]])
    with pytest.raises(SecAggError, match="not among"):
        c.unmask(a[1:])
    first = c.unmask(a[:4])
    assert c.unmask(list(reversed(a[:4]))) == first  # same request again is fine
    with pytest.raises(SecAggError, match="second, different"):
        c.unmask(a)  # tries to flip node 4 from dropped to survivor
    with pytest.raises(SecAggError, match="second, different"):
        c.unmask([a[0], a[1], a[2], a[4]])


def test_unmask_before_mask_refused():
    c = new_client(0)
    with pytest.raises(SecAggError):
        c.unmask([c.address])


def test_equivocating_server_cannot_collect_both_kinds_for_one_peer():
    """Server tells different honest nodes different survivor sets about peer 3.

    With n=4 (t=3) it can get at most 2 honest non-3 nodes + node 3 itself on the 'survived'
    side; the 'dropped' side then has too few shares to rebuild the mask key."""
    g = Group(4)
    a = [g.addr(i) for i in range(4)]
    r0 = g.clients[0].unmask(a)  # told: everyone survived
    r1 = g.clients[1].unmask(a)
    r3 = g.clients[3].unmask(a)
    r2 = g.clients[2].unmask(a[:3])  # told: node 3 dropped
    seed_pts = {}
    key_pts = {}
    order = sorted(a)
    for rv in (r0, r1, r2, r3):
        x = order.index(rv.address) + 1
        if a[3] in rv.self_mask_shares:
            seed_pts[x] = int(rv.self_mask_shares[a[3]], 16)
        if a[3] in rv.mask_key_shares:
            key_pts[x] = int(rv.mask_key_shares[a[3]], 16)
    t = secagg_threshold(4)
    assert len(seed_pts) >= t  # self-mask of node 3 is recoverable (it did survive)
    assert len(key_pts) < t  # but its mask key is not
    with pytest.raises(SecAggError):
        shamir_combine(key_pts, t)


# -------------------------------------------------------- malicious server vs recover_sum


def honest_round(n=5, u3=(0, 1, 2, 3, 4), u2=None):
    g = Group(n, u2=u2)
    out, reveals = g.run(u3)
    return g, list(u3), reveals


def call(g, u3, reveals, masked=None, adverts=None, senders=None):
    return recover_sum(
        masked if masked is not None else {g.addr(i): g.masked[i] for i in u3},
        adverts if adverts is not None else g.adverts,
        senders if senders is not None else [g.addr(i) for i in g.u2],
        reveals,
        RID,
        GID,
    )


def test_recover_sum_rejects_corrupted_share_when_redundant():
    g, u3, reveals = honest_round()
    rv = reveals[0]
    k = next(iter(rv.self_mask_shares))
    forged = dict(rv.self_mask_shares)
    forged[k] = ("%0132x" % ((int(forged[k], 16) + 1) % PRIME))
    bad = [UnmaskReveal(address=rv.address, self_mask_shares=forged, mask_key_shares={}), *reveals[1:]]
    with pytest.raises(SecAggError, match="inconsistent"):
        call(g, u3, bad)


def test_recover_sum_detects_wrong_mask_key_share():
    g = Group(5)
    u3 = [0, 1, 2, 3]  # node 4 dropped
    surv = [g.addr(i) for i in u3]
    reveals = [g.clients[i].unmask(surv) for i in u3]
    victim = g.addr(4)
    rv = reveals[0]
    forged = dict(rv.mask_key_shares)
    forged[victim] = "%0132x" % ((int(forged[victim], 16) + 7) % PRIME)
    bad = [UnmaskReveal(address=rv.address, self_mask_shares=rv.self_mask_shares, mask_key_shares=forged), *reveals[1:]]
    with pytest.raises(SecAggError):
        call(g, u3, bad)
    # with exactly t shares a wrong one is only caught by the advert check
    t = secagg_threshold(5)
    exact = [bad[0], *bad[1:t]]
    with pytest.raises(SecAggError):
        recover_sum({g.addr(i): g.masked[i] for i in u3}, g.adverts, [g.addr(i) for i in range(5)], exact + [], RID, GID)


def test_recover_sum_rejects_key_share_for_a_survivor():
    g, u3, reveals = honest_round()
    rv = reveals[0]
    evil = UnmaskReveal(
        address=rv.address,
        self_mask_shares=rv.self_mask_shares,
        mask_key_shares={g.addr(1): "00" * 66},
    )
    with pytest.raises(SecAggError, match="did not drop"):
        call(g, u3, [evil, *reveals[1:]])


def test_recover_sum_structure_checks():
    g, u3, reveals = honest_round()
    good = {g.addr(i): g.masked[i] for i in u3}
    with pytest.raises(SecAggError, match="duplicate reveal"):
        call(g, u3, [reveals[0], *reveals])
    ghost = UnmaskReveal(address=ACCOUNTS[7].address.lower(), self_mask_shares={}, mask_key_shares={})
    with pytest.raises(SecAggError):
        call(g, u3, [ghost, *reveals])
    with pytest.raises(SecAggError, match="too few|not enough"):
        call(g, u3, reveals[:2])
    # dtype / shape / length
    for bad in (
        {**good, g.addr(0): good[g.addr(0)].astype(np.int64)},
        {**good, g.addr(0): good[g.addr(0)][:-1]},
        {**good, g.addr(0): good[g.addr(0)].reshape(1, -1)},
        {**good, g.addr(0): good[g.addr(0)].astype(np.float32)},
    ):
        with pytest.raises(SecAggError):
            call(g, u3, reveals, masked=bad)
    # a masked vector from someone who never shared secrets
    with pytest.raises(SecAggError, match="never shared"):
        call(g, u3, reveals, senders=[g.addr(i) for i in range(4)])
    # senders outside the group / duplicated
    with pytest.raises(SecAggError):
        call(g, u3, reveals, senders=[*[g.addr(i) for i in range(5)], g.addr(0)])
    with pytest.raises(SecAggError):
        call(g, u3, reveals, senders=[ACCOUNTS[7].address.lower(), *[g.addr(i) for i in range(4)]])
    # empty / too few survivors
    with pytest.raises(SecAggError):
        call(g, u3, reveals, masked={})
    with pytest.raises(SecAggError, match="below the threshold"):
        call(g, u3, reveals, masked={k: good[k] for k in list(good)[:3]})
    # tampered adverts
    bad_adv = [g.adverts[0].model_copy(update={"mask_pk": g.adverts[1].mask_pk}), *g.adverts[1:]]
    with pytest.raises(SecAggError, match="invalid advert"):
        call(g, u3, reveals, adverts=bad_adv)
    with pytest.raises(SecAggError, match="below the minimum"):
        call(g, u3, reveals, adverts=g.adverts[:2])
    # malformed share strings
    rv = reveals[0]
    for junk in ("zz", "00" * 10, "ff" * 66):
        broken = UnmaskReveal(
            address=rv.address,
            self_mask_shares={**rv.self_mask_shares, g.addr(1): junk},
            mask_key_shares={},
        )
        with pytest.raises(SecAggError):
            call(g, u3, [broken, *reveals[1:]])
    assert np.allclose(call(g, u3, reveals), g.expected(u3), atol=1e-5)  # control


def test_tampered_masked_vector_changes_sum_but_never_crashes_silently():
    """Corrupting an upload cannot be detected from the sum alone; scoring catches it.
    Documented limit: we only assert the result is not claimed to be correct."""
    g, u3, reveals = honest_round()
    masked = {g.addr(i): g.masked[i].copy() for i in u3}
    masked[g.addr(0)][0] ^= np.uint32(1 << 20)
    out = call(g, u3, reveals, masked=masked)
    assert not np.allclose(out, g.expected(u3), atol=1e-3)


# --------------------------------------------------------------- statistical hiding


def test_masked_vectors_look_uniform():
    d = 60_000
    g = Group(4, d=d, scale=0.0)  # all-zero updates: any structure in the output would be visible
    for i in range(4):
        m = g.masked[i]
        by = m.view(np.uint8)
        counts = np.bincount(by, minlength=256)
        assert stats.chisquare(counts).pvalue > 1e-4
        bits = np.unpackbits(by)
        assert abs(bits.mean() - 0.5) < 5 * 0.5 / math.sqrt(bits.size)
        assert stats.kstest(m / 2**32, "uniform").pvalue > 1e-4
    # distinct nodes' masks are uncorrelated
    a = g.masked[0].astype(np.float64) / 2**32
    b = g.masked[1].astype(np.float64) / 2**32
    r = np.corrcoef(a, b)[0, 1]
    assert abs(r) < 5 / math.sqrt(d)


def test_masked_distribution_independent_of_input():
    d = 40_000
    big = Group(4, d=d, scale=3.0, seed=1)
    zero = Group(4, d=d, scale=0.0, seed=2)
    for arr in (big.masked[0], zero.masked[0]):
        assert stats.kstest(arr / 2**32, "uniform").pvalue > 1e-4
    assert stats.ks_2samp(big.masked[0] / 2**32, zero.masked[0] / 2**32).pvalue > 1e-4
    # masked is not the plain encoding
    assert not np.array_equal(zero.masked[0], np.zeros(d, np.uint32))


def test_fresh_masks_each_round_even_for_same_wallet():
    d = 1000
    a = Group(3, d=d, scale=0.0).masked[0]
    b = Group(3, d=d, scale=0.0).masked[0]
    assert not np.array_equal(a, b)
    assert np.mean(a == b) < 0.01


def test_pairwise_masks_cancel_in_a_three_node_group():
    """Only self masks remain after summing, and recover_sum removes exactly those."""
    g = Group(3, d=100)
    out, _ = g.run([0, 1, 2])
    assert np.allclose(out, g.expected([0, 1, 2]), atol=1e-5)
