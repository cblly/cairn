"""Secure aggregation in the style of Bonawitz et al. (2017), with a fixed-point mod-2**32 sum.

Per round and group each node holds two ephemeral X25519 keys: `enc` (to encrypt Shamir shares to
peers) and `mask` (to derive pairwise masks). It also draws a random self-mask seed. Its masked
upload is

    encode(delta) + sum_j sign(i,j) * PRG(pair_ij) + PRG(self_i)    (mod 2**32)

Pairwise masks cancel when both ends upload. For each peer the server later learns exactly one
of two things: the self-mask seed (peer uploaded) or the mask secret key (peer dropped), never
both, because honest nodes refuse. Shamir sharing (prime 2**521 - 1, threshold
`secagg_threshold(n)` > 2n/3) lets the server rebuild whichever it is entitled to.

Everything the server supplies is treated as hostile: group size, threshold, survivor sets and
message contents are all checked locally.
"""

from __future__ import annotations

import base64
import hmac
import os
import secrets
from collections.abc import Callable, Iterable

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.protocol import (
    FIXED_POINT_SCALE,
    MIN_GROUP_SIZE,
    EncryptedShare,
    KeyAdvert,
    UnmaskReveal,
    key_advert_message,
    secagg_threshold,
)

PRIME = (1 << 521) - 1  # Shamir field; far larger than the 256-bit secrets it protects
SHARE_BYTES = 66
_MOD = 1 << 32
_VERSION = b"cairn-secagg-v1"
_MAX_VECTOR = 100_000_000  # elements; bounds PRG work


class SecAggError(Exception):
    """Protocol violation, tampering, or a state where continuing would leak or return garbage."""


# --------------------------------------------------------------------------- primitives


def _ctx(round_id: str, group_id: int) -> bytes:
    return f"{round_id}|{group_id}".encode()


def _hkdf(secret: bytes, purpose: str, *parts: str | bytes, length: int = 32) -> bytes:
    info = b"/".join(
        [_VERSION, purpose.encode(), *[p if isinstance(p, bytes) else p.encode() for p in parts]]
    )
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=info).derive(secret)


def _prg(key: bytes, n: int) -> np.ndarray:
    """n uint32 words of ChaCha20 keystream under `key` (nonce is zero: keys are single-use)."""
    if n > _MAX_VECTOR:
        raise SecAggError("vector too long")
    enc = Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None).encryptor()
    return np.frombuffer(enc.update(bytes(4 * n)), dtype="<u4").astype(np.uint32)


def _hex_key(s: str) -> bytes:
    if not isinstance(s, str) or len(s) != 64:
        raise SecAggError("public keys are 32 bytes of hex")
    try:
        return bytes.fromhex(s)
    except ValueError:
        raise SecAggError("public key is not hex") from None


def _exchange(sk: X25519PrivateKey, pk_hex: str) -> bytes:
    try:
        shared = sk.exchange(X25519PublicKey.from_public_bytes(_hex_key(pk_hex)))
    except ValueError as e:
        raise SecAggError("invalid X25519 public key") from e
    if not any(shared):
        raise SecAggError("degenerate X25519 shared secret")
    return shared


def _pub_hex(sk: X25519PrivateKey) -> str:
    return sk.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ).hex()


def _pair_key(shared: bytes, ctx: bytes, a: str, b: str) -> bytes:
    lo, hi = sorted((a, b))
    return _hkdf(shared, "pairwise-mask", ctx, lo, hi)


def _self_key(seed: bytes, ctx: bytes, addr: str) -> bytes:
    return _hkdf(seed, "self-mask", ctx, addr)


# --------------------------------------------------------------------------- shamir


def _eval_poly(coeffs: list[int], x: int) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % PRIME
    return acc


def shamir_split(secret: int, threshold: int, xs: Iterable[int]) -> dict[int, int]:
    if not 0 <= secret < PRIME:
        raise ValueError("secret out of field")
    coeffs = [secret] + [secrets.randbelow(PRIME) for _ in range(threshold - 1)]
    return {x: _eval_poly(coeffs, x) for x in xs}


def _interpolate(points: list[tuple[int, int]], at: int) -> int:
    total = 0
    for i, (xi, yi) in enumerate(points):
        num, den = 1, 1
        for j, (xj, _) in enumerate(points):
            if i != j:
                num = num * (at - xj) % PRIME
                den = den * (xi - xj) % PRIME
        total = (total + yi * num * pow(den, -1, PRIME)) % PRIME
    return total


def shamir_combine(points: dict[int, int], threshold: int) -> int:
    """Rebuild the secret from >= threshold points; extra points must lie on the same polynomial."""
    if len(points) < threshold:
        raise SecAggError("not enough shares")
    pts = sorted(points.items())
    base = pts[:threshold]
    for x, y in pts[threshold:]:
        if _interpolate(base, x) != y:
            raise SecAggError("inconsistent shares: at least one participant sent a bad share")
    return _interpolate(base, 0)


def _share_hex(v: int) -> str:
    return v.to_bytes(SHARE_BYTES, "big").hex()


def _parse_share(s: str) -> int:
    if not isinstance(s, str) or len(s) != 2 * SHARE_BYTES:
        raise SecAggError("malformed share")
    try:
        v = int.from_bytes(bytes.fromhex(s), "big")
    except ValueError:
        raise SecAggError("malformed share") from None
    if v >= PRIME:
        raise SecAggError("share out of field")
    return v


# ------------------------------------------------------------------------ fixed point


def clip_bound(group_size: int) -> float:
    """Largest per-element magnitude a node may contribute so that a sum over the group fits."""
    return _int_bound(group_size) / FIXED_POINT_SCALE


def _int_bound(group_size: int) -> int:
    return ((1 << 31) - 1) // group_size


def encode_fixed(delta: np.ndarray, group_size: int) -> np.ndarray:
    """float -> uint32 two's complement fixed point, clipping so n of them cannot overflow."""
    v = np.asarray(delta, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise SecAggError("delta must be a non-empty 1-D vector")
    if not np.isfinite(v).all():
        raise SecAggError("delta contains NaN or infinity")
    b = _int_bound(group_size)
    q = np.clip(np.rint(v * FIXED_POINT_SCALE), -b, b).astype(np.int64)
    return (q & (_MOD - 1)).astype(np.uint32)


def decode_fixed(total: np.ndarray) -> np.ndarray:
    return (total.astype(np.uint32).view(np.int32).astype(np.float64) / FIXED_POINT_SCALE).astype(
        np.float32
    )


# ---------------------------------------------------------------------------- adverts


def _sig_bytes(sig: str) -> bytes:
    s = sig[2:] if sig.startswith(("0x", "0X")) else sig
    return bytes.fromhex(s)


def verify_advert(advert: KeyAdvert, round_id: str, group_id: int) -> bool:
    """True iff both keys are valid X25519 points and the wallet signature matches the address."""
    try:
        _hex_key(advert.enc_pk)
        _hex_key(advert.mask_pk)
        X25519PublicKey.from_public_bytes(bytes.fromhex(advert.enc_pk))
        X25519PublicKey.from_public_bytes(bytes.fromhex(advert.mask_pk))
        msg = key_advert_message(round_id, group_id, advert.address, advert.enc_pk, advert.mask_pk)
        signer = Account.recover_message(encode_defunct(text=msg), signature=_sig_bytes(advert.signature))
        return signer.lower() == advert.address.lower()
    except Exception:  # any parse or recovery failure is simply "invalid"
        return False


def _validate_adverts(adverts: list[KeyAdvert], round_id: str, group_id: int) -> dict[str, KeyAdvert]:
    if len(adverts) < MIN_GROUP_SIZE:
        raise SecAggError(f"group of {len(adverts)} is below the minimum of {MIN_GROUP_SIZE}")
    by_addr: dict[str, KeyAdvert] = {}
    enc_keys: set[str] = set()
    mask_keys: set[str] = set()
    for a in adverts:
        addr = a.address.lower()
        if addr in by_addr:
            raise SecAggError("duplicate address in adverts")
        if not verify_advert(a, round_id, group_id):
            raise SecAggError(f"invalid advert from {addr}")
        enc, mk = a.enc_pk.lower(), a.mask_pk.lower()
        if enc in enc_keys or mk in mask_keys or enc == mk:
            raise SecAggError("repeated public key in adverts")
        enc_keys.add(enc)
        mask_keys.add(mk)
        by_addr[addr] = a
    if enc_keys & mask_keys:
        raise SecAggError("a key is used for both roles")
    return by_addr


# ---------------------------------------------------------------------------- client


class SecAggClient:
    """One node's side of one round in one group. Single use: build a new one per round."""

    def __init__(self, address: str, round_id: str, group_id: int, sign: Callable[[str], str]):
        if not isinstance(address, str) or len(address) != 42:
            raise ValueError("bad address")
        self.address = address.lower()
        self.round_id = round_id
        self.group_id = group_id
        self._sign = sign
        self._ctx = _ctx(round_id, group_id)
        self._enc_sk = X25519PrivateKey.generate()
        self._mask_sk = X25519PrivateKey.generate()
        self._seed = secrets.token_bytes(32)
        self._advert: KeyAdvert | None = None
        # set by make_shares
        self._adverts: dict[str, KeyAdvert] | None = None
        self._order: list[str] = []
        self._threshold = 0
        self._shares_out: list[EncryptedShare] | None = None
        self._own_sk_share = 0
        self._own_seed_share = 0
        # set by mask
        self._peer_sk_share: dict[str, int] = {}
        self._peer_seed_share: dict[str, int] = {}
        self._u2: set[str] | None = None
        self._masked = False
        # set by unmask
        self._reveal_for: frozenset[str] | None = None
        self._reveal: UnmaskReveal | None = None
        self._revealed_self: set[str] = set()
        self._revealed_key: set[str] = set()

    # ----- round 0
    def advertise(self) -> KeyAdvert:
        if self._advert is None:
            enc, mk = _pub_hex(self._enc_sk), _pub_hex(self._mask_sk)
            sig = self._sign(key_advert_message(self.round_id, self.group_id, self.address, enc, mk))
            self._advert = KeyAdvert(address=self.address, enc_pk=enc, mask_pk=mk, signature=sig)
        return self._advert

    # ----- round 1
    def _share_key(self, peer_enc_pk: str, sender: str, recipient: str) -> ChaCha20Poly1305:
        shared = _exchange(self._enc_sk, peer_enc_pk)
        return ChaCha20Poly1305(_hkdf(shared, "share-key", self._ctx, sender, recipient))

    def _aad(self, sender: str, recipient: str) -> bytes:
        return b"|".join([_VERSION, self._ctx, sender.encode(), recipient.encode()])

    def make_shares(self, adverts: list[KeyAdvert]) -> list[EncryptedShare]:
        own = self.advertise()
        by_addr = _validate_adverts(list(adverts), self.round_id, self.group_id)
        mine = by_addr.get(self.address)
        if mine is None or (mine.enc_pk.lower(), mine.mask_pk.lower()) != (own.enc_pk, own.mask_pk):
            raise SecAggError("the advert set does not contain this node's own advert")
        if self._shares_out is not None:
            if set(by_addr) != set(self._adverts or {}) or any(
                (by_addr[k].enc_pk, by_addr[k].mask_pk)
                != (self._adverts[k].enc_pk, self._adverts[k].mask_pk)  # type: ignore[index]
                for k in by_addr
            ):
                raise SecAggError("shares were already made for a different advert set")
            return list(self._shares_out)
        n = len(by_addr)
        t = secagg_threshold(n)  # always computed here, never taken from the server
        order = sorted(by_addr)
        xs = {addr: i + 1 for i, addr in enumerate(order)}
        sk_int = int.from_bytes(self._mask_sk.private_bytes_raw(), "big")
        seed_int = int.from_bytes(self._seed, "big")
        sk_shares = shamir_split(sk_int, t, xs.values())
        seed_shares = shamir_split(seed_int, t, xs.values())
        out: list[EncryptedShare] = []
        for addr in order:
            if addr == self.address:
                self._own_sk_share = sk_shares[xs[addr]]
                self._own_seed_share = seed_shares[xs[addr]]
                continue
            plain = (
                b"\x01"
                + xs[addr].to_bytes(2, "big")
                + sk_shares[xs[addr]].to_bytes(SHARE_BYTES, "big")
                + seed_shares[xs[addr]].to_bytes(SHARE_BYTES, "big")
            )
            nonce = os.urandom(12)
            ct = self._share_key(by_addr[addr].enc_pk, self.address, addr).encrypt(
                nonce, plain, self._aad(self.address, addr)
            )
            out.append(
                EncryptedShare(
                    sender=self.address,
                    recipient=addr,
                    ciphertext=base64.b64encode(nonce + ct).decode(),
                )
            )
        self._adverts = by_addr
        self._order = order
        self._threshold = t
        self._shares_out = out
        return list(out)

    # ----- round 2
    def _decrypt_share(self, es: EncryptedShare) -> tuple[int, int]:
        sender = es.sender.lower()
        try:
            blob = base64.b64decode(es.ciphertext, validate=True)
        except Exception:
            raise SecAggError(f"share from {sender} is not base64") from None
        if len(blob) < 12 + 16:
            raise SecAggError(f"share from {sender} is truncated")
        assert self._adverts is not None
        key = self._share_key(self._adverts[sender].enc_pk, sender, self.address)
        try:
            plain = key.decrypt(blob[:12], blob[12:], self._aad(sender, self.address))
        except InvalidTag:
            raise SecAggError(f"share from {sender} failed authentication") from None
        if len(plain) != 1 + 2 + 2 * SHARE_BYTES or plain[0] != 1:
            raise SecAggError(f"share from {sender} is malformed")
        x = int.from_bytes(plain[1:3], "big")
        if x != self._order.index(self.address) + 1:
            raise SecAggError(f"share from {sender} was made for a different position")
        sk = int.from_bytes(plain[3 : 3 + SHARE_BYTES], "big")
        seed = int.from_bytes(plain[3 + SHARE_BYTES :], "big")
        if sk >= PRIME or seed >= PRIME:
            raise SecAggError(f"share from {sender} is out of field")
        return sk, seed

    def mask(self, delta: np.ndarray, incoming: list[EncryptedShare]) -> np.ndarray:
        """Masked uint32 vector. Callable once: re-masking a different delta would leak the difference."""
        if self._adverts is None:
            raise SecAggError("make_shares must run first")
        if self._masked:
            raise SecAggError("masks are single-use; this client already produced its upload")
        senders: set[str] = set()
        peer_sk: dict[str, int] = {}
        peer_seed: dict[str, int] = {}
        for es in incoming:
            s, r = es.sender.lower(), es.recipient.lower()
            if r != self.address:
                raise SecAggError("share addressed to someone else")
            if s == self.address or s not in self._adverts:
                raise SecAggError("share from an unknown sender")
            if s in senders:
                raise SecAggError("duplicate share from one sender")
            peer_sk[s], peer_seed[s] = self._decrypt_share(es)
            senders.add(s)
        u2 = senders | {self.address}
        if len(u2) < self._threshold:
            raise SecAggError(
                f"only {len(u2)} members shared secrets; {self._threshold} are needed to recover"
            )
        n = len(self._adverts)
        vec = encode_fixed(delta, n)
        total = vec.copy()
        for peer in sorted(senders):
            shared = _exchange(self._mask_sk, self._adverts[peer].mask_pk)
            m = _prg(_pair_key(shared, self._ctx, self.address, peer), vec.size)
            if self.address < peer:
                total += m
            else:
                total -= m
        total += _prg(_self_key(self._seed, self._ctx, self.address), vec.size)
        self._peer_sk_share, self._peer_seed_share = peer_sk, peer_seed
        self._u2 = u2
        self._masked = True
        return total.astype(np.uint32, copy=False)

    # ----- round 3
    def unmask(self, survivors: list[str]) -> UnmaskReveal:
        if not self._masked or self._u2 is None:
            raise SecAggError("mask must run first")
        surv = [s.lower() for s in survivors]
        sset = frozenset(surv)
        if len(sset) != len(surv):
            raise SecAggError("duplicate survivors")
        if self._reveal is not None:
            if sset != self._reveal_for:
                raise SecAggError("refusing a second, different unmask request")
            return self._reveal
        if not sset <= self._u2:
            raise SecAggError("survivors include nodes outside the mask set")
        if self.address not in sset:
            raise SecAggError("this node is not among the survivors")
        if len(sset) < self._threshold:
            raise SecAggError(
                f"{len(sset)} survivors is below the threshold of {self._threshold}"
            )
        self_shares: dict[str, str] = {}
        key_shares: dict[str, str] = {}
        for peer in sorted(self._u2):
            if peer in sset:
                v = self._own_seed_share if peer == self.address else self._peer_seed_share[peer]
                self_shares[peer] = _share_hex(v)
                self._revealed_self.add(peer)
            else:
                key_shares[peer] = _share_hex(self._peer_sk_share[peer])
                self._revealed_key.add(peer)
        if self._revealed_self & self._revealed_key:
            raise SecAggError("internal error: would reveal both share kinds for a peer")
        self._reveal_for = sset
        self._reveal = UnmaskReveal(
            address=self.address, self_mask_shares=self_shares, mask_key_shares=key_shares
        )
        return self._reveal


# ---------------------------------------------------------------------------- server


def recover_sum(
    masked: dict[str, np.ndarray],
    adverts: list[KeyAdvert],
    share_senders: list[str],
    reveals: list[UnmaskReveal],
    round_id: str,
    group_id: int,
) -> np.ndarray:
    """Sum of the survivors' deltas (float32), or SecAggError. Never garbage that is detectable.

    `masked` holds the uploads of U3 (survivors), `share_senders` is U2 (everyone whose shares
    were distributed), `adverts` is U1. Detected: invalid adverts or signatures, set
    inconsistencies, too few survivors or shares, malformed or mutually inconsistent shares
    (when more than the threshold are supplied), wrong-length or wrong-dtype vectors, a
    reconstructed mask key that does not match its advertised public key. Not detectable: a
    self-mask seed rebuilt from exactly `threshold` shares, one of which is wrong (seeds have no
    public commitment); that is caught downstream by validation scoring.
    """
    by_addr = _validate_adverts(list(adverts), round_id, group_id)
    n = len(by_addr)
    t = secagg_threshold(n)
    order = sorted(by_addr)
    xs = {a: i + 1 for i, a in enumerate(order)}
    ctx = _ctx(round_id, group_id)

    u2_list = [a.lower() for a in share_senders]
    u2 = set(u2_list)
    if len(u2) != len(u2_list) or not u2 <= set(by_addr):
        raise SecAggError("share senders are duplicated or not group members")
    if len(u2) < t:
        raise SecAggError("too few share senders to ever recover")

    vecs: dict[str, np.ndarray] = {}
    for k, v in masked.items():
        a = k.lower()
        if a in vecs:
            raise SecAggError("duplicate masked vector")
        if not isinstance(v, np.ndarray) or v.dtype != np.uint32 or v.ndim != 1 or v.size == 0:
            raise SecAggError("masked vectors must be non-empty 1-D uint32 arrays")
        vecs[a] = v
    u3 = set(vecs)
    if not u3 <= u2:
        raise SecAggError("a masked vector came from a node that never shared secrets")
    if len(u3) < t:
        raise SecAggError(f"{len(u3)} survivors is below the threshold of {t}")
    sizes = {v.size for v in vecs.values()}
    if len(sizes) != 1:
        raise SecAggError("masked vectors differ in length")
    size = sizes.pop()
    if size > _MAX_VECTOR:
        raise SecAggError("vector too long")
    dropped = u2 - u3

    seed_pts: dict[str, dict[int, int]] = {j: {} for j in u3}
    key_pts: dict[str, dict[int, int]] = {j: {} for j in dropped}
    seen_reveals: set[str] = set()
    for rv in reveals:
        who = rv.address.lower()
        if who in seen_reveals:
            raise SecAggError("duplicate reveal")
        seen_reveals.add(who)
        if who not in u3:
            raise SecAggError("reveal from a node that is not a survivor")
        for peer, sh in rv.self_mask_shares.items():
            p = peer.lower()
            if p not in u3:
                raise SecAggError("self-mask share for a node that did not survive")
            seed_pts[p][xs[who]] = _parse_share(sh)
        for peer, sh in rv.mask_key_shares.items():
            p = peer.lower()
            if p not in dropped:
                raise SecAggError("mask-key share for a node that did not drop")
            key_pts[p][xs[who]] = _parse_share(sh)
    # (a peer in both dicts of one reveal is impossible: u3 and dropped are disjoint)

    total = np.zeros(size, dtype=np.uint32)
    for v in vecs.values():
        total += v

    for j in sorted(u3):
        seed_int = shamir_combine(seed_pts[j], t)
        if seed_int >= (1 << 256):
            raise SecAggError(f"recovered self-mask seed for {j} is out of range")
        total -= _prg(_self_key(seed_int.to_bytes(32, "big"), ctx, j), size)

    for v_addr in sorted(dropped):
        sk_int = shamir_combine(key_pts[v_addr], t)
        if sk_int >= (1 << 256):
            raise SecAggError(f"recovered mask key for {v_addr} is out of range")
        sk = X25519PrivateKey.from_private_bytes(sk_int.to_bytes(32, "big"))
        if not hmac.compare_digest(_pub_hex(sk), by_addr[v_addr].mask_pk.lower()):
            raise SecAggError(f"recovered mask key for {v_addr} does not match its advert")
        for u in sorted(u3):
            shared = _exchange(sk, by_addr[u].mask_pk)
            m = _prg(_pair_key(shared, ctx, u, v_addr), size)
            # survivor u added +m if u < v else -m; undo it
            if u < v_addr:
                total -= m
            else:
                total += m
    return decode_fixed(total)
