"""End-to-end encrypted files between nodes. The coordinator only relays ciphertext.

Standard pieces, composed in the usual way:

* The recipient publishes a transfer key signed by its wallet, so the relay cannot swap in its own.
* A fresh file key and the private details (name, real size, hash) are wrapped with HPKE (RFC 9180)
  for X25519 + ML-KEM-768, so traffic recorded today stays closed even if one of the two is broken.
* The content is encrypted in 64 KiB chunks with the STREAM construction, as the age tool does:
  each nonce holds a counter and a last-chunk flag, so reordering, dropping or cutting is detected.
* The sender's wallet signs recipient, key, wrapped key and ciphertext hash.

The relay still learns who sends to whom, when, and the size rounded up by at most 12% (Padmé).
Rotating a transfer key twice makes files sent to the first one unreadable for good.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey, MLKEM768PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.hpke import (
    AEAD,
    KDF,
    KEM,
    MLKEM768X25519PrivateKey,
    MLKEM768X25519PublicKey,
    Suite,
)
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.filelock import file_lock
from cairn.node.errors import CairnError
from cairn.protocol import TransferKey, TransferManifest

CHUNK = 64 * 1024
TAG = 16
_SUITE = Suite(KEM.MLKEM768_X25519, KDF.HKDF_SHA256, AEAD.CHACHA20_POLY1305)
_PK_MLKEM, _PK_X = 1184, 32
_SEED = 64 + 32


class TransferError(CairnError):
    """A transfer that is malformed, altered, or not meant for this wallet."""


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _unb64(s: str, what: str) -> bytes:
    try:
        return base64.b64decode(s, validate=True)
    except ValueError:
        raise TransferError(f"{what} is not base64") from None


def _recovered(text: str, signature: str) -> str | None:
    try:
        return Account.recover_message(encode_defunct(text=text), signature=signature).lower()
    except Exception:
        return None


# ------------------------------------------------------------------ keys


def key_id(public_key: str) -> str:
    """Short name of a published (base64) transfer key."""
    return hashlib.sha256(_unb64(public_key, "transfer key")).hexdigest()


def _key_text(address: str, public_key: str, created_at: int) -> str:
    return f"cairn-transfer-key-v1|{address.lower()}|{created_at}|{public_key}"


def verify_key(k: TransferKey) -> bool:
    """True if the wallet `k.address` really published this key."""
    return _recovered(_key_text(k.address, k.public_key, k.created_at), k.signature) == k.address


def _private(seed: bytes) -> tuple[MLKEM768X25519PrivateKey, str]:
    m, x = MLKEM768PrivateKey.from_seed_bytes(seed[:64]), X25519PrivateKey.from_private_bytes(seed[64:])
    public = m.public_key().public_bytes_raw() + x.public_key().public_bytes_raw()
    return MLKEM768X25519PrivateKey(m, x), _b64(public)


def _public(public_key: str) -> MLKEM768X25519PublicKey:
    raw = _unb64(public_key, "transfer key")
    if len(raw) != _PK_MLKEM + _PK_X:
        raise TransferError("transfer key has the wrong length")
    try:
        return MLKEM768X25519PublicKey(
            MLKEM768PublicKey.from_public_bytes(raw[:_PK_MLKEM]), X25519PublicKey.from_public_bytes(raw[_PK_MLKEM:])
        )
    except ValueError as e:
        raise TransferError("transfer key is malformed") from e


class KeyRing:
    """This wallet's transfer keys, random and encrypted at rest with the wallet's password.

    The newest key is published. One older key is kept, so files already on their way still open.
    """

    def __init__(self, path: str | Path, address: str, password: str, *, scrypt_n: int = 1 << 15) -> None:
        self.path, self.address, self._password, self._n = Path(path), address.lower(), password, scrypt_n
        self.received: list[str] = []
        self._keys: list[tuple[int, bytes]] = []
        with file_lock(self.path):
            if self.path.exists():
                self._load()
            else:
                self._keys = [(int(time.time()), os.urandom(_SEED))]
                self._save()

    def _cipher(self, salt: bytes, n: int) -> ChaCha20Poly1305:
        return ChaCha20Poly1305(Scrypt(salt=salt, length=32, n=n, r=8, p=1).derive(self._password.encode()))

    def _load(self) -> None:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            if doc["address"] != self.address:
                raise TransferError(f"{self.path} belongs to wallet {doc['address']}")
            n = int(doc["n"])
            if not (1 << 12) <= n <= (1 << 20):
                raise TransferError("unreasonable key file parameters")
            blob = self._cipher(_unb64(doc["salt"], "salt"), n).decrypt(
                _unb64(doc["nonce"], "nonce"), _unb64(doc["data"], "data"), self.address.encode()
            )
            inner = json.loads(blob)
            self._keys = [(int(t), bytes.fromhex(s)) for t, s in inner["keys"]]
            self.received = list(inner["received"])
        except InvalidTag:
            raise TransferError("wrong password, or the transfer key file was altered") from None
        except (OSError, KeyError, ValueError, TypeError) as e:
            raise TransferError(f"cannot read transfer keys: {e}") from e

    def _save(self) -> None:
        salt, nonce = os.urandom(16), os.urandom(12)
        inner = json.dumps({"keys": [(t, s.hex()) for t, s in self._keys], "received": self.received[-10_000:]})
        sealed = self._cipher(salt, self._n).encrypt(nonce, inner.encode(), self.address.encode())
        doc = {"address": self.address, "n": self._n, "salt": _b64(salt), "nonce": _b64(nonce), "data": _b64(sealed)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)

    def rotate(self) -> None:
        with file_lock(self.path):
            self._load()
            newest = self._keys[-1]
            self._keys = [newest, (max(int(time.time()), newest[0] + 1), os.urandom(_SEED))]
            self._save()

    def published(self, sign: Callable[[str], str]) -> TransferKey:
        created, seed = self._keys[-1]
        pub = _private(seed)[1]
        return TransferKey(
            address=self.address, public_key=pub, created_at=created, signature=sign(_key_text(self.address, pub, created))
        )

    def private_for(self, wanted: str) -> MLKEM768X25519PrivateKey:
        for _, seed in self._keys:
            sk, pub = _private(seed)
            if key_id(pub) == wanted:
                return sk
        raise TransferError("this file was encrypted to a key you have since deleted")

    def mark_received(self, transfer_id: str) -> None:
        with file_lock(self.path):
            self._load()
            self.received.append(transfer_id)
            self._save()


# ------------------------------------------------------------------ STREAM


def _nonce(counter: int, last: bool) -> bytes:
    return counter.to_bytes(11, "big") + (b"\x01" if last else b"\x00")


def padded(n: int) -> int:
    """Padmé: hides the exact size at a cost of at most 12%."""
    if n < 2:
        return n
    e = n.bit_length() - 1
    mask = (1 << max(e - e.bit_length(), 0)) - 1
    return (n + mask) & ~mask


def ciphertext_size(plain: int) -> int:
    return plain + TAG * max(1, -(-plain // CHUNK))


def _encrypt_stream(src: BinaryIO, size: int, total: int, key: bytes) -> Iterator[bytes]:
    aead, done, i = ChaCha20Poly1305(key), 0, 0
    while True:
        want = min(CHUNK, total - done)
        expect = max(0, min(want, size - done))
        real = src.read(expect)
        if len(real) != expect:
            raise TransferError("the file changed while it was being sent")
        done += want
        yield aead.encrypt(_nonce(i, done == total), real + bytes(want - len(real)), None)
        i += 1
        if done == total:
            return


def _decrypt_stream(src: BinaryIO, total: int, key: bytes) -> Iterator[bytes]:
    aead, done, i = ChaCha20Poly1305(key), 0, 0
    while True:
        want = min(CHUNK, total - done)
        done += want
        try:
            yield aead.decrypt(_nonce(i, done == total), src.read(want + TAG), None)
        except (InvalidTag, ValueError):
            raise TransferError("the file was altered or cut short on the way") from None
        i += 1
        if done == total:
            if src.read(1):
                raise TransferError("unexpected data after the end of the file")
            return


# ------------------------------------------------------------------ send and receive


def _info(sender: str, recipient: str, kid: str, created_at: int) -> bytes:
    """Binds the wrapped key to this sender and recipient, so it cannot be lifted into another transfer."""
    return f"cairn-transfer-v1|{sender}|{recipient}|{kid}|{created_at}".encode()


def transfer_id(m: TransferManifest) -> str:
    body = m.model_dump(mode="json", exclude={"signature"})
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def manifest_text(m: TransferManifest) -> str:
    return f"cairn-transfer-v1|{transfer_id(m)}"


def verify_manifest(m: TransferManifest) -> bool:
    return _recovered(manifest_text(m), m.signature) == m.sender


def seal(
    path: str | Path, dst: str | Path, sender: str, sign: Callable[[str], str], to: TransferKey, recipient: str
) -> TransferManifest:
    """Encrypt `path` into `dst` for `recipient`, whose key `to` came from the untrusted relay."""
    sender, recipient, path = sender.lower(), recipient.lower(), Path(path)
    if to.address != recipient or not verify_key(to):
        raise TransferError(f"the transfer key offered for {recipient} was not signed by that wallet")
    with open(path, "rb") as fh:
        plain_hash = hashlib.file_digest(fh, "sha256").hexdigest()
    size = path.stat().st_size
    key, total, cipher_hash = secrets.token_bytes(32), padded(size), hashlib.sha256()
    with open(path, "rb") as src, open(dst, "wb") as out:
        for block in _encrypt_stream(src, size, total, key):
            cipher_hash.update(block)
            out.write(block)
    kid, now = key_id(to.public_key), int(time.time())
    private = json.dumps({"key": key.hex(), "name": path.name[:200], "size": size, "sha256": plain_hash}).encode()
    wrapped = _SUITE.encrypt(private.ljust(1536), _public(to.public_key), _info(sender, recipient, kid, now))
    m = TransferManifest(
        sender=sender, recipient=recipient, key_id=kid, created_at=now, wrapped=_b64(wrapped),
        size=ciphertext_size(total), sha256=cipher_hash.hexdigest(), signature="",
    )
    return m.model_copy(update={"signature": sign(manifest_text(m))})


@dataclass(frozen=True)
class Details:
    name: str
    size: int
    sha256: str
    key: bytes


def open_manifest(m: TransferManifest, ring: KeyRing) -> Details:
    """Check who sent this and read its private details, without needing the content."""
    if m.recipient != ring.address:
        raise TransferError("this transfer is for someone else")
    if not verify_manifest(m):
        raise TransferError(f"this transfer was not signed by {m.sender}")
    private = ring.private_for(m.key_id)
    try:
        raw = _SUITE.decrypt(_unb64(m.wrapped, "wrapped key"), private, _info(m.sender, m.recipient, m.key_id, m.created_at))
        d = json.loads(raw)
        out = Details(safe_name(str(d["name"])), int(d["size"]), str(d["sha256"]), bytes.fromhex(d["key"]))
    except Exception as e:  # InvalidTag, or a sender who wrapped nonsense
        raise TransferError("the wrapped key does not open") from e
    if out.size < 0 or len(out.key) != 32 or ciphertext_size(padded(out.size)) != m.size:
        raise TransferError("the transfer contradicts itself about its size")
    return out


def unseal(details: Details, src: str | Path, dst: str | Path) -> None:
    """Decrypt into `dst`. Nothing appears there unless every byte checks out."""
    dst = Path(dst)
    if dst.exists():
        raise TransferError(f"{dst} already exists")
    tmp = dst.with_name(f".{dst.name}.{secrets.token_hex(6)}.part")
    digest, left = hashlib.sha256(), details.size
    try:
        with open(src, "rb") as fh, open(tmp, "wb") as out:
            for block in _decrypt_stream(fh, padded(details.size), details.key):
                real, pad = block[:left], block[left:]
                if pad.strip(b"\0"):
                    raise TransferError("the padding is not empty")
                left -= len(real)
                digest.update(real)
                out.write(real)
        if left or not hmac.compare_digest(digest.hexdigest(), details.sha256):
            raise TransferError("the content does not match what the sender signed")
        if dst.exists():
            raise TransferError(f"{dst} already exists")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)


def safe_name(name: str) -> str:
    """The sender picks the name, so it may not contain a path or anything a system treats specially."""
    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r'[\x00-\x1f\x7f<>:"|?*\u202a-\u202e\u2066-\u2069]', "_", base).strip(" .")[:150]
    return base if base and not _RESERVED.match(base) else f"received-{base or 'file'}"
