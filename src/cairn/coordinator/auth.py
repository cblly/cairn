"""Signed-request authentication, replay protection, rate limiting, bounded body reads."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from collections import deque

from eth_account import Account
from eth_account.messages import encode_defunct
from fastapi import HTTPException, Request

from cairn.protocol import auth_message_for_digest

from .db import Store

_NONCE_RE = re.compile(r"^[A-Za-z0-9_\-.:]{8,128}$")


class NonceStore:
    """Single-use nonces, persisted so replays are rejected across restarts."""

    def __init__(self, store: Store, window_s: int) -> None:
        self.store = store
        self.window = window_s
        self._last_prune = 0.0

    def use(self, address: str, nonce: str, ts: int, now: float) -> bool:
        """True if the nonce was fresh. Kept until the timestamp can no longer pass the window."""
        expires = max(int(now), ts) + self.window + 5
        try:
            self.store.run(
                "INSERT INTO nonces(address, nonce, expires) VALUES(?,?,?)", (address, nonce, expires)
            )
        except sqlite3.IntegrityError:
            return False
        if now - self._last_prune > 30:
            self._last_prune = now
            self.store.run("DELETE FROM nonces WHERE expires < ?", (int(now),))
        return True


class RateLimiter:
    """Sliding window per key, memory bounded by pruning idle keys."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window = window_s
        self.hits: dict[str, deque[float]] = {}
        self._last_prune = 0.0

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        q = self.hits.setdefault(key, deque())
        while q and q[0] <= now - self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        if now - self._last_prune > self.window:
            self._last_prune = now
            for k in [k for k, v in self.hits.items() if not v or v[-1] <= now - self.window]:
                del self.hits[k]
        return True


async def read_body(request: Request, limit: int) -> bytes:
    """Read the body, refusing more than ``limit`` bytes before buffering them."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise HTTPException(413, "request body too large")
        except ValueError:
            raise HTTPException(400, "bad content-length") from None
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, "request body too large")
        chunks.append(chunk)
    return b"".join(chunks)


def path_and_query(request: Request) -> str:
    raw = request.scope.get("raw_path")
    path = raw.decode("latin-1") if raw else request.url.path
    path = path.split("?", 1)[0]
    qs = request.scope.get("query_string", b"")
    return path + ("?" + qs.decode("latin-1") if qs else "")


def verify_signed(
    request: Request, body: bytes | str, audience: str, nonces: NonceStore, window_s: int
) -> str:
    """Return the authenticated lower-case address or raise 401. `body` may be its sha256 hex digest."""
    digest = body if isinstance(body, str) else hashlib.sha256(body).hexdigest()
    h = request.headers
    addr_h = h.get("x-cairn-address")
    ts_h = h.get("x-cairn-timestamp")
    nonce = h.get("x-cairn-nonce")
    sig = h.get("x-cairn-signature")
    if not (addr_h and ts_h and nonce and sig):
        raise HTTPException(401, "missing authentication headers")
    if len(addr_h) != 42 or not addr_h.lower().startswith("0x"):
        raise HTTPException(401, "bad address")
    try:
        int(addr_h, 16)
        ts = int(ts_h)
    except ValueError:
        raise HTTPException(401, "bad address or timestamp") from None
    if not _NONCE_RE.match(nonce):
        raise HTTPException(401, "bad nonce")
    now = time.time()
    if abs(now - ts) > window_s:
        raise HTTPException(401, "timestamp outside the allowed window")
    msg = auth_message_for_digest(audience, request.method, path_and_query(request), ts_h, nonce, digest)
    try:
        sig_hex = sig if sig.startswith("0x") else "0x" + sig
        recovered = Account.recover_message(encode_defunct(text=msg), signature=sig_hex)
    except Exception:
        raise HTTPException(401, "bad signature") from None
    address = addr_h.lower()
    if recovered.lower() != address:
        raise HTTPException(401, "signature does not match address")
    if not nonces.use(address, nonce, ts, now):
        raise HTTPException(401, "nonce already used")
    return address
