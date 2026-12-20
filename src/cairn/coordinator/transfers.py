"""Relay for encrypted files between nodes. It stores ciphertext it cannot read, for a few days."""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import time
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

from cairn.protocol import Ack, TransferKey, TransferManifest, TransferView
from cairn.transfer import key_id, transfer_id, verify_key, verify_manifest

from .runtime import Runtime

UPLOAD_WINDOW_S = 3600.0


def add_transfer_routes(
    app: FastAPI,
    rt: Runtime,
    *,
    signed: Callable,
    registered: Callable,
    parse: Callable,
    verify: Callable[[Request, str], str],
    throttle: Callable,
    address_of: Callable,
) -> None:
    st = rt.settings
    folder = rt.data_dir / "transfers"
    folder.mkdir(parents=True, exist_ok=True)

    def remove(tid: str) -> None:
        rt.store.run("DELETE FROM transfers WHERE id=?", (tid,))
        (folder / tid).unlink(missing_ok=True)

    def purge() -> None:
        now = time.time()
        unfinished = now + st.transfer_ttl_s - UPLOAD_WINDOW_S
        for r in rt.store.all("SELECT id FROM transfers WHERE expires<? OR (ready=0 AND expires<?)", (now, unfinished)):
            remove(r["id"])

    def row_for(tid: str) -> Any:
        row = rt.store.one("SELECT * FROM transfers WHERE id=?", (tid,))
        if row is None or row["expires"] < time.time():
            raise HTTPException(404, "no such transfer")
        return row

    def stored_key(address: str) -> TransferKey:
        row = rt.store.one("SELECT key FROM transfer_keys WHERE address=?", (address,))
        if row is None:
            raise HTTPException(404, "that node has not set up encrypted transfers")
        return TransferKey.model_validate_json(row["key"])

    @app.put("/v1/transfer-key", response_model=Ack)
    async def put_key(request: Request) -> Ack:
        address, body = await signed(request)
        registered(address)
        key = parse(TransferKey, body)
        if key.address != address or not verify_key(key) or key.created_at > time.time() + 300:
            raise HTTPException(400, "transfer key is not validly signed by this wallet")
        with rt.store.tx() as c:
            old = c.execute("SELECT created_at FROM transfer_keys WHERE address=?", (address,)).fetchone()
            if old and old["created_at"] > key.created_at:
                raise HTTPException(409, "a newer transfer key is already published")
            c.execute(
                "INSERT OR REPLACE INTO transfer_keys(address, created_at, key) VALUES(?,?,?)",
                (address, key.created_at, key.model_dump_json()),
            )
        return Ack()

    @app.get("/v1/transfer-key/{address}", response_model=TransferKey)
    async def get_key(address: str) -> TransferKey:
        return stored_key(address_of(address))

    @app.post("/v1/transfers", response_model=TransferView)
    async def create(request: Request) -> TransferView:
        address, body = await signed(request)
        registered(address)
        m = parse(TransferManifest, body)
        if m.sender != address or not verify_manifest(m):
            raise HTTPException(400, "manifest is not signed by the sender")
        if abs(m.created_at - time.time()) > UPLOAD_WINDOW_S:
            raise HTTPException(400, "manifest is too old")
        if m.size > st.max_transfer_bytes:
            raise HTTPException(413, f"files may be at most {st.max_transfer_bytes} bytes")
        if m.key_id != key_id(stored_key(m.recipient).public_key):
            raise HTTPException(409, "the recipient has a newer transfer key; fetch it and encrypt again")
        purge()
        tid = transfer_id(m)
        with rt.store.tx() as c:
            mine = c.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(size),0) b FROM transfers WHERE sender=?", (address,)
            ).fetchone()
            theirs = c.execute("SELECT COUNT(*) n FROM transfers WHERE recipient=?", (m.recipient,)).fetchone()["n"]
            if c.execute("SELECT 1 FROM transfers WHERE id=?", (tid,)).fetchone():
                raise HTTPException(409, "already sent")
            if mine["n"] >= st.max_transfers_per_node or mine["b"] + m.size > st.max_transfer_bytes * 4:
                raise HTTPException(429, "too many of your transfers are still waiting to be collected")
            if theirs >= st.max_transfers_per_node * 5:
                raise HTTPException(429, "that node's inbox is full")
            c.execute(
                "INSERT INTO transfers(id, sender, recipient, size, manifest, ready, expires) VALUES(?,?,?,?,?,0,?)",
                (tid, address, m.recipient, m.size, m.model_dump_json(), time.time() + st.transfer_ttl_s),
            )
        return TransferView(id=tid, manifest=m, ready=False)

    @app.put("/v1/transfers/{tid}/data", response_model=Ack)
    async def upload(tid: str, request: Request) -> Ack:
        throttle(request)
        row = row_for(tid)
        if (request.headers.get("x-cairn-address") or "").lower() != row["sender"]:
            raise HTTPException(403, "only the sender may upload this")
        want = TransferManifest.model_validate_json(row["manifest"])
        tmp = folder / f"{row['id']}.{secrets.token_hex(6)}.part"
        digest, size = hashlib.sha256(), 0
        try:
            with open(tmp, "wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > want.size:
                        raise HTTPException(413, "more data than announced")
                    digest.update(chunk)
                    await asyncio.to_thread(fh.write, chunk)
            if verify(request, digest.hexdigest()) != row["sender"]:
                raise HTTPException(403, "only the sender may upload this")
            if size != want.size or digest.hexdigest() != want.sha256:
                raise HTTPException(400, "data does not match the manifest")
            if not row["ready"]:
                os.replace(tmp, folder / row["id"])
                rt.store.run("UPDATE transfers SET ready=1 WHERE id=?", (row["id"],))
        finally:
            tmp.unlink(missing_ok=True)
        return Ack()

    @app.get("/v1/transfers", response_model=list[TransferView])
    async def listing(request: Request, box: str = Query(default="in", pattern="^(in|out)$")) -> list[TransferView]:
        address, _ = await signed(request)
        purge()
        where = "recipient=? AND ready=1" if box == "in" else "sender=?"
        rows = rt.store.all(f"SELECT * FROM transfers WHERE {where} ORDER BY expires", (address,))
        return [
            TransferView(id=r["id"], manifest=TransferManifest.model_validate_json(r["manifest"]), ready=bool(r["ready"]))
            for r in rows
        ]

    @app.get("/v1/transfers/{tid}/data")
    async def download(tid: str, request: Request) -> FileResponse:
        address, _ = await signed(request)
        row = row_for(tid)
        if address != row["recipient"] or not row["ready"]:
            raise HTTPException(404, "no such transfer")
        return FileResponse(folder / row["id"], media_type="application/octet-stream")

    @app.delete("/v1/transfers/{tid}", response_model=Ack)
    async def delete(tid: str, request: Request) -> Ack:
        address, _ = await signed(request)
        row = row_for(tid)
        if address not in (row["sender"], row["recipient"]):
            raise HTTPException(404, "no such transfer")
        remove(row["id"])
        return Ack()
