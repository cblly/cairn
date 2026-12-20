"""Signed HTTP client for the coordinator API."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from eth_account import Account
from eth_account.messages import encode_defunct
from eth_account.signers.local import LocalAccount
from pydantic import BaseModel, TypeAdapter

from cairn.filelock import file_lock
from cairn.node.errors import CairnError, CoordinatorError, NoReceipt, SecurityViolation
from cairn.protocol import (
    Ack,
    Complaint,
    InfoResponse,
    JobView,
    KeyAdvert,
    NodeView,
    PayoutClaim,
    Receipt,
    RegisterNodeRequest,
    RoundView,
    SharesRequest,
    Task,
    TransferKey,
    TransferManifest,
    TransferView,
    UnmaskReveal,
    WitnessSignature,
    WitnessWork,
    auth_message_for_digest,
)
from cairn.receipts import valid_receipt

MAX_JSON_BYTES = 8 * 1024 * 1024


def json_bytes(m: BaseModel) -> bytes:
    return json.dumps(m.model_dump(mode="json"), separators=(",", ":")).encode()


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class CoordinatorClient:
    """Talks to one coordinator. Requests are signed with `audience` = the PINNED coordinator
    address, so a different server cannot replay them. The audience is fixed at construction;
    the caller verifies /v1/info against its pin."""

    def __init__(
        self,
        base_url: str,
        account: LocalAccount | None = None,
        *,
        audience: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.account = account
        self.audience = audience.lower() if audience else None
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> CoordinatorClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------ plumbing

    def _headers(self, method: str, path_q: str, body: bytes, digest: str | None = None) -> dict[str, str]:
        if self.account is None or self.audience is None:
            raise CairnError("signing requires an account and a pinned coordinator address")
        ts = str(int(time.time()))
        nonce = secrets.token_hex(16)
        digest = digest or hashlib.sha256(body).hexdigest()
        msg = auth_message_for_digest(self.audience, method, path_q, ts, nonce, digest)
        sig = Account.sign_message(encode_defunct(text=msg), self.account.key).signature.hex()
        return {
            "X-Cairn-Address": self.account.address.lower(),
            "X-Cairn-Timestamp": ts,
            "X-Cairn-Nonce": nonce,
            "X-Cairn-Signature": sig if sig.startswith("0x") else "0x" + sig,
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: bytes = b"",
        content_type: str | None = None,
        signed: bool = False,
        max_bytes: int = MAX_JSON_BYTES,
    ) -> tuple[bytes, httpx.Headers]:
        path_q = path + ("?" + urlencode(params) if params else "")
        headers = self._headers(method, path_q, body) if signed else {}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            with self._http.stream(
                method, self.base_url + path_q, content=body or None, headers=headers
            ) as resp:
                declared = resp.headers.get("content-length")
                if declared is not None and declared.isdigit() and int(declared) > max_bytes:
                    raise SecurityViolation(f"{path}: response of {declared} bytes exceeds limit {max_bytes}")
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise SecurityViolation(f"{path}: response exceeds limit {max_bytes} bytes")
                    chunks.append(chunk)
                data = b"".join(chunks)
                hdrs = resp.headers
                status = resp.status_code
        except httpx.HTTPError as e:
            raise CairnError(f"cannot reach coordinator at {self.base_url}: {e.__class__.__name__}: {e}") from e
        if status >= 400:
            detail = data[:500].decode("utf-8", "replace")
            try:
                detail = str(json.loads(data).get("detail", detail))
            except (ValueError, AttributeError):
                pass
            raise CoordinatorError(status, detail)
        return data, hdrs

    def _json(self, method: str, path: str, model: type[BaseModel] | Any, *, payload: BaseModel | None = None,
              params: dict[str, Any] | None = None, signed: bool = False) -> Any:
        body = b""
        ctype = None
        if payload is not None:
            body = json_bytes(payload)
            ctype = "application/json"
        data, _ = self._request(method, path, params=params, body=body, content_type=ctype, signed=signed)
        try:
            return TypeAdapter(model).validate_json(data)
        except ValueError as e:
            raise SecurityViolation(f"{path}: malformed response: {e}") from e

    # ------------------------------------------------------------ endpoints

    def info(self) -> InfoResponse:
        return self._json("GET", "/v1/info", InfoResponse)

    def job(self, job_id: int) -> JobView:
        return self._json("GET", f"/v1/jobs/{job_id}", JobView)

    def jobs(self) -> list[JobView]:
        return self._json("GET", "/v1/jobs", list[JobView])

    def rounds(self, job_id: int) -> list[RoundView]:
        return self._json("GET", f"/v1/jobs/{job_id}/rounds", list[RoundView])

    def node(self, address: str) -> NodeView:
        return self._json("GET", f"/v1/nodes/{address.lower()}", NodeView)

    def pledge(self, address: str) -> str:
        try:
            data, _ = self._request("GET", f"/v1/nodes/{address.lower()}/pledge")
            return str(json.loads(data)["pledge"])
        except CoordinatorError as e:
            if e.status == 404:
                return ""
            raise
        except (ValueError, KeyError, TypeError) as e:
            raise SecurityViolation("malformed pledge") from e

    def register(self, req: RegisterNodeRequest) -> NodeView:
        return self._json("POST", "/v1/nodes/register", NodeView, payload=req, signed=True)

    def join(self, job_id: int) -> Ack:
        return self._json("POST", f"/v1/jobs/{job_id}/join", Ack, signed=True)

    def next_task(self, job_id: int) -> Task:
        return self._json("GET", "/v1/tasks/next", Task, params={"job_id": job_id}, signed=True)

    def post_keys(self, round_id: str, advert: KeyAdvert) -> Any:
        return self._json("POST", f"/v1/rounds/{round_id}/keys", Ack, payload=advert, signed=True)

    def post_shares(self, round_id: str, req: SharesRequest) -> Any:
        return self._json("POST", f"/v1/rounds/{round_id}/shares", Ack, payload=req, signed=True)

    def post_unmask(self, round_id: str, req: UnmaskReveal) -> Receipt:
        return self._deliver("unmask", f"/v1/rounds/{round_id}/unmask", json_bytes(req))

    def _deliver(self, kind: str, path: str, body: bytes, params: dict[str, Any] | None = None) -> Receipt:
        """Upload something that decides pay, and insist on a valid receipt for it."""
        assert self.account is not None and self.audience is not None
        ctype = "application/json" if kind == "unmask" else "application/octet-stream"
        data, _ = self._request("POST", path, params=params, body=body, content_type=ctype, signed=True)
        try:
            ack = Ack.model_validate_json(data)
        except ValueError as e:
            raise SecurityViolation(f"{path}: malformed response: {e}") from e
        r = Receipt(kind=kind, digest=hashlib.sha256(body).hexdigest(), signature=ack.receipt)  # type: ignore[arg-type]
        if not valid_receipt(self.audience, path.split("/")[3], self.account.address, r):
            raise NoReceipt("the coordinator took our work without a valid receipt; not working for it any further")
        return r

    def post_checkpoints(self, round_id: str, raw: bytes) -> Ack:
        data, _ = self._request("POST", f"/v1/rounds/{round_id}/checkpoints", body=raw,
                                content_type="application/octet-stream", signed=True)
        return Ack.model_validate_json(data)

    def complain(self, job_id: int, c: Complaint) -> Ack:
        return self._json("POST", f"/v1/jobs/{job_id}/complaints", Ack, payload=c, signed=True)

    def corrections(self, job_id: int) -> list[Complaint]:
        return self._json("GET", f"/v1/jobs/{job_id}/corrections", list[Complaint])

    def post_masked(self, round_id: str, raw: bytes) -> Receipt:
        return self._deliver("masked", f"/v1/rounds/{round_id}/masked", raw)

    def post_compute(self, round_id: str, raw: bytes, *, shard: int, seed: int, version: int, chain: list[str]) -> Receipt:
        # the assignment and checkpoint hashes are part of the signed URL, so neither side can change them later
        return self._deliver("compute", f"/v1/rounds/{round_id}/compute", raw,
                             {"shard": shard, "seed": seed, "version": version, "chain": "".join(chain)})

    def model_bytes(self, job_id: int, max_bytes: int, version: int | None = None) -> tuple[bytes, int]:
        params = {"version": version} if version is not None else None
        data, hdrs = self._request("GET", f"/v1/jobs/{job_id}/model", params=params, max_bytes=max_bytes)
        try:
            ver = int(hdrs.get("x-model-version", ""))
        except ValueError as e:
            raise SecurityViolation("model response lacks a valid X-Model-Version header") from e
        return data, ver

    def shard_bytes(self, job_id: int, index: int, max_bytes: int) -> bytes:
        data, _ = self._request("GET", f"/v1/jobs/{job_id}/shards/{index}", signed=True, max_bytes=max_bytes)
        return data

    def put_validation(self, job_id: int, raw: bytes) -> Any:
        data, _ = self._request("PUT", f"/v1/jobs/{job_id}/validation", body=raw,
                                content_type="application/octet-stream", signed=True, max_bytes=MAX_JSON_BYTES)
        return data

    def put_shard(self, job_id: int, index: int, raw: bytes) -> Any:
        data, _ = self._request("PUT", f"/v1/jobs/{job_id}/shards/{index}", body=raw,
                                content_type="application/octet-stream", signed=True)
        return data

    def put_base(self, job_id: int, path: str | Path) -> None:
        self._upload(f"/v1/jobs/{job_id}/base", path, file_sha256(path))

    def _upload(self, path_q: str, path: str | Path, digest: str) -> None:
        """Stream a large file; hashed first because the hash is what gets signed."""
        headers = self._headers("PUT", path_q, b"", digest)
        headers["Content-Length"] = str(os.path.getsize(path))
        headers["Content-Type"] = "application/octet-stream"
        try:
            with open(path, "rb") as fh:
                r = self._http.put(self.base_url + path_q, headers=headers, timeout=None,
                                   content=iter(lambda: fh.read(1 << 20), b""))
        except httpx.HTTPError as e:
            raise CairnError(f"upload failed: {e.__class__.__name__}: {e}") from e
        if r.status_code >= 400:
            raise CoordinatorError(r.status_code, r.text[:500])

    def fetch_base(self, job_id: int, sha256: str, size: int, cache: str | Path) -> Path:
        """Frozen base weights as a local file, downloaded once and checked against the job's hash."""
        path = Path(cache) / f"{sha256}.f32"
        with file_lock(path, timeout=3600):  # nodes on one computer share the download
            return self._fetch_base(job_id, sha256, size, path)

    def _fetch_base(self, job_id: int, sha256: str, size: int, path: Path) -> Path:
        if path.exists() and path.stat().st_size == size and file_sha256(path) == sha256:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._download(f"/v1/jobs/{job_id}/base", path, size, sha256, "base model")
        return path

    def _download(self, path_q: str, path: Path, size: int, sha256: str, what: str) -> None:
        """Stream to disk. The file appears only if its size and hash are right."""
        tmp = path.with_name(f"{sha256}.{secrets.token_hex(6)}.part")
        digest, got = hashlib.sha256(), 0
        try:
            with self._http.stream("GET", self.base_url + path_q, headers=self._headers("GET", path_q, b"")) as r:
                if r.status_code >= 400:
                    r.read()
                    raise CoordinatorError(r.status_code, r.text[:500])
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        got += len(chunk)
                        if got > size:
                            raise SecurityViolation(f"{what} is larger than announced")
                        digest.update(chunk)
                        fh.write(chunk)
            if got != size or digest.hexdigest() != sha256:
                raise SecurityViolation(f"{what} does not match its hash")
            os.replace(tmp, path)
        except httpx.HTTPError as e:
            raise CairnError(f"download failed: {e.__class__.__name__}: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------ encrypted files

    def put_transfer_key(self, key: TransferKey) -> Ack:
        return self._json("PUT", "/v1/transfer-key", Ack, payload=key, signed=True)

    def transfer_key(self, address: str) -> TransferKey:
        return self._json("GET", f"/v1/transfer-key/{address.lower()}", TransferKey)

    def send_file(self, manifest: TransferManifest, sealed: str | Path) -> str:
        view = self._json("POST", "/v1/transfers", TransferView, payload=manifest, signed=True)
        self._upload(f"/v1/transfers/{view.id}/data", sealed, manifest.sha256)
        return view.id

    def transfers(self, box: str = "in") -> list[TransferView]:
        return self._json("GET", "/v1/transfers", list[TransferView], params={"box": box}, signed=True)

    def fetch_transfer(self, view: TransferView, dst: str | Path) -> None:
        m = view.manifest
        self._download(f"/v1/transfers/{view.id}/data", Path(dst), m.size, m.sha256, "transfer")

    def delete_transfer(self, transfer_id: str) -> Ack:
        return self._json("DELETE", f"/v1/transfers/{transfer_id}", Ack, signed=True)

    # ------------------------------------------------------------ witnesses

    def history(self, job_id: int, after: int = 0) -> list[RoundView]:
        return self._json("GET", f"/v1/jobs/{job_id}/history", list[RoundView], params={"after": after})

    def witness_work(self) -> WitnessWork:
        return self._json("GET", "/v1/witness/work", WitnessWork, signed=True)

    def witness_sign(self, sig: WitnessSignature) -> Ack:
        return self._json("POST", "/v1/witness/signatures", Ack, payload=sig, signed=True)

    def witness_file(self, path: str, max_bytes: int) -> bytes:
        return self._request("GET", f"/v1/witness/{path}", signed=True, max_bytes=max_bytes)[0]

    def create_job(self, req: BaseModel) -> JobView:
        return self._json("POST", "/v1/jobs", JobView, payload=req, signed=True)

    def payouts(self, address: str) -> list[PayoutClaim]:
        return self._json("GET", f"/v1/payouts/{address.lower()}", list[PayoutClaim])
