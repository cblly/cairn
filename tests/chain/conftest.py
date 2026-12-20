"""Fixtures for chain tests. The e2e ones start their own Hardhat node on a free port and stop
exactly the process tree they started."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from web3 import Web3

from cairn.chain.web3_client import HARDHAT_ACCOUNTS, Deployment, Wallet, Web3Chain

REPO = Path(__file__).resolve().parents[2]
CONTRACTS = REPO / "contracts"

# Short delays so tests run in seconds. Mirrors what scripts/deploy.ts accepts.
E2E_ENV = {
    "CAIRN_FEE_BPS": "200",
    "CAIRN_MIN_STAKE": "1000",
    "CAIRN_CHALLENGE_PERIOD": "3",
    "CAIRN_ARBITER_TIMEOUT": "6",
    "CAIRN_CLOSE_DELAY": "6",
    "CAIRN_UNBONDING_PERIOD": "10",
    "CAIRN_SLASH_DELAY": "3",
    "CAIRN_WITNESS_THRESHOLD": "0",  # the contracts behind the gate; the gate itself is covered in tests/e2e
}
E18 = 10**18


def _npx() -> str:
    exe = shutil.which("npx")
    if exe is None:
        pytest.skip("npx (Node.js) is not installed; Hardhat e2e tests need it")
    return exe


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_tree(proc: subprocess.Popen) -> None:
    """Stops `proc` and everything it spawned, nothing else."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            timeout=30,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


class HardhatNode:
    """A Hardhat node this process started."""

    def __init__(self, extra_env: dict[str, str] | None = None) -> None:
        if not (CONTRACTS / "node_modules").is_dir():
            pytest.fail("contracts/node_modules is missing: run `npm install` in contracts/ first")
        self.npx = _npx()
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.env = {**os.environ, "CAIRN_RPC_URL": self.url, **(extra_env or {})}
        self._log = tempfile.NamedTemporaryFile("w+", suffix=".hardhat.log", delete=False)
        popen_kw: dict = {}
        if sys.platform == "win32":
            popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kw["start_new_session"] = True
        self.proc = subprocess.Popen(
            [self.npx, "hardhat", "node", "--hostname", "127.0.0.1", "--port", str(self.port)],
            cwd=CONTRACTS,
            env=self.env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            **popen_kw,
        )
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise

    def _wait_ready(self, timeout: float = 90.0) -> None:
        w3 = Web3(Web3.HTTPProvider(self.url, request_kwargs={"timeout": 2}))
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"hardhat node exited early:\n{self.log()}")
            try:
                w3.eth.chain_id  # noqa: B018
                return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError(f"hardhat node not ready after {timeout}s:\n{self.log()}")

    def log(self) -> str:
        self._log.flush()
        return Path(self._log.name).read_text(errors="replace")[-4000:]

    def run_script(
        self, script: str, extra_env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.npx, "hardhat", "run", script, "--network", "localhost"],
            cwd=CONTRACTS,
            env={**self.env, **(extra_env or {})},
            capture_output=True,
            text=True,
            timeout=300,
        )

    def stop(self) -> None:
        kill_tree(self.proc)
        try:
            self._log.close()
            os.unlink(self._log.name)
        except OSError:
            pass


def ensure_compiled() -> None:
    if not (CONTRACTS / "node_modules").is_dir():
        pytest.fail("contracts/node_modules is missing: run `npm install` in contracts/ first")
    r = subprocess.run(
        [_npx(), "hardhat", "compile"], cwd=CONTRACTS, capture_output=True, text=True, timeout=600
    )
    if r.returncode != 0:
        pytest.fail(f"hardhat compile failed:\n{r.stdout}\n{r.stderr}")


@dataclass
class E2E:
    node: HardhatNode
    deployment_path: Path
    deployment: Deployment

    def rpc(self, method: str, params: list | None = None):
        w3 = Web3(Web3.HTTPProvider(self.node.url))
        resp = w3.provider.make_request(method, params or [])
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp["result"]

    def coordinator(self) -> Web3Chain:
        return Web3Chain.from_deployment(self.deployment_path, HARDHAT_ACCOUNTS[1].key.hex())

    def wallet(self, index: int) -> Wallet:
        """Hardhat account `index`: 0 admin/arbiter/guardian, 1 coordinator, 2 sponsor, 3+ nodes."""
        return Wallet.from_deployment(self.deployment_path, HARDHAT_ACCOUNTS[index].key.hex())

    def advance(self, seconds: int) -> None:
        self.rpc("evm_increaseTime", [seconds])
        self.rpc("evm_mine")


@pytest.fixture(scope="session")
def _e2e_session():
    ensure_compiled()
    node = HardhatNode()
    out = Path(tempfile.mkdtemp(prefix="cairn-e2e-")) / "local.json"
    try:
        r = node.run_script("scripts/deploy.ts", {**E2E_ENV, "CAIRN_DEPLOYMENT_OUT": str(out)})
        if r.returncode != 0:
            pytest.fail(f"deploy failed:\n{r.stdout}\n{r.stderr}\n{node.log()}")
        yield E2E(node, out, Deployment.load(out))
    finally:
        node.stop()
        shutil.rmtree(out.parent, ignore_errors=True)


@pytest.fixture()
def e2e(_e2e_session: E2E):
    """The shared node, rolled back to a clean deployment after every test."""
    snap = _e2e_session.rpc("evm_snapshot")
    try:
        yield _e2e_session
    finally:
        _e2e_session.rpc("evm_revert", [snap])
