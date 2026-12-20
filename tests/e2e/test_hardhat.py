"""Full run against a real local Hardhat chain: deploy, stake, escrow, train, root, claim, balances."""

import hashlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from web3 import Web3

from cairn.chain.web3_client import Deployment, Wallet, Web3Chain, hardhat_account
from cairn.chain.errors import ChainRevert
from cairn.coordinator.app import create_app
from cairn.coordinator.settings import Settings
from cairn.ml import data as mldata
from cairn.node.agent import NodeAgent
from cairn.node.client import CoordinatorClient
from cairn.node.synthetic import make_blobs
from cairn.privacy.accountant import PrivacyLedger
from cairn.protocol import CreateJobRequest, DPConfig, JobMode, JobSpec, JobStatus, ModelSpec, TrainConfig
from cairn.witness import Witness

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "contracts"
TOKEN = 10**18
NPX = shutil.which("npx") or shutil.which("npx.cmd")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_tree(proc: subprocess.Popen) -> None:
    """Stop only the process we started (and its children)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        import signal

        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="module")
def chain_env(tmp_path_factory):
    if NPX is None or not (CONTRACTS / "node_modules").exists():
        pytest.skip("node/npx or contracts/node_modules missing")
    tmp = tmp_path_factory.mktemp("hardhat")
    port = free_port()
    rpc = f"http://127.0.0.1:{port}"
    env = {**os.environ, "CAIRN_RPC_URL": rpc}
    # a file, not a pipe: Hardhat logs every call and would block once an unread pipe filled up
    log_path = tmp / "node.log"
    log = open(log_path, "wb")
    kw = dict(cwd=CONTRACTS, env=env, stdout=log, stderr=subprocess.STDOUT)
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    node = subprocess.Popen([NPX, "hardhat", "node", "--port", str(port)], **kw)
    try:
        w3 = Web3(Web3.HTTPProvider(rpc))
        for _ in range(120):
            try:
                if w3.is_connected():
                    break
            except Exception:
                pass
            if node.poll() is not None:
                pytest.fail("hardhat node exited early: " + log_path.read_text(errors="replace"))
            time.sleep(0.5)
        else:
            pytest.fail("hardhat node did not start")
        dep = tmp / "local.json"
        denv = {**env, "CAIRN_DEPLOYMENT_OUT": str(dep), "CAIRN_CHALLENGE_PERIOD": "3",
                "CAIRN_ARBITER_TIMEOUT": "6", "CAIRN_CLOSE_DELAY": "60", "CAIRN_FALLBACK_DELAY": "20", "CAIRN_UNBONDING_PERIOD": "20",
                "CAIRN_SLASH_DELAY": "5", "CAIRN_MIN_STAKE": "1000", "CAIRN_FEE_BPS": "200"}
        r = subprocess.run([NPX, "hardhat", "run", "scripts/deploy.ts", "--network", "localhost"], cwd=CONTRACTS,
                           env=denv, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stdout + r.stderr
        yield dep, rpc
    finally:
        kill_tree(node)
        log.close()


@pytest.mark.parametrize("mode", ["compute", "private"])
def test_full_cycle_on_hardhat(chain_env, tmp_path, mode):
    dep_path, rpc = chain_env
    dep = Deployment.load(dep_path)
    coord_acct = hardhat_account(1)
    sponsor_acct = hardhat_account(2)
    n_nodes = 4
    node_accts = [hardhat_account(3 + i + (0 if mode == "compute" else 4)) for i in range(n_nodes)]
    assert dep.coordinator == coord_acct.address.lower()

    chain = Web3Chain(dep, coord_acct.key.hex())
    read_chain = Web3Chain(dep, None)
    app = create_app(chain, Settings(
        data_dir=tmp_path / "coord", phase_keys_s=20, phase_shares_s=20, phase_masked_s=120, phase_unmask_s=20,
        phase_compute_s=60, lobby_wait_s=1.0, join_ttl_s=15, lobby_poll_s=0.05, poll_retry_after_s=0.2,
        retry_backoff_base_s=0.2, retry_backoff_max_s=1.0, payout_interval_s=1.0, chain_poll_s=1.0,
        rate_limit_requests=1_000_000))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    sthread = threading.Thread(target=server.run, daemon=True)
    sthread.start()
    t0 = time.time()
    while not server.started:
        assert time.time() - t0 < 30
        time.sleep(0.05)

    agents, threads, stops, watchers = [], [], [], []
    try:
        # ---- nodes stake on chain
        wallets = [Wallet(dep, a.key.hex()) for a in node_accts]
        min_stake = read_chain.min_stake()
        for w in wallets:
            w.stake(min_stake)
            assert read_chain.is_active_node(w.address)
        before = [w.balance() for w in wallets]

        # ---- sponsor creates the job in escrow
        feat, cls, rounds = 8, 3, 3
        model = ModelSpec(arch="logreg", input_shape=[feat], num_classes=cls)
        val = mldata.to_npz_bytes(make_blobs(800, features=feat, classes=cls, sample_seed=9999))
        reward = 100 * TOKEN
        shards = [mldata.to_npz_bytes(make_blobs(500, features=feat, classes=cls, sample_seed=i + 1))
                  for i in range(n_nodes)]
        if mode == "compute":
            extra = dict(mode=JobMode.COMPUTE, train=TrainConfig(learning_rate=0.5, local_steps=20, batch_size=32),
                         audit_rate=0.25, shard_sha256s=[hashlib.sha256(b).hexdigest() for b in shards])
        else:
            extra = dict(mode=JobMode.PRIVATE, group_size=4,
                         train=TrainConfig(learning_rate=1.0, local_steps=15, batch_size=1, sample_rate=0.1),
                         dp=DPConfig(noise_multiplier=0.8, clip_norm=1.0, delta=1e-5))
        spec = JobSpec(name="e2e", model=model, rounds=rounds, reward_per_round=reward, min_nodes=n_nodes,
                       max_nodes=n_nodes, validation_sha256=hashlib.sha256(val).hexdigest(),
                       max_val_loss_increase=0.3, **extra)
        sponsor = Wallet(dep, sponsor_acct.key.hex())
        sponsor_before = sponsor.balance()
        treasury_w = Wallet(dep, hardhat_account(0).key.hex())
        treasury_before = treasury_w.balance()
        with pytest.raises(ChainRevert) as e:  # the coordinator's key alone moves nothing
            chain._link.send(chain._link.registry.functions.proposeSlash(Web3.to_checksum_address(wallets[0].address), 1, b"\1" * 32))
        assert e.value.error == "AccessControlUnauthorizedAccount"
        job_id = sponsor.create_job(spec.spec_hash(), reward, rounds, dep.job_authority)
        budget = reward * rounds
        deposit = budget * 200 // 10_000
        assert sponsor_before - sponsor.balance() == budget + deposit

        sc = CoordinatorClient(url, sponsor_acct, audience=dep.coordinator)
        sc.create_job(CreateJobRequest(onchain_job_id=job_id, spec=spec))
        sc.put_validation(job_id, val)
        if mode == "compute":
            for i, raw in enumerate(shards):
                sc.put_shard(job_id, i, raw)

        # ---- nodes train
        for i, acct in enumerate(node_accts):
            ds = led = None
            if mode == "private":
                ds = make_blobs(500, features=feat, classes=cls, sample_seed=i + 1)
                led = PrivacyLedger(tmp_path / f"led{i}.json", max_epsilon=30, delta=1e-5)
            ag = NodeAgent(url, acct, job_id, ds, led, expected_coordinator=dep.coordinator, chain=read_chain,
                           join_interval=2.0)
            ev = threading.Event()
            th = threading.Thread(target=lambda a=ag, e=ev: a.run(e), daemon=True)
            agents.append(ag), stops.append(ev), threads.append(th)
            th.start()
        assert chain.witness_threshold() == 2 and len(chain.witnesses()) == 3
        for i in (0, 1):  # two of the three are enough
            w = Witness(url, hardhat_account(15 + i), read_chain, dep.coordinator, tmp_path / f"w{i}.json")
            ev = threading.Event()
            watchers.append(w), stops.append(ev)
            threads.append(threading.Thread(target=w.run, args=(ev, 1.0), daemon=True))
            threads[-1].start()
        deadline = time.time() + 400
        while sc.job(job_id).status is not JobStatus.COMPLETED:
            assert time.time() < deadline, "job did not complete"
            assert any(t.is_alive() for t in threads)
            time.sleep(1)
        job = sc.job(job_id)
        assert job.latest_val_accuracy and job.latest_val_accuracy > 0.8

        # ---- root proposed, challenge period passes, coordinator finalises
        end = time.time() + 120
        while True:
            onchain = read_chain.get_job(job_id)
            # private pay arrives in steps: the base at once, the held part when the job ends
            if onchain.final_total >= sc.job(job_id).paid_total > 0 and read_chain.pending_root(job_id) is None:
                break
            assert not any(w.refused for w in watchers), [w.refused for w in watchers]
            chain.advance_time(4)
            assert time.time() < end, "root was never finalised"
            time.sleep(1.5)
        final_total = onchain.final_total
        # every slot was filled; in private mode this job is too small for anyone to look lazy
        assert final_total == rounds * reward

        # ---- everyone claims; balances to the wei
        claimed_sum = 0
        for w, b in zip(wallets, before):
            claims = sc.payouts(w.address)
            assert len(claims) == 1
            c = claims[0]
            assert c.cumulative_amount == c.allocated > 0
            w.claim(job_id, w.address, c.cumulative_amount, list(c.proof))
            assert w.balance() - b == c.cumulative_amount
            assert w.claimed(job_id) == c.cumulative_amount
            claimed_sum += c.cumulative_amount
        assert claimed_sum == final_total
        fee = final_total * 200 // 10_000
        treasury_after = treasury_w.balance()
        escrow = int(treasury_w._link.call(treasury_w._link.token.functions.balanceOf(
            Web3.to_checksum_address(dep.job_escrow))))
        assert treasury_after - treasury_before == fee
        assert escrow == budget + deposit - claimed_sum - fee  # nothing created or lost
        if mode == "private":
            assert all(0 < a.ledger.spent("node") < 30 for a in agents)
    finally:
        for e in stops:
            e.set()
        for t in threads:
            t.join(30)
        server.should_exit = True
        sthread.join(15)


def test_gate_fallback_and_complaints_on_hardhat(chain_env):
    dep = Deployment.load(chain_env[0])
    operator, witness = (Web3Chain(dep, hardhat_account(i).key.hex()) for i in (1, 15))
    sponsor = Wallet(dep, hardhat_account(2).key.hex())
    job = sponsor.create_job("0x" + "11" * 32, TOKEN, 2, dep.job_authority)
    root = "0x" + "22" * 32
    assert operator.fallback_delay() == 20 and operator.queued_root(job) is None
    operator.queue_root(job, root, TOKEN, 1)
    q = witness.queued_root(job)
    assert (q.root, q.cumulative_total, q.rounds_completed, q.objected) == (root, TOKEN, 1, False)
    with pytest.raises(ChainRevert) as e:
        operator.release_root(job)
    assert e.value.error == "NotReleasable"
    witness.object_root(job, root)
    operator.advance_time(21)
    with pytest.raises(ChainRevert) as e:
        operator.release_root(job)
    assert e.value.error == "RootHasObjection" and witness.queued_root(job).objected
    second = "0x" + "33" * 32
    operator.queue_root(job, second, TOKEN, 1)
    operator.advance_time(21)
    operator.release_root(job)
    assert operator.pending_root(job).root == second

    node = Web3Chain(dep, hardhat_account(9).key.hex())
    node.complain(job, b"proof")
    assert [(c.node, c.data) for c in operator.complaints(job)] == [(hardhat_account(9).address.lower(), b"proof")]
    assert operator.complaints(job + 1) == []
