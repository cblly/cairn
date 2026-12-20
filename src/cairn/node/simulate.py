"""`cairn simulate`: a whole network in one process, no blockchain.

Starts an InMemoryChain, a real coordinator on a localhost port (real HTTP), a sponsor and N nodes
with synthetic data, optionally one node that drops out and one that cheats, and reports accuracy
per round, epsilon spent and who earned what.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import uvicorn
from eth_account import Account

from cairn.chain.memory import InMemoryChain
from cairn.ml import data as mldata
from cairn.ml.models import init_params
from cairn.ml.training import evaluate, segment_bounds
from cairn.witness import Witness
from cairn.node.agent import NODE_LEDGER_KEY, NodeAgent, limit_threads
from cairn.node.client import CoordinatorClient
from cairn.node.errors import CairnError
from cairn.node.synthetic import make_blobs
from cairn.privacy.accountant import PrivacyLedger
from cairn.protocol import (
    CreateJobRequest, DPConfig, JobMode, JobSpec, JobStatus, ModelSpec, RoundPhase, TrainConfig,
)

TOKEN = 10**18


@dataclass
class NodeReport:
    address: str
    role: str  # honest | dropout | cheater
    rounds_trained: int
    epsilon: float | None
    earned: int
    claimed_on_chain: int = 0


@dataclass
class SimReport:
    mode: str
    accuracies: list[tuple[int, float, float]] = field(default_factory=list)  # (round, accuracy, loss)
    initial_accuracy: float = 0.0
    final_accuracy: float = 0.0
    nodes: list[NodeReport] = field(default_factory=list)
    status: str = ""
    failed_rounds: int = 0
    reward_per_round: int = 0
    witness_signatures: int = 0
    witness_refusals: list[str] = field(default_factory=list)
    slashes: int = 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fmt(wei: int) -> str:
    return f"{wei / TOKEN:,.2f}"


def _agent_class(role: str, drop_on: int = 2):
    if role in ("honest", "donor"):
        return NodeAgent

    if role == "dropout":

        class Dropout(NodeAgent):
            """Takes part in key exchange and share distribution, then vanishes once."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self._count = 0

            def _vanish(self, task) -> bool:
                self._count += 1
                if self._count == drop_on:
                    self._note(f"round {task.round_id}: (simulated) going offline")
                    return True
                return False

            def _do_masked(self, task):
                if not self._vanish(task):
                    super()._do_masked(task)

            def _do_compute(self, task):
                if not self._vanish(task):
                    super()._do_compute(task)

        return Dropout

    class Cheater(NodeAgent):
        """Submits garbage instead of honest training."""

        def _private_delta(self, spec, params):
            return -25.0 * super()._private_delta(spec, params)  # scaled gradient ascent

        def _compute_delta(self, spec, params, shard, seed, keep):
            rng = np.random.default_rng(seed + 99)
            made_up = (rng.normal(size=params.shape) * 0.5).astype(np.float32)
            for _ in segment_bounds(spec.train.local_steps):
                keep(made_up)
            return made_up

    return Cheater


def run_simulation(
    mode: str = "private",
    nodes: int = 6,
    rounds: int = 5,
    *,
    dropout: bool = False,
    cheater: bool = False,
    threads: int | None = 1,
    seed: int = 0,
    donors: int = 0,
    say: Callable[[str], None] = print,
    timeout_s: float = 600.0,
    workdir: str | Path | None = None,
) -> SimReport:
    if mode not in ("private", "compute"):
        raise CairnError("--mode must be private or compute")
    if nodes < 3:
        raise CairnError("need at least 3 nodes")
    if rounds < 1:
        raise CairnError("need at least 1 round")
    if nodes - int(dropout) - int(cheater) < 1:
        raise CairnError("too few nodes for the requested dropout/cheater")
    private = mode == "private"
    if private and donors:
        raise CairnError("private jobs cannot take donated compute; use --mode compute")
    if private and (dropout or cheater) and nodes < 6:
        say("note: with fewer than 6 nodes there is a single group, so a dropout or cheater sinks whole rounds")
    limit_threads(threads)
    logging.getLogger("uvicorn").setLevel(logging.WARNING)

    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="cairn-sim-"))
    tmp.mkdir(parents=True, exist_ok=True)
    witnesses = [Account.create() for _ in range(3)]
    chain = InMemoryChain(min_stake=1000 * TOKEN, challenge_period=2, arbiter_timeout=4, close_delay=5,
                          unbonding_period=20, slash_delay=5,
                          witnesses=[w.address for w in witnesses], witness_threshold=2)
    coordinator = chain.coordinator_address

    features, classes, per_node = 8, 3, 600
    model = ModelSpec(arch="logreg", input_shape=[features], num_classes=classes)
    validation = make_blobs(1000, features=features, classes=classes, world_seed=seed, sample_seed=10_000)
    val_bytes = mldata.to_npz_bytes(validation)
    reward_per_round = 100 * TOKEN
    group_size = 4 if nodes >= 8 else 3 if nodes >= 6 else nodes
    shard_bytes: list[bytes] = []
    if private:
        extra = dict(
            mode=JobMode.PRIVATE,
            train=TrainConfig(learning_rate=1.0, local_steps=15, batch_size=1, sample_rate=0.05),
            dp=DPConfig(noise_multiplier=1.5, clip_norm=1.0, delta=1e-5),
            group_size=group_size,
        )
    else:
        shard_bytes = [
            mldata.to_npz_bytes(make_blobs(per_node, features=features, classes=classes,
                                           world_seed=seed, sample_seed=i + 1))
            for i in range(nodes + donors)
        ]
        extra = dict(
            mode=JobMode.COMPUTE,
            accepts_donations=donors > 0,
            train=TrainConfig(learning_rate=0.5, local_steps=20, batch_size=32),
            audit_rate=0.25,
            shard_sha256s=[hashlib.sha256(b).hexdigest() for b in shard_bytes],
        )
    spec = JobSpec(
        name=f"simulated {mode} job", model=model, rounds=rounds, reward_per_round=reward_per_round,
        # a slashed cheater loses its place, so compute jobs must be able to go on without it
        min_nodes=nodes if private else nodes - int(cheater), max_nodes=nodes + donors, validation_sha256=hashlib.sha256(val_bytes).hexdigest(),
        init_seed=seed, max_val_loss_increase=0.3, **extra,
    )

    from cairn.coordinator.app import create_app
    from cairn.coordinator.settings import Settings

    settings = Settings(
        data_dir=tmp / "coordinator", phase_keys_s=20, phase_shares_s=20, phase_masked_s=120,
        phase_unmask_s=20, phase_compute_s=60, lobby_wait_s=1.0, join_ttl_s=15, lobby_poll_s=0.05,
        poll_retry_after_s=0.2, retry_backoff_base_s=0.2, retry_backoff_max_s=1.0,
        payout_interval_s=1.0, chain_poll_s=1.0, rate_limit_requests=1_000_000,
    )
    app = create_app(chain, settings)
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    server_thread = threading.Thread(target=server.run, daemon=True, name="sim-coordinator")
    server_thread.start()
    t0 = time.time()
    while not server.started:
        if not server_thread.is_alive() or time.time() - t0 > 30:
            raise CairnError("the simulated coordinator did not start")
        time.sleep(0.05)

    witness_stop = threading.Event()
    watchers = [Witness(url, w, chain, coordinator, tmp / f"witness-{i}.json") for i, w in enumerate(witnesses)]
    watcher_threads = [threading.Thread(target=w.run, args=(witness_stop, 0.5), daemon=True, name=f"witness-{i}")
                       for i, w in enumerate(watchers)]
    for t in watcher_threads:
        t.start()

    agents: list[tuple[NodeAgent, threading.Thread, threading.Event, str]] = []
    report = SimReport(mode=mode, reward_per_round=reward_per_round)
    try:
        sponsor = Account.create()
        chain.fund(sponsor.address, 10_000 * TOKEN)
        job_id = chain.wallet(sponsor.address).create_job(spec.spec_hash(), reward_per_round, rounds, coordinator)
        sc = CoordinatorClient(url, sponsor, audience=coordinator)
        sc.create_job(CreateJobRequest(onchain_job_id=job_id, spec=spec))
        sc.put_validation(job_id, val_bytes)
        for i, raw in enumerate(shard_bytes):
            sc.put_shard(job_id, i, raw)
        say(f"job {job_id}: {mode} mode, {nodes} nodes, {rounds} rounds, "
            f"{_fmt(reward_per_round)} tokens per round in escrow")

        roles = ["cheater"] * int(cheater) + ["dropout"] * int(dropout)
        roles += ["honest"] * (nodes - len(roles)) + ["donor"] * donors
        for i, role in enumerate(roles):
            acct = Account.create()
            if role != "donor":
                chain.fund(acct.address, 2000 * TOKEN)
                chain.wallet(acct.address).stake(1000 * TOKEN)
            dataset = ledger = None
            if private:
                dataset = make_blobs(per_node, features=features, classes=classes, world_seed=seed,
                                     sample_seed=i + 1)
                ledger = PrivacyLedger(tmp / f"ledger-{i}.json", max_epsilon=30.0, delta=1e-5)
            ev = threading.Event()
            ag = _agent_class(role)(url, acct, job_id, dataset, ledger, expected_coordinator=coordinator,
                                    chain=chain, join_interval=2.0, donate=role == "donor")
            agents.append((ag, threading.Thread(target=_run_agent, args=(ag, ev), daemon=True,
                                                name=f"node-{i}"), ev, role))
        for _, th, _, _ in agents:
            th.start()

        init = evaluate(model, init_params(model, seed), validation)
        report.initial_accuracy = init.accuracy
        say(f"round 0 (untrained model): accuracy {init.accuracy:6.1%}  loss {init.loss:.3f}")
        shown: set[str] = set()
        deadline = time.time() + timeout_s
        while True:
            job = sc.job(job_id)  # before the rounds: a job seen as finished has all its rounds listed
            for r in sorted(sc.rounds(job_id), key=lambda r: r.started_at):
                if r.id in shown or r.phase not in (RoundPhase.DONE, RoundPhase.FAILED):
                    continue
                shown.add(r.id)
                if r.phase is RoundPhase.DONE:
                    acc = r.val_accuracy or 0.0
                    ok = sum(g.accepted for g in r.groups)
                    report.accuracies.append((len(report.accuracies) + 1, acc, r.val_loss or 0.0))
                    say(f"round {len(report.accuracies)}: accuracy {acc:6.1%}  loss {r.val_loss or 0:.3f}  "
                        f"groups accepted {ok}/{len(r.groups)}  participants {r.participants}")
                else:
                    report.failed_rounds += 1
                    reasons = "; ".join(sorted({g.reason for g in r.groups if g.reason})) or "phase failed"
                    say(f"          (a round failed and is retried: {reasons})")
            if job.status in (JobStatus.COMPLETED, JobStatus.CANCELLED):
                report.status = job.status.value
                break
            if time.time() > deadline:
                report.status = "timeout"
                break
            if not any(th.is_alive() for _, th, _, _ in agents):
                report.status = "nodes_stopped"
                break
            time.sleep(0.4)
        report.final_accuracy = sc.job(job_id).latest_val_accuracy or 0.0

        claimed: dict[str, int] = {}
        if report.status == "completed":
            end = time.time() + 40
            while time.time() < end:  # wait for the root to become final
                cl = [sc.payouts(ag.address) for ag, *_ in agents]
                if any(cl) and all(all(x.cumulative_amount >= x.allocated for x in c) for c in cl):
                    break
                time.sleep(0.5)
            for ag, *_ in agents:
                for c in sc.payouts(ag.address):
                    if c.cumulative_amount > c.claimed:
                        chain.wallet(ag.address).claim(c.job_id, c.account, c.cumulative_amount, list(c.proof))
                claimed[ag.address] = chain.claimed(job_id, ag.address)
        for ag, _, _, role in agents:
            allocated = sum(c.allocated for c in sc.payouts(ag.address))
            eps = ag.ledger.spent(NODE_LEDGER_KEY) if (private and ag.ledger is not None) else None
            report.nodes.append(NodeReport(ag.address, role, ag.stats.rounds_trained, eps, allocated,
                                           claimed.get(ag.address, 0)))
        sc.close()
    finally:
        for _, _, ev, _ in agents:
            ev.set()
        for _, th, _, _ in agents:
            th.join(timeout=30)
        witness_stop.set()
        for t in watcher_threads:
            t.join(timeout=30)
        report.witness_signatures = sum(len(w.signed) for w in watchers)
        report.witness_refusals = sorted({m for w in watchers for m in w.refused.values()})
        report.slashes = chain.slash_count()
        server.should_exit = True
        server_thread.join(timeout=15)
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    return report


def _run_agent(agent: NodeAgent, stop: threading.Event) -> None:
    try:
        agent.run(stop)
    except Exception as e:  # noqa: BLE001 - reported, never silently lost
        agent.stats.events.append(f"stopped by error: {e}")
        logging.getLogger("cairn.node").warning("node %s stopped: %s", agent.address[:10], e)


def print_report(rep: SimReport, say: Callable[[str], None] = print) -> None:
    say("")
    say(f"result: job {rep.status}; accuracy {rep.initial_accuracy:.1%} -> {rep.final_accuracy:.1%}"
        f" over {len(rep.accuracies)} successful rounds ({rep.failed_rounds} failed and retried)")
    say("")
    private = rep.mode == "private"
    head = f"{'node':<14}{'role':<9}{'rounds':>7}" + (f"{'epsilon':>9}" if private else "")
    say(head + f"{'earned':>12}{'claimed':>12}")
    for n in rep.nodes:
        row = f"{n.address[:12]:<14}{n.role:<9}{n.rounds_trained:>7}"
        if private:
            row += f"{n.epsilon:>9.2f}" if n.epsilon is not None else f"{'-':>9}"
        say(row + f"{_fmt(n.earned):>12}{_fmt(n.claimed_on_chain):>12}")
    say(f"\nwitnesses: {rep.witness_signatures} signatures given, {len(rep.witness_refusals)} claims refused; "
        f"{rep.slashes} slash proposed")
    for why in rep.witness_refusals:
        say(f"  refused: {why}")
    total = sum(n.earned for n in rep.nodes)
    say(f"\ntotal allocated to nodes: {_fmt(total)} tokens (pool per round "
        f"{_fmt(rep.reward_per_round)}; unearned pay stays with the sponsor)")
