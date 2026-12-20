"""Witnesses against a real coordinator over HTTP, honest and dishonest."""

import hashlib
import json
import shutil
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from eth_account import Account

from cairn.chain import merkle
from cairn.chain.memory import InMemoryChain
from cairn.coordinator.app import create_app
from cairn.coordinator.settings import Settings
from cairn.ml import data as mldata
from cairn.ml.models import init_params
from cairn.node.client import CoordinatorClient
from cairn.node.errors import CairnError, CoordinatorError
from cairn.node.simulate import _agent_class
from cairn.node.synthetic import make_blobs
from cairn.privacy.accountant import PrivacyLedger
from cairn.protocol import (
    Complaint,
    CreateJobRequest,
    DPConfig,
    JobSpec,
    JobStatus,
    ModelSpec,
    Receipt,
    TrainConfig,
    WitnessSignature,
)
from cairn.receipts import receipt_text, why_not_owed
from cairn.witness import Witness

TOKEN = 10**18


class Net:
    """One coordinator whose payout loop only moves when a test calls `cycle`."""

    def __init__(self, tmp, fallback=0):
        self.tmp = tmp
        self.keys = [Account.create() for _ in range(3)]
        self.chain = InMemoryChain(min_stake=1000 * TOKEN, witnesses=[k.address for k in self.keys], witness_threshold=2, fallback_delay=fallback)
        self.app = create_app(self.chain, Settings.for_tests(
            tmp / "coord", payout_interval_s=3600, phase_keys_s=30, phase_shares_s=30, phase_masked_s=30, phase_unmask_s=30,
            phase_compute_s=30, phase_reveal_s=30, rate_limit_requests=10**6))
        self.rt = self.app.state.runtime
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            time.sleep(0.02)
        self.stop = threading.Event()
        self.n = 0

    def close(self):
        self.stop.set()
        self.server.should_exit = True
        self.thread.join(20)

    def cycle(self):
        self.app.state.payouts.cycle()

    def witness(self, i=0, fresh=True):
        self.n += 1
        return Witness(self.url, self.keys[i], self.chain, self.chain.coordinator_address,
                       self.tmp / (f"w{self.n}.json" if fresh else f"keep{i}.json"), cache_dir=self.tmp / "cache")

    def run_job(self, spec, val, shards=(), base=None, roles=(), data=None, timeout=120):
        sponsor = Account.create()
        self.chain.fund(sponsor.address, 10**6 * TOKEN)
        job = self.chain.wallet(sponsor.address).create_job(
            spec.spec_hash(), spec.reward_per_round, spec.rounds, self.chain.coordinator_address)
        c = CoordinatorClient(self.url, sponsor, audience=self.chain.coordinator_address)
        c.create_job(CreateJobRequest(onchain_job_id=job, spec=spec))
        c.put_validation(job, val)
        if base is not None:
            path = self.tmp / "base.f32"
            path.write_bytes(base.tobytes())
            with pytest.raises(CoordinatorError):  # wrong content is refused
                bad = self.tmp / "bad.f32"
                bad.write_bytes(np.zeros_like(base).tobytes())
                c.put_base(job, bad)
            c.put_base(job, path)
        for i, s in enumerate(shards):
            c.put_shard(job, i, s)
        threads = []
        for i in range(spec.max_nodes):
            acct = Account.create()
            self.chain.fund(acct.address, 2000 * TOKEN)
            self.chain.wallet(acct.address).stake(1000 * TOKEN)
            led = PrivacyLedger(self.tmp / f"led{job}-{i}.json", 50, 1e-5) if data else None
            ag = _agent_class(roles[i] if i < len(roles) else "honest")(
                self.url, acct, job, data(i) if data else None, led, chain=self.chain, join_interval=0.5,
                cache_dir=self.tmp / "cache")
            threads.append(threading.Thread(target=ag.run, args=(self.stop,), daemon=True))
            threads[-1].start()
        end = time.time() + timeout
        while c.job(job).status is not JobStatus.COMPLETED:
            assert time.time() < end, "job did not finish"
            time.sleep(0.1)
        for t in threads:
            t.join(20)
        return job


def blobs(n, s):
    return make_blobs(n, features=8, classes=3, sample_seed=s)


@pytest.fixture(scope="module")
def private(tmp_path_factory):
    net = Net(tmp_path_factory.mktemp("private"), fallback=100)
    val = mldata.to_npz_bytes(blobs(500, 9999))
    spec = JobSpec(name="p", mode="private", model=ModelSpec(arch="logreg", input_shape=[8], num_classes=3),
                   train=TrainConfig(learning_rate=1.0, local_steps=10, batch_size=1, sample_rate=0.1),
                   dp=DPConfig(noise_multiplier=1, clip_norm=1, delta=1e-5), rounds=3, reward_per_round=90 * TOKEN,
                   min_nodes=9, max_nodes=9, group_size=3, max_val_loss_increase=0.3,
                   validation_sha256=hashlib.sha256(val).hexdigest())
    net.job = net.run_job(spec, val, roles=["cheater"], data=lambda i: blobs(400, i))
    net.cycle()
    yield net
    net.close()


@pytest.fixture
def tampered(private):
    """Lets a test falsify the coordinator's records, and puts everything back afterwards."""
    rt = private.rt
    rounds = [tuple(r) for r in rt.store.all("SELECT id, groups FROM rounds")]
    roots = [tuple(r) for r in rt.store.all("SELECT root, cumulative_total FROM roots")]
    files = private.tmp / "files"
    shutil.copytree(rt.job_dir(private.job), files)
    yield private
    for rid, groups in rounds:
        rt.store.run("UPDATE rounds SET groups=? WHERE id=?", (groups, rid))
    rt.store.run("DELETE FROM roots")
    rt._ledgers.clear()
    shutil.rmtree(rt.job_dir(private.job))
    shutil.move(files, rt.job_dir(private.job))
    rt.store.run("DELETE FROM witness_sigs")
    private.cycle()
    assert [tuple(r) for r in rt.store.all("SELECT root, cumulative_total FROM roots")] == roots


def edit_round(net, change, which=0):
    row = net.rt.store.all("SELECT id, groups FROM rounds WHERE phase='done' ORDER BY rowid")[which]
    groups = json.loads(row["groups"])
    change(groups)
    net.rt.store.run("UPDATE rounds SET groups=? WHERE id=?", (json.dumps(groups), row["id"]))


def repropose(net):
    """The dishonest coordinator computes a payout that fits its falsified history."""
    net.rt.store.run("DELETE FROM roots")
    net.rt._ledgers.clear()
    net.cycle()


def refuses(net, match):
    w = net.witness()
    w.step()
    assert not w.signed, "signed a false claim"
    why = " | ".join(w.refused.values())
    assert match in why, why


def accepted(groups):
    return next(g for g in groups if g["accepted"])


def test_dishonest_private_rounds_are_refused(tampered):
    def reject_honest_group(gs):
        g = accepted(gs)
        g.update(accepted=False, fault="harm", reason="validation loss too high")

    edit_round(tampered, reject_honest_group)
    repropose(tampered)
    refuses(tampered, "was rejected, but its validation loss")


def test_accepting_the_poisoned_group_is_refused(tampered):
    def accept_bad(gs):
        g = next(g for g in gs if not g["accepted"])
        g.update(accepted=True, fault="", reason="")

    edit_round(tampered, accept_bad)
    repropose(tampered)
    refuses(tampered, "was accepted, but its validation loss")


def test_crediting_an_outsider_is_refused(tampered):
    ghost = Account.create().address.lower()

    def swap(gs):
        g = accepted(gs)
        g["members"][0] = g["survivors"][0] = ghost

    edit_round(tampered, swap)
    repropose(tampered)
    refuses(tampered, "no deposit on chain")


def test_altered_model_score_and_deltas_are_refused(tampered):
    rt, job = tampered.rt, tampered.job
    raw = np.frombuffer(rt.model_path(job, 1).read_bytes(), "<f4").copy()
    raw[0] += 1
    rt.model_path(job, 1).write_bytes(raw.tobytes())
    refuses(tampered, "not the average of the accepted groups")


def test_falsified_payout_total_is_refused(tampered):
    rt = tampered.rt
    earned = {Account.create().address.lower(): 250 * TOKEN}
    root, _ = merkle.build(tampered.job, earned)
    rt.store.run("UPDATE roots SET root=?, cumulative_total=?", (root, str(250 * TOKEN)))
    refuses(tampered, "do not follow from the round history")


def test_rewriting_checked_history_is_noticed_after_a_restart(tampered):
    w = tampered.witness(1, fresh=False)
    w.step()
    assert len(w.signed) == 1
    edit_round(tampered, lambda gs: accepted(gs).update(val_loss=0.123))
    again = tampered.witness(1, fresh=False)
    again.step()
    assert not again.signed and "rewrote rounds" in " ".join(again.refused.values())


def test_unsigned_payout_waits_for_objections(tampered):
    net, job = tampered, tampered.job
    net.rt.settings.fallback_after_s = 0
    try:
        net.cycle()
        q = net.chain.queued_root(job)
        assert q is not None and not q.objected and net.chain.pending_root(job) is None
        w = net.witness()
        w.step()  # a witness that checked it has nothing against it
        assert not w.refused and not net.chain.queued_root(job).objected
        net.cycle()
        assert net.chain.pending_root(job) is None  # still waiting in public
        # now the coordinator announces a false payout instead
        root, _ = merkle.build(job, {Account.create().address.lower(): 250 * TOKEN})
        net.rt.store.run("DELETE FROM roots WHERE root<>?", (q.root,))
        net.rt.store.run("UPDATE roots SET root=?, cumulative_total=?", (root, str(250 * TOKEN)))
        net.cycle()
        assert net.chain.queued_root(job).root == root
        alone = net.witness(2)
        alone.step()
        assert net.chain.queued_root(job).objected  # one witness was enough
        net.chain.advance(101)
        net.cycle()
        assert net.chain.pending_root(job) is None
    finally:
        net.rt.settings.fallback_after_s = 3600


def test_a_witness_objects_to_what_it_cannot_check(private):
    net = private
    other = net.chain.wallet(Account.create().address)
    net.chain.fund(other.address, 10**4 * TOKEN)
    hidden = other.create_job("0x" + "11" * 32, TOKEN, 1, net.chain.coordinator_address)
    net.chain.queue_root(hidden, "0x" + "22" * 32, TOKEN, 1)  # a job the coordinator never shows
    w = net.witness()
    w.watch_queue()
    assert not net.chain.queued_root(hidden).objected  # not at once: it may still appear
    net.chain.advance(60)
    w.watch_queue()
    assert net.chain.queued_root(hidden).objected


def test_a_payout_for_a_round_not_seen_yet_is_checked_not_refused(private):
    net = private
    w = net.witness()
    real = w.client.jobs
    w.client.jobs = lambda: []  # as if the last round ended just after the witness looked
    w.step()
    w.client.jobs = real
    assert w.signed and not w.refused
    net.rt.store.run("DELETE FROM witness_sigs")


def test_honest_payout_needs_two_witnesses_then_goes_through(private):
    net = private
    a, b = net.witness(0), net.witness(1)
    a.step()
    net.cycle()
    assert a.signed and not a.refused and net.chain.pending_root(net.job) is None  # one is not enough
    a.step()
    assert len(a.signed) == 1  # nothing left for this one to do
    b.step()
    net.cycle()
    pending = net.chain.pending_root(net.job)
    assert pending is not None and pending.rounds_completed == 3
    assert pending.cumulative_total <= 3 * 90 * TOKEN


def test_only_witnesses_get_in(private):
    net = private
    stranger = CoordinatorClient(net.url, Account.create(), audience=net.chain.coordinator_address)
    for call in (stranger.witness_work, lambda: stranger.witness_file(f"jobs/{net.job}/validation", 10**8)):
        with pytest.raises(CoordinatorError) as e:
            call()
        assert e.value.status == 403
    me = CoordinatorClient(net.url, net.keys[2], audience=net.chain.coordinator_address)
    with pytest.raises(CoordinatorError) as e:
        me.witness_sign(WitnessSignature(kind="root", key="1:0x" + "ab" * 32, signature="0x" + "11" * 65))
    assert e.value.status == 404
    with pytest.raises(CairnError, match="not a witness"):
        Witness(net.url, Account.create(), net.chain, net.chain.coordinator_address, net.tmp / "x.json").run(threading.Event())


@pytest.fixture(scope="module")
def compute(tmp_path_factory):
    """A compute job that fine-tunes adapters on a frozen transformer, with one cheater."""
    net = Net(tmp_path_factory.mktemp("compute"))
    full = ModelSpec(arch="transformer", input_shape=[8], num_classes=3, vocab_size=16, d_model=16, n_layers=1, n_heads=2)
    base = init_params(full, 1)
    from cairn.ml.models import num_base_params
    lora = full.model_copy(update=dict(lora_rank=2, base_sha256="0" * 64))
    base = base[: num_base_params(lora)].astype("<f4")  # the classifier head is trained, not frozen
    lora = lora.model_copy(update=dict(base_sha256=hashlib.sha256(base.tobytes()).hexdigest()))

    def tokens(n, seed):
        x = np.random.default_rng(seed).integers(0, 16, (n, 8))
        return mldata.to_npz_bytes(mldata.Dataset(x.astype(np.float32), (x[:, -1] % 3).astype(np.int64)))

    val, shards = tokens(60, 99), [tokens(60, i) for i in range(4)]
    spec = JobSpec(name="c", mode="compute", model=lora, rounds=2, reward_per_round=40 * TOKEN, min_nodes=3, max_nodes=4,
                   train=TrainConfig(learning_rate=0.1, local_steps=8, batch_size=8), audit_rate=1.0,
                   validation_sha256=hashlib.sha256(val).hexdigest(),
                   shard_sha256s=[hashlib.sha256(s).hexdigest() for s in shards])
    net.job = net.run_job(spec, val, shards, base, roles=["cheater"])
    net.cycle()
    yield net
    net.close()


def forge(net, **changes):
    """A new slash request with a self-consistent hash, as a dishonest coordinator would make it."""
    row = net.rt.store.one("SELECT * FROM slashes")
    rec = {**json.loads(row["record"]), **changes}
    blob = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    ev = "0x" + hashlib.sha256(blob.encode()).hexdigest()
    shutil.copy(net.rt.evidence_path(row["evidence"]), net.rt.evidence_path(ev))
    net.rt.store.run("INSERT INTO slashes VALUES(?,?,?,?,?,?,?,?,?)",
                     (ev, net.job, rec["round_id"], rec["node"], row["amount"], "pending", None, time.time(), blob))
    return ev


def test_forged_accusations_are_refused(compute):
    net = compute
    real = json.loads(net.rt.store.one("SELECT record FROM slashes")["record"])
    honest = next(r["address"] for r in net.rt.store.all("SELECT address FROM nodes") if r["address"] != real["node"])
    made = [
        (forge(net, node=honest), "did not sign this upload"),
        (forge(net, seed=real["seed"] + 1), "for a different task"),
        (forge(net, seed=real["seed"] + 1,
               request={**real["request"], "path": real["request"]["path"].replace(str(real["seed"]), str(real["seed"] + 1))}),
         "did not sign this upload"),
        (forge(net, update_sha256="ab" * 32), "committed checkpoints do not fit"),
        (forge(net, segment=None), "not what the node committed to"),
    ]
    try:
        w = net.witness()
        w.step()
        for ev, why in made:
            assert why in w.refused[f"slash {ev}"] and ev not in w.signed
        assert len([k for k in w.signed if k.startswith("0x")]) == 1  # the genuine one
    finally:
        for ev, _ in made:
            net.rt.store.run("DELETE FROM slashes WHERE evidence=?", (ev,))


def test_a_node_reported_offline_proves_otherwise_and_is_paid(compute):
    net, job = compute, compute.job
    r = net.rt.history(job)[-1]
    group = next(g for g in r.groups if g.accepted)
    node, spec = group.members[0], net.rt.spec_of(net.rt.job_row(job))

    def receipt(kind="compute", who=node, rid=r.id):
        digest = "ab" * 32
        return Receipt(kind=kind, digest=digest, signature=net.chain.sign_text(
            receipt_text(net.chain.coordinator_address, rid, who, kind, digest)))

    proof = Complaint(round_id=r.id, node=node, receipts=[receipt()])
    assert "was credited" in net.rt.uphold(job, proof)  # nothing to correct while the record is right
    before = [tuple(x) for x in net.rt.store.all("SELECT id, groups FROM rounds")]
    owed = net.rt.sync_pay(job)[0].earned[node]
    row = json.loads(net.rt.store.one("SELECT groups FROM rounds WHERE id=?", (r.id,))["groups"])
    for g in row:
        if node in g["members"]:
            g.update(accepted=False, survivors=[], fault="dropout", reason="no submission")
    net.rt.store.run("UPDATE rounds SET groups=? WHERE id=?", (json.dumps(row), r.id))
    try:
        repropose(net)
        short = net.rt.sync_pay(job)[0].earned[node]
        assert short < owed
        fake = Receipt(kind="compute", digest="ab" * 32, signature="0x" + "11" * 65)
        view = net.rt.round_by_id(job, r.id)
        for bad, why in ((fake, "not signed"), (receipt(who="0x" + "1" * 40), "not signed"), (receipt(rid="1-99"), "not signed"),
                         (receipt("unmask"), "no receipt for the update")):
            c = Complaint(round_id=r.id, node=node, receipts=[bad])
            assert why in why_not_owed(spec, view, c, net.chain.coordinator_address)
        # The coordinator ignores the node, so the proof goes on chain, where witnesses see it.
        net.chain.complain(job, proof.model_dump_json().encode(), sender=node)
        net.chain.complain(job, b"nonsense", sender=node)
        w = net.witness()
        w.step()
        assert not [k for k in w.refused if k.startswith("payout")]  # a little time to react
        net.chain.advance(700)
        w = net.witness(1)  # the first one has signed already
        w.step()
        assert "this payout ignores it" in " ".join(w.refused.values())
        # An honest coordinator picks it up by itself, and then everyone agrees again.
        net.rt.store.run("DELETE FROM witness_sigs")
        net.cycle()
        repropose(net)
        assert net.rt.sync_pay(job)[0].earned[node] == owed
        w = net.witness()
        w.step()
        assert not [k for k in w.refused if k.startswith("payout")] and any(":" in k for k in w.signed)
    finally:
        for rid, groups in before:
            net.rt.store.run("UPDATE rounds SET groups=? WHERE id=?", (groups, rid))
        net.rt.store.run("DELETE FROM corrections")
        net.rt.store.run("DELETE FROM witness_sigs")
        net.chain._complaints.clear()
        repropose(net)


def test_genuine_slash_and_payout_reach_the_chain(compute):
    net = compute
    assert net.chain.slash_count() == 0
    for i in (1, 2):
        w = net.witness(i)
        w.step()
        assert not w.refused and len(w.signed) == 2
    net.cycle()
    assert net.chain.slash_count() == 1 and net.chain.pending_root(net.job) is not None
    cheater = net.rt.store.one("SELECT node FROM slashes")["node"]
    assert net.chain.get_slash(1)["node"] == cheater and not net.chain.is_active_node(cheater)
    last = net.rt.history(net.job)[-1]
    assert last.participants == 3  # it was shut out even before witnesses had signed
