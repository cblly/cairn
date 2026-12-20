"""Donated compute: free, checked more, never at the expense of paid nodes."""

import hashlib
import json
import threading
import time
from datetime import datetime

import pytest
from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.donation import check_rate, pledge_text, valid_pledge
from cairn.fairpay import PayLedger
from cairn.ml import data as mldata
from cairn.node.client import CoordinatorClient
from cairn.node.donor import Donor
from cairn.node.errors import CairnError, CoordinatorError, SecurityViolation
from cairn.node.polite import Interrupted, Manners, Rules, parse_hours
from cairn.node.simulate import _agent_class, run_simulation
from cairn.protocol import (
    CreateJobRequest,
    GroupResult,
    JobSpec,
    JobStatus,
    ModelSpec,
    RegisterNodeRequest,
    RoundView,
    TrainConfig,
)

from .test_witness import TOKEN, Net, blobs

COORD = "0x" + "c" * 40


def sign(acct, text):
    return "0x" + bytes(acct.sign_message(encode_defunct(text=text)).signature).hex()


# ------------------------------------------------------------------ rules


def test_checks_thin_out_but_never_below_the_jobs_own_rate():
    assert [check_rate(n, 0.2) for n in (0, 4, 5, 10, 1000)] == [1, 1, 0.5, 1 / 3, 0.2]


def test_pledge_is_bound_to_address_and_coordinator():
    a, b = Account.create(), Account.create()
    sig = sign(a, pledge_text(COORD, a.address))
    assert valid_pledge(COORD, a.address, sig)
    assert not valid_pledge(COORD, b.address, sig) and not valid_pledge("0x" + "d" * 40, a.address, sig)
    assert not valid_pledge(COORD, a.address, "") and not valid_pledge(COORD, a.address, "0x" + "11" * 65)


def spec(**kw):
    d = dict(name="t", mode="compute", model=ModelSpec(arch="logreg", input_shape=[8], num_classes=3), rounds=3,
             train=TrainConfig(learning_rate=0.5, local_steps=60, batch_size=32), reward_per_round=1200, min_nodes=2,
             max_nodes=8, accepts_donations=True, validation_sha256="0" * 64, shard_sha256s=["0" * 64] * 8)
    return JobSpec(**{**d, **kw})


def ledger_for(paid, donors, **kw):
    addr = ["0x" + f"{i:040x}" for i in range(1, 20)]
    groups = [GroupResult(group_id=i, members=[addr[i]], survivors=[addr[i]], accepted=True, donated=i >= paid)
              for i in range(paid + donors)]
    led = PayLedger(spec(**kw))
    led.add(RoundView(id="1-1", job_id=1, index=0, phase="done", participants=len(groups), deadline=None, groups=groups,
                      val_loss=None, val_accuracy=None, started_at=0, finished_at=1))
    return [led.earned.get(a, 0) for a in addr[: len(groups)]]


def test_donors_never_dilute_paid_nodes_nor_inflate_their_pay():
    assert ledger_for(4, 0) == [300] * 4
    assert ledger_for(4, 3) == [300] * 4 + [0] * 3
    # One paid node among donors gets what a minimum round would give it, not the whole pool: the check
    # that cheating does not pay relies on that bound.
    assert ledger_for(1, 4) == [600, 0, 0, 0, 0]
    assert ledger_for(0, 3) == [0, 0, 0]


def test_private_jobs_cannot_take_donations():
    with pytest.raises(ValueError, match="donated"):
        spec(mode="private", shard_sha256s=[], min_nodes=4, dp=dict(noise_multiplier=1, clip_norm=1, delta=1e-5))
    with pytest.raises(CairnError):
        run_simulation("private", nodes=4, rounds=1, donors=1, say=lambda *_: None)


# ------------------------------------------------------------------ manners


class World:
    def __init__(self):
        self.t, self.battery, self.idle, self.hour = 0.0, False, 1e9, 12

    def manners(self, rules, **kw):
        return Manners(rules, battery=lambda: self.battery, idle=lambda: self.idle, clock=lambda: self.t,
                       now=lambda: datetime(2026, 1, 1, self.hour), **kw)


def test_it_waits_for_power_idleness_hours_and_the_daily_limit():
    w = World()
    m = w.manners(Rules(idle_minutes=5, hours=parse_hours("22-7"), daily_minutes=10), used_today=0)
    assert "chosen hours" in m.blocked()
    for w.hour in (22, 23, 0, 6):
        assert m.blocked() == ""
    w.hour = 7
    assert "chosen hours" in m.blocked()
    w.hour, w.idle = 23, 60
    assert "in use" in m.blocked()
    w.idle, w.battery = 1e9, True
    assert "battery" in m.blocked()
    w.battery = None  # a desktop that does not report power
    assert m.blocked() == ""
    m._today = (datetime(2026, 1, 1).date(), 601)
    assert "limit" in m.blocked()
    assert w.manners(Rules(idle_minutes=0, battery=True)).blocked() == ""


def test_it_works_only_its_share_of_the_time(monkeypatch):
    w = World()
    m = w.manners(Rules(share=25))
    rests = []
    monkeypatch.setattr(m.stop, "wait", lambda s: rests.append(s) or False)
    m.begin()
    w.t = 2.0
    m.breathe()
    assert rests == [6.0] and m.worked == m.used_today == 2.0


def test_it_gives_way_when_someone_sits_down_and_when_stopped():
    w = World()
    m = w.manners(Rules(share=100), give_up_after=0)
    m.begin()
    w.idle = 1
    with pytest.raises(Interrupted, match="in use"):
        m.breathe()
    m.stop.set()
    with pytest.raises(Interrupted, match="stopping"):
        m.breathe()


@pytest.mark.parametrize("bad", ["", "7", "25-3", "7-7", "0-24", "a-b"])
def test_bad_hours(bad):
    with pytest.raises(ValueError):
        parse_hours(bad)


@pytest.mark.parametrize("bad", [dict(share=0), dict(share=101), dict(idle_minutes=-1), dict(daily_minutes=-1)])
def test_bad_rules(bad):
    with pytest.raises(ValueError):
        Rules(**bad)


# ------------------------------------------------------------------ with a real coordinator


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    n = Net(tmp_path_factory.mktemp("donors"))
    n.rt.settings.donor_grace_s = 1.0
    n.rt.settings.lobby_wait_s = 1.5
    yield n
    n.close()


def open_job(net, **kw):
    val = mldata.to_npz_bytes(blobs(200, 999))
    shards = [mldata.to_npz_bytes(blobs(200, i)) for i in range(8)]
    s = spec(validation_sha256=hashlib.sha256(val).hexdigest(), shard_sha256s=[hashlib.sha256(x).hexdigest() for x in shards],
             **{"reward_per_round": 12 * TOKEN, **kw})
    sponsor = Account.create()
    net.chain.fund(sponsor.address, 10**6 * TOKEN)
    job = net.chain.wallet(sponsor.address).create_job(s.spec_hash(), s.reward_per_round, s.rounds, net.chain.coordinator_address)
    c = CoordinatorClient(net.url, sponsor, audience=net.chain.coordinator_address)
    c.create_job(CreateJobRequest(onchain_job_id=job, spec=s))
    c.put_validation(job, val)
    for i, x in enumerate(shards):
        c.put_shard(job, i, x)
    return job, c


def start(net, job, role="honest", donate=False, cls=None):
    acct = Account.create()
    if not donate:
        net.chain.fund(acct.address, 2000 * TOKEN)
        net.chain.wallet(acct.address).stake(1000 * TOKEN)
    ag = (cls or _agent_class(role))(net.url, acct, job, chain=net.chain, join_interval=0.3, donate=donate)
    out = {}

    def run():
        try:
            out["end"] = ag.run(net.stop)
        except CairnError as e:
            out["end"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ag.thread, ag.out = t, out
    return ag


def finish(c, job, limit=90):
    end = time.time() + limit
    while c.job(job).status is not JobStatus.COMPLETED:
        assert time.time() < end, "job did not finish"
        time.sleep(0.1)


def test_donors_help_are_checked_and_the_witnesses_agree(net):
    job, c = open_job(net)
    paid = [start(net, job) for _ in range(2)]
    donors = [start(net, job, donate=True) for _ in range(3)]
    finish(c, job)
    rounds = net.rt.history(job)
    for r in rounds:
        for g in r.groups:
            is_donor = g.members[0] in {d.address for d in donors}
            assert g.donated == is_donor and (not is_donor or g.audited or not g.accepted)  # new donors: always checked
    assert any(g.donated and g.accepted for r in rounds for g in r.groups)
    led = net.rt.sync_pay(job)[0]
    assert {a for a, v in led.earned.items() if v} == {p.address for p in paid}
    assert all(led.earned[p.address] == 3 * 6 * TOKEN for p in paid)
    node = c.node(donors[0].address)
    assert node.donor and node.earned_total == 0 and node.stake == 0
    net.cycle()
    w = net.witness()
    w.step()
    assert w.signed and not w.refused


def test_relabelling_a_paid_node_as_a_donor_is_refused(net):
    job, c = open_job(net)
    for _ in range(3):
        start(net, job)
    finish(c, job)
    row = net.rt.store.one("SELECT id, groups FROM rounds WHERE job_id=? AND phase='done'", (job,))
    groups = json.loads(row["groups"])
    groups[0]["donated"] = True
    net.rt.store.run("UPDATE rounds SET groups=? WHERE id=?", (json.dumps(groups), row["id"]))
    net.rt._ledgers.clear()
    net.cycle()
    w = net.witness(1)
    w.step()
    assert "never agreed to work for free" in " ".join(w.refused.values())
    assert not [k for k in w.signed if k.startswith(f"{job}:")]


def test_a_donor_that_fakes_results_is_turned_away_without_a_slash(net):
    job, c = open_job(net, rounds=2)
    [start(net, job) for _ in range(2)]
    fake = start(net, job, "cheater", donate=True)
    finish(c, job)
    fake.thread.join(20)
    assert "no longer accepted" in str(fake.out["end"])
    assert not net.rt.store.all("SELECT 1 FROM slashes WHERE job_id=?", (job,))
    mine = [g for r in net.rt.history(job) for g in r.groups if fake.address in g.members]
    assert len(mine) == 1 and not mine[0].accepted and mine[0].donated
    again = CoordinatorClient(net.url, fake.account, audience=net.chain.coordinator_address)
    with pytest.raises(CoordinatorError) as e:
        again.register(RegisterNodeRequest(pledge=sign(fake.account, pledge_text(net.chain.coordinator_address, fake.address))))
    assert e.value.status == 403


def test_a_donor_that_vanishes_does_not_hold_up_paid_nodes(net):
    class Vanishes(_agent_class("honest")):
        def _do_compute(self, task):
            return None

    net.rt.settings.phase_compute_s = 60
    job, c = open_job(net, rounds=2)
    t = time.time()
    gone = start(net, job, donate=True, cls=Vanishes)
    [start(net, job) for _ in range(2)]
    finish(c, job)
    assert time.time() - t < 40
    led = net.rt.sync_pay(job)[0]
    assert sum(led.earned.values()) == 2 * 12 * TOKEN and gone.address not in led.earned


def test_where_donors_are_not_welcome(net):
    job, c = open_job(net, accepts_donations=False, rounds=1)
    d = start(net, job, donate=True)
    d.thread.join(20)
    assert "does not take donated compute" in str(d.out["end"])
    acct = Account.create()
    api = CoordinatorClient(net.url, acct, audience=net.chain.coordinator_address)
    with pytest.raises(CoordinatorError) as e:
        api.register(RegisterNodeRequest())
    assert e.value.status == 403
    with pytest.raises(CoordinatorError) as e:
        api.register(RegisterNodeRequest(pledge="0x" + "11" * 65))
    assert e.value.status == 400
    api.register(RegisterNodeRequest(pledge=sign(acct, pledge_text(net.chain.coordinator_address, acct.address))))
    for call in (lambda: api.join(job), lambda: api.next_task(job), lambda: api.shard_bytes(job, 0, 10**6)):
        with pytest.raises(CoordinatorError) as e:
            call()
        assert e.value.status == 403
    from cairn.protocol import TransferKey
    with pytest.raises(CoordinatorError) as e:  # free identities may not fill the file relay
        api.put_transfer_key(TransferKey(address=acct.address, public_key="", created_at=0, signature=""))
    assert e.value.status == 403 and "stake" in e.value.detail


def test_places_go_to_paid_nodes_first(net):
    net.rt.settings.lobby_wait_s = 5.0
    try:
        job, c = open_job(net, max_nodes=3, min_nodes=3, rounds=1)
        donors = [start(net, job, donate=True) for _ in range(4)]
        time.sleep(1.5)  # enough donors are waiting, but paid nodes still get their chance
        paid = [start(net, job) for _ in range(2)]
        finish(c, job)
    finally:
        net.rt.settings.lobby_wait_s = 1.5
    r = net.rt.history(job)[-1]
    members = [m for g in r.groups for m in g.members]
    assert {p.address for p in paid} <= set(members) and len(members) == 3
    assert len(set(members) & {d.address for d in donors}) == 1


def test_the_donor_program_finds_a_job_by_itself(net, tmp_path):
    job, c = open_job(net, rounds=2, min_nodes=1)
    said = []
    d = Donor(net.url, tmp_path, Rules(idle_minutes=0, battery=True, share=100), job=job, say=said.append)
    d.run(threading.Event(), once=True)
    assert c.job(job).status is JobStatus.COMPLETED and any("Helping job" in s for s in said)
    t = d.totals()
    assert t["rounds"] == 2 and t["seconds"] > 0
    again = Donor(net.url, tmp_path, Rules(), say=said.append)
    assert again.account.address == d.account.address and again.totals()["rounds"] == 2
    assert again.manners.used_today == pytest.approx(t["seconds"])
    again.state["coordinators"][net.url] = "0x" + "e" * 40
    with pytest.raises(SecurityViolation, match="now run by"):
        again.run(threading.Event(), once=True)


def test_plain_http_to_the_outside_is_pointed_out(tmp_path):
    said = []
    Donor("http://example.org", tmp_path, Rules(), say=said.append)
    assert "does not use HTTPS" in said[0]
    said.clear()
    Donor("http://127.0.0.1:8000", tmp_path, Rules(), say=said.append)
    assert not said


def test_the_demo_with_donors():
    rep = run_simulation("compute", nodes=3, rounds=2, donors=2, say=lambda *_: None, timeout_s=200)
    assert rep.status == "completed" and not rep.witness_refusals
    assert sum(n.earned for n in rep.nodes) == 2 * (rep.reward_per_round // 3 * 3)
    assert all(n.earned == 0 for n in rep.nodes if n.role == "donor")
