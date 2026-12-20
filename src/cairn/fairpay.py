"""Who gets paid what, as a pure function of a job's public round history.

The coordinator and every witness run this same code on the same history and must reach the same
integers. Amounts are computed from +, -, *, / on Python floats only. The one part that uses numpy,
finding lazy nodes, yields yes or no with wide margins, not amounts.

Compute jobs: an accepted update earns its slot (pool // paid participants) at once. Donated work
(`cairn.donation`) earns nothing and takes nothing from the others.

Private jobs: secure aggregation hides individual updates, so only groups can be judged.
Groups are reshuffled every round, though, and that makes individuals visible statistically:

* A group rejected for harm does not simply lose its pay. Its slots are held. Each member's
  cheating rate is estimated from which groups failed and which did not (EM on a noisy-OR model),
  and each held slot is then paid in proportion to the chance that this member was not to blame.
* Part of every accepted slot (`contribution_pct`) is held too, and withheld from nodes found not to
  have trained (`cairn.lazy`). Such a node is then on probation: its whole pay is held, and lost if
  the next settlement finds the same. One mistaken finding can therefore never cost everything.

Held pay is settled every SETTLE_EVERY completed rounds and when the job ends. Settled amounts
never change, so cumulative totals only grow, and never exceed pool * completed rounds.

An upheld complaint (`cairn.receipts`) pays a wrongly uncredited node its slot of that round.
"""

from __future__ import annotations

from dataclasses import dataclass

from cairn.lazy import RoundSignal, lazy_nodes
from cairn.protocol import Complaint, JobMode, JobSpec, RoundPhase, RoundView
from cairn.scoring import read_signal

SETTLE_EVERY = 10
MAX_OBSERVATIONS = 400  # most recent group outcomes used as evidence
MAX_SIGNALS = 60  # most recent rounds used to find lazy nodes

# blame
_PRIOR_BAD, _PRIOR_GOOD = 0.1, 1.0
_EM_STEPS = 60
BLAME_CUTOFF = 50  # percent; more likely than not to be the culprit: no pay for that round
SUSPECT_RATE, SUSPECT_MIN_REJECTIONS = 0.7, 3


@dataclass(frozen=True)
class Outcome:
    members: tuple[str, ...]
    rejected: bool


def cheat_rates(history: list[Outcome]) -> dict[str, float]:
    """Estimated share of rounds in which each node sends an update that sinks its group."""
    rate = {m: 0.2 for o in history for m in o.members}
    for _ in range(_EM_STEPS):
        blame = dict.fromkeys(rate, 0.0)
        seen = dict.fromkeys(rate, 0)
        for o in history:
            shares = blame_shares(o.members, rate) if o.rejected else {}
            for m in o.members:
                seen[m] += 1
                blame[m] += shares.get(m, 0.0)
        rate = {m: (blame[m] + _PRIOR_BAD) / (seen[m] + _PRIOR_BAD + _PRIOR_GOOD) for m in rate}
    return rate


def blame_shares(members: tuple[str, ...], rate: dict[str, float]) -> dict[str, float]:
    """P(this member misbehaved | the group was rejected)."""
    clean = 1.0
    for m in members:
        clean *= 1.0 - rate[m]
    return {m: rate[m] / (1.0 - clean) for m in members}


def suspects(history: list[Outcome]) -> set[str]:
    rejections: dict[str, int] = {}
    for o in history:
        if o.rejected:
            for m in o.members:
                rejections[m] = rejections.get(m, 0) + 1
    rates = cheat_rates(history)
    return {m for m, r in rates.items() if r >= SUSPECT_RATE and rejections.get(m, 0) >= SUSPECT_MIN_REJECTIONS}


def slot_value(spec: JobSpec, r: RoundView) -> int:
    """What one paid participant of a completed round can earn. Donors do not dilute it; and where they
    stand in for paid nodes, it stays at what a round with the minimum number of nodes would give."""
    if r.phase is not RoundPhase.DONE:
        return 0
    donors = sum(len(g.members) for g in r.groups if g.donated)
    return spec.reward_per_round // max(r.participants - donors, spec.min_nodes)


class PayLedger:
    """Feed it every finished round, oldest first. `earned` is final, `held` is still undecided."""

    def __init__(self, spec: JobSpec) -> None:
        self.spec = spec
        self.earned: dict[str, int] = {}
        self.completed = 0
        self.outcomes: list[Outcome] = []
        self.signals: list[RoundSignal] = []
        self.probation: set[str] = set()  # found lazy at the last settlement
        self._corrected: set[tuple[str, str]] = set()
        self._held_harm: list[tuple[tuple[str, ...], int]] = []
        self._held_contrib: dict[str, int] = {}
        self.finished = False

    def _pay(self, who: str, amount: int) -> None:
        if amount > 0:
            self.earned[who] = self.earned.get(who, 0) + amount

    def _pay_base(self, who: str, amount: int) -> None:
        if who in self.probation:
            self._held_contrib[who] = self._held_contrib.get(who, 0) + amount
        else:
            self._pay(who, amount)

    def correct(self, r: RoundView, c: Complaint) -> None:
        """Pay a node its slot of a round that wrongly did not credit it. The caller has checked the proof."""
        if (c.round_id, c.node) in self._corrected:
            raise ValueError("this complaint was already settled")
        self._corrected.add((c.round_id, c.node))
        self._pay(c.node, slot_value(self.spec, r))

    @property
    def held(self) -> dict[str, int]:
        out = dict(self._held_contrib)
        for members, slot in self._held_harm:
            for m in members:
                out[m] = out.get(m, 0) + slot
        return {a: v for a, v in out.items() if v}

    def add(self, r: RoundView) -> None:
        if self.finished:
            raise ValueError("job already settled")
        if r.phase not in (RoundPhase.DONE, RoundPhase.FAILED):
            raise ValueError("round is not finished")
        done = r.phase is RoundPhase.DONE
        slot = slot_value(self.spec, r)
        paid = [m for g in r.groups for m in g.survivors if not g.donated]
        if len(set(paid)) != len(paid) or len(paid) > r.participants:
            raise ValueError("round pays more nodes than took part")
        if self.spec.mode is JobMode.COMPUTE:
            for g in r.groups:
                if g.accepted and not g.donated:
                    for m in g.survivors:
                        self._pay(m, slot)
        else:
            bonus = slot * self.spec.contribution_pct // 100
            for g in r.groups:
                members = tuple(g.survivors)
                if g.accepted:
                    self.outcomes.append(Outcome(members, False))
                    for m in members:
                        self._pay_base(m, slot - bonus)
                        self._held_contrib[m] = self._held_contrib.get(m, 0) + bonus
                elif g.fault == "harm":
                    self.outcomes.append(Outcome(members, True))
                    if slot:
                        self._held_harm.append((members, slot))
                else:  # others dropped out: those who delivered did their part
                    for m in members:
                        self._pay_base(m, slot - bonus)
            if (signal := read_signal(r.signal, r.groups)) is not None:
                self.signals.append(signal)
            del self.outcomes[:-MAX_OBSERVATIONS], self.signals[:-MAX_SIGNALS]
        if done:
            self.completed += 1
            if self.completed % SETTLE_EVERY == 0:
                self._settle()

    def finish(self) -> None:
        """The job has ended: decide everything still held with the evidence there is."""
        if not self.finished:
            self._settle()
            self.finished = True

    def _settle(self) -> None:
        if self._held_harm:
            rates = cheat_rates(self.outcomes)
            for members, slot in self._held_harm:
                for m, share in blame_shares(members, {x: rates.get(x, 0.2) for x in members}).items():
                    blame = min(int(share * 100 + 0.5), 100)
                    self._pay(m, 0 if blame > BLAME_CUTOFF else slot * (100 - blame) // 100)
        if self._held_contrib:
            lazy = lazy_nodes(self.signals)
            self.probation = lazy
            for m, amount in self._held_contrib.items():
                if m not in lazy:
                    self._pay(m, amount)
        self._held_harm, self._held_contrib = [], {}

    def suspects(self) -> set[str]:
        return suspects(self.outcomes) if self.spec.mode is JobMode.PRIVATE else set()


def replay(
    spec: JobSpec, rounds: list[RoundView], finished: bool, corrections: list[Complaint] | None = None
) -> PayLedger:
    ledger = PayLedger(spec)
    for r in rounds:
        ledger.add(r)
    if finished:
        ledger.finish()
    by_id = {r.id: r for r in rounds}
    for c in corrections or []:
        ledger.correct(by_id[c.round_id], c)
    return ledger
