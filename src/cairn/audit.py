"""Re-execution of compute work, shared by the coordinator and the witnesses.

Training is cut into short segments (`cairn.ml.training.segment_bounds`). With its update a node
commits to the hash of every checkpoint in between. Only then does the coordinator pick random
segments; the node shows their two checkpoints, and the auditor replays just those steps.

That is cheap, and precise: CPUs replay in float64 and GPUs train in float32, but over 25 steps the
difference stays small, where over a whole long run it can grow to 20%. Leaving out a single step of
25 moves the result by about 4% or more. A rounding difference can still flip a ReLU or a max-pool
choice now and then, so if a segment is not an obvious match, the auditor repeats it from minutely
nudged weights to see how far honest results spread there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from cairn.ml.data import Dataset
from cairn.ml.training import ComputeRun
from cairn.protocol import JobSpec

TOLERANCE = 1e-2  # relative L2 error that always passes
NUDGES = 4
NUDGE_SIZE = 1e-6
DRIFT_FACTOR = 2.0  # margin over the largest spread among the auditor's own replays
MAX_DRIFT = 0.3  # beyond this, replay proves nothing about this segment
SLASH_ERROR = 0.4  # below this work may go unpaid, but stake is never touched


@dataclass(frozen=True)
class Verdict:
    kind: Literal["pass", "reject", "slash", "unclear"]
    error: float
    tolerance: float
    segment: int | None = None  # None: the whole update was replayed


_ORDER = ("pass", "unclear", "reject", "slash")


def relative_error(update: np.ndarray, reference: np.ndarray) -> float:
    if not np.isfinite(update).all():
        return math.inf
    u = update.astype(np.float64)
    r = reference.astype(np.float64)
    return float(np.linalg.norm(u - r)) / max(float(np.linalg.norm(r)), 1e-12)


class Auditor:
    def __init__(
        self, spec: JobSpec, params: np.ndarray, shard: Dataset, seed: int, base: np.ndarray | None = None,
        device: str = "cpu",
    ) -> None:
        args = (spec.model, params, shard, spec.train, seed)
        self.params, self.seed = params, seed
        self.single = ComputeRun(*args, device, base=base, single=True)
        # A CPU can afford float64 as its reference. A GPU auditor compares with its own float32
        # replays; the nudged ones show how far those can be off.
        self.exact = ComputeRun(*args, base=base) if device == "cpu" else None
        self.count = len(self.single.bounds)

    def _judge(self, claimed: np.ndarray, replay, segment: int | None) -> Verdict:
        """`replay(run, nudge)` returns the change made by the work, from a start moved by `nudge`."""
        quick = replay(self.single, None)
        if np.isfinite(quick).all() and (e := relative_error(claimed, quick)) <= TOLERANCE:
            return Verdict("pass", e, TOLERANCE, segment)
        ref = quick if self.exact is None else replay(self.exact, None)
        if not np.isfinite(ref).all():
            return Verdict("reject", math.inf, 0.0, segment)  # the job itself diverged: nothing here is usable
        err = relative_error(claimed, ref)
        if err <= TOLERANCE:
            return Verdict("pass", err, TOLERANCE, segment)
        rng = np.random.Generator(np.random.PCG64(self.seed))
        drift = relative_error(quick, ref)
        for _ in range(NUDGES):
            nudge = (NUDGE_SIZE * np.abs(self.params) * rng.normal(size=self.params.size)).astype(np.float32)
            drift = max(drift, relative_error(replay(self.single, nudge), ref))
        if not drift <= MAX_DRIFT:
            # even then, work as far off as none at all is not paid
            return Verdict("unclear" if err <= 0.9 else "reject", err, drift, segment)
        tol = max(TOLERANCE, DRIFT_FACTOR * drift)
        if err <= tol:
            return Verdict("pass", err, tol, segment)
        return Verdict("slash" if err > max(SLASH_ERROR, 2 * tol) else "reject", err, tol, segment)

    def segment(self, index: int, before: np.ndarray, after: np.ndarray) -> Verdict:
        if not np.isfinite(before).all():
            return Verdict("reject", math.inf, 0.0, index)  # whoever made `before` is caught one segment earlier

        def replay(run: ComputeRun, nudge: np.ndarray | None) -> np.ndarray:
            start = before if nudge is None else before + nudge
            return run.segment(index, start).astype(np.float64) - start

        return self._judge(after.astype(np.float64) - before, replay, index)

    def whole(self, update: np.ndarray) -> Verdict:
        """Replay everything. Used when a node will not show its checkpoints."""

        def replay(run: ComputeRun, nudge: np.ndarray | None) -> np.ndarray:
            delta = np.zeros_like(self.params) if nudge is None else nudge
            for i in range(self.count):
                delta = run.segment(i, delta)
            return delta if nudge is None else delta.astype(np.float64) - nudge

        return self._judge(update, replay, None)


    def segments(self, shown: list[tuple[int, np.ndarray, np.ndarray]]) -> Verdict:
        """The worst of several segments. Stops at clear cheating."""
        worst: Verdict | None = None
        for index, before, after in shown:
            v = self.segment(index, before, after)
            if worst is None or (_ORDER.index(v.kind), v.error) > (_ORDER.index(worst.kind), worst.error):
                worst = v
            if v.kind == "slash":
                break
        assert worst is not None
        return worst
