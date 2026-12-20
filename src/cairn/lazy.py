"""Finding nodes that send empty, random or copied updates in private jobs.

Secure aggregation shows only each group's combined update. But a group's update is the sum of its
members', groups are reshuffled every round, and an update says which kinds of records it was
trained on: it points along the (negative) loss gradients of those classes. So the rounds together
form one linear model, solved here by generalised least squares:

    group update = mean over members of ( sum over classes c of  volume[node, c] * -gradient[c]
                                          + copied[node, j] * (public update j rounds ago) ) + noise

1. Copying. Earlier public updates carry the random privacy noise of their rounds, which honest
   training cannot reproduce. So `copied` is estimated only from the part of those updates that lies
   outside the class gradients. A node far above the others there rebuilt its update from old ones.
2. Volume: how much training on records of each class a node contributed. The total is clearly
   positive for any node that trained, however unusual its data, and near zero for one that did not.
   Groups with a proven copier are left out, as borrowed progress would blur the picture.

The noise level is known from how long the updates are outside the modelled directions. A node is
called lazy only if its volume is under VOLUME_BELOW of the typical node's *and* the rounds could be
explained almost as well without it, while the evidence for the others is strong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_CLASSES = 16  # more classes than this are pooled
COPIES = 3  # earlier public updates to look for
VOLUME_BELOW = 0.4
EVIDENCE_BELOW = 0.15
VOLUME_SIGMAS = 3.5
MIN_EVIDENCE = 15.0
MIN_ROUNDS = 5
COPY_ABOVE = 0.3  # share of an old update found in a node's own
COPY_SIGMAS = 4.5


@dataclass(frozen=True)
class RoundSignal:
    """What one round reveals. Directions are the class gradients (first `classes`) and past updates."""

    groups: list[tuple[str, ...]]
    classes: int
    gram: np.ndarray  # (k, k) inner products of the directions
    dots: np.ndarray  # (groups, k) minus the group updates' inner products with them
    norms: np.ndarray  # (groups,) length of each group update
    size: int  # number of trained parameters


def _nonneg(a: np.ndarray, y: np.ndarray, x: np.ndarray, sweeps: int, skip: slice | None = None) -> np.ndarray:
    """min 1/2 x'ax - y'x with x >= 0, by coordinate descent."""
    x = x.copy()
    r = a @ x - y
    d = np.diag(a)
    idx = [k for k in range(len(x)) if skip is None or not skip.start <= k < skip.stop]
    for _ in range(sweeps):
        moved = 0.0
        for k in idx:
            new = max(0.0, x[k] - r[k] / d[k])
            if new != x[k]:
                step = new - x[k]
                r += a[:, k] * step
                moved = max(moved, abs(step) * d[k] ** 0.5)
                x[k] = new
        if moved < 1e-3:
            break
    return x


def _copied(rounds: list[RoundSignal], nodes: list[str], lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Per node: (share of the last `lags` public updates found in its own, standard error)."""
    at, n, j = {m: i for i, m in enumerate(nodes)}, len(nodes), lags
    big, rhs = np.zeros((n, j, n, j)), np.zeros((n, j))
    for r in rounds:
        c, u = r.classes, r.classes + j
        sizes = np.array([len(g) for g in r.groups], dtype=float)
        cross = r.gram[c:u, :c] @ np.linalg.pinv(r.gram[:c, :c], rcond=1e-6, hermitian=True)
        gram = r.gram[c:u, c:u] - cross @ r.gram[:c, c:u]  # past updates without the class directions
        dots = r.dots[:, c:u] - r.dots[:, :c] @ cross.T
        noise = float(np.mean(r.norms**2 * sizes)) / max(r.size, 1)
        if not noise > 0:
            continue
        for g, d in zip(r.groups, dots, strict=True):
            ix = [at[m] for m in g]
            rhs[ix] += d / noise
            for i in ix:
                big[i, :, ix, :] += gram / (noise * len(g))
    a = big.reshape(n * j, n * j)
    scale = np.trace(a) / max(len(a), 1)
    if not scale > 0:
        return np.zeros(n), np.full(n, np.inf)
    inv = np.linalg.inv(a + 1e-3 * scale * np.eye(len(a)))
    share = (inv @ rhs.ravel()).reshape(n, j).sum(1)
    spread = np.array([inv[i * j : (i + 1) * j, i * j : (i + 1) * j].sum() for i in range(n)]) ** 0.5
    return share - np.median(share), spread  # progress everyone shares is not copying


def copiers(rounds: list[RoundSignal]) -> set[str]:
    nodes = sorted({m for r in rounds for g in r.groups for m in g})
    out: set[str] = set()
    for lags in range(1, COPIES + 1):
        above, spread = _copied(rounds, nodes, lags)
        out |= {m for m, v, e in zip(nodes, above, spread, strict=True) if v > COPY_ABOVE and v > COPY_SIGMAS * e}
    return out


def volumes(rounds: list[RoundSignal]) -> dict[str, tuple[float, float, float]]:
    """Per node: (training volume, evidence that it contributed at all, standard error of the volume)."""
    nodes = sorted({m for r in rounds for g in r.groups for m in g})
    if not nodes or not rounds:
        return {}
    at, n, k = {m: i for i, m in enumerate(nodes)}, len(nodes), len(rounds[0].gram)
    big, rhs = np.zeros((n, k, n, k)), np.zeros((n, k))
    for r in rounds:
        c = r.classes
        sizes = np.array([len(g) for g in r.groups], dtype=float)
        # Express every round in units of its own overall training volume: later rounds learn less.
        mean = (r.dots * sizes[:, None]).sum(0) / sizes.sum()
        ridge = r.gram + 1e-3 * np.trace(r.gram[:c, :c]) / c * np.eye(k)
        unit = float(_nonneg(ridge, mean, np.zeros(k), 200)[:c].sum())
        if not unit > 0:
            continue
        f, norms = r.dots / unit, r.norms / unit
        inside = np.einsum("gi,ij,gj->g", f, np.linalg.pinv(r.gram, rcond=1e-6, hermitian=True), f)
        noise = float(np.mean(np.maximum(norms**2 - inside, 0) * sizes)) / max(r.size - k, 1)
        if not noise > 0:
            continue
        for g, fg in zip(r.groups, f, strict=True):
            w, ix = 1.0 / (noise * len(g)), [at[m] for m in g]
            rhs[ix] += w * len(g) * fg
            for i in ix:
                big[i, :, ix, :] += w * r.gram
    a, y = big.reshape(n * k, n * k), rhs.ravel()
    scale = np.trace(a) / len(a)
    if not scale > 0:
        return {}
    a = a + 1e-3 * scale * np.eye(len(a))
    inv = np.linalg.inv(a)
    x = _nonneg(a, y, np.maximum(inv @ y, 0), 300)
    best = 0.5 * x @ (a @ x) - y @ x
    out = {}
    for m, i in at.items():
        mine = slice(i * k, i * k + rounds[0].classes)
        z = x.copy()
        z[mine] = 0.0
        z = _nonneg(a, y, z, 60, skip=mine)
        error = float(inv[mine, mine].sum()) ** 0.5
        out[m] = (float(x[mine].sum()), float(0.5 * z @ (a @ z) - y @ z - best), error)
    return out


def lazy_nodes(rounds: list[RoundSignal]) -> set[str]:
    seen: dict[str, int] = {}
    for r in rounds:
        for g in r.groups:
            for m in g:
                seen[m] = seen.get(m, 0) + 1
    copied = {m for m in copiers(rounds) if seen[m] >= MIN_ROUNDS} if rounds else set()
    # Borrowed progress would be credited to a copier's groups, so judge volume without those groups.
    clean = []
    for r in rounds:
        keep = [i for i, g in enumerate(r.groups) if not copied & set(g)]
        if keep:
            c = r.classes
            clean.append(RoundSignal([r.groups[i] for i in keep], c, r.gram[:c, :c], r.dots[keep, :c], r.norms[keep], r.size))
    est = volumes(clean)
    judged = {m: sum(m in g for r in clean for g in r.groups) for m in est}
    if len(est) < 3:
        return copied
    volume = float(np.median([v for v, _, _ in est.values()]))
    evidence = float(np.median([e for _, e, _ in est.values()]))
    if evidence < MIN_EVIDENCE:
        return copied
    return copied | {
        m for m, (v, e, error) in est.items()
        if judged[m] >= MIN_ROUNDS
        and v < VOLUME_BELOW * volume
        and e < EVIDENCE_BELOW * evidence
        and volume - v > VOLUME_SIGMAS * error  # measured well enough for this very node
    }
