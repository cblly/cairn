"""Renyi-DP accounting for the Poisson-subsampled Gaussian mechanism, and a persistent ledger.

The RDP of the sampled Gaussian mechanism follows Mironov, Talwar & Zhang (2019): integer
orders use the exact binomial sum, fractional orders the two-sided series of the same paper.
RDP is converted to (epsilon, delta) with the tight bound of Balle et al. (2020) / Canonne,
Kamath & Steinke (2020):

    eps = rdp(a) + log((a-1)/a) - (log(delta) + log(a)) / (a-1),  minimised over orders a.

The accounting assumes Poisson sampling with add/remove-one-record adjacency, which is what
`cairn.ml.training.train_private` implements.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from cairn.filelock import file_lock

ORDERS: tuple[float, ...] = tuple(
    [1 + x / 10.0 for x in range(1, 100)] + [float(a) for a in range(12, 64)] + [128.0, 256.0, 512.0]
)


class PrivacyError(Exception):
    """Base class for accounting failures."""


class BudgetExceeded(PrivacyError):
    """A charge would push a dataset past its epsilon limit. Nothing was charged."""


class LedgerCorruptError(PrivacyError):
    """The ledger file is unreadable or inconsistent. Training must not proceed."""


# ------------------------------------------------------------------ log-space helpers


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def _log_sub(a: float, b: float) -> float:
    """log(exp(a) - exp(b)) for a > b."""
    if b == -math.inf:
        return a
    if a == b:
        return -math.inf
    if a < b:
        raise ValueError("log_sub needs a >= b")
    return a + math.log1p(-math.exp(b - a))


def _log_erfc(x: float) -> float:
    if x < 20.0:
        return math.log(math.erfc(x))
    # asymptotic expansion, relative error < 1e-12 for x >= 20
    x2 = x * x
    series = 1 - 1 / (2 * x2) + 3 / (4 * x2**2) - 15 / (8 * x2**3)
    return -x2 - math.log(x) - 0.5 * math.log(math.pi) + math.log(series)


def _log_comb(n: float, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _log_a_int(q: float, sigma: float, alpha: int) -> float:
    log_a = -math.inf
    lq, l1q = math.log(q), math.log1p(-q)
    for k in range(alpha + 1):
        term = (
            _log_comb(alpha, k)
            + k * lq
            + (alpha - k) * l1q
            + (k * k - k) / (2.0 * sigma**2)
        )
        log_a = _log_add(log_a, term)
    return log_a


def _log_a_frac(q: float, sigma: float, alpha: float) -> float:
    """log A_alpha for fractional alpha (Mironov et al. 2019, Sec. 3.3), as in TF-Privacy."""
    log_a0, log_a1 = -math.inf, -math.inf
    i = 0
    z0 = sigma**2 * math.log(1 / q - 1) + 0.5
    lq, l1q = math.log(q), math.log1p(-q)
    floor_alpha = math.floor(alpha)
    while True:
        log_coef = math.lgamma(alpha + 1) - math.lgamma(i + 1) - math.lgamma(alpha - i + 1)
        positive = (max(0, i - 1 - floor_alpha) % 2) == 0  # sign of binom(alpha, i)
        j = alpha - i
        log_t0 = log_coef + i * lq + j * l1q
        log_t1 = log_coef + j * lq + i * l1q
        log_e0 = math.log(0.5) + _log_erfc((i - z0) / (math.sqrt(2) * sigma))
        log_e1 = math.log(0.5) + _log_erfc((z0 - j) / (math.sqrt(2) * sigma))
        log_s0 = log_t0 + (i * i - i) / (2 * sigma**2) + log_e0
        log_s1 = log_t1 + (j * j - j) / (2 * sigma**2) + log_e1
        if positive:
            log_a0 = _log_add(log_a0, log_s0)
            log_a1 = _log_add(log_a1, log_s1)
        else:
            log_a0 = _log_sub(log_a0, log_s0)
            log_a1 = _log_sub(log_a1, log_s1)
        i += 1
        if max(log_s0, log_s1) < -30 and i > alpha:
            break
        if i > 100_000:
            raise PrivacyError("RDP series did not converge")
    return _log_add(log_a0, log_a1)


def _rdp_one(q: float, sigma: float, alpha: float) -> float:
    if q == 0:
        return 0.0
    if sigma == 0:
        return math.inf
    if q == 1.0:
        return alpha / (2.0 * sigma**2)
    if math.isinf(alpha):
        return math.inf
    if float(alpha).is_integer():
        log_a = _log_a_int(q, sigma, int(alpha))
    else:
        log_a = _log_a_frac(q, sigma, alpha)
    return max(0.0, log_a / (alpha - 1.0))


@lru_cache(maxsize=4096)
def _rdp_cached(q: float, sigma: float, orders: tuple[float, ...]) -> tuple[float, ...]:
    out = []
    for a in orders:
        try:
            out.append(_rdp_one(q, sigma, a))
        except (OverflowError, ValueError):
            out.append(math.inf)
    return tuple(out)


def compute_rdp(
    sample_rate: float, noise_multiplier: float, steps: int, orders: Sequence[float] = ORDERS
) -> list[float]:
    """RDP of `steps` compositions of the sampled Gaussian mechanism at each order."""
    _check_params(sample_rate, noise_multiplier, steps)
    per = _rdp_cached(float(sample_rate), float(noise_multiplier), tuple(float(a) for a in orders))
    return [steps * r for r in per]


def rdp_to_epsilon(rdp: Sequence[float], delta: float, orders: Sequence[float] = ORDERS) -> float:
    """Tight RDP -> (eps, delta) conversion, minimised over the orders."""
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0, 1)")
    if len(rdp) != len(orders):
        raise ValueError("rdp and orders differ in length")
    best = math.inf
    for a, r in zip(orders, rdp, strict=True):
        if a <= 1 or not math.isfinite(r):
            continue
        eps = r + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        best = min(best, eps)
    return max(0.0, best)


def _check_params(sample_rate: float, noise_multiplier: float, steps: int) -> None:
    if not (isinstance(sample_rate, (int, float)) and 0 < sample_rate <= 1):
        raise ValueError("sample_rate must be in (0, 1]")
    if not (isinstance(noise_multiplier, (int, float)) and noise_multiplier > 0):
        raise ValueError("noise_multiplier must be positive")
    if not math.isfinite(noise_multiplier) or not math.isfinite(sample_rate):
        raise ValueError("non-finite parameter")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a non-negative integer")


def epsilon(sample_rate: float, noise_multiplier: float, steps: int, delta: float) -> float:
    """(eps, delta)-DP guarantee of `steps` Poisson-subsampled Gaussian steps."""
    if steps == 0:
        _check_params(sample_rate, noise_multiplier, steps)
        return 0.0
    return rdp_to_epsilon(compute_rdp(sample_rate, noise_multiplier, steps), delta)


# ------------------------------------------------------------------------- ledger

_FP_RE = re.compile(r"^[0-9a-zA-Z._:-]{1,256}$")


class PrivacyLedger:
    """Per-dataset privacy spend, composed as RDP per order across every job.

    The file is the source of truth: each call re-reads it under a lock, so several
    processes may share one ledger. Any unreadable or inconsistent file raises
    LedgerCorruptError; the ledger never silently resets to zero.
    """

    VERSION = 1

    def __init__(self, path: str | os.PathLike[str], max_epsilon: float, delta: float):
        if not (isinstance(max_epsilon, (int, float)) and max_epsilon > 0):
            raise ValueError("max_epsilon must be positive")
        if not (0 < delta < 1):
            raise ValueError("delta must be in (0, 1)")
        self.path = Path(path)
        self.max_epsilon = float(max_epsilon)
        self.delta = float(delta)
        self.orders = ORDERS

    # -- file io
    def _load(self) -> dict[str, list[float]]:
        if not self.path.exists():
            return {}
        try:
            raw = self.path.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except (OSError, ValueError) as e:
            raise LedgerCorruptError(f"cannot read ledger {self.path}: {e}") from e
        if not isinstance(doc, dict) or doc.get("version") != self.VERSION:
            raise LedgerCorruptError("unknown ledger format")
        if doc.get("orders") != list(self.orders):
            raise LedgerCorruptError("ledger orders do not match this version")
        data = doc.get("datasets")
        if not isinstance(data, dict):
            raise LedgerCorruptError("ledger has no datasets table")
        out: dict[str, list[float]] = {}
        for fp, vec in data.items():
            if not isinstance(fp, str) or not _FP_RE.match(fp):
                raise LedgerCorruptError("bad dataset key")
            if not isinstance(vec, list) or len(vec) != len(self.orders):
                raise LedgerCorruptError("bad RDP vector length")
            for v in vec:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise LedgerCorruptError("bad RDP entry")
                if not math.isfinite(v) or v < 0:
                    raise LedgerCorruptError("RDP entries must be finite and non-negative")
            out[fp] = [float(v) for v in vec]
        return out

    def _store(self, data: dict[str, list[float]]) -> None:
        doc = {"version": self.VERSION, "delta": self.delta, "orders": list(self.orders),
               "datasets": data}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, allow_nan=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _check_fp(dataset_fp: str) -> None:
        if not isinstance(dataset_fp, str) or not _FP_RE.match(dataset_fp):
            raise ValueError("dataset fingerprint must be a short plain string")

    # -- api
    def spent(self, dataset_fp: str) -> float:
        """Epsilon spent so far on this dataset at the ledger's delta."""
        self._check_fp(dataset_fp)
        with file_lock(self.path):
            vec = self._load().get(dataset_fp)
        if vec is None:
            return 0.0
        return rdp_to_epsilon(vec, self.delta, self.orders)

    def charge(
        self, dataset_fp: str, sample_rate: float, noise_multiplier: float, steps: int
    ) -> float:
        """Add the cost of `steps` DP-SGD steps. Returns the new total epsilon.

        Raises BudgetExceeded, leaving the ledger untouched, if the total would pass the limit.
        """
        self._check_fp(dataset_fp)
        add = compute_rdp(sample_rate, noise_multiplier, steps, self.orders)
        with file_lock(self.path):
            data = self._load()
            old = data.get(dataset_fp, [0.0] * len(self.orders))
            new = [a + b for a, b in zip(old, add, strict=True)]
            total = rdp_to_epsilon(new, self.delta, self.orders) if any(new) else 0.0
            if not (total <= self.max_epsilon):  # also catches NaN
                raise BudgetExceeded(
                    f"epsilon would reach {total:.4g}, limit is {self.max_epsilon:.4g}"
                )
            if steps > 0:
                if not all(math.isfinite(v) for v in new):
                    raise BudgetExceeded("privacy loss is unbounded at some orders")
                data[dataset_fp] = new
                self._store(data)
        return total
