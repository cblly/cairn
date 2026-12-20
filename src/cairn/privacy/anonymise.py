"""k-anonymity (and optional l-diversity) for CSV files.

Pipeline: drop direct identifiers, globally recode quasi-identifiers (numeric binning,
categorical grouping) with a Datafly-style search that coarsens the most diverse column until
few enough rows are outliers, suppress the rows that remain in undersized (or insufficiently
diverse) classes, then re-read the written file and verify it really is k-anonymous before
moving it into place.

This is de-identification, not a proof of privacy: k-anonymity does not stop attribute
disclosure (use l-diversity), and does not hold up against an adversary with rich outside data.
"""

from __future__ import annotations

import csv
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPRESSED = "*"
OTHER = "*other*"
_MISSING = "?"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
_PHONE_RE = re.compile(r"^\+?[\d][\d\s().-]{6,19}$")
_ID_NAME_RE = re.compile(
    r"(^|[^a-z])(id|uuid|guid|ssn|nin|passport|email|e-mail|phone|mobile|tel|name|surname|"
    r"address|postcode|zip|ip|license|licence|account|iban|nhs)([^a-z]|$)",
    re.IGNORECASE,
)


class AnonymisationError(ValueError):
    """The input cannot be anonymised as requested, or verification of the output failed."""


@dataclass
class AnonymiseReport:
    rows_in: int
    rows_out: int
    rows_suppressed: int
    k: int
    l: int  # noqa: E741
    dropped: list[str]
    quasi: list[str]
    sensitive: str | None
    generalisation: dict[str, str]  # column -> description of the final level
    classes: int
    smallest_class: int
    min_sensitive_diversity: int | None
    warnings: list[str] = field(default_factory=list)
    verified: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"rows: {self.rows_in} in, {self.rows_out} out, {self.rows_suppressed} suppressed",
            f"k = {self.k}, smallest class = {self.smallest_class}, classes = {self.classes}",
            f"dropped: {', '.join(self.dropped) or 'none'}",
        ]
        for col, desc in self.generalisation.items():
            lines.append(f"  {col}: {desc}")
        if self.sensitive:
            lines.append(
                f"l = {self.l} on '{self.sensitive}', weakest class has "
                f"{self.min_sensitive_diversity} distinct values"
            )
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


# ----------------------------------------------------------------------- generalisers


def _try_float(s: str) -> float | None:
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _nice(x: float) -> float:
    if x <= 0:
        return 1.0
    exp = math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        w = m * 10.0**exp
        if w >= x * (1 - 1e-12):
            return w
    return 10.0 ** (exp + 1)


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.6g}"


class _Numeric:
    kind = "numeric"

    def __init__(self, values: list[str]):
        self.vals = [_try_float(v) for v in values]
        nums = [v for v in self.vals if v is not None]
        self.all_int = all(float(v).is_integer() for v in nums)
        lo, hi = (min(nums), max(nums)) if nums else (0.0, 0.0)
        self.lo = lo
        widths: list[float] = []
        span = hi - lo
        if span > 0:
            for bins in (64, 32, 16, 8, 4, 2):
                w = _nice(span / bins)
                if self.all_int:
                    w = max(1.0, w)
                if not widths or w > widths[-1]:
                    widths.append(w)
        self.widths = widths
        self.raw = values

    @property
    def top(self) -> int:
        return len(self.widths) + 1  # level 0 raw, 1..len(widths) bins, top = suppressed

    def apply(self, level: int) -> list[str]:
        if level == 0:
            return [r if r != "" else _MISSING for r in self.raw]
        if level >= self.top:
            return [SUPPRESSED] * len(self.raw)
        w = self.widths[level - 1]
        base = math.floor(self.lo / w) * w
        out = []
        for v in self.vals:
            if v is None:
                out.append(_MISSING)
                continue
            a = base + math.floor((v - base) / w) * w
            out.append(f"[{_fmt(a)}, {_fmt(a + w)})")
        return out

    def describe(self, level: int) -> str:
        if level == 0:
            return "unchanged"
        if level >= self.top:
            return "fully suppressed"
        return f"binned, width {_fmt(self.widths[level - 1])}"


class _Categorical:
    kind = "categorical"

    def __init__(self, values: list[str], k: int):
        self.raw = [v if v != "" else _MISSING for v in values]
        self.counts = Counter(self.raw)
        n = len(values)
        thresholds: list[int] = []
        t = k
        while t <= 2 * n:
            thresholds.append(t)
            t *= 2
        self.thresholds = thresholds  # level i (>=1) merges values with count < thresholds[i-1]

    @property
    def top(self) -> int:
        return len(self.thresholds) + 1

    def apply(self, level: int) -> list[str]:
        if level == 0:
            return list(self.raw)
        if level >= self.top:
            return [SUPPRESSED] * len(self.raw)
        thr = self.thresholds[level - 1]
        return [v if self.counts[v] >= thr else OTHER for v in self.raw]

    def describe(self, level: int) -> str:
        if level == 0:
            return "unchanged"
        if level >= self.top:
            return "fully suppressed"
        return f"values seen fewer than {self.thresholds[level - 1]} times grouped as {OTHER}"


# ------------------------------------------------------------------------- analysis


def _classes(
    rows_q: list[tuple[str, ...]], sens: list[str] | None
) -> dict[tuple[str, ...], list[int]]:
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, key in enumerate(rows_q):
        groups[key].append(i)
    return groups


def _bad_rows(
    groups: dict[tuple[str, ...], list[int]], sens: list[str] | None, k: int, l: int  # noqa: E741
) -> set[int]:
    bad: set[int] = set()
    for idx in groups.values():
        if len(idx) < k or (sens is not None and len({sens[i] for i in idx}) < l):
            bad.update(idx)
    return bad


def _identifier_warnings(
    header: list[str],
    table: dict[str, list[str]],
    quasi_numeric: set[str],
    sensitive: str | None,
    quasi: list[str],
) -> list[str]:
    warns: list[str] = []
    n = len(next(iter(table.values()))) if table else 0
    for col in header:
        vals = [v for v in table[col] if v != ""]
        if not vals:
            continue
        role = "quasi-identifier" if col in quasi else "kept column"
        if sum(bool(_EMAIL_RE.match(v)) for v in vals) >= 0.5 * len(vals):
            warns.append(f"column '{col}' looks like email addresses (undeclared identifier)")
            continue
        if sum(bool(_PHONE_RE.match(v)) and sum(c.isdigit() for c in v) >= 7 for v in vals) >= 0.5 * len(vals) and (
            any(c in v for v in vals[:50] for c in "+-() .") or all(len(v) >= 10 for v in vals[:50])
        ):
            warns.append(f"column '{col}' looks like phone numbers (undeclared identifier)")
            continue
        if col in quasi_numeric or col == sensitive:
            continue
        distinct = len(set(vals))
        if n >= 10 and distinct / len(vals) >= 0.9:
            warns.append(
                f"{role} '{col}' is nearly unique ({distinct}/{len(vals)} distinct values) "
                "and may identify individuals"
            )
        elif _ID_NAME_RE.search(col) and col not in quasi:
            warns.append(f"column name '{col}' suggests an identifier; consider dropping it")
    return warns


# --------------------------------------------------------------------------- main


def anonymise_csv(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    drop: Sequence[str],
    quasi: Sequence[str] | Mapping[str, str | None],
    k: int,
    sensitive: str | None = None,
    l: int = 1,  # noqa: E741
    max_suppression: float = 0.05,
) -> AnonymiseReport:
    """Write a k-anonymous copy of `src` to `dst` and report what was done.

    quasi: column names, or {name: "numeric"|"categorical"|None} to force a treatment
        (default: numeric if every non-blank value parses as a number).
    max_suppression: fraction of rows the search may delete before it generalises further.
    The output file is created only after the written file has been re-read and verified.
    """
    src_p, dst_p = Path(src), Path(dst)
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise AnonymisationError("k must be an integer >= 2")
    if isinstance(l, bool) or not isinstance(l, int) or l < 1:
        raise AnonymisationError("l must be an integer >= 1")
    if l > 1 and sensitive is None:
        raise AnonymisationError("l-diversity needs a sensitive column")
    if not 0 <= max_suppression < 1:
        raise AnonymisationError("max_suppression must be in [0, 1)")
    if src_p.resolve() == dst_p.resolve():
        raise AnonymisationError("source and destination must differ")
    if not isinstance(quasi, Mapping) and len(set(quasi)) != len(list(quasi)):
        raise AnonymisationError("duplicate column names in drop or quasi")
    quasi_spec = dict(quasi) if isinstance(quasi, Mapping) else {q: None for q in quasi}
    quasi_cols = list(quasi_spec)
    drop_cols = list(drop)
    if not quasi_cols:
        raise AnonymisationError("declare at least one quasi-identifier")
    if len(set(quasi_cols)) != len(quasi_cols) or len(set(drop_cols)) != len(drop_cols):
        raise AnonymisationError("duplicate column names in drop or quasi")

    with open(src_p, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            raise AnonymisationError("csv is empty") from None
        rows = []
        for lineno, r in enumerate(reader, start=2):
            if not r:
                continue
            if len(r) != len(header):
                raise AnonymisationError(f"line {lineno}: expected {len(header)} fields, got {len(r)}")
            rows.append(r)
    if len(set(header)) != len(header):
        raise AnonymisationError("duplicate column names in header")
    for c in [*drop_cols, *quasi_cols, *([sensitive] if sensitive else [])]:
        if c not in header:
            raise AnonymisationError(f"column '{c}' not in csv")
    if set(drop_cols) & set(quasi_cols):
        raise AnonymisationError("a column cannot be both dropped and a quasi-identifier")
    if sensitive and (sensitive in drop_cols or sensitive in quasi_cols):
        raise AnonymisationError("the sensitive column cannot be dropped or a quasi-identifier")
    n_in = len(rows)
    if n_in < k:
        raise AnonymisationError(f"only {n_in} rows; cannot reach k={k}")

    table = {c: [r[i] for r in rows] for i, c in enumerate(header)}
    kept_header = [c for c in header if c not in drop_cols]

    gens: dict[str, _Numeric | _Categorical] = {}
    for c in quasi_cols:
        want = quasi_spec[c]
        vals = table[c]
        if want not in (None, "numeric", "categorical"):
            raise AnonymisationError(f"unknown treatment {want!r} for '{c}'")
        numericish = all(v == "" or _try_float(v) is not None for v in vals) and any(v != "" for v in vals)
        if want == "numeric" and not numericish:
            raise AnonymisationError(f"column '{c}' is not numeric")
        use_numeric = numericish if want is None else want == "numeric"
        gens[c] = _Numeric(vals) if use_numeric else _Categorical(vals, k)
    quasi_numeric = {c for c, g in gens.items() if isinstance(g, _Numeric)}
    warnings = _identifier_warnings(kept_header, table, quasi_numeric, sensitive, quasi_cols)

    sens = table[sensitive] if sensitive else None
    levels = dict.fromkeys(quasi_cols, 0)
    cache: dict[tuple[str, int], list[str]] = {}

    def column(c: str) -> list[str]:
        key = (c, levels[c])
        if key not in cache:
            cache[key] = gens[c].apply(levels[c])
        return cache[key]

    while True:
        cols = [column(c) for c in quasi_cols]
        keys = [tuple(col[i] for col in cols) for i in range(n_in)]
        groups = _classes(keys, sens)
        bad = _bad_rows(groups, sens, k, l)
        if len(bad) <= max_suppression * n_in:
            break
        movable = [c for c in quasi_cols if levels[c] < gens[c].top]
        if not movable:
            break
        pick = max(movable, key=lambda c: (len(set(column(c))), -levels[c]))
        levels[pick] += 1
    if len(bad) == n_in:
        raise AnonymisationError(
            f"cannot reach k={k}"
            + (f" with l={l}" if l > 1 else "")
            + " even with every quasi-identifier fully generalised"
        )
    keep = [i for i in range(n_in) if i not in bad]
    cols_final = {c: column(c) for c in quasi_cols}
    col_index = {c: header.index(c) for c in kept_header}

    out_rows: list[list[str]] = []
    for i in keep:
        row = []
        for c in kept_header:
            row.append(cols_final[c][i] if c in cols_final else rows[i][col_index[c]])
        out_rows.append(row)

    fd, tmp = tempfile.mkstemp(prefix=dst_p.name + ".", suffix=".tmp", dir=dst_p.parent or ".")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(kept_header)
            w.writerows(out_rows)
        stats = _verify_file(Path(tmp), kept_header, quasi_cols, sensitive, k, l)
        os.replace(tmp, dst_p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

    return AnonymiseReport(
        rows_in=n_in,
        rows_out=len(keep),
        rows_suppressed=n_in - len(keep),
        k=k,
        l=l,
        dropped=drop_cols,
        quasi=quasi_cols,
        sensitive=sensitive,
        generalisation={c: gens[c].describe(levels[c]) for c in quasi_cols},
        classes=stats[0],
        smallest_class=stats[1],
        min_sensitive_diversity=stats[2],
        warnings=warnings,
        verified=True,
    )


def _verify_file(
    path: Path, expect_header: list[str], quasi: list[str], sensitive: str | None, k: int, l: int  # noqa: E741
) -> tuple[int, int, int | None]:
    """Re-read what was written and check k-anonymity (and l-diversity). Raises if violated."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != expect_header:
            raise AnonymisationError("verification failed: header changed")
        qi = [header.index(c) for c in quasi]
        si = header.index(sensitive) if sensitive else None
        sizes: Counter[tuple[str, ...]] = Counter()
        sens_vals: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for r in reader:
            key = tuple(r[i] for i in qi)
            sizes[key] += 1
            if si is not None:
                sens_vals[key].add(r[si])
    if not sizes:
        raise AnonymisationError("verification failed: no rows survive")
    smallest = min(sizes.values())
    if smallest < k:
        raise AnonymisationError(f"verification failed: a class of size {smallest} < k={k}")
    min_div = None
    if si is not None:
        min_div = min(len(v) for v in sens_vals.values())
        if min_div < l:
            raise AnonymisationError(f"verification failed: a class has {min_div} < l={l} values")
    return len(sizes), smallest, min_div
