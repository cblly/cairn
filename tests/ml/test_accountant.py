import json
import math
import subprocess
import sys
import textwrap

import pytest
from scipy import integrate, optimize, stats

import cairn.privacy.accountant as acc
from cairn.privacy.accountant import (
    ORDERS,
    BudgetExceeded,
    LedgerCorruptError,
    PrivacyLedger,
    compute_rdp,
    epsilon,
    rdp_to_epsilon,
)


def numeric_log_a(q, sigma, alpha):
    """A_alpha = E_{z~N(0,s^2)}[((1-q) + q*exp((2z-1)/(2s^2)))^alpha], by quadrature."""

    def f(z):
        t = math.log(q) + (2 * z - 1) / (2 * sigma**2)
        inner = max(t, math.log1p(-q)) + math.log1p(math.exp(-abs(t - math.log1p(-q))))
        return math.exp(-z * z / (2 * sigma**2) - 0.5 * math.log(2 * math.pi * sigma**2) + alpha * inner)

    lo, hi = -15 * sigma, 1 + alpha * sigma**2 + 15 * sigma
    pts = [0.0, 0.5 + sigma**2 * math.log((1 - q) / q) if q < 1 else 0.0, 1 + (alpha - 1) * sigma**2]
    v, _ = integrate.quad(f, lo, hi, limit=1000, epsabs=0, epsrel=1e-12, points=sorted(set(pts)))
    return math.log(v)


def numeric_log_b(q, sigma, alpha):
    """Reverse direction: E_{z~mixture}[(mu0/mu)^alpha] (must not exceed the forward one)."""

    def f(z):
        m0 = math.exp(-z * z / (2 * sigma**2))
        m1 = math.exp(-((z - 1) ** 2) / (2 * sigma**2))
        mu = (1 - q) * m0 + q * m1
        return mu / math.sqrt(2 * math.pi * sigma**2) * (m0 / mu) ** alpha

    lim = 12 * sigma + 4 * alpha * sigma
    v, _ = integrate.quad(f, -lim, lim + 1, limit=800, epsabs=0, epsrel=1e-12)
    return math.log(v)


GRID = [(0.01, 1.0), (0.05, 0.8), (0.2, 2.0), (0.002, 0.7), (0.5, 1.5)]


@pytest.mark.parametrize("q,sigma", GRID)
@pytest.mark.parametrize("alpha", [2.0, 3.0, 5.0, 8.0, 1.5, 2.5, 7.3, 12.7])
def test_rdp_matches_numerical_integration(q, sigma, alpha):
    if alpha * (alpha - 1) / (2 * sigma**2) > 300:  # beyond double-precision quadrature
        pytest.skip("integrand overflows float64")
    want = numeric_log_a(q, sigma, alpha) / (alpha - 1)
    got = acc._rdp_one(q, sigma, alpha)
    assert got == pytest.approx(max(want, 0.0), rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("q,sigma", GRID[:3])
@pytest.mark.parametrize("alpha", [2.0, 4.0, 3.5])
def test_forward_direction_dominates(q, sigma, alpha):
    assert numeric_log_b(q, sigma, alpha) <= numeric_log_a(q, sigma, alpha) + 1e-9


def test_q_one_is_plain_gaussian():
    for sigma in (0.5, 1.0, 3.0):
        for a in (1.5, 2.0, 10.0, 33.3):
            assert acc._rdp_one(1.0, sigma, a) == a / (2 * sigma**2)


def test_integer_and_fractional_branches_agree_at_integers():
    for q, sigma in GRID:
        for a in (2, 4, 9):
            assert acc._log_a_int(q, sigma, a) == pytest.approx(
                acc._log_a_frac(q, sigma, a + 1e-7), rel=1e-5, abs=1e-9
            )


def test_small_q_asymptotics():
    # for q -> 0: rdp(alpha) ~ alpha * q^2 * (exp(1/sigma^2) - 1) / 2
    q, sigma = 1e-4, 1.5
    for a in (2, 3, 5):
        approx = a * q * q * (math.exp(1 / sigma**2) - 1) / 2
        assert acc._rdp_one(q, sigma, a) == pytest.approx(approx, rel=2e-3)


def test_zero_steps_and_monotonicity():
    assert epsilon(0.01, 1.0, 0, 1e-5) == 0.0
    base = epsilon(0.01, 1.0, 1000, 1e-5)
    assert epsilon(0.01, 1.0, 2000, 1e-5) > base
    assert epsilon(0.02, 1.0, 1000, 1e-5) > base
    assert epsilon(0.01, 0.8, 1000, 1e-5) > base
    assert epsilon(0.01, 1.0, 1000, 1e-7) > base
    assert epsilon(0.01, 2.0, 1000, 1e-5) < base


def test_gaussian_mechanism_limit_sound_and_close():
    """q=1, one step is the Gaussian mechanism. The RDP route must upper-bound the exact
    analytic-Gaussian epsilon (Balle & Wang 2018) and be within ~10% of it."""
    delta = 1e-5
    for sigma in (3.0, 5.0, 8.0):

        def d_of(e):
            return stats.norm.cdf(1 / (2 * sigma) - e * sigma) - math.exp(e) * stats.norm.cdf(
                -1 / (2 * sigma) - e * sigma
            )

        exact = optimize.brentq(lambda e: d_of(e) - delta, 0, 20)
        got = epsilon(1.0, sigma, 1, delta)
        assert got >= exact - 1e-9
        assert got <= exact * 1.10


def test_reference_value_tf_privacy():
    """DP-SGD on MNIST: N=60000, batch 256, sigma=1.1, 60 epochs, delta=1e-5.

    TF-Privacy documents eps ~= 3.01 (classic RDP conversion). We reproduce that, and the tight
    conversion used by default must be strictly better."""
    q, steps = 256 / 60000, int(60 * 60000 / 256)
    rdp = compute_rdp(q, 1.1, steps)
    classic = min(r - math.log(1e-5) / (a - 1) for a, r in zip(ORDERS, rdp, strict=True))
    assert classic == pytest.approx(3.01, abs=0.02)
    tight = epsilon(q, 1.1, steps, 1e-5)
    assert tight < classic
    assert tight == pytest.approx(2.5966, abs=2e-3)  # regression pin for this implementation


def test_composition_is_additive_in_rdp():
    a = compute_rdp(0.02, 1.2, 300)
    b = compute_rdp(0.02, 1.2, 500)
    c = compute_rdp(0.02, 1.2, 800)
    assert all(x + y == pytest.approx(z, rel=1e-12) for x, y, z in zip(a, b, c, strict=True))


def test_conversion_validates():
    with pytest.raises(ValueError):
        rdp_to_epsilon([1.0], 0.0, [2.0])
    with pytest.raises(ValueError):
        rdp_to_epsilon([1.0, 2.0], 1e-5, [2.0])
    assert rdp_to_epsilon([math.inf], 1e-5, [2.0]) == math.inf


@pytest.mark.parametrize(
    "args", [(0, 1.0, 5), (1.5, 1.0, 5), (0.1, 0, 5), (0.1, -1, 5), (0.1, 1.0, -1), (0.1, 1.0, 2.5),
             (float("nan"), 1.0, 5), (0.1, float("inf"), 5)]
)
def test_bad_inputs(args):
    with pytest.raises(ValueError):
        epsilon(*args, 1e-5)


def test_extreme_parameters_do_not_crash():
    assert epsilon(0.5, 0.31, 10_000, 1e-6) > 100
    assert epsilon(1e-6, 50.0, 10, 1e-6) < 0.05  # floor is log(1/delta)/(max_order-1)


# ---------------------------------------------------------------------------- ledger


def new_ledger(tmp_path, eps=8.0, delta=1e-5):
    return PrivacyLedger(tmp_path / "ledger.json", max_epsilon=eps, delta=delta)


def test_ledger_charges_compose_like_one_run(tmp_path):
    led = new_ledger(tmp_path)
    assert led.spent("ds") == 0.0
    e1 = led.charge("ds", 0.02, 1.0, 200)
    assert led.spent("ds") == pytest.approx(e1)
    e2 = led.charge("ds", 0.02, 1.0, 300)
    assert e2 > e1
    assert e2 == pytest.approx(epsilon(0.02, 1.0, 500, 1e-5), rel=1e-9)
    # a different job with other parameters composes at the RDP level (tighter than adding eps)
    e3 = led.charge("ds", 0.05, 1.5, 100)
    assert e3 < e2 + epsilon(0.05, 1.5, 100, 1e-5)
    assert led.spent("other") == 0.0
    # persists across instances
    assert new_ledger(tmp_path).spent("ds") == pytest.approx(e3)


def test_ledger_refuses_and_charges_nothing(tmp_path):
    led = new_ledger(tmp_path, eps=2.0)
    led.charge("ds", 0.02, 1.0, 100)
    before = (tmp_path / "ledger.json").read_bytes()
    spent = led.spent("ds")
    with pytest.raises(BudgetExceeded):
        led.charge("ds", 0.02, 1.0, 100_000)
    assert (tmp_path / "ledger.json").read_bytes() == before
    assert led.spent("ds") == spent
    # a first charge that is already too big leaves no entry behind
    with pytest.raises(BudgetExceeded):
        led.charge("fresh", 0.5, 0.31, 10_000)
    assert led.spent("fresh") == 0.0
    assert "fresh" not in json.loads(before)["datasets"]
    # and small charges still work afterwards
    led.charge("ds", 0.02, 1.0, 10)


def test_budget_is_exact_boundary(tmp_path):
    e = epsilon(0.02, 1.0, 400, 1e-5)
    led = new_ledger(tmp_path, eps=e)
    led.charge("ds", 0.02, 1.0, 400)  # exactly at the limit is allowed
    with pytest.raises(BudgetExceeded):
        led.charge("ds", 0.02, 1.0, 1)


def test_zero_step_charge_is_noop(tmp_path):
    led = new_ledger(tmp_path)
    assert led.charge("ds", 0.1, 1.0, 0) == 0.0
    assert not (tmp_path / "ledger.json").exists() or led.spent("ds") == 0.0


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{not json",
        "[]",
        '{"version": 2, "orders": [], "datasets": {}}',
        '{"version": 1, "orders": [1.1], "datasets": {}}',
        "NULLBYTES",
    ],
)
def test_ledger_fails_closed_on_corruption(tmp_path, content):
    p = tmp_path / "ledger.json"
    p.write_bytes(b"\x00" * 50 if content == "NULLBYTES" else content.encode())
    led = PrivacyLedger(p, 5.0, 1e-5)
    with pytest.raises(LedgerCorruptError):
        led.spent("ds")
    with pytest.raises(LedgerCorruptError):
        led.charge("ds", 0.1, 1.0, 10)
    assert p.read_bytes() == (b"\x00" * 50 if content == "NULLBYTES" else content.encode())


def test_ledger_rejects_tampered_entries(tmp_path):
    led = new_ledger(tmp_path)
    led.charge("ds", 0.02, 1.0, 100)
    p = tmp_path / "ledger.json"
    doc = json.loads(p.read_text())
    for mutate in (
        lambda d: d["datasets"]["ds"].__setitem__(0, -1.0),
        lambda d: d["datasets"]["ds"].pop(),
        lambda d: d["datasets"]["ds"].__setitem__(3, "x"),
        lambda d: d["datasets"].__setitem__("bad key!", d["datasets"]["ds"]),
        lambda d: d["datasets"].__setitem__("ds", None),
    ):
        d2 = json.loads(json.dumps(doc))
        mutate(d2)
        p.write_text(json.dumps(d2))
        with pytest.raises(LedgerCorruptError):
            led.spent("ds")
    p.write_text(json.dumps(doc))
    assert led.spent("ds") > 0
    for bad in (float("nan"), float("inf")):
        d2 = json.loads(json.dumps(doc))
        d2["datasets"]["ds"][2] = bad
        p.write_text(json.dumps(d2))  # json emits NaN / Infinity tokens
        with pytest.raises(LedgerCorruptError):
            led.spent("ds")


def test_ledger_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        PrivacyLedger(tmp_path / "l", 0, 1e-5)
    with pytest.raises(ValueError):
        PrivacyLedger(tmp_path / "l", 1.0, 0)
    led = new_ledger(tmp_path)
    with pytest.raises(ValueError):
        led.charge("../../etc", 0.1, 1.0, 1)
    with pytest.raises(ValueError):
        led.charge("ds", 0.1, 1.0, -1)


def test_write_failure_leaves_ledger_intact(tmp_path, monkeypatch):
    led = new_ledger(tmp_path)
    led.charge("ds", 0.02, 1.0, 100)
    p = tmp_path / "ledger.json"
    before = p.read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(acc.os, "replace", boom)
    with pytest.raises(OSError):
        led.charge("ds", 0.02, 1.0, 100)
    monkeypatch.undo()
    assert p.read_bytes() == before
    assert [f.name for f in tmp_path.iterdir() if f.suffix == ".tmp"] == []
    assert new_ledger(tmp_path).spent("ds") == led.spent("ds")


def test_concurrent_processes_lose_no_updates(tmp_path):
    script = textwrap.dedent(
        """
        import sys
        from cairn.privacy.accountant import PrivacyLedger
        led = PrivacyLedger(sys.argv[1], 1e6, 1e-5)
        for _ in range(6):
            led.charge("shared", 0.01, 1.0, 5)
        """
    )
    sp = tmp_path / "worker.py"
    sp.write_text(script)
    path = str(tmp_path / "ledger.json")
    procs = [subprocess.Popen([sys.executable, str(sp), path]) for _ in range(6)]
    assert [p.wait(timeout=180) for p in procs] == [0] * 6
    led = PrivacyLedger(path, 1e6, 1e-5)
    assert led.spent("shared") == pytest.approx(epsilon(0.01, 1.0, 6 * 6 * 5, 1e-5), rel=1e-9)


def test_concurrent_processes_cannot_jointly_overspend(tmp_path):
    one = epsilon(0.02, 1.0, 100, 1e-5)
    limit = epsilon(0.02, 1.0, 300, 1e-5)  # room for 3 of the 6 attempts
    script = textwrap.dedent(
        """
        import sys
        from cairn.privacy.accountant import PrivacyLedger, BudgetExceeded
        led = PrivacyLedger(sys.argv[1], float(sys.argv[2]), 1e-5)
        try:
            led.charge("ds", 0.02, 1.0, 100)
            print("OK")
        except BudgetExceeded:
            print("REFUSED")
        """
    )
    sp = tmp_path / "w.py"
    sp.write_text(script)
    path = str(tmp_path / "ledger.json")
    procs = [
        subprocess.Popen([sys.executable, str(sp), path, repr(limit)], stdout=subprocess.PIPE, text=True)
        for _ in range(6)
    ]
    outs = [p.communicate(timeout=180)[0].strip() for p in procs]
    assert outs.count("OK") == 3 and outs.count("REFUSED") == 3
    assert PrivacyLedger(path, limit, 1e-5).spent("ds") <= limit + 1e-12
    assert one < limit
