"""Core system invariants, checked on randomly generated (out-of-sample) term
sheets with Hypothesis. Each test states one non-negotiable property.

Default profile: 150 examples per property, derandomised (reproducible in CI).
Run ``pytest --hypothesis-profile=thorough`` for 2000 examples each.
"""

import math
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.batch import PackedPlans, price_batch, solve_yields_batch
from bondengine.cashflows import YieldConvention, build_plan
from bondengine.daycount import DayCount
from bondengine.pricing import discount_terms, price_from_yield, yield_from_clean_price, yield_from_dirty_price
from bondengine.reference import reference_dirty_price, reference_yield
from bondengine.schedule import build_schedule

from ..conftest import bond_and_settlement, conventions, yields


def _plan(bs, conv):
    bond, settle = bs
    return build_plan(bond, settle, conv)


@given(bond_and_settlement(), conventions, yields)
def test_price_yield_round_trip(bs, conv, y):
    """INV-1: yield -> price -> yield recovers the yield to 1e-10 (absolute)."""
    plan = _plan(bs, conv)
    res = price_from_yield(plan, y)
    back = yield_from_clean_price(plan, res.clean_price)
    assert back.yield_to_maturity == pytest.approx(y, abs=1e-10)


@given(bond_and_settlement(), conventions, yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex(bs, conv, y, dy):
    """INV-2: P(y) strictly decreasing; convexity > 0 (option-free bonds)."""
    plan = _plan(bs, conv)
    lo, mid, hi = (price_from_yield(plan, v).dirty_price for v in (y - dy, y, y + dy))
    assert lo > mid > hi
    assert lo + hi - 2 * mid > -1e-9 * mid  # discrete convexity (tolerance for rounding)
    assert price_from_yield(plan, y).convexity > 0


@given(bond_and_settlement(), conventions, yields)
def test_dirty_equals_clean_plus_accrued(bs, conv, y):
    """INV-3: dirty = clean + accrued, accrued >= 0."""
    res = price_from_yield(_plan(bs, conv), y)
    assert res.accrued_interest >= 0
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)


@given(bond_and_settlement(), conventions)
def test_accrued_zero_on_period_start_and_bounded(bs, conv):
    """INV-4: accrued is 0 on an accrual start and never exceeds rate * year-fraction bound."""
    bond, settle = bs
    plan = build_plan(bond, settle, conv)
    for p in build_schedule(bond):
        if p.accrual_start == settle:
            assert plan.accrued == 0
    # bound: rate * 100 * (period length in years, generous 1.1x for 30/360 / ACT/360 quirks)
    current = next(p for p in build_schedule(bond) if p.accrual_end > settle)
    if bond.frequency:
        bound = float(bond.coupon_rate) * 100 * ((current.ref_end - current.ref_start).days / 360) * 1.1
        assert plan.accrued <= bound + 1e-12


@given(bond_and_settlement(), conventions, st.floats(-0.01, 0.20))
def test_analytic_risk_matches_finite_differences(bs, conv, y):
    """INV-5: modified duration, convexity and DV01 equal central finite differences."""
    plan = _plan(bs, conv)
    res = price_from_yield(plan, y)
    h = 1e-5
    up, dn = discount_terms(plan, y + h)[0], discount_terms(plan, y - h)[0]
    p = res.dirty_price
    fd_dur = -(up - dn) / (2 * h) / p
    fd_cvx = (up + dn - 2 * p) / (h * h) / p
    assert res.modified_duration == pytest.approx(fd_dur, rel=1e-6, abs=1e-8)
    assert res.convexity == pytest.approx(fd_cvx, rel=1e-3, abs=1e-3)
    assert res.dv01 == pytest.approx(res.modified_duration * p * 1e-4, rel=1e-12)
    assert res.yield_elasticity == pytest.approx(-res.modified_duration * y, rel=1e-12, abs=1e-15)


@given(bond_and_settlement(max_years=30), conventions, st.floats(-0.01, 0.20))
def test_float64_matches_50_digit_reference(bs, conv, y):
    """INV-6 (numerical parity): float64 dirty price within 1e-9 of the 50-digit Decimal engine."""
    plan = _plan(bs, conv)
    fast = price_from_yield(plan, y).dirty_price
    exact = float(reference_dirty_price(plan, repr(y)))
    assert fast == pytest.approx(exact, rel=1e-12, abs=1e-9)


@given(st.lists(st.tuples(bond_and_settlement(), conventions, yields), min_size=1, max_size=40))
def test_vectorised_engine_matches_scalar(items):
    """INV-7: NumPy batch engine == scalar engine (price, risk, and solved yield)."""
    plans = [_plan(bs, conv) for bs, conv, _ in items]
    ys = np.array([y for _, _, y in items])
    packed = PackedPlans.pack(plans)
    out = price_batch(packed, ys)
    for i, plan in enumerate(plans):
        ref = price_from_yield(plan, ys[i])
        assert out["dirty_price"][i] == pytest.approx(ref.dirty_price, rel=1e-12, abs=1e-10)
        assert out["modified_duration"][i] == pytest.approx(ref.modified_duration, rel=1e-10, abs=1e-12)
        assert out["convexity"][i] == pytest.approx(ref.convexity, rel=1e-10, abs=1e-10)
    solved, _, ok = solve_yields_batch(packed, out["dirty_price"])
    # A plan whose every flow is paid at settlement (exponents all 0) has a price
    # independent of yield: the yield is not identifiable and BOTH engines reject it.
    identifiable = np.array([any(x > 0 for x in p.exponents) for p in plans])
    assert (ok == identifiable).all()
    np.testing.assert_allclose(solved[ok], ys[ok], rtol=0, atol=1e-10)


@given(bond_and_settlement(), conventions, yields)
def test_deterministic_bit_for_bit(bs, conv, y):
    """INV-8: identical inputs give bit-identical outputs (no hidden state, no randomness)."""
    bond, settle = bs
    build_plan.cache_clear()
    a = price_from_yield(build_plan(bond, settle, conv), y)
    build_plan.cache_clear()
    b = price_from_yield(build_plan(bond, settle, conv), y)
    assert a == b


@given(bond_and_settlement(), yields)
def test_pull_to_par(bs, y):
    """INV-9: one day before maturity the clean price is within a day's carry of redemption."""
    bond, _ = bs
    assume(bond.maturity_date - bond.issue_date > timedelta(days=2))
    plan = build_plan(bond, bond.maturity_date - timedelta(days=1), YieldConvention.ANNUAL_ACT365)
    res = price_from_yield(plan, y)
    # remaining value ~ final flow discounted for ~1 day (business-day roll adds <= ~7 days)
    final_flow = plan.amounts[-1]
    assert abs(res.dirty_price - final_flow) <= final_flow * (abs(math.log1p(y)) * 10 / 365 + 1e-12)


@st.composite
def regular_bonds(draw):
    """Coupon bonds whose issue date sits exactly on the schedule (no stub)."""
    from bondengine.bond import Bond
    from bondengine.calendar import add_months, is_month_end

    freq = draw(st.sampled_from([1, 2, 4, 12]))
    n = draw(st.integers(2, 60))
    maturity = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2080, 1, 1)))
    eom = draw(st.booleans())
    issue = add_months(maturity, -n * (12 // freq), eom and is_month_end(maturity))
    coupon = Decimal(draw(st.integers(1, 2000))) / Decimal(10000)
    bond = Bond("R", issue, maturity, coupon, freq, draw(st.sampled_from(list(DayCount))), end_of_month=eom)
    k = draw(st.integers(0, n - 1))
    return bond, k


@given(regular_bonds())
def test_par_coupon_bond_prices_at_par_on_coupon_dates(bk):
    """INV-10: a FIXED-basis bond yielding its own coupon is priced at 100 on any coupon date (STREET)."""
    bond, k = bk
    periods = build_schedule(bond)
    assume(not any(p.is_stub for p in periods))
    plan = build_plan(bond, periods[k].accrual_start, YieldConvention.STREET)
    # 30/360 month-end February periods are not whole periods by construction; excluded explicitly
    assume(all(abs(x - round(x)) < 1e-12 for x in plan.exponents))
    res = price_from_yield(plan, float(bond.coupon_rate))
    assert res.clean_price == pytest.approx(float(bond.redemption), abs=1e-9)


@pytest.mark.slow
@given(bond_and_settlement(max_years=10), st.floats(-0.01, 0.2))
def test_solver_agrees_with_independent_decimal_bisection(bs, y):
    """INV-11: safeguarded-Newton yield == 50-digit bisection yield (independent algorithm)."""
    plan = _plan(bs, YieldConvention.STREET)
    dirty = reference_dirty_price(plan, repr(y))
    fast = yield_from_dirty_price(plan, float(dirty)).yield_to_maturity
    slow = float(reference_yield(plan, dirty, digits=16))
    assert fast == pytest.approx(slow, abs=1e-11)


def test_decimal_coupon_inputs_are_exact():
    """Coupons are parsed from decimal text, so 7.18% is exactly 718/10000, not a binary approximation."""
    from bondengine.bond import Bond

    b = Bond("X", date(2023, 8, 14), date(2033, 8, 14), 0.0718, 2, DayCount.THIRTY_360)
    assert b.coupon_rate == Decimal("0.0718")


@given(bond_and_settlement(), conventions)
def test_float_plan_matches_exact_rational_plan(bs, conv):
    """INV-12: the float64 plan builder and the exact Fraction builder agree to ~1 ulp."""
    from bondengine.schedule import coupon_amount

    bond, settle = bs
    plan = build_plan(bond, settle, conv)
    exact = plan.exact()
    assert len(exact.amounts) == len(plan.amounts)
    for a, ea, x, ex in zip(plan.amounts, exact.amounts, plan.exponents, exact.exponents):
        assert a == pytest.approx(float(ea), rel=1e-14, abs=1e-14)
        assert x == pytest.approx(float(ex), rel=1e-14, abs=1e-14)
    assert plan.accrued == pytest.approx(float(exact.accrued), rel=1e-14, abs=1e-14)
    # the schedule endpoint's per-period coupon is the same exact quantity
    future = [p for p in build_schedule(bond) if p.accrual_end > settle]
    coupons = list(exact.amounts)
    coupons[-1] -= Fraction(bond.redemption)
    assert coupons == [coupon_amount(bond, p) for p in future]
