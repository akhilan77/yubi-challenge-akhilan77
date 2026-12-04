"""Pricing against independent references: Excel/LibreOffice PRICE, YIELD,
DURATION documented examples, and closed-form textbook formulas."""

import math
from datetime import date
from decimal import Decimal

import pytest

from bondengine.bond import Bond, CouponBasis
from bondengine.cashflows import YieldConvention as YC, build_plan
from bondengine.daycount import DayCount
from bondengine.errors import BondEngineError, ConvergenceError, InvalidTermSheetError, SettlementError
from bondengine.pricing import analyze, price_from_yield, yield_from_clean_price, yield_from_dirty_price

D = date


def street(bond, settle):
    return build_plan(bond, settle, YC.STREET)


# --- documented spreadsheet examples (US 30/360, semi-annual) ---------------


def test_excel_price_example():
    # PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, basis 0) = 94.63436162
    bond = Bond("X", D(2007, 11, 15), D(2017, 11, 15), Decimal("0.0575"), 2, DayCount.THIRTY_360)
    assert price_from_yield(street(bond, D(2008, 2, 15)), 0.065).clean_price == pytest.approx(94.63436162, abs=5e-9)


def test_excel_yield_example():
    # YIELD(2008-02-15, 2016-11-15, 5.75%, 95.04287, 100, 2, basis 0) = 6.5% (price is rounded to 5 dp)
    bond = Bond("X", D(2006, 11, 15), D(2016, 11, 15), Decimal("0.0575"), 2, DayCount.THIRTY_360)
    res = yield_from_clean_price(street(bond, D(2008, 2, 15)), 95.04287)
    assert res.yield_to_maturity == pytest.approx(0.065, abs=1e-7)


def test_excel_duration_example():
    # DURATION(2018-07-01, 2048-01-01, 8%, 9%, 2, basis 1) = 10.9191453
    bond = Bond("X", D(2018, 1, 1), D(2048, 1, 1), Decimal("0.08"), 2, DayCount.ACT_ACT_ICMA)
    assert price_from_yield(street(bond, D(2018, 7, 1)), 0.09).macaulay_duration == pytest.approx(10.9191453, abs=5e-8)


# --- closed forms ------------------------------------------------------------


def closed_form(c, y, f, n, face=100.0):
    v = 1 / (1 + y / f)
    cpn = face * c / f
    price = sum(cpn * v**i for i in range(1, n + 1)) + face * v**n
    mac = (sum(i / f * cpn * v**i for i in range(1, n + 1)) + n / f * face * v**n) / price
    return price, mac, mac / (1 + y / f)


@pytest.mark.parametrize("c,y,f,years", [(0.08, 0.09, 2, 8), (0.05, 0.03, 1, 10), (0.12, 0.12, 4, 3), (0.0, 0.04, 2, 7)])
def test_on_coupon_date_matches_closed_form(c, y, f, years):
    bond = Bond("X", D(2020, 1, 1), D(2020 + years, 1, 1), Decimal(str(c)), f, DayCount.ACT_ACT_ICMA)
    res = price_from_yield(street(bond, D(2020, 1, 1)), y)
    p, mac, mod = closed_form(c, y, f, years * f)
    assert res.dirty_price == pytest.approx(p, abs=1e-10)
    assert res.macaulay_duration == pytest.approx(mac, abs=1e-10)
    assert res.modified_duration == pytest.approx(mod, abs=1e-10)
    assert res.accrued_interest == 0


@pytest.mark.parametrize("dc", list(DayCount))
def test_par_bond_prices_at_par_on_coupon_date(dc):
    bond = Bond("X", D(2021, 3, 15), D(2031, 3, 15), Decimal("0.0645"), 2, dc)
    assert price_from_yield(street(bond, D(2023, 3, 15)), 0.0645).clean_price == pytest.approx(100.0, abs=1e-11)


def test_zero_coupon_closed_forms():
    bond = Bond("Z", D(2026, 1, 1), D(2036, 1, 1), 0, 0, DayCount.ACT_365F, compounding_frequency=2)
    res = price_from_yield(street(bond, D(2026, 1, 1)), 0.06)
    assert res.dirty_price == pytest.approx(100 / 1.03**20, abs=1e-11)
    assert res.macaulay_duration == pytest.approx(10.0, abs=1e-12)  # zero: Macaulay == maturity
    xirr = build_plan(bond, D(2026, 1, 1), YC.ANNUAL_ACT365)
    t = (D(2036, 1, 1) - D(2026, 1, 1)).days / 365
    assert price_from_yield(xirr, 0.06).dirty_price == pytest.approx(100 / 1.06**t, abs=1e-11)


def test_accrued_interest_30_360():
    # 7.18% semi-annual, last coupon 14-Aug, settle 7-Dec: 30/360 days = 113
    bond = Bond("G", D(2023, 8, 14), D(2033, 8, 14), Decimal("0.0718"), 2, DayCount.THIRTY_360)
    assert street(bond, D(2026, 12, 7)).accrued == pytest.approx(7.18 * 113 / 360, abs=1e-13)


def test_accrual_basis_coupons_vary_with_period_length():
    bond = Bond("N", D(2024, 3, 15), D(2027, 3, 15), Decimal("0.0790"), 1, DayCount.ACT_365F,
                coupon_basis=CouponBasis.ACCRUAL)
    plan = build_plan(bond, D(2024, 3, 15), YC.ANNUAL_ACT365)
    starts = [D(2024, 3, 15), D(2025, 3, 15), D(2026, 3, 15), D(2027, 3, 15)]
    coupons = list(plan.amounts)
    coupons[-1] -= 100  # final flow carries the redemption
    for amount, a, b in zip(coupons, starts, starts[1:]):
        assert (b - a).days == 365
        assert amount == pytest.approx(7.9 * (b - a).days / 365, abs=1e-12)
    leap = Bond("L", D(2027, 6, 1), D(2028, 6, 1), Decimal("0.0790"), 1, DayCount.ACT_365F, coupon_basis=CouponBasis.ACCRUAL)
    leap_plan = build_plan(leap, D(2027, 6, 1), YC.ANNUAL_ACT365)
    assert leap_plan.amounts[0] == pytest.approx(100 + 7.9 * 366 / 365, abs=1e-12)  # spans 29-Feb-2028


def test_negative_yield_supported():
    bond = Bond("N", D(2021, 3, 1), D(2028, 3, 1), 0, 1, DayCount.ACT_ACT_ICMA)
    res = yield_from_clean_price(street(bond, D(2026, 12, 7)), 100.6)
    assert res.yield_to_maturity < 0
    assert price_from_yield(street(bond, D(2026, 12, 7)), res.yield_to_maturity).clean_price == pytest.approx(100.6, abs=1e-11)


def test_deep_discount_and_distressed_converge():
    zero = Bond("Z", D(2026, 1, 1), D(2056, 1, 1), 0, 0, DayCount.THIRTY_360, compounding_frequency=2)
    plan = street(zero, D(2026, 12, 7))
    x = plan.exponents[0]  # fractional half-years to maturity
    assert yield_from_clean_price(plan, 0.5).yield_to_maturity == pytest.approx(2 * (200 ** (1 / x) - 1), abs=1e-12)
    junk = Bond("J", D(2024, 7, 1), D(2027, 1, 1), Decimal("0.14"), 2, DayCount.THIRTY_360)
    res = yield_from_clean_price(street(junk, D(2026, 12, 7)), 5.0)  # 25 days to maturity, near-default price
    assert math.isfinite(res.yield_to_maturity) and res.yield_to_maturity > 10
    assert res.solver_iterations < 200


def test_analyze_dispatch_and_errors(gsec):
    s = D(2026, 12, 7)
    a = analyze(gsec, s, YC.STREET, "yield", 0.0652)
    b = analyze(gsec, s, YC.STREET, "clean_price", a.clean_price)
    c = analyze(gsec, s, YC.STREET, "dirty_price", a.dirty_price)
    assert b.yield_to_maturity == pytest.approx(0.0652, abs=1e-13)
    assert c.yield_to_maturity == pytest.approx(0.0652, abs=1e-13)
    with pytest.raises(BondEngineError):
        analyze(gsec, s, YC.STREET, "spread", 1.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_inputs_rejected(gsec, bad):
    plan = street(gsec, D(2026, 12, 7))
    with pytest.raises(BondEngineError):
        price_from_yield(plan, bad)
    with pytest.raises(BondEngineError):
        yield_from_clean_price(plan, bad)


def test_yield_outside_domain_rejected(gsec):
    with pytest.raises(BondEngineError):
        price_from_yield(street(gsec, D(2026, 12, 7)), -2.0)  # 1 + y/2 <= 0


@pytest.mark.parametrize("price", [0.0, -5.0])
def test_non_positive_price_rejected(gsec, price):
    with pytest.raises(BondEngineError):
        yield_from_dirty_price(street(gsec, D(2026, 12, 7)), price)


def test_unattainable_price_raises_convergence_error():
    # all cash flows are paid before/at settlement-equivalent time -> price capped
    bond = Bond("P", D(2026, 1, 1), D(2026, 12, 8), 0, 0, DayCount.ACT_365F, compounding_frequency=1)
    plan = build_plan(bond, D(2026, 12, 7), YC.ANNUAL_ACT365)
    with pytest.raises(ConvergenceError):
        yield_from_dirty_price(plan, 1e308)


@pytest.mark.parametrize("settle", [D(2023, 8, 13), D(2033, 8, 14), D(2040, 1, 1)])
def test_settlement_outside_life_rejected(gsec, settle):
    with pytest.raises(SettlementError):
        street(gsec, settle)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(maturity_date=D(2020, 1, 1)),
        dict(frequency=3),
        dict(coupon_rate=Decimal("-0.01")),
        dict(coupon_rate=Decimal("1.5")),
        dict(frequency=0),  # zero-coupon with a coupon
        dict(redemption=Decimal(0)),
        dict(calendar="NOWHERE"),
        dict(bond_id=""),
        dict(maturity_date=D(2150, 1, 1)),
        dict(coupon_rate=float("nan")),
        dict(compounding_frequency=4),  # differs from coupon frequency
    ],
)
def test_invalid_term_sheets(kwargs):
    base = dict(bond_id="B", issue_date=D(2021, 1, 1), maturity_date=D(2031, 1, 1), coupon_rate=Decimal("0.05"),
                frequency=2, day_count=DayCount.THIRTY_360)
    base.update(kwargs)
    with pytest.raises(InvalidTermSheetError):
        Bond(**base)


def test_bond_is_hashable_and_normalised():
    a = Bond("B", D(2021, 1, 1), D(2031, 1, 1), 0.05, 2, "30/360")
    b = Bond("B", D(2021, 1, 1), D(2031, 1, 1), Decimal("0.05"), 2, DayCount.THIRTY_360)
    assert a == b and hash(a) == hash(b)
