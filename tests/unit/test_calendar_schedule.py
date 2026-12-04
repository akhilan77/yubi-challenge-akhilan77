"""Calendars, date rolling and coupon schedule generation."""

from datetime import date
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given

from bondengine.bond import Bond, CouponBasis, StubType
from bondengine.calendar import (
    INDIA_FIXED,
    WEEKENDS_ONLY,
    BusinessDayConvention as BDC,
    add_months,
    get_calendar,
)
from bondengine.daycount import DayCount
from bondengine.schedule import build_schedule, coupon_amount

from ..conftest import bonds

D = date


def test_weekend_rolls():
    sat = D(2026, 1, 31)  # Saturday, month end
    assert WEEKENDS_ONLY.adjust(sat, BDC.FOLLOWING) == D(2026, 2, 2)
    assert WEEKENDS_ONLY.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 1, 30)  # stays in January
    assert WEEKENDS_ONLY.adjust(sat, BDC.PRECEDING) == D(2026, 1, 30)
    assert WEEKENDS_ONLY.adjust(sat, BDC.UNADJUSTED) == sat
    sun = D(2026, 3, 1)  # Sunday, month start
    assert WEEKENDS_ONLY.adjust(sun, BDC.MODIFIED_PRECEDING) == D(2026, 3, 2)
    assert WEEKENDS_ONLY.adjust(sun, BDC.PRECEDING) == D(2026, 2, 27)


def test_india_fixed_holidays():
    assert not INDIA_FIXED.is_business_day(D(2027, 1, 26))  # Republic Day (Tuesday)
    assert INDIA_FIXED.adjust(D(2027, 1, 26), BDC.FOLLOWING) == D(2027, 1, 27)
    assert INDIA_FIXED.is_business_day(D(2027, 1, 27))


def test_unknown_calendar():
    with pytest.raises(ValueError):
        get_calendar("MARS")


def test_add_months_clamps_and_eom():
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2023, 1, 31), 1) == D(2023, 2, 28)
    assert add_months(D(2024, 2, 29), 6, end_of_month=True) == D(2024, 8, 31)
    assert add_months(D(2024, 2, 29), 6, end_of_month=False) == D(2024, 8, 29)
    assert add_months(D(2024, 3, 31), -1) == D(2024, 2, 29)
    assert add_months(D(2024, 12, 15), 1) == D(2025, 1, 15)
    assert add_months(D(2025, 1, 15), -1) == D(2024, 12, 15)


def _bond(**kw):
    base = dict(bond_id="T", issue_date=D(2020, 1, 15), maturity_date=D(2025, 1, 15), coupon_rate=Decimal("0.06"),
                frequency=2, day_count=DayCount.ACT_ACT_ICMA)
    base.update(kw)
    return Bond(**base)


def test_regular_semiannual_schedule():
    periods = build_schedule(_bond())
    assert len(periods) == 10
    assert not any(p.is_stub for p in periods)
    assert periods[0].accrual_start == D(2020, 1, 15) and periods[-1].accrual_end == D(2025, 1, 15)


def test_short_front_stub():
    periods = build_schedule(_bond(issue_date=D(2020, 3, 1)))
    first = periods[0]
    assert first.is_stub and first.accrual_start == D(2020, 3, 1) and first.accrual_end == D(2020, 7, 15)
    assert first.ref_start == D(2020, 1, 15)
    assert not any(p.is_stub for p in periods[1:])


def test_short_back_stub():
    periods = build_schedule(_bond(maturity_date=D(2024, 11, 1), stub=StubType.SHORT_BACK))
    last = periods[-1]
    assert last.is_stub and last.accrual_start == D(2024, 7, 15) and last.accrual_end == D(2024, 11, 1)
    assert last.ref_end == D(2025, 1, 15)


def test_end_of_month_rule_preserved():
    periods = build_schedule(_bond(issue_date=D(2021, 2, 28), maturity_date=D(2031, 2, 28), end_of_month=True))
    assert {p.accrual_end.day for p in periods if p.accrual_end.month == 8} == {31}
    periods = build_schedule(_bond(issue_date=D(2021, 2, 28), maturity_date=D(2031, 2, 28), end_of_month=False))
    assert {p.accrual_end.day for p in periods if p.accrual_end.month == 8} == {28}


def test_no_day_drift_without_eom():
    # anchored on the 31st: Mar 31 -> Sep 30 (clamped) -> Mar 31 (not 30)
    periods = build_schedule(_bond(issue_date=D(2020, 3, 31), maturity_date=D(2023, 3, 31), end_of_month=False))
    assert [p.accrual_end for p in periods][:3] == [D(2020, 9, 30), D(2021, 3, 31), D(2021, 9, 30)]


def test_payment_dates_rolled_but_accrual_unadjusted():
    periods = build_schedule(_bond(issue_date=D(2025, 1, 31), maturity_date=D(2026, 1, 31), frequency=4,
                                   business_day_convention=BDC.MODIFIED_FOLLOWING))
    q = periods[1]  # accrual end 2025-07-31? no: quarter ends Apr 30, Jul 31, Oct 31, Jan 31
    assert all(p.accrual_end.day in (30, 31) for p in periods)
    jan = periods[-1]
    assert jan.accrual_end == D(2026, 1, 31) and jan.payment_date == D(2026, 1, 30)  # Sat -> Fri (modified)
    assert q.payment_date.weekday() < 5


def test_zero_coupon_single_period():
    periods = build_schedule(_bond(frequency=0, coupon_rate=Decimal(0)))
    assert len(periods) == 1


def test_fixed_coupon_sum_equals_rate_times_years():
    bond = _bond(day_count=DayCount.THIRTY_360, coupon_basis=CouponBasis.FIXED)
    total = sum(coupon_amount(bond, p) for p in build_schedule(bond))
    assert total == Fraction(6) * 5  # 6% * 5 years * 100 face


@given(bonds())
def test_schedule_invariants(bond):
    periods = build_schedule(bond)
    assert periods[0].accrual_start == bond.issue_date
    assert periods[-1].accrual_end == bond.maturity_date
    for a, b in zip(periods, periods[1:]):
        assert a.accrual_end == b.accrual_start  # contiguous, no gaps/overlaps
        assert a.accrual_end < b.accrual_end  # strictly increasing
    for i, p in enumerate(periods):
        assert p.ref_start <= p.accrual_start < p.accrual_end <= p.ref_end
        if p.is_stub and not bond.is_zero_coupon:
            assert i == (0 if bond.stub is StubType.SHORT_FRONT else len(periods) - 1)
        if bond.business_day_convention is not BDC.UNADJUSTED:
            assert get_calendar(bond.calendar).is_business_day(p.payment_date)
        assert abs((p.payment_date - p.accrual_end).days) <= 7
