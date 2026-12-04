"""Shared fixtures and Hypothesis strategies."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bondengine.bond import Bond, CouponBasis, StubType
from bondengine.calendar import BusinessDayConvention
from bondengine.cashflows import YieldConvention
from bondengine.daycount import DayCount

settings.register_profile(
    "default", max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True
)
settings.register_profile("thorough", max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("default")

SETTLE = date(2026, 12, 7)


@pytest.fixture
def gsec() -> Bond:
    return Bond("IN-GSEC-0718-2033", date(2023, 8, 14), date(2033, 8, 14), Decimal("0.0718"), 2, DayCount.THIRTY_360,
                calendar="IN", end_of_month=False)


@st.composite
def bonds(draw, max_years: int = 40) -> Bond:
    frequency = draw(st.sampled_from([0, 1, 2, 4, 12]))
    issue = draw(st.dates(min_value=date(1995, 1, 1), max_value=date(2060, 12, 31)))
    tenor_days = draw(st.integers(min_value=20, max_value=365 * max_years))
    maturity = issue + timedelta(days=tenor_days)
    coupon = Decimal(0) if frequency == 0 else Decimal(draw(st.integers(0, 2000))) / Decimal(10000)
    return Bond(
        bond_id="H",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=frequency,
        day_count=draw(st.sampled_from(list(DayCount))),
        business_day_convention=draw(st.sampled_from(list(BusinessDayConvention))),
        calendar=draw(st.sampled_from(["WEEKENDS_ONLY", "IN"])),
        end_of_month=draw(st.booleans()),
        stub=draw(st.sampled_from(list(StubType))),
        coupon_basis=draw(st.sampled_from(list(CouponBasis))),
        compounding_frequency=draw(st.sampled_from([1, 2, 4, 12])) if frequency == 0 else None,
    )


@st.composite
def bond_and_settlement(draw, max_years: int = 40):
    bond = draw(bonds(max_years))
    life = (bond.maturity_date - bond.issue_date).days
    settle = bond.issue_date + timedelta(days=draw(st.integers(0, life - 1)))
    return bond, settle


conventions = st.sampled_from(list(YieldConvention))
yields = st.floats(min_value=-0.02, max_value=0.25, allow_nan=False, allow_infinity=False)
