"""Coupon schedule generation.

Accrual periods use *unadjusted* dates; only payment dates are rolled with the
business-day convention (standard bond-market practice). Every k-th date is
computed directly from the anchor (``anchor +/- k*step``) rather than by
repeated stepping, so month-end days never drift (31 -> 30 -> 30 ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .bond import Bond, CouponBasis, StubType
from .calendar import add_months, get_calendar, is_month_end
from .daycount import year_fraction


@dataclass(frozen=True, slots=True)
class Period:
    accrual_start: date
    accrual_end: date
    ref_start: date  # quasi-coupon period used by ACT/ACT-ICMA and fractional periods
    ref_end: date
    payment_date: date
    is_stub: bool


# Small on purpose: a schedule is only needed while its plan is built (the plan
# cache keeps the result), and full-life Period lists are the largest objects.
@lru_cache(maxsize=1024)
def build_schedule(bond: Bond) -> tuple[Period, ...]:
    cal = get_calendar(bond.calendar)
    bdc = bond.business_day_convention

    if bond.is_zero_coupon:
        pay = cal.adjust(bond.maturity_date, bdc)
        return (Period(bond.issue_date, bond.maturity_date, bond.issue_date, bond.maturity_date, pay, False),)

    step = 12 // bond.frequency
    if bond.stub is StubType.SHORT_FRONT:
        bounds = _backward_dates(bond.issue_date, bond.maturity_date, step, bond.end_of_month)
    else:
        bounds = _forward_dates(bond.issue_date, bond.maturity_date, step, bond.end_of_month)

    periods = []
    for start, end, ref_start, ref_end in bounds:
        periods.append(
            Period(start, end, ref_start, ref_end, cal.adjust(end, bdc), (start, end) != (ref_start, ref_end))
        )
    return tuple(periods)


def _backward_dates(issue: date, maturity: date, step: int, eom: bool):
    eom = eom and is_month_end(maturity)
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, eom)
        if d <= issue:
            quasi_start = d
            break
        dates.append(d)
        k += 1
    dates.reverse()  # ascending coupon dates, last == maturity
    out = []
    first_end = dates[0]
    out.append((issue, first_end, quasi_start, first_end))  # stub iff quasi_start != issue
    for start, end in zip(dates, dates[1:]):
        out.append((start, end, start, end))
    return out


def _forward_dates(issue: date, maturity: date, step: int, eom: bool):
    eom = eom and is_month_end(issue)
    dates = [issue]
    k = 1
    while True:
        d = add_months(issue, k * step, eom)
        if d >= maturity:
            quasi_end = d
            break
        dates.append(d)
        k += 1
    out = [(start, end, start, end) for start, end in zip(dates, dates[1:])]
    last_start = dates[-1]
    out.append((last_start, maturity, last_start, quasi_end))  # stub iff quasi_end != maturity
    return out


def coupon_amount(bond: Bond, period: Period) -> Fraction:
    """Coupon paid at the end of ``period`` per 100 face (exact)."""
    if bond.is_zero_coupon or bond.coupon_rate == 0:
        return Fraction(0)
    rate = Fraction(bond.coupon_rate) * 100
    if not period.is_stub and bond.coupon_basis is CouponBasis.FIXED:
        return rate / bond.frequency
    return rate * year_fraction(
        bond.day_count, period.accrual_start, period.accrual_end, period.ref_start, period.ref_end, bond.frequency
    )


def accrued_in_period(bond: Bond, period: Period, settlement: date) -> Fraction:
    """Accrued interest from period start to ``settlement`` per 100 face (exact)."""
    if bond.is_zero_coupon or bond.coupon_rate == 0 or settlement <= period.accrual_start:
        return Fraction(0)
    rate = Fraction(bond.coupon_rate) * 100
    return rate * year_fraction(
        bond.day_count, period.accrual_start, settlement, period.ref_start, period.ref_end, bond.frequency
    )
