"""Day-count conventions.

All year fractions are computed as exact rationals (``fractions.Fraction``) so
that the high-precision reference engine and the float64 fast path share one
source of truth. ``float(Fraction)`` is correctly rounded, so the fast path
loses nothing beyond the final IEEE-754 rounding.

References: ISDA 2006 Definitions s4.16; ICMA Rule 251.
"""

from __future__ import annotations

import calendar as _cal
from datetime import date
from enum import Enum
from fractions import Fraction


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360 = "30/360"  # ISDA 30/360 "Bond Basis"
    THIRTY_E_360 = "30E/360"  # ISDA 30E/360 "Eurobond Basis"


_THIRTY_TYPES = frozenset({DayCount.THIRTY_360, DayCount.THIRTY_E_360})


def _days_in_year(year: int) -> int:
    return 366 if _cal.isleap(year) else 365


def thirty_360_days(dc: DayCount, start: date, end: date) -> int:
    """Day count under a 30/360 rule (numerator of the year fraction)."""
    d1, d2 = start.day, end.day
    if dc is DayCount.THIRTY_360:
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    elif dc is DayCount.THIRTY_E_360:
        d1 = min(d1, 30)
        d2 = min(d2, 30)
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"{dc} is not a 30/360 convention")
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def accrual_days(dc: DayCount, start: date, end: date) -> int:
    """Days between two dates as counted by the convention (actual or 30-type)."""
    if dc in _THIRTY_TYPES:
        return thirty_360_days(dc, start, end)
    return (end - start).days


def year_fraction(
    dc: DayCount,
    start: date,
    end: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Fraction:
    """Exact year fraction between ``start`` and ``end``.

    ACT/ACT-ICMA needs the reference (quasi-coupon) period and frequency; it is
    defined as ``days(start, end) / (days(ref_start, ref_end) * frequency)``.
    """
    if end < start:
        raise ValueError(f"end {end} precedes start {start}")
    if start == end:
        return Fraction(0)

    if dc is DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if dc in _THIRTY_TYPES:
        return Fraction(thirty_360_days(dc, start, end), 360)
    if dc is DayCount.ACT_ACT_ISDA:
        if start.year == end.year:
            return Fraction((end - start).days, _days_in_year(start.year))
        first = Fraction((date(start.year + 1, 1, 1) - start).days, _days_in_year(start.year))
        last = Fraction((end - date(end.year, 1, 1)).days, _days_in_year(end.year))
        return first + (end.year - start.year - 1) + last
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and frequency")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("reference period must have positive length")
        return Fraction((end - start).days, ref_days * frequency)
    raise ValueError(f"unsupported day count {dc!r}")  # pragma: no cover
