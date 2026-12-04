"""Business-day calendars and date-roll conventions.

Calendars are rule-based (weekend days + fixed-date holidays + an explicit
holiday list), so they work for any year without a hardcoded date table.
"""

from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    weekend: frozenset[int] = frozenset({5, 6})  # Saturday, Sunday
    fixed_holidays: frozenset[tuple[int, int]] = frozenset()  # (month, day) every year
    extra_holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        if d.weekday() in self.weekend:
            return False
        if (d.month, d.day) in self.fixed_holidays:
            return False
        return d not in self.extra_holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            adjusted = self._roll(d, +1)
            if convention is BusinessDayConvention.MODIFIED_FOLLOWING and adjusted.month != d.month:
                adjusted = self._roll(d, -1)
            return adjusted
        adjusted = self._roll(d, -1)
        if convention is BusinessDayConvention.MODIFIED_PRECEDING and adjusted.month != d.month:
            adjusted = self._roll(d, +1)
        return adjusted

    def _roll(self, d: date, step: int) -> date:
        # A calendar with every weekday a holiday would loop forever; 31 steps is
        # far beyond any real holiday cluster, so treat it as a config error.
        for _ in range(31):
            d += timedelta(days=step)
            if self.is_business_day(d):
                return d
        raise ValueError(f"calendar {self.name!r} has no business day near {d}")


WEEKENDS_ONLY = HolidayCalendar("WEEKENDS_ONLY")

# Illustrative Indian settlement calendar: weekends plus fixed-date national /
# Mumbai bank holidays. Lunar holidays (Diwali, Holi, ...) move each year and
# would be supplied through ``extra_holidays`` from an official RBI list.
INDIA_FIXED = HolidayCalendar(
    "IN",
    fixed_holidays=frozenset({(1, 26), (5, 1), (8, 15), (10, 2), (12, 25)}),
)

CALENDARS: dict[str, HolidayCalendar] = {c.name: c for c in (WEEKENDS_ONLY, INDIA_FIXED)}


def get_calendar(name: str) -> HolidayCalendar:
    try:
        return CALENDARS[name]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}; known: {sorted(CALENDARS)}") from None


_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    # lookup table instead of calendar.monthrange (which also computes a weekday):
    # schedule generation calls this ~100x per bond, it was the top cold-path cost
    if month == 2 and _cal.isleap(year):
        return 29
    return _DAYS_IN_MONTH[month]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Shift by whole months, clamping the day; optionally pin to month end."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last_day = days_in_month(year, month)
    if end_of_month and d.day == days_in_month(d.year, d.month):
        return date(year, month, last_day)
    return date(year, month, min(d.day, last_day))
