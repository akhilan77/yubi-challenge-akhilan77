"""Cash-flow plan: everything about a bond that is fixed once settlement and
yield convention are known.

A plan reduces every supported yield convention to one discounting formula:

    dirty_price(y) = sum_i  A_i * (1 + y/k) ** (-X_i)

* STREET (ICMA periodic):   k = compounding frequency, X_i = fractional number of
  quasi-coupon periods from settlement to cash flow i.
* ANNUAL_ACT365 (SEBI/XIRR): k = 1, X_i = actual days from settlement to the
  (adjusted) payment date / 365.

That uniformity is what lets the scalar, vectorised and Decimal engines share
analytics code and be checked against each other for numerical parity.

The same builder runs in two arithmetic modes:
* float  - used by the fast engines and memoised per (bond, settlement, convention);
* exact  - ``fractions.Fraction`` everywhere, built lazily (``plan.exact()``) only
  for the 50-digit reference engine. Profiling showed Fraction arithmetic was
  ~65% of cold plan-build time, so it is kept off the hot path.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from enum import Enum
from fractions import Fraction
from functools import lru_cache

from .bond import Bond, CouponBasis
from .calendar import add_months
from .daycount import accrual_days, year_fraction
from .errors import SettlementError
from .schedule import Period, build_schedule


class YieldConvention(str, Enum):
    STREET = "STREET"
    ANNUAL_ACT365 = "ANNUAL_ACT365"


@dataclass(frozen=True)
class ExactTerms:
    amounts: tuple[Fraction, ...]
    exponents: tuple[Fraction, ...]
    accrued: Fraction


@dataclass(frozen=True, eq=False)
class CashflowPlan:
    bond: Bond
    settlement: date
    convention: YieldConvention
    k: int
    payment_dates: tuple[date, ...]
    amounts: tuple[float, ...]  # per 100 face, coupon + redemption
    exponents: tuple[float, ...]
    accrued: float

    @property
    def redemption(self) -> float:
        return float(self.bond.redemption)

    def exact(self) -> ExactTerms:
        """Exact rational amounts/exponents/accrued (slow; reference engine only)."""
        return _exact_terms(self.bond, self.settlement, self.convention)


# Sized to hold a 100k-position book: a cyclic batch larger than an LRU gets 0% hits.
# ~4-5 KB per cached plan (two float tuples), i.e. ~0.6 GB at capacity.
@lru_cache(maxsize=131072)
def build_plan(bond: Bond, settlement: date, convention: YieldConvention) -> CashflowPlan:
    convention = YieldConvention(convention)
    future, k, payment_dates = _future_periods(bond, settlement, convention)
    amounts, exponents, accrued = _compute(bond, settlement, convention, future, k, exact=False)
    return CashflowPlan(bond, settlement, convention, k, payment_dates, tuple(amounts), tuple(exponents), accrued)


@lru_cache(maxsize=2048)
def _exact_terms(bond: Bond, settlement: date, convention: YieldConvention) -> ExactTerms:
    future, k, _ = _future_periods(bond, settlement, convention)
    amounts, exponents, accrued = _compute(bond, settlement, convention, future, k, exact=True)
    return ExactTerms(tuple(amounts), tuple(exponents), accrued)


def _future_periods(bond: Bond, settlement: date, convention: YieldConvention):
    if not (bond.issue_date <= settlement < bond.maturity_date):
        raise SettlementError(
            f"settlement {settlement} must satisfy issue_date {bond.issue_date} <= settlement < "
            f"maturity_date {bond.maturity_date}"
        )
    # a flow belongs to the buyer iff its accrual period ends after settlement
    future = [p for p in build_schedule(bond) if p.accrual_end > settlement]
    k = bond.yield_frequency if convention is YieldConvention.STREET else 1
    return future, k, tuple(p.payment_date for p in future)


def _compute(bond, settlement, convention, future, k, *, exact: bool):
    if exact:
        num = Fraction
        rate = Fraction(bond.coupon_rate) * 100
        redemption = Fraction(bond.redemption)

        def ratio(a: int, b: int):
            return Fraction(a, b)

        def yf(*args):
            return year_fraction(*args)
    else:
        num = float
        rate = float(bond.coupon_rate) * 100.0
        redemption = float(bond.redemption)

        def ratio(a: int, b: int):
            return a / b

        def yf(*args):
            return float(year_fraction(*args))

    has_coupon = not bond.is_zero_coupon and bond.coupon_rate != 0
    f = bond.frequency

    def coupon(p: Period):
        if not has_coupon:
            return num(0)
        if not p.is_stub and bond.coupon_basis is CouponBasis.FIXED:
            return rate / f
        return rate * yf(bond.day_count, p.accrual_start, p.accrual_end, p.ref_start, p.ref_end, f)

    amounts = [coupon(p) for p in future]
    amounts[-1] += redemption

    current = future[0]
    if has_coupon and settlement > current.accrual_start:
        accrued = rate * yf(bond.day_count, current.accrual_start, settlement, current.ref_start, current.ref_end, f)
    else:
        accrued = num(0)

    if convention is YieldConvention.STREET:
        exponents = _street_exponents(bond, future, settlement, k, ratio)
    else:
        exponents = [ratio(max(0, (p.payment_date - settlement).days), 365) for p in future]
    return amounts, exponents, accrued


def _quasi_grid(bond: Bond, settlement: date, k: int) -> list[date]:
    """Ascending quasi-coupon dates covering [settlement, maturity]."""
    if not bond.is_zero_coupon:
        periods = build_schedule(bond)
        points = {p.ref_start for p in periods} | {p.ref_end for p in periods}
        return sorted(points)
    step = 12 // k
    grid = [bond.maturity_date]
    j = 1
    while grid[-1] > settlement:
        grid.append(add_months(bond.maturity_date, -j * step, bond.end_of_month))
        j += 1
    grid.reverse()
    return grid


def _street_exponents(bond, future, settlement, k, ratio) -> list:
    """Fractional quasi-periods from settlement to each cash-flow date.

    Each grid segment [g_j, g_{j+1}] counts as one period; partial coverage is
    measured with the bond's own day counting (actual days or 30/360 days).
    """
    grid = _quasi_grid(bond, settlement, k)
    dc = bond.day_count

    def seg_fraction(j: int, lo: date, hi: date):
        length = accrual_days(dc, grid[j], grid[j + 1])
        if length <= 0:  # pragma: no cover - grid points are >= 1 month apart
            raise SettlementError("degenerate quasi-coupon period")
        return ratio(accrual_days(dc, lo, hi), length)

    i = bisect_right(grid, settlement) - 1  # grid[i] <= settlement < grid[i+1]
    first_partial = seg_fraction(i, settlement, grid[i + 1])
    out = []
    for p in future:
        d = p.accrual_end
        j = bisect_right(grid, d) - 1  # grid[j] <= d
        if j == i:  # cash flow inside the settlement segment (only for odd short periods)
            out.append(seg_fraction(i, settlement, d))
            continue
        x = first_partial + (j - i - 1)
        if d != grid[j]:  # back stub: maturity falls inside segment j
            x += seg_fraction(j, grid[j], d)
        out.append(x)
    return out
