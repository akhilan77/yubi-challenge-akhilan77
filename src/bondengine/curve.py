"""Zero curves, curve-based pricing and z-spread.

Rates are stored continuously compounded. Time is ACT/365F years from the
curve's as-of date. Extrapolation is flat in the zero rate on both ends.

Curve price for settlement s (forward-valued to s):

    dirty(s) = sum_i A_i * D(t_i) / D(t_s),    D(t) = exp(-(r(t) + z) * t)

z (the z-spread) is solved so that dirty(s) equals a market dirty price.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from enum import Enum

from .cashflows import CashflowPlan
from .errors import BondEngineError, InvalidMarketDataError, SettlementError
from .solver import solve_decreasing

MAX_CURVE_POINTS = 200


class Interpolation(str, Enum):
    LINEAR_ZERO = "LINEAR_ZERO"  # linear in zero rate
    LOG_LINEAR_DF = "LOG_LINEAR_DF"  # linear in r*t == piecewise-flat forwards


class Compounding(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"


_PERIODS = {Compounding.ANNUAL: 1, Compounding.SEMI_ANNUAL: 2}


@dataclass(frozen=True)
class ZeroCurve:
    as_of: date
    tenors: tuple[float, ...]  # years, strictly increasing, > 0
    rates: tuple[float, ...]  # continuously compounded
    interpolation: Interpolation = Interpolation.LINEAR_ZERO

    @classmethod
    def from_rates(
        cls,
        as_of: date,
        tenors,
        rates,
        compounding: Compounding = Compounding.CONTINUOUS,
        interpolation: Interpolation = Interpolation.LINEAR_ZERO,
    ) -> "ZeroCurve":
        tenors = tuple(float(t) for t in tenors)
        rates = tuple(float(r) for r in rates)
        if not tenors or len(tenors) != len(rates):
            raise InvalidMarketDataError("tenors and rates must be non-empty and the same length")
        if len(tenors) > MAX_CURVE_POINTS:
            raise InvalidMarketDataError(f"at most {MAX_CURVE_POINTS} curve points")
        if not all(math.isfinite(v) for v in tenors + rates):
            raise InvalidMarketDataError("tenors and rates must be finite")
        if tenors[0] <= 0 or any(b <= a for a, b in zip(tenors, tenors[1:])):
            raise InvalidMarketDataError("tenors must be positive and strictly increasing")
        if any(not (-0.2 < r < 1.0) for r in rates):
            raise InvalidMarketDataError("rates must lie in (-20%, 100%)")
        compounding = Compounding(compounding)
        if compounding is not Compounding.CONTINUOUS:
            m = _PERIODS[compounding]
            rates = tuple(m * math.log1p(r / m) for r in rates)
        return cls(as_of, tenors, rates, Interpolation(interpolation))

    def zero_rate(self, t: float) -> float:
        ts, rs = self.tenors, self.rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        j = bisect_right(ts, t)
        t0, t1, r0, r1 = ts[j - 1], ts[j], rs[j - 1], rs[j]
        w = (t - t0) / (t1 - t0)
        if self.interpolation is Interpolation.LINEAR_ZERO:
            return r0 + w * (r1 - r0)
        return (r0 * t0 + w * (r1 * t1 - r0 * t0)) / t

    def discount_factor(self, t: float) -> float:
        if t < 0:
            raise BondEngineError("negative time")
        return math.exp(-self.zero_rate(t) * t)

    def year_fraction(self, d: date) -> float:
        return (d - self.as_of).days / 365.0


def _curve_terms(curve: ZeroCurve, plan: CashflowPlan):
    if plan.settlement < curve.as_of:
        raise SettlementError(f"settlement {plan.settlement} precedes curve as-of {curve.as_of}")
    t_s = curve.year_fraction(plan.settlement)
    r_s = curve.zero_rate(t_s)
    terms = []
    for amount, pay in zip(plan.amounts, plan.payment_dates):
        t = max(curve.year_fraction(pay), t_s)
        # A_i * exp(-r_i t_i + r_s t_s); spread enters as exp(-z (t_i - t_s))
        terms.append((amount * math.exp(-curve.zero_rate(t) * t + r_s * t_s), t - t_s))
    return terms


def _value_and_slope(terms, z: float) -> tuple[float, float]:
    price = slope = 0.0
    for base, tau in terms:
        e = -z * tau
        if e > 709.0:
            return math.inf, -math.inf
        pv = base * math.exp(e)
        price += pv
        slope -= tau * pv
    return price, slope


def curve_dirty_price(curve: ZeroCurve, plan: CashflowPlan, z_spread: float = 0.0) -> float:
    if not math.isfinite(z_spread):
        raise BondEngineError("z_spread must be finite")
    return _value_and_slope(_curve_terms(curve, plan), z_spread)[0]


def solve_z_spread(curve: ZeroCurve, plan: CashflowPlan, dirty_price: float) -> tuple[float, int]:
    if not (math.isfinite(dirty_price) and dirty_price > 0):
        raise BondEngineError("price must be positive and finite")
    terms = _curve_terms(curve, plan)
    if all(tau == 0 for _, tau in terms):
        raise BondEngineError("z-spread undefined: no cash flow after settlement")
    result = solve_decreasing(
        lambda z: _value_and_slope(terms, z), dirty_price, lo=-0.5, hi=0.5, x0=0.0, lo_is_domain_bound=False
    )
    return result.root, result.iterations
