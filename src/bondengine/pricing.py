"""Scalar (single-bond) pricing and risk analytics, float64.

With b = 1 + y/k and DF_i = b ** -X_i:

    P        = sum A_i DF_i                               (dirty price)
    dP/dy    = -sum A_i (X_i/k) DF_i / b
    d2P/dy2  =  sum A_i X_i (X_i+1) / k^2 DF_i / b^2
    Macaulay = sum (X_i/k) A_i DF_i / P                   (years)
    Modified = -(dP/dy) / P        Convexity = (d2P/dy2) / P
    DV01     = -(dP/dy) * 1e-4     (price change per 1bp, per 100 face)
    Yield elasticity = (dP/P) / (dy/y) = (dP/dy) * y / P
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date

from .bond import Bond
from .cashflows import CashflowPlan, YieldConvention, build_plan
from .errors import BondEngineError, ConvergenceError
from .solver import solve_decreasing

_MAX_EXP = 709.0  # exp(709) ~ 8e307, just below float64 max


@dataclass(frozen=True)
class BondAnalytics:
    yield_to_maturity: float
    convention: str
    clean_price: float
    dirty_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float
    solver_iterations: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def discount_terms(plan: CashflowPlan, y: float) -> tuple[float, float, float, float]:
    """Return (P, dP/dy, d2P/dy2, sum (X/k) A DF) at yield ``y``."""
    k = plan.k
    base = 1.0 + y / k
    if not base > 0.0:
        raise BondEngineError(f"yield {y} outside domain (1 + y/{k} must be > 0)")
    log_base = math.log1p(y / k)
    inv_b = 1.0 / base
    price = slope = curvature = time_weighted = 0.0
    for amount, x in zip(plan.amounts, plan.exponents):
        e = -x * log_base
        if e > _MAX_EXP:
            return math.inf, -math.inf, math.inf, math.inf
        pv = amount * math.exp(e)
        price += pv
        t = x / k
        time_weighted += t * pv
        slope -= t * pv * inv_b
        curvature += x * (x + 1.0) / (k * k) * pv * inv_b * inv_b
    return price, slope, curvature, time_weighted


def _analytics(plan: CashflowPlan, y: float, iterations: int = 0) -> BondAnalytics:
    price, slope, curvature, time_weighted = discount_terms(plan, y)
    if not (math.isfinite(price) and price > 0):
        raise BondEngineError("price is not finite at this yield")
    return BondAnalytics(
        yield_to_maturity=y,
        convention=plan.convention.value,
        clean_price=price - plan.accrued,
        dirty_price=price,
        accrued_interest=plan.accrued,
        macaulay_duration=time_weighted / price,
        modified_duration=-slope / price,
        convexity=curvature / price,
        dv01=-slope * 1e-4,
        yield_elasticity=slope * y / price,
        solver_iterations=iterations,
    )


def price_from_yield(plan: CashflowPlan, y: float) -> BondAnalytics:
    _check_finite(y, "yield")
    return _analytics(plan, float(y))


def yield_from_dirty_price(plan: CashflowPlan, dirty_price: float) -> BondAnalytics:
    _check_finite(dirty_price, "price")
    if dirty_price <= 0:
        raise BondEngineError("price must be positive")

    def value_and_slope(y: float) -> tuple[float, float]:
        if 1.0 + y / plan.k <= 0.0:
            return math.inf, -math.inf
        p, s, _, _ = discount_terms(plan, y)
        return p, s

    guess = initial_yield_guess(plan, dirty_price)
    try:
        result = solve_decreasing(
            value_and_slope, dirty_price, lo=-float(plan.k), hi=1.0, x0=guess, lo_is_domain_bound=True
        )
    except ConvergenceError as exc:
        raise ConvergenceError(f"cannot solve yield for price {dirty_price}: {exc}") from None
    return _analytics(plan, result.root, result.iterations)


def yield_from_clean_price(plan: CashflowPlan, clean_price: float) -> BondAnalytics:
    _check_finite(clean_price, "price")
    return yield_from_dirty_price(plan, clean_price + plan.accrued)


def initial_yield_guess(plan: CashflowPlan, dirty_price: float) -> float:
    """Classic approximate-yield formula; only a starting point for Newton."""
    years = max(plan.exponents[-1] / plan.k, 1.0 / 365)
    clean = dirty_price - plan.accrued
    annual_coupon = float(plan.bond.coupon_rate) * 100.0
    redemption = plan.redemption
    guess = (annual_coupon + (redemption - clean) / years) / max((redemption + clean) / 2.0, 1e-9)
    return min(max(guess, -0.5 * plan.k), 5.0)


def analyze(
    bond: Bond,
    settlement: date,
    convention: YieldConvention,
    quote_type: str,
    value: float,
) -> BondAnalytics:
    plan = build_plan(bond, settlement, YieldConvention(convention))
    if quote_type == "yield":
        return price_from_yield(plan, value)
    if quote_type == "clean_price":
        return yield_from_clean_price(plan, value)
    if quote_type == "dirty_price":
        return yield_from_dirty_price(plan, value)
    raise BondEngineError(f"unknown quote_type {quote_type!r}")


def _check_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise BondEngineError(f"{name} must be a finite number")
