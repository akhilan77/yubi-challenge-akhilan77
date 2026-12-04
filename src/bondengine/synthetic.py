"""Seeded synthetic data generators for stress tests, benchmarks and samples.

Every generator takes an explicit seed, so "random" workloads are exactly
reproducible across machines (determinism is a stated invariant).
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from decimal import Decimal

from .bond import Bond, CouponBasis, StubType
from .calendar import BusinessDayConvention
from .cashflows import YieldConvention
from .daycount import DayCount
from .portfolio import Position

_DAY_COUNTS = list(DayCount)
_STUBS = list(StubType)
_BDCS = [BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING, BusinessDayConvention.UNADJUSTED]


def random_bond(rng: random.Random, settlement: date, idx: int = 0) -> Bond:
    frequency = rng.choice([0, 1, 2, 2, 2, 4, 12])
    issue = settlement - timedelta(days=rng.randint(0, 3650))
    maturity = settlement + timedelta(days=rng.randint(10, 365 * 40))
    coupon = Decimal(0) if frequency == 0 else Decimal(rng.randint(0, 1500)) / Decimal(10000)
    return Bond(
        bond_id=f"SYN-{idx:06d}",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=frequency,
        day_count=rng.choice(_DAY_COUNTS),
        business_day_convention=rng.choice(_BDCS),
        calendar=rng.choice(["WEEKENDS_ONLY", "IN"]),
        end_of_month=rng.random() < 0.5,
        stub=rng.choice(_STUBS),
        coupon_basis=rng.choice([CouponBasis.FIXED, CouponBasis.ACCRUAL]),
        compounding_frequency=rng.choice([1, 2]) if frequency == 0 else None,
    )


def random_portfolio(n: int, settlement: date, seed: int = 7) -> list[Position]:
    rng = random.Random(seed)
    positions = []
    for i in range(n):
        bond = random_bond(rng, settlement, i)
        convention = rng.choice(list(YieldConvention))
        if rng.random() < 0.5:
            positions.append(Position(bond, "yield", round(rng.uniform(-0.005, 0.15), 6), convention, 1e6))
        else:
            positions.append(Position(bond, "clean_price", round(rng.uniform(60.0, 130.0), 4), convention, 1e6))
    return positions


def demand_observations(
    n: int, true_elasticity: float, seed: int, noise_sd: float = 0.15, alpha: float = 10.0
) -> tuple[list[float], list[float]]:
    """ln Q = alpha + eps * ln P + N(0, sd^2), prices spread around par."""
    rng = random.Random(seed)
    prices, quantities = [], []
    for _ in range(n):
        p = rng.uniform(96.0, 104.0)
        q = math.exp(alpha + true_elasticity * math.log(p / 100.0) + rng.gauss(0.0, noise_sd))
        prices.append(round(p, 4))
        quantities.append(round(q, 2))
    return prices, quantities
