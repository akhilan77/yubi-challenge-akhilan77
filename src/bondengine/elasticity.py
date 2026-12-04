"""Price elasticity of demand, estimated from market observations.

Model (constant-elasticity demand):  ln Q = alpha + epsilon * ln P + noise

epsilon is the OLS slope; its standard error and a Student-t confidence
interval are computed exactly (t quantile via the regularised incomplete beta
function), so no SciPy dependency is needed. For a debt marketplace, Q can be
bid volume in a primary issue and P the clean price (or 100 - yield-implied
discount) at which the bids were placed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .errors import BondEngineError

MAX_OBSERVATIONS = 100_000


@dataclass(frozen=True)
class ElasticityEstimate:
    elasticity: float
    intercept: float
    std_error: float
    t_statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    confidence: float
    r_squared: float
    n_observations: int
    demand_is_elastic: bool  # |epsilon| > 1 with the CI excluding the unit band

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_demand_elasticity(
    prices: list[float], quantities: list[float], confidence: float = 0.95
) -> ElasticityEstimate:
    n = len(prices)
    if n != len(quantities):
        raise BondEngineError("prices and quantities must have equal length")
    if n < 3:
        raise BondEngineError("need at least 3 observations")
    if n > MAX_OBSERVATIONS:
        raise BondEngineError(f"at most {MAX_OBSERVATIONS} observations")
    if not 0.5 <= confidence < 1:
        raise BondEngineError("confidence must be in [0.5, 1)")
    for p, q in zip(prices, quantities):
        if not (math.isfinite(p) and math.isfinite(q) and p > 0 and q > 0):
            raise BondEngineError("prices and quantities must be positive and finite")

    xs = [math.log(p) for p in prices]
    ys = [math.log(q) for q in quantities]
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18 * max(1.0, mx * mx) * n:
        raise BondEngineError("prices have no variation; elasticity is not identifiable")
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = math.fsum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    rss = max(math.fsum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys)), 0.0)
    dof = n - 2
    sigma2 = rss / dof
    se = math.sqrt(sigma2 / sxx)
    r2 = 1.0 - rss / syy if syy > 0 else 1.0
    tcrit = student_t_quantile(0.5 + confidence / 2, dof)
    if se > 0:
        tstat = slope / se
        # two-sided tail computed directly (1 - cdf would cancel to 0.0 for large |t|)
        pval = regularized_incomplete_beta(dof / 2.0, 0.5, dof / (dof + tstat * tstat))
    else:  # perfect fit
        tstat = math.copysign(math.inf, slope) if slope else 0.0
        pval = 0.0 if slope else 1.0
    lo, hi = slope - tcrit * se, slope + tcrit * se
    return ElasticityEstimate(
        elasticity=slope,
        intercept=intercept,
        std_error=se,
        t_statistic=tstat,
        p_value=max(0.0, min(1.0, pval)),
        ci_low=lo,
        ci_high=hi,
        confidence=confidence,
        r_squared=r2,
        n_observations=n,
        demand_is_elastic=(hi < -1.0) or (lo > 1.0),
    )


# --- Student-t distribution -------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, dof: int) -> float:
    if dof <= 0:
        raise BondEngineError("degrees of freedom must be positive")
    x = dof / (dof + t * t)
    tail = 0.5 * regularized_incomplete_beta(dof / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def student_t_quantile(p: float, dof: int) -> float:
    if not 0 < p < 1:
        raise BondEngineError("p must be in (0, 1)")
    if p < 0.5:
        return -student_t_quantile(1 - p, dof)
    lo, hi = 0.0, 1.0
    while student_t_cdf(hi, dof) < p:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return 0.5 * (lo + hi)
