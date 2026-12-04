"""Safeguarded Newton root finder for strictly decreasing functions.

Bond price is strictly decreasing and convex in yield (and in z-spread), so a
root is unique. Plain Newton can overshoot out of the domain (1 + y/k <= 0) on
deep-discount or very short bonds; this solver keeps a bracket [lo, hi] that
always contains the root and falls back to bisection whenever a Newton step
would leave it. Convergence is therefore guaranteed, and quadratic near the root.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass

from .errors import ConvergenceError

ValueAndSlope = Callable[[float], tuple[float, float]]


@dataclass(frozen=True)
class SolverResult:
    root: float
    iterations: int


def solve_decreasing(
    func: ValueAndSlope,
    target: float,
    lo: float,
    hi: float,
    x0: float,
    *,
    lo_is_domain_bound: bool,
    xtol: float = 4 * sys.float_info.epsilon,  # stop within a few ulps of the root
    max_iter: int = 200,
    max_expansions: int = 60,
) -> SolverResult:
    """Find x in (lo, hi) with func(x)[0] == target, func strictly decreasing.

    ``lo_is_domain_bound``: lo is an exclusive domain limit (e.g. y = -k), so the
    bracket is only expanded upward; otherwise both ends may be expanded.
    """
    if not math.isfinite(target):
        raise ConvergenceError("target must be finite")

    def value(x: float) -> float:
        return func(x)[0]

    # --- establish a valid bracket: value(lo) > target > value(hi) ------------
    if lo_is_domain_bound:
        lo_probe = lo + max(abs(lo), 1.0) * 1e-12
        if not value(lo_probe) > target:
            raise ConvergenceError("target is above the maximum attainable value")
        lo = lo_probe
    else:
        width = max(1.0, hi - lo)
        for _ in range(max_expansions):
            if value(lo) > target:
                break
            lo -= width
            width *= 2
        else:
            raise ConvergenceError("could not bracket root from below")
    width = max(1.0, hi - lo)
    for _ in range(max_expansions):
        if value(hi) < target:
            break
        hi += width
        width *= 2
    else:
        raise ConvergenceError("could not bracket root from above")

    x = x0 if lo < x0 < hi else 0.5 * (lo + hi)
    for iteration in range(1, max_iter + 1):
        fx, slope = func(x)
        err = fx - target
        if err == 0.0:
            return SolverResult(x, iteration)
        if err > 0:
            lo = x  # value too high -> root lies to the right
        else:
            hi = x
        candidate = x - err / slope if (math.isfinite(slope) and slope < 0) else math.nan
        if not (lo < candidate < hi):
            candidate = 0.5 * (lo + hi)
        if abs(candidate - x) <= xtol * (1.0 + abs(x)) or hi - lo <= xtol * (1.0 + abs(x)):
            return SolverResult(candidate, iteration)
        x = candidate
    raise ConvergenceError(f"no convergence after {max_iter} iterations (bracket [{lo}, {hi}])")
