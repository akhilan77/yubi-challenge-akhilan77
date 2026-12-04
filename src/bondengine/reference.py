"""High-precision reference engine (50 significant digits, ``decimal``).

Uses the exact rational cash-flow terms (``plan.exact()``: Fractions),
so the only approximation is Decimal arithmetic at 50 digits. It is ~100x
slower than float64 and exists to (a) prove numerical parity of the fast paths
in tests and (b) serve ``high_precision`` API requests.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .cashflows import CashflowPlan
from .errors import BondEngineError

PRECISION = 50


def _dec(fr: Fraction) -> Decimal:
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def reference_dirty_price(plan: CashflowPlan, y: Decimal | str | float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        y = Decimal(str(y)) if not isinstance(y, Decimal) else y
        base = Decimal(1) + y / plan.k
        if base <= 0:
            raise BondEngineError("yield outside domain")
        total = Decimal(0)
        terms = plan.exact()
        for amount, x in zip(terms.amounts, terms.exponents):
            total += _dec(amount) * base ** (-_dec(x))
        return +total


def reference_accrued(plan: CashflowPlan) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return _dec(plan.exact().accrued)


def refine_yield(plan: CashflowPlan, dirty_price: Decimal | str | float, y0: float, steps: int = 4) -> Decimal:
    """Polish a float64 yield with Newton steps in 50-digit arithmetic.

    Newton converges quadratically, so from a ~1e-15 start two steps already
    reach ~30 digits; we run a few more and stop when the step is negligible.
    """
    with localcontext() as ctx:
        ctx.prec = PRECISION
        target = Decimal(str(dirty_price)) if not isinstance(dirty_price, Decimal) else dirty_price
        y = Decimal(repr(y0))
        k = Decimal(plan.k)
        for _ in range(steps):
            base = Decimal(1) + y / k
            if base <= 0:
                raise BondEngineError("yield outside domain")
            price = slope = Decimal(0)
            terms = plan.exact()
            for amount, x in zip(terms.amounts, terms.exponents):
                a, xd = _dec(amount), _dec(x)
                pv = a * base ** (-xd)
                price += pv
                slope -= xd / k * pv / base
            step = (price - target) / slope
            y -= step
            if abs(step) < Decimal("1e-40"):
                break
        return +y


def reference_yield(plan: CashflowPlan, dirty_price: Decimal | str | float, digits: int = 30) -> Decimal:
    """Bisection to ``digits`` decimal places (slow, unconditionally robust)."""
    with localcontext() as ctx:
        ctx.prec = PRECISION
        target = Decimal(str(dirty_price)) if not isinstance(dirty_price, Decimal) else dirty_price
        if target <= 0:
            raise BondEngineError("price must be positive")
        lo = Decimal(-plan.k) + Decimal("1e-12")
        hi = Decimal(1)
        while reference_dirty_price(plan, hi) > target:
            hi *= 2
            if hi > 10**6:
                raise BondEngineError("price too low to solve")
        if reference_dirty_price(plan, lo) <= target:
            raise BondEngineError("price too high to solve")
        tol = Decimal(10) ** (-digits)
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if reference_dirty_price(plan, mid) > target:
                lo = mid
            else:
                hi = mid
        return +((lo + hi) / 2)
