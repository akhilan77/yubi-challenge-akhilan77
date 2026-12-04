"""Vectorised batch engine (NumPy).

N bonds with ragged cash-flow counts are stored flat (CSR: one array of all
flows + row offsets, O(total flows) memory). For computation, rows are grouped
into width buckets and each bucket is densified into a zero-padded n x w block
(padding has amount 0, so it contributes nothing). Pricing, analytics and a
*vectorised* safeguarded Newton yield solve then run as whole-array operations:
one Python-level iteration prices every bond in the bucket at once.

The scalar engine (``pricing.py``) is the specification; tests assert this
engine agrees with it to ~1e-10 on random portfolios.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .cashflows import CashflowPlan


@dataclass(frozen=True)
class DenseBlock:
    amounts: np.ndarray  # (n, w), zero padded
    exponents: np.ndarray  # (n, w)
    k: np.ndarray  # (n,)
    accrued: np.ndarray  # (n,)
    counts: np.ndarray  # (n,) real cash flows per row (rest is padding)

    def take(self, idx: np.ndarray) -> "DenseBlock":
        """Rows ``idx``, with padding columns trimmed to the widest selected row."""
        counts = self.counts[idx]
        width = int(counts.max()) if counts.size else 1
        return DenseBlock(self.amounts[idx, :width], self.exponents[idx, :width], self.k[idx], self.accrued[idx], counts)


@dataclass(frozen=True)
class PackedPlans:
    amounts_flat: np.ndarray  # (total_flows,)
    exponents_flat: np.ndarray  # (total_flows,)
    offsets: np.ndarray  # (N + 1,) row i is flat[offsets[i]:offsets[i+1]]
    k: np.ndarray  # (N,)
    accrued: np.ndarray  # (N,)
    counts: np.ndarray  # (N,)

    @classmethod
    def pack(cls, plans: list[CashflowPlan]) -> "PackedPlans":
        counts = np.fromiter((len(p.amounts) for p in plans), dtype=np.int64, count=len(plans))
        offsets = np.zeros(len(plans) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        total = int(offsets[-1])
        amounts = np.fromiter(chain.from_iterable(p.amounts for p in plans), dtype=float, count=total)
        exponents = np.fromiter(chain.from_iterable(p.exponents for p in plans), dtype=float, count=total)
        k = np.fromiter((p.k for p in plans), dtype=float, count=len(plans))
        accrued = np.fromiter((p.accrued for p in plans), dtype=float, count=len(plans))
        return cls(amounts, exponents, offsets, k, accrued, counts)

    def dense(self, idx: np.ndarray) -> DenseBlock:
        """Densify rows ``idx`` into an n x max(count) zero-padded block (fully vectorised)."""
        lens = self.counts[idx]
        n, width = idx.size, int(lens.max()) if idx.size else 1
        rows = np.repeat(np.arange(n), lens)
        within = np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens)
        src = np.repeat(self.offsets[idx], lens) + within
        amounts = np.zeros((n, width))
        exponents = np.zeros((n, width))
        amounts[rows, within] = self.amounts_flat[src]
        exponents[rows, within] = self.exponents_flat[src]
        return DenseBlock(amounts, exponents, self.k[idx], self.accrued[idx], lens)


def width_buckets(counts: np.ndarray) -> list[np.ndarray]:
    """Group row indices by cash-flow count class (<=8, <=16, <=32, ...).

    Packing a 2-flow bill next to a 480-flow monthly bond would waste ~99% of
    the bill's row; bucketing caps padding waste at 2x per bucket.
    """
    classes = np.ceil(np.log2(np.maximum(counts, 8))).astype(np.int64)
    return [np.flatnonzero(classes == c) for c in np.unique(classes)]


def _terms(packed: DenseBlock, y: np.ndarray, with_curvature: bool = False):
    """(price, dP/dy, sum (X/k) A DF, d2P/dy2 or None) for every row.

    exp() overflow yields inf (or nan for a zero amount times inf); both are
    mapped to price=+inf, which is the mathematically correct limit and keeps
    the solver's bracket logic valid. Padding (amount 0, exponent 0) is inert.
    """
    k = packed.k
    base = 1.0 + y / k
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        log_base = np.log1p(y / k)
        x = packed.exponents
        pv = packed.amounts * np.exp(x * -log_base[:, None])
        price = pv.sum(axis=1)
        tw = np.einsum("ij,ij->i", x, pv) / k
        slope = -tw / base
        curvature = None
        if with_curvature:
            curvature = np.einsum("ij,ij->i", x * (x + 1.0), pv) / (k * k) / (base * base)
    bad = ~np.isfinite(price) | ~(base > 0)
    price = np.where(bad, np.inf, price)
    slope = np.where(bad, -np.inf, slope)
    return price, slope, tw, curvature


def price_batch(packed: PackedPlans, yields: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(yields, dtype=float)
    out: dict[str, np.ndarray] = {}
    for idx in width_buckets(packed.counts):
        part = _price_core(packed.dense(idx), y[idx])
        for key, arr in part.items():
            out.setdefault(key, np.empty(y.shape[0]))[idx] = arr
    return out


def _price_core(packed: DenseBlock, y: np.ndarray) -> dict[str, np.ndarray]:
    price, slope, tw, curvature = _terms(packed, y, with_curvature=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "yield_to_maturity": y,
            "dirty_price": price,
            "clean_price": price - packed.accrued,
            "accrued_interest": packed.accrued.copy(),
            "macaulay_duration": tw / price,
            "modified_duration": -slope / price,
            "convexity": curvature / price,
            "dv01": -slope * 1e-4,
            "yield_elasticity": slope * y / price,
        }


def solve_yields_batch(
    packed: PackedPlans,
    dirty_prices: np.ndarray,
    xtol: float = 4 * np.finfo(float).eps,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised bracketed Newton over width buckets. Returns (yields, iterations, converged)."""
    target = np.asarray(dirty_prices, dtype=float)
    n = target.shape[0]
    y = np.full(n, np.nan)
    its = np.zeros(n, dtype=np.int64)
    ok = np.zeros(n, dtype=bool)
    for idx in width_buckets(packed.counts):
        y[idx], its[idx], ok[idx] = _solve_core(packed.dense(idx), target[idx], xtol, max_iter)
    return y, its, ok


def _solve_core(packed: DenseBlock, target: np.ndarray, xtol: float, max_iter: int):
    """Vectorised bracketed Newton. Returns (yields, iterations, converged).

    Work is compacted to the still-unconverged rows every iteration, so one
    slow bond (e.g. a deep-discount 40y zero) never makes the whole batch pay
    for its extra iterations.
    """
    n = target.shape[0]
    k = packed.k
    valid = np.isfinite(target) & (target > 0)
    lo = -k + k * 1e-12
    hi = np.ones(n)
    x0 = np.full(n, 0.05)

    sub = packed.take

    # Analytic bracket. With S = sum A_i and b = 1 + y/k, every flow's exponent lies
    # in [X_first, X_last], so P(y) is sandwiched between S*b^-X_first and S*b^-X_last
    # (order depends on b >< 1). Solving each bound for P = target gives two yields
    # that bracket the root - no search needed for almost every bond.
    rows = np.arange(n)
    x_first = packed.exponents[:, 0]
    x_last = packed.exponents[rows, np.maximum(packed.counts - 1, 0)]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        log_ratio = np.log(packed.amounts.sum(axis=1) / target)
        y_first = k * np.expm1(log_ratio / x_first)
        y_last = k * np.expm1(log_ratio / x_last)
    analytic = valid & (x_first > 0) & np.isfinite(y_first) & np.isfinite(y_last)
    a_lo = np.minimum(y_first, y_last)
    a_hi = np.maximum(y_first, y_last)
    a_lo = np.maximum(a_lo - 1e-9 * (1 + np.abs(a_lo)), lo)  # widen: bounds can be exact roots
    a_hi = a_hi + 1e-9 * (1 + np.abs(a_hi))
    lo = np.where(analytic, a_lo, lo)
    hi = np.where(analytic, a_hi, hi)
    x0 = np.where(analytic, y_last, x0)  # PV is back-loaded: the X_last bound is usually closest
    if analytic.any():  # verify; any row whose analytic bracket fails falls back to search
        idx = np.flatnonzero(analytic)
        p_lo_a, _, _, _ = _terms(sub(idx), lo[idx])
        p_hi_a, _, _, _ = _terms(sub(idx), hi[idx])
        bad = idx[~((p_lo_a > target[idx]) & (p_hi_a < target[idx]))]
        lo[bad], hi[bad], x0[bad] = -k[bad] + k[bad] * 1e-12, 1.0, 0.05

    # expand hi until price(hi) < target (price decreasing in yield)
    pending = np.flatnonzero(valid)
    for _ in range(60):
        if pending.size == 0:
            break
        p_hi, _, _, _ = _terms(sub(pending), hi[pending])
        need = p_hi >= target[pending]
        pending = pending[need]
        hi[pending] = hi[pending] * 2.0 + 1.0
    valid[pending] = False  # could not bracket from above
    p_lo, _, _, _ = _terms(packed, lo)
    valid &= p_lo > target

    inside0 = (x0 > lo) & (x0 < hi)
    y = np.where(valid, np.where(inside0, x0, 0.5 * (lo + hi)), np.nan)
    iterations = np.zeros(n, dtype=np.int64)
    active = np.flatnonzero(valid)
    for _ in range(max_iter):
        if active.size == 0:
            break
        ya, la, ha, ta = y[active], lo[active], hi[active], target[active]
        price, slope, _, _ = _terms(sub(active), ya)
        err = price - ta
        la = np.where(err > 0, ya, la)
        ha = np.where(err <= 0, ya, ha)
        with np.errstate(invalid="ignore", divide="ignore"):
            cand = ya - err / slope
        inside = np.isfinite(cand) & (cand > la) & (cand < ha)
        cand = np.where(inside, cand, 0.5 * (la + ha))
        scale = xtol * (1.0 + np.abs(ya))
        done = (np.abs(cand - ya) <= scale) | (err == 0) | (ha - la <= scale)
        y[active] = np.where(err == 0, ya, cand)
        lo[active], hi[active] = la, ha
        iterations[active] += 1
        active = active[~done]
    converged = valid.copy()
    converged[active] = False
    y = np.where(converged, y, np.nan)
    return y, iterations, converged
