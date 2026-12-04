"""Portfolio (batch) pricing service: validation, partial failure, vectorised core.

Each position carries its own term sheet, quote and yield convention. Invalid
positions are reported individually; they never abort the rest of the batch.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .batch import PackedPlans, price_batch, solve_yields_batch
from .bond import Bond
from .cashflows import CashflowPlan, YieldConvention, build_plan
from .errors import BondEngineError

QUOTE_TYPES = ("yield", "clean_price", "dirty_price")
MAX_BATCH = 100_000


@dataclass(frozen=True)
class Position:
    bond: Bond
    quote_type: str
    quote_value: float
    convention: YieldConvention = YieldConvention.STREET
    notional: float = 100.0


@dataclass
class PortfolioResult:
    rows: list[dict]
    errors: list[dict]
    elapsed_ms: float
    totals: dict = field(default_factory=dict)


def price_portfolio(positions: list[Position], settlement: date) -> PortfolioResult:
    if len(positions) > MAX_BATCH:
        raise BondEngineError(f"batch limited to {MAX_BATCH} positions")
    start = time.perf_counter()
    plans: list[CashflowPlan] = []
    accepted: list[tuple[int, Position]] = []
    errors: list[dict] = []
    for idx, pos in enumerate(positions):
        try:
            if pos.quote_type not in QUOTE_TYPES:
                raise BondEngineError(f"quote_type must be one of {QUOTE_TYPES}")
            if not math.isfinite(pos.quote_value):
                raise BondEngineError("quote_value must be finite")
            if not (math.isfinite(pos.notional) and pos.notional > 0):
                raise BondEngineError("notional must be positive")
            plans.append(build_plan(pos.bond, settlement, YieldConvention(pos.convention)))
            accepted.append((idx, pos))
        except BondEngineError as exc:
            errors.append({"index": idx, "bond_id": pos.bond.bond_id, "error": str(exc)})

    rows: list[dict] = []
    if plans:
        packed = PackedPlans.pack(plans)
        n = len(plans)
        yields = np.full(n, np.nan)
        iterations = np.zeros(n, dtype=np.int64)
        quote_types = np.array([p.quote_type for _, p in accepted])
        values = np.array([p.quote_value for _, p in accepted], dtype=float)

        is_yield = quote_types == "yield"
        yields[is_yield] = values[is_yield]
        need_solve = ~is_yield
        if need_solve.any():
            dirty_target = np.where(quote_types == "clean_price", values + packed.accrued, values)
            solved, its, ok = solve_yields_batch(packed, np.where(need_solve, dirty_target, 1.0))
            yields[need_solve] = solved[need_solve]
            iterations[need_solve] = its[need_solve]
            for j in np.flatnonzero(need_solve & ~ok):
                idx, pos = accepted[j]
                errors.append({"index": idx, "bond_id": pos.bond.bond_id, "error": "price not attainable by any yield"})

        with np.errstate(invalid="ignore"):
            domain_ok = 1.0 + yields / packed.k > 0
        for j in np.flatnonzero(is_yield & ~domain_ok):
            idx, pos = accepted[j]
            errors.append({"index": idx, "bond_id": pos.bond.bond_id, "error": "yield outside domain (1 + y/k <= 0)"})

        metrics = price_batch(packed, np.where(domain_ok, yields, 0.0))
        good = np.isfinite(yields) & domain_ok & np.isfinite(metrics["dirty_price"])
        for j in np.flatnonzero(is_yield & domain_ok & ~np.isfinite(metrics["dirty_price"])):
            idx, pos = accepted[j]
            errors.append({"index": idx, "bond_id": pos.bond.bond_id, "error": "price overflows at this yield"})
        for j in np.flatnonzero(good):
            idx, pos = accepted[j]
            row = {"index": idx, "bond_id": pos.bond.bond_id, "convention": plans[j].convention.value}
            for key, arr in metrics.items():
                row[key] = float(arr[j])
            row["market_value"] = row["dirty_price"] / 100.0 * pos.notional
            row["notional"] = pos.notional
            row["solver_iterations"] = int(iterations[j])
            rows.append(row)

    rows.sort(key=lambda r: r["index"])
    errors.sort(key=lambda e: e["index"])
    mv = math.fsum(r["market_value"] for r in rows)
    dv01 = math.fsum(r["dv01"] / 100.0 * r["notional"] for r in rows)
    totals = {
        "positions_priced": len(rows),
        "positions_failed": len(errors),
        "market_value": mv,
        "dv01": dv01,
        "mv_weighted_modified_duration": (
            math.fsum(r["modified_duration"] * r["market_value"] for r in rows) / mv if mv else 0.0
        ),
    }
    return PortfolioResult(rows, errors, (time.perf_counter() - start) * 1e3, totals)
