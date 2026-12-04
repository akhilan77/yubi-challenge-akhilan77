"""Adversarial and stress scenarios: the engine must either return a correct,
finite answer or a clean domain error - never NaN, a crash or a hang."""

import math
import time
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.bond import Bond
from bondengine.cashflows import YieldConvention, build_plan
from bondengine.daycount import DayCount
from bondengine.errors import BondEngineError
from bondengine.portfolio import Position, price_portfolio
from bondengine.pricing import discount_terms, price_from_yield, yield_from_clean_price
from bondengine.synthetic import random_portfolio

from ..conftest import bond_and_settlement, conventions

SETTLE = date(2026, 12, 7)


@given(bond_and_settlement(), conventions,
       st.one_of(st.floats(min_value=-1e6, max_value=1e6), st.sampled_from([math.nan, math.inf, -math.inf])))
def test_any_price_input_gives_answer_or_clean_error(bs, conv, price):
    plan = build_plan(*bs, conv)
    try:
        res = yield_from_clean_price(plan, price)
    except BondEngineError:
        return
    assert math.isfinite(res.yield_to_maturity) and math.isfinite(res.dirty_price)
    # Backward stability: the answer is exact to within a few ulps of the yield.
    # Near y = -k the price is so sensitive that one ulp of y moves it visibly,
    # so the tolerance is |dP/dy| * ulp(y), floored at 1e-9 relative.
    slope = discount_terms(plan, res.yield_to_maturity)[1]
    tol = max(1e-9 * max(1.0, abs(price)), 16 * abs(slope) * math.ulp(res.yield_to_maturity))
    assert abs(res.clean_price - price) <= tol


@given(bond_and_settlement(), conventions,
       st.one_of(st.floats(min_value=-50, max_value=1e4), st.sampled_from([math.nan, math.inf, -math.inf])))
def test_any_yield_input_gives_answer_or_clean_error(bs, conv, y):
    plan = build_plan(*bs, conv)
    try:
        res = price_from_yield(plan, y)
    except BondEngineError:
        return
    assert res.dirty_price > 0 and math.isfinite(res.dirty_price) and math.isfinite(res.convexity)


def test_extreme_but_valid_bonds():
    s = SETTLE
    cases = [
        Bond("ONE-DAY", s - timedelta(days=180), s + timedelta(days=1), Decimal("0.10"), 2, DayCount.ACT_360),
        Bond("100Y-MONTHLY", s, s + timedelta(days=365 * 99), Decimal("0.20"), 12, DayCount.ACT_365F),
        Bond("ZERO-COUPON-RATE", s - timedelta(days=10), s + timedelta(days=3650), 0, 4, DayCount.THIRTY_E_360),
        Bond("FEB29-EOM", date(2024, 2, 29), date(2044, 2, 29), Decimal("0.05"), 2, DayCount.THIRTY_360,
             end_of_month=True),
    ]
    for bond in cases:
        for conv in YieldConvention:
            plan = build_plan(bond, s, conv)
            for y in (-0.05, 0.0, 0.07, 3.0):
                res = price_from_yield(plan, y)
                back = yield_from_clean_price(plan, res.clean_price)
                assert back.yield_to_maturity == pytest.approx(y, abs=1e-9), (bond.bond_id, conv, y)


def test_out_of_sample_portfolio_all_priced():
    """2,000 random term sheets/quotes never seen before: every one priced or cleanly rejected."""
    positions = random_portfolio(2000, SETTLE, seed=20261204)
    res = price_portfolio(positions, SETTLE)
    assert len(res.rows) + len(res.errors) == 2000
    assert len(res.rows) >= 1990  # only truly unattainable quotes may be rejected
    for r in res.rows:
        assert all(math.isfinite(r[k]) for k in ("yield_to_maturity", "dirty_price", "modified_duration", "convexity"))
        assert r["dirty_price"] == pytest.approx(r["clean_price"] + r["accrued_interest"], abs=1e-9)


def test_batch_handles_garbage_quotes_per_row():
    bond = Bond("B", date(2021, 1, 1), date(2031, 1, 1), Decimal("0.05"), 2, DayCount.THIRTY_360)
    positions = [
        Position(bond, "clean_price", 101.0),
        Position(bond, "clean_price", float("nan")),
        Position(bond, "clean_price", -3.0),
        Position(bond, "yield", -5.0),  # outside domain
        Position(bond, "clean_price", 1e9),  # absurd but attainable: solved deep in negative yield
        Position(bond, "mystery", 1.0),
        Position(bond, "yield", 0.05, notional=-1),
        Position(bond, "yield", 0.05),
    ]
    res = price_portfolio(positions, SETTLE)
    assert [r["index"] for r in res.rows] == [0, 4, 7]
    assert [e["index"] for e in res.errors] == [1, 2, 3, 5, 6]
    absurd = res.rows[1]
    assert absurd["yield_to_maturity"] < -1.0 and absurd["clean_price"] == pytest.approx(1e9, rel=1e-9)


def test_batch_size_limit():
    with pytest.raises(BondEngineError):
        price_portfolio([None] * 100_001, SETTLE)  # type: ignore[list-item]


@pytest.mark.slow
def test_throughput_floor_large_batch():
    """Stress: 20k positions must price well inside the 3-minute budget (floor, not a benchmark)."""
    positions = random_portfolio(20_000, SETTLE, seed=1)
    start = time.perf_counter()
    res = price_portfolio(positions, SETTLE)
    elapsed = time.perf_counter() - start
    assert len(res.rows) + len(res.errors) == 20_000
    assert elapsed < 60, elapsed
    assert np.isfinite([r["dirty_price"] for r in res.rows]).all()
