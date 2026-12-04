"""Zero curves / z-spread, and the demand-elasticity estimator."""

import math
from datetime import date
from decimal import Decimal

import pytest

from bondengine.bond import Bond
from bondengine.cashflows import YieldConvention as YC, build_plan
from bondengine.curve import Compounding, Interpolation, ZeroCurve, curve_dirty_price, solve_z_spread
from bondengine.daycount import DayCount
from bondengine.elasticity import estimate_demand_elasticity, student_t_cdf, student_t_quantile
from bondengine.errors import BondEngineError, InvalidMarketDataError, SettlementError
from bondengine.pricing import price_from_yield
from bondengine.synthetic import demand_observations

D = date
SETTLE = D(2026, 12, 7)
BOND = Bond("C", D(2024, 3, 15), D(2034, 3, 15), Decimal("0.07"), 2, DayCount.ACT_365F)


def test_interpolation_hits_pillars_and_extrapolates_flat():
    for interp in Interpolation:
        c = ZeroCurve.from_rates(SETTLE, [1, 2, 5], [0.05, 0.06, 0.07], interpolation=interp)
        assert c.zero_rate(1) == pytest.approx(0.05) and c.zero_rate(5) == pytest.approx(0.07)
        assert c.zero_rate(0.1) == pytest.approx(0.05) and c.zero_rate(30) == pytest.approx(0.07)
    lin = ZeroCurve.from_rates(SETTLE, [1, 2], [0.05, 0.06])
    assert lin.zero_rate(1.5) == pytest.approx(0.055)
    ll = ZeroCurve.from_rates(SETTLE, [1, 2], [0.05, 0.06], interpolation=Interpolation.LOG_LINEAR_DF)
    assert ll.zero_rate(1.5) * 1.5 == pytest.approx(0.05 + 0.5 * (0.12 - 0.05))  # linear in r*t


def test_compounding_conversion():
    c = ZeroCurve.from_rates(SETTLE, [1], [0.06], compounding=Compounding.ANNUAL)
    assert c.discount_factor(1) == pytest.approx(1 / 1.06, abs=1e-15)
    c = ZeroCurve.from_rates(SETTLE, [1], [0.06], compounding=Compounding.SEMI_ANNUAL)
    assert c.discount_factor(1) == pytest.approx(1 / 1.03**2, abs=1e-15)


def test_flat_curve_equals_annual_yield_price():
    """Invariant: flat continuous curve r (as-of = settlement) == ANNUAL_ACT365 yield e^r - 1."""
    r = 0.068
    curve = ZeroCurve.from_rates(SETTLE, [0.5, 30], [r, r])
    plan = build_plan(BOND, SETTLE, YC.ANNUAL_ACT365)
    assert curve_dirty_price(curve, plan) == pytest.approx(price_from_yield(plan, math.exp(r) - 1).dirty_price, abs=1e-11)


def test_z_spread_round_trip_and_monotone():
    curve = ZeroCurve.from_rates(SETTLE, [0.25, 1, 5, 10, 30], [0.055, 0.057, 0.0625, 0.0655, 0.0705], Compounding.ANNUAL)
    plan = build_plan(BOND, SETTLE, YC.STREET)
    for z in (-0.01, 0.0, 0.0123, 0.25):
        p = curve_dirty_price(curve, plan, z)
        solved, _ = solve_z_spread(curve, plan, p)
        assert solved == pytest.approx(z, abs=1e-12)
    assert curve_dirty_price(curve, plan, 0.01) < curve_dirty_price(curve, plan, 0.0)


def test_curve_forward_valuation_when_settlement_after_as_of():
    curve = ZeroCurve.from_rates(D(2026, 12, 1), [1, 10], [0.06, 0.06])
    plan = build_plan(BOND, SETTLE, YC.STREET)
    flat_from_settle = ZeroCurve.from_rates(SETTLE, [1, 10], [0.06, 0.06])
    assert curve_dirty_price(curve, plan) == pytest.approx(curve_dirty_price(flat_from_settle, plan), abs=1e-10)


@pytest.mark.parametrize(
    "tenors,rates",
    [([], []), ([1, 2], [0.05]), ([2, 1], [0.05, 0.05]), ([0, 1], [0.05, 0.05]), ([1, 1], [0.05, 0.05]),
     ([1], [float("nan")]), ([1], [1.5]), ([float("inf")], [0.05])],
)
def test_invalid_curves(tenors, rates):
    with pytest.raises(InvalidMarketDataError):
        ZeroCurve.from_rates(SETTLE, tenors, rates)


def test_settlement_before_curve_date_rejected():
    curve = ZeroCurve.from_rates(D(2027, 1, 1), [1], [0.05])
    with pytest.raises(SettlementError):
        curve_dirty_price(curve, build_plan(BOND, SETTLE, YC.STREET))


def test_z_spread_bad_price():
    curve = ZeroCurve.from_rates(SETTLE, [1], [0.05])
    with pytest.raises(BondEngineError):
        solve_z_spread(curve, build_plan(BOND, SETTLE, YC.STREET), -1)


# --- elasticity ---------------------------------------------------------------


def test_t_distribution_reference_values():
    assert student_t_quantile(0.975, 10) == pytest.approx(2.228138852, abs=1e-8)
    assert student_t_quantile(0.975, 1) == pytest.approx(12.70620474, abs=1e-7)
    assert student_t_quantile(0.995, 30) == pytest.approx(2.749995654, abs=1e-8)
    assert student_t_quantile(0.025, 10) == pytest.approx(-2.228138852, abs=1e-8)
    assert student_t_cdf(0.0, 5) == pytest.approx(0.5)


def test_noise_free_data_recovers_elasticity_exactly():
    prices = [95, 97, 99, 101, 103, 105]
    qty = [1000 * (p / 100) ** -4.2 for p in prices]
    est = estimate_demand_elasticity(prices, qty)
    assert est.elasticity == pytest.approx(-4.2, abs=1e-10)
    assert est.r_squared == pytest.approx(1.0, abs=1e-12)
    assert est.demand_is_elastic


def test_inelastic_demand_flagged_correctly():
    p, q = demand_observations(500, -0.3, seed=11, noise_sd=0.05)
    est = estimate_demand_elasticity(p, q)
    assert est.ci_low < -0.3 < est.ci_high
    assert not est.demand_is_elastic


@pytest.mark.slow
def test_confidence_interval_is_calibrated():
    """Statistical invariant: a 95% CI must cover the true value ~95% of the time."""
    true_eps, trials, covered = -6.0, 400, 0
    for seed in range(trials):
        p, q = demand_observations(30, true_eps, seed=seed, noise_sd=0.2)
        est = estimate_demand_elasticity(p, q, confidence=0.95)
        covered += est.ci_low <= true_eps <= est.ci_high
    coverage = covered / trials
    # binomial sd at n=400 is ~1.1%; +/-3.3 sd band
    assert 0.915 <= coverage <= 0.985, coverage


@pytest.mark.parametrize(
    "prices,qty",
    [([1, 2], [1, 2]), ([100, 100, 100], [1, 2, 3]), ([1, -2, 3], [1, 2, 3]), ([1, 2, 3], [1, 0, 3]),
     ([1, 2, float("nan")], [1, 2, 3]), ([1, 2, 3], [1, 2])],
)
def test_elasticity_invalid_inputs(prices, qty):
    with pytest.raises(BondEngineError):
        estimate_demand_elasticity(prices, qty)
