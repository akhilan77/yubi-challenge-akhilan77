"""FastAPI application: thin HTTP layer over the pure pricing engine.

Endpoints are synchronous ``def`` functions: pricing is CPU-bound, so FastAPI
runs them in its worker thread pool and the event loop stays responsive. The
engine is stateless and immutable apart from the copy-on-write market-data
store, so concurrent requests need no locking on the hot path.
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..calendar import BusinessDayConvention
from ..cashflows import YieldConvention, build_plan
from ..curve import Compounding, Interpolation, ZeroCurve, curve_dirty_price, solve_z_spread
from ..daycount import DayCount, year_fraction
from ..dataio import DATA_DIR, load_curve, parse_positions_csv
from ..elasticity import estimate_demand_elasticity
from ..errors import BondEngineError, CurveNotFoundError, VersionConflictError
from ..market_data import CurveSnapshot, MarketDataStore
from ..portfolio import Position, price_portfolio
from ..pricing import BondAnalytics, analyze, discount_terms, price_from_yield
from ..reference import reference_accrued, reference_dirty_price, refine_yield
from ..schedule import build_schedule, coupon_amount
from . import schemas as s

log = logging.getLogger("bondengine.api")
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 6 * 1024 * 1024


def create_app(store: MarketDataStore | None = None, preload_sample_curve: bool = True) -> FastAPI:
    app = FastAPI(
        title="Yubi Bond Pricing Engine",
        version=__version__,
        description="Deterministic fixed-income pricing: schedules, day counts, yield/price, risk, curves.",
    )
    app.state.store = store or MarketDataStore()
    if preload_sample_curve and (DATA_DIR / "sample_curve.json").exists():
        curve_id, curve = load_curve(DATA_DIR / "sample_curve.json")
        app.state.store.upsert_curve(curve_id, curve)

    _install_middleware(app)
    _install_error_handlers(app)
    _install_routes(app)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


# --------------------------------------------------------------------------- middleware


def _install_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        length = request.headers.get("content-length")
        if length and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            return JSONResponse({"error": "request body too large", "request_id": request_id}, status_code=413)
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1e3
        response.headers["x-request-id"] = request_id
        response.headers["x-process-time-ms"] = f"{elapsed_ms:.3f}"
        log.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.3f",
            request_id, request.method, request.url.path, response.status_code, elapsed_ms,
        )
        return response


def _install_error_handlers(app: FastAPI) -> None:
    def body(request: Request, message: str, **extra) -> dict:
        return {"error": message, "request_id": getattr(request.state, "request_id", None), **extra}

    @app.exception_handler(CurveNotFoundError)
    async def not_found(request: Request, exc: CurveNotFoundError):
        return JSONResponse(body(request, str(exc)), status_code=404)

    @app.exception_handler(VersionConflictError)
    async def conflict(request: Request, exc: VersionConflictError):
        return JSONResponse(body(request, str(exc)), status_code=409)

    @app.exception_handler(BondEngineError)
    async def domain_error(request: Request, exc: BondEngineError):
        return JSONResponse(body(request, str(exc), kind=type(exc).__name__), status_code=400)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()
        ]
        return JSONResponse(body(request, "invalid request", details=details), status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("request_id=%s unhandled error", getattr(request.state, "request_id", None))
        return JSONResponse(body(request, "internal error"), status_code=500)


# --------------------------------------------------------------------------- helpers


def _snapshot_dict(snap: CurveSnapshot) -> dict:
    c = snap.curve
    return {
        "curve_id": snap.curve_id,
        "version": snap.version,
        "updated_at": snap.updated_at,
        "as_of": c.as_of.isoformat(),
        "tenors": list(c.tenors),
        "rates_continuous": list(c.rates),
        "interpolation": c.interpolation.value,
    }


def _curve_from_in(curve: s.CurveIn) -> ZeroCurve:
    return ZeroCurve.from_rates(curve.as_of, curve.tenors, curve.rates, curve.compounding, curve.interpolation)


def _finite_or_none(x: float) -> float | None:
    return x if math.isfinite(x) else None


# --------------------------------------------------------------------------- routes


def _install_routes(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "curves": len(app.state.store.list_curves())}

    @app.get("/api/v1/conventions")
    def conventions():
        return {
            "day_counts": [d.value for d in DayCount],
            "business_day_conventions": [b.value for b in BusinessDayConvention],
            "yield_conventions": [y.value for y in YieldConvention],
            "frequencies": [0, 1, 2, 4, 12],
            "calendars": ["WEEKENDS_ONLY", "IN"],
            "interpolations": [i.value for i in Interpolation],
            "compounding": [c.value for c in Compounding],
        }

    @app.post("/api/v1/bonds/schedule")
    def schedule(req: s.ScheduleRequest):
        bond = req.bond.to_domain()
        periods = build_schedule(bond)
        rows = []
        for i, p in enumerate(periods):
            amount = coupon_amount(bond, p)
            if i == len(periods) - 1:
                amount += Fraction(bond.redemption)
            rows.append({
                "accrual_start": p.accrual_start, "accrual_end": p.accrual_end,
                "payment_date": p.payment_date, "ref_start": p.ref_start, "ref_end": p.ref_end,
                "is_stub": p.is_stub, "cashflow_per_100": float(amount),
            })
        return {"bond_id": bond.bond_id, "periods": rows, "count": len(rows)}

    @app.post("/api/v1/bonds/analytics")
    def analytics(req: s.AnalyticsRequest):
        bond = req.bond.to_domain()
        result: BondAnalytics = analyze(bond, req.settlement_date, req.yield_convention, req.quote.type, req.quote.value)
        plan = build_plan(bond, req.settlement_date, req.yield_convention)
        out = {"bond_id": bond.bond_id, "settlement_date": req.settlement_date, **result.to_dict()}
        if req.include_cashflows:
            base = 1.0 + result.yield_to_maturity / plan.k
            flows = []
            for d, a, x in zip(plan.payment_dates, plan.amounts, plan.exponents):
                df = base ** -x
                flows.append({"payment_date": d, "amount": a, "periods": x, "discount_factor": df, "present_value": a * df})
            out["cashflows"] = flows
        if req.high_precision:
            if req.quote.type == "yield":
                y_dec = Decimal(repr(req.quote.value))
            else:
                target = Decimal(repr(req.quote.value))
                if req.quote.type == "clean_price":
                    target += reference_accrued(plan)
                y_dec = refine_yield(plan, target, result.yield_to_maturity)
            dirty = reference_dirty_price(plan, y_dec)
            accrued = reference_accrued(plan)
            out["high_precision"] = {
                "digits": 50,
                "yield_to_maturity": str(y_dec),
                "dirty_price": str(dirty),
                "accrued_interest": str(accrued),
                "clean_price": str(dirty - accrued),
            }
        return out

    @app.post("/api/v1/bonds/price-yield-profile")
    def profile(req: s.ProfileRequest):
        bond = req.bond.to_domain()
        plan = build_plan(bond, req.settlement_date, req.yield_convention)
        center = price_from_yield(plan, req.center_yield)
        half = req.shift_bp / 1e4
        points = []
        for i in range(req.points):
            y = req.center_yield - half + 2 * half * i / (req.points - 1)
            if 1.0 + y / plan.k <= 0:
                continue
            p = discount_terms(plan, y)[0]
            if not math.isfinite(p):
                continue
            dy = y - req.center_yield
            approx_d = center.dirty_price * (1 - center.modified_duration * dy)
            approx_dc = center.dirty_price * (1 - center.modified_duration * dy + 0.5 * center.convexity * dy * dy)
            points.append({
                "yield": y, "dirty_price": p,
                "duration_approx": approx_d, "duration_convexity_approx": approx_dc,
            })
        return {"bond_id": bond.bond_id, "center": center.to_dict(), "points": points}

    @app.post("/api/v1/bonds/curve-price")
    def curve_price(req: s.CurvePriceRequest):
        if (req.curve_id is None) == (req.curve is None):
            raise BondEngineError("provide exactly one of curve_id or curve")
        if req.z_spread is not None and req.clean_price is not None:
            raise BondEngineError("provide at most one of z_spread or clean_price")
        version = None
        if req.curve_id is not None:
            snap = app.state.store.get_curve(req.curve_id)
            curve, version = snap.curve, snap.version
        else:
            curve = _curve_from_in(req.curve)
        bond = req.bond.to_domain()
        plan = build_plan(bond, req.settlement_date, req.yield_convention)
        if req.clean_price is not None:
            z, iterations = solve_z_spread(curve, plan, req.clean_price + plan.accrued)
        else:
            z, iterations = (req.z_spread or 0.0), 0
        dirty = curve_dirty_price(curve, plan, z)
        ytm = analyze(bond, req.settlement_date, req.yield_convention, "dirty_price", dirty)
        return {
            "bond_id": bond.bond_id,
            "curve_version": version,
            "z_spread": z,
            "z_spread_bp": z * 1e4,
            "solver_iterations": iterations,
            "dirty_price": dirty,
            "clean_price": dirty - plan.accrued,
            "accrued_interest": plan.accrued,
            "yield_to_maturity": ytm.yield_to_maturity,
            "modified_duration": ytm.modified_duration,
        }

    @app.post("/api/v1/portfolio/price")
    def portfolio(req: s.BatchRequest):
        positions = [
            Position(p.bond.to_domain(), p.quote.type, p.quote.value, p.yield_convention, p.notional)
            for p in req.positions
        ]
        res = price_portfolio(positions, req.settlement_date)
        return {"rows": res.rows, "errors": res.errors, "totals": res.totals, "elapsed_ms": res.elapsed_ms}

    @app.post("/api/v1/portfolio/price-csv")
    def portfolio_csv(req: s.BatchCsvRequest):
        positions, parse_errors = parse_positions_csv(req.csv)
        res = price_portfolio(positions, req.settlement_date) if positions else None
        rows = res.rows if res else []
        errors = [{"stage": "parse", **e} for e in parse_errors]
        if res:
            errors += [{"stage": "price", **e} for e in res.errors]
        return {
            "rows": rows,
            "errors": errors,
            "totals": res.totals if res else {},
            "elapsed_ms": res.elapsed_ms if res else 0.0,
        }

    @app.get("/api/v1/market/curves")
    def list_curves():
        return [_snapshot_dict(snap) for snap in app.state.store.list_curves()]

    @app.get("/api/v1/market/curves/{curve_id}")
    def get_curve(curve_id: str):
        snap = app.state.store.get_curve(curve_id)
        out = _snapshot_dict(snap)
        c = snap.curve
        top = max(c.tenors[-1], 1.0)
        grid = [top * i / 60 for i in range(1, 61)]
        out["sampled"] = [
            {"t": t, "zero_rate": c.zero_rate(t), "discount_factor": c.discount_factor(t)} for t in grid
        ]
        return out

    @app.put("/api/v1/market/curves/{curve_id}")
    def put_curve(curve_id: str, req: s.CurveUpsert):
        curve = _curve_from_in(req)
        snap = app.state.store.upsert_curve(curve_id, curve, req.expected_version)
        return _snapshot_dict(snap)

    @app.post("/api/v1/analytics/demand-elasticity")
    def demand_elasticity(req: s.ElasticityRequest):
        est = estimate_demand_elasticity(
            [o.price for o in req.observations], [o.quantity for o in req.observations], req.confidence
        )
        out = est.to_dict()
        out["t_statistic"] = _finite_or_none(out["t_statistic"])
        return out

    @app.post("/api/v1/daycount")
    def daycount(req: s.DayCountRequest):
        if req.end < req.start:
            raise BondEngineError("end must not precede start")
        try:
            fr = year_fraction(req.convention, req.start, req.end, req.ref_start, req.ref_end, req.frequency)
        except ValueError as exc:
            raise BondEngineError(str(exc)) from None
        return {
            "convention": req.convention.value,
            "year_fraction": float(fr),
            "exact": f"{fr.numerator}/{fr.denominator}",
            "actual_days": (req.end - req.start).days,
        }

    @app.get("/api/v1/sample/portfolio-csv", include_in_schema=False)
    def sample_csv():
        return {"csv": (DATA_DIR / "sample_bonds.csv").read_text(encoding="utf-8"), "settlement_date": date(2026, 12, 7)}

    @app.get("/api/v1/sample/demand-csv", include_in_schema=False)
    def sample_demand():
        return {"csv": (DATA_DIR / "sample_demand.csv").read_text(encoding="utf-8")}
