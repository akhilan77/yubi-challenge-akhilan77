"""Request/response models. Pydantic enforces types and bounds at the edge;
domain rules (maturity after issue, etc.) are enforced again by the engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..bond import Bond, CouponBasis, StubType
from ..calendar import BusinessDayConvention
from ..cashflows import YieldConvention
from ..curve import Compounding, Interpolation
from ..daycount import DayCount

DATE_MIN = date(1900, 1, 1)
DATE_MAX = date(2200, 12, 31)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_date(v: date) -> date:
    if not DATE_MIN <= v <= DATE_MAX:
        raise ValueError(f"date must be between {DATE_MIN} and {DATE_MAX}")
    return v


class BondIn(_Strict):
    bond_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9 ._%/-]+$")
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Field(ge=0, le=1, description="annual coupon as decimal, 0.0718 = 7.18%")
    frequency: Literal[0, 1, 2, 4, 12]
    day_count: DayCount
    redemption: Decimal = Field(default=Decimal(100), gt=0, le=1000)
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: Literal["WEEKENDS_ONLY", "IN"] = "WEEKENDS_ONLY"
    end_of_month: bool = True
    stub: StubType = StubType.SHORT_FRONT
    coupon_basis: CouponBasis = CouponBasis.FIXED
    compounding_frequency: Literal[1, 2, 4, 12] | None = None

    _dates = field_validator("issue_date", "maturity_date")(_check_date)

    def to_domain(self) -> Bond:
        return Bond(**self.model_dump())


class QuoteIn(_Strict):
    type: Literal["yield", "clean_price", "dirty_price"]
    value: float = Field(allow_inf_nan=False, ge=-10, le=10000)


class AnalyticsRequest(_Strict):
    bond: BondIn
    settlement_date: date
    quote: QuoteIn
    yield_convention: YieldConvention = YieldConvention.STREET
    include_cashflows: bool = True
    high_precision: bool = False

    _dates = field_validator("settlement_date")(_check_date)


class ScheduleRequest(_Strict):
    bond: BondIn


class ProfileRequest(_Strict):
    bond: BondIn
    settlement_date: date
    yield_convention: YieldConvention = YieldConvention.STREET
    center_yield: float = Field(allow_inf_nan=False, ge=-0.5, le=2.0)
    shift_bp: float = Field(default=300, gt=0, le=2000)
    points: int = Field(default=41, ge=3, le=401)


class CurveIn(_Strict):
    as_of: date
    tenors: list[float] = Field(min_length=1, max_length=200)
    rates: list[float] = Field(min_length=1, max_length=200)
    compounding: Compounding = Compounding.CONTINUOUS
    interpolation: Interpolation = Interpolation.LINEAR_ZERO

    _dates = field_validator("as_of")(_check_date)


class CurveUpsert(CurveIn):
    expected_version: int | None = Field(default=None, ge=0)


class CurvePriceRequest(_Strict):
    bond: BondIn
    settlement_date: date
    curve_id: str | None = Field(default=None, max_length=64)
    curve: CurveIn | None = None
    z_spread: float | None = Field(default=None, allow_inf_nan=False, ge=-0.5, le=5)
    clean_price: float | None = Field(default=None, allow_inf_nan=False, gt=0, le=10000)
    yield_convention: YieldConvention = YieldConvention.STREET

    _dates = field_validator("settlement_date")(_check_date)


class PositionIn(_Strict):
    bond: BondIn
    quote: QuoteIn
    yield_convention: YieldConvention = YieldConvention.STREET
    notional: float = Field(default=100.0, gt=0, le=1e13, allow_inf_nan=False)


class BatchRequest(_Strict):
    settlement_date: date
    positions: list[PositionIn] = Field(min_length=1, max_length=20_000)

    _dates = field_validator("settlement_date")(_check_date)


class BatchCsvRequest(_Strict):
    settlement_date: date
    csv: str = Field(min_length=1, max_length=5_000_000)

    _dates = field_validator("settlement_date")(_check_date)


class DemandObservation(_Strict):
    price: float = Field(gt=0, allow_inf_nan=False)
    quantity: float = Field(gt=0, allow_inf_nan=False)


class ElasticityRequest(_Strict):
    observations: list[DemandObservation] = Field(min_length=3, max_length=100_000)
    confidence: float = Field(default=0.95, ge=0.5, lt=1)


class DayCountRequest(_Strict):
    convention: DayCount
    start: date
    end: date
    ref_start: date | None = None
    ref_end: date | None = None
    frequency: Literal[1, 2, 4, 12] | None = None
