"""Bond term sheet: an immutable, validated, hashable value object.

Being frozen + hashable lets cash-flow plans be memoised per (bond, settlement)
and makes the engine safe to share across threads without locks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from .calendar import BusinessDayConvention, get_calendar
from .daycount import DayCount
from .errors import InvalidTermSheetError

SUPPORTED_FREQUENCIES = (0, 1, 2, 4, 12)  # 0 = zero-coupon
MAX_TENOR_YEARS = 100


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"  # schedule rolled backward from maturity
    SHORT_BACK = "SHORT_BACK"  # schedule rolled forward from issue


class CouponBasis(str, Enum):
    # FIXED: every regular period pays rate/frequency (US/EU/IN G-sec market practice).
    # ACCRUAL: every period pays rate * year_fraction(period) (e.g. ACT/365F NCDs).
    FIXED = "FIXED"
    ACCRUAL = "ACCRUAL"


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date  # accrual start ("dated date")
    maturity_date: date
    coupon_rate: Decimal  # annual, as a decimal: 0.0718 == 7.18 %
    frequency: int
    day_count: DayCount
    redemption: Decimal = Decimal(100)  # per 100 face
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS_ONLY"
    end_of_month: bool = True
    stub: StubType = StubType.SHORT_FRONT
    coupon_basis: CouponBasis = CouponBasis.FIXED
    compounding_frequency: int | None = None  # yield compounding for zero-coupon bonds

    def __post_init__(self) -> None:
        # Normalise numeric inputs so equal bonds hash equally.
        object.__setattr__(self, "coupon_rate", _to_decimal(self.coupon_rate, "coupon_rate"))
        object.__setattr__(self, "redemption", _to_decimal(self.redemption, "redemption"))
        object.__setattr__(self, "day_count", DayCount(self.day_count))
        object.__setattr__(
            self, "business_day_convention", BusinessDayConvention(self.business_day_convention)
        )
        object.__setattr__(self, "stub", StubType(self.stub))
        object.__setattr__(self, "coupon_basis", CouponBasis(self.coupon_basis))
        self._validate()

    def _validate(self) -> None:
        if not self.bond_id or len(self.bond_id) > 64:
            raise InvalidTermSheetError("bond_id must be 1-64 characters")
        if self.maturity_date <= self.issue_date:
            raise InvalidTermSheetError("maturity_date must be after issue_date")
        if (self.maturity_date - self.issue_date).days > MAX_TENOR_YEARS * 366:
            raise InvalidTermSheetError(f"tenor exceeds {MAX_TENOR_YEARS} years")
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise InvalidTermSheetError(f"frequency must be one of {SUPPORTED_FREQUENCIES}")
        if not (Decimal(0) <= self.coupon_rate <= Decimal(1)):
            raise InvalidTermSheetError("coupon_rate must be between 0 and 1 (0%-100%)")
        if self.frequency == 0 and self.coupon_rate != 0:
            raise InvalidTermSheetError("zero-coupon bond (frequency 0) must have coupon_rate 0")
        if self.frequency > 0 and self.compounding_frequency not in (None, self.frequency):
            raise InvalidTermSheetError("compounding_frequency only applies to zero-coupon bonds")
        if self.compounding_frequency is not None and self.compounding_frequency not in (1, 2, 4, 12):
            raise InvalidTermSheetError("compounding_frequency must be 1, 2, 4 or 12")
        if not (Decimal(0) < self.redemption <= Decimal(1000)):
            raise InvalidTermSheetError("redemption must be in (0, 1000] per 100 face")
        try:
            get_calendar(self.calendar)
        except ValueError as exc:
            raise InvalidTermSheetError(str(exc)) from None

    @property
    def is_zero_coupon(self) -> bool:
        return self.frequency == 0

    @property
    def yield_frequency(self) -> int:
        """Compounding frequency used by the STREET yield convention."""
        if self.frequency:
            return self.frequency
        return self.compounding_frequency or 1


def _to_decimal(value: object, name: str) -> Decimal:
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, str)):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(repr(value))  # shortest repr: 0.0718 -> Decimal('0.0718')
    else:
        raise InvalidTermSheetError(f"{name} must be numeric")
    if not result.is_finite():
        raise InvalidTermSheetError(f"{name} must be finite")
    return result
