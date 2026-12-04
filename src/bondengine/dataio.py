"""Loading term sheets, quotes, curves and demand observations from files."""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path

from .bond import Bond
from .cashflows import YieldConvention
from .curve import ZeroCurve
from .errors import BondEngineError
from .portfolio import Position

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BOND_COLUMNS = (
    "bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count",
)
OPTIONAL_COLUMNS = {
    "redemption": "100",
    "business_day_convention": "FOLLOWING",
    "calendar": "WEEKENDS_ONLY",
    "end_of_month": "true",
    "stub": "SHORT_FRONT",
    "coupon_basis": "FIXED",
    "compounding_frequency": "",
    "yield_convention": "STREET",
    "quote_type": "yield",
    "quote_value": "",
    "notional": "100",
}
MAX_CSV_ROWS = 100_000


def _parse_date(text: str, field: str, line: int) -> date:
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        raise BondEngineError(f"line {line}: {field} must be an ISO date (YYYY-MM-DD), got {text!r}") from None


def bond_from_row(row: dict, line: int = 0) -> Bond:
    try:
        comp = row.get("compounding_frequency", "").strip()
        return Bond(
            bond_id=row["bond_id"].strip(),
            issue_date=_parse_date(row["issue_date"], "issue_date", line),
            maturity_date=_parse_date(row["maturity_date"], "maturity_date", line),
            coupon_rate=row["coupon_rate"].strip(),
            frequency=int(row["frequency"]),
            day_count=row["day_count"].strip(),
            redemption=(row.get("redemption") or "100").strip(),
            business_day_convention=(row.get("business_day_convention") or "FOLLOWING").strip(),
            calendar=(row.get("calendar") or "WEEKENDS_ONLY").strip(),
            end_of_month=(row.get("end_of_month") or "true").strip().lower() in ("1", "true", "yes", "y"),
            stub=(row.get("stub") or "SHORT_FRONT").strip(),
            coupon_basis=(row.get("coupon_basis") or "FIXED").strip(),
            compounding_frequency=int(comp) if comp else None,
        )
    except BondEngineError:
        raise
    except (KeyError, ValueError, ArithmeticError) as exc:
        raise BondEngineError(f"line {line}: invalid term sheet ({exc})") from None


def parse_positions_csv(text: str) -> tuple[list[Position], list[dict]]:
    """Parse a portfolio CSV. Returns (positions, per-line parse errors)."""
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in BOND_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise BondEngineError(f"CSV missing required columns: {missing}")
    positions, errors = [], []
    for n, row in enumerate(reader, start=2):
        if n - 1 > MAX_CSV_ROWS:
            raise BondEngineError(f"CSV limited to {MAX_CSV_ROWS} rows")
        try:
            bond = bond_from_row(row, n)
            value_text = (row.get("quote_value") or "").strip()
            if not value_text:
                raise BondEngineError(f"line {n}: quote_value is required")
            positions.append(
                Position(
                    bond=bond,
                    quote_type=(row.get("quote_type") or "yield").strip(),
                    quote_value=float(value_text),
                    convention=YieldConvention((row.get("yield_convention") or "STREET").strip()),
                    notional=float((row.get("notional") or "100").strip()),
                )
            )
        except (BondEngineError, ValueError) as exc:
            errors.append({"line": n, "bond_id": (row.get("bond_id") or "").strip(), "error": str(exc)})
    return positions, errors


def load_positions(path: Path) -> tuple[list[Position], list[dict]]:
    return parse_positions_csv(Path(path).read_text(encoding="utf-8"))


def curve_from_dict(data: dict) -> ZeroCurve:
    try:
        return ZeroCurve.from_rates(
            as_of=date.fromisoformat(data["as_of"]),
            tenors=data["tenors"],
            rates=data["rates"],
            compounding=data.get("compounding", "CONTINUOUS"),
            interpolation=data.get("interpolation", "LINEAR_ZERO"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BondEngineError(f"invalid curve definition ({exc})") from None


def load_curve(path: Path) -> tuple[str, ZeroCurve]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["curve_id"], curve_from_dict(data)


def load_demand(path: Path) -> tuple[list[float], list[float]]:
    prices, quantities = [], []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            prices.append(float(row["price"]))
            quantities.append(float(row["quantity"]))
    return prices, quantities
