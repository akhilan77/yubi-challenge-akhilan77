"""Thread-safe market-data store with immutable, versioned curve snapshots.

Concurrency model (copy-on-write):
* Writers take one lock, build a *new* dict with the new snapshot and swap the
  reference. Snapshots are frozen, so a reader can never see a half-updated
  curve (no torn reads).
* Readers take no lock: reading one attribute reference is atomic in CPython,
  and (with free-threaded builds in mind) they only ever see a fully built dict.
* Optimistic concurrency: an update may pass ``expected_version``; a mismatch
  raises ``VersionConflictError`` (HTTP 409) instead of silently overwriting a
  concurrent writer's curve (lost-update protection).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone

from .curve import ZeroCurve
from .errors import CurveNotFoundError, InvalidMarketDataError, VersionConflictError

MAX_CURVES = 1000


@dataclass(frozen=True)
class CurveSnapshot:
    curve_id: str
    version: int
    curve: ZeroCurve
    updated_at: str


class MarketDataStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._curves: dict[str, CurveSnapshot] = {}

    def upsert_curve(self, curve_id: str, curve: ZeroCurve, expected_version: int | None = None) -> CurveSnapshot:
        if not curve_id or len(curve_id) > 64 or not curve_id.replace("-", "").replace("_", "").isalnum():
            raise InvalidMarketDataError("curve_id must be 1-64 chars of [A-Za-z0-9_-]")
        with self._lock:
            current = self._curves.get(curve_id)
            current_version = current.version if current else 0
            if expected_version is not None and expected_version != current_version:
                raise VersionConflictError(
                    f"curve {curve_id!r} is at version {current_version}, expected {expected_version}"
                )
            if current is None and len(self._curves) >= MAX_CURVES:
                raise InvalidMarketDataError(f"store is limited to {MAX_CURVES} curves")
            snapshot = CurveSnapshot(
                curve_id, current_version + 1, curve, datetime.now(timezone.utc).isoformat(timespec="seconds")
            )
            updated = dict(self._curves)
            updated[curve_id] = snapshot
            self._curves = updated  # atomic reference swap
            return snapshot

    def get_curve(self, curve_id: str) -> CurveSnapshot:
        snapshot = self._curves.get(curve_id)
        if snapshot is None:
            raise CurveNotFoundError(f"curve {curve_id!r} not found")
        return snapshot

    def list_curves(self) -> list[CurveSnapshot]:
        return sorted(self._curves.values(), key=lambda s: s.curve_id)
