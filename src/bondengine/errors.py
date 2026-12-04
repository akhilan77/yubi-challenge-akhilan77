"""Domain exceptions.

Every error raised by the engine derives from ``BondEngineError`` so the API
layer can map domain failures to HTTP 4xx responses without leaking internals.
"""


class BondEngineError(Exception):
    """Base class for all expected (user-facing) engine errors."""


class InvalidTermSheetError(BondEngineError):
    """The bond definition is internally inconsistent (e.g. maturity before issue)."""


class InvalidMarketDataError(BondEngineError):
    """A curve or quote is malformed (non-increasing tenors, NaN rates, ...)."""


class SettlementError(BondEngineError):
    """Settlement date is outside the bond's life."""


class ConvergenceError(BondEngineError):
    """A root solver could not find a solution within tolerance."""


class CurveNotFoundError(BondEngineError):
    """A referenced curve id does not exist in the market-data store."""


class VersionConflictError(BondEngineError):
    """Optimistic-concurrency check failed on a market-data update."""
