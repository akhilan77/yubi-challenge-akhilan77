"""Concurrency invariants: pure pricing is thread-safe and deterministic; the
market-data store never exposes torn snapshots or loses updates."""

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import create_app
from bondengine.cashflows import build_plan
from bondengine.curve import ZeroCurve
from bondengine.errors import VersionConflictError
from bondengine.market_data import MarketDataStore
from bondengine.pricing import analyze
from bondengine.synthetic import random_portfolio

SETTLE = date(2026, 12, 7)


def test_parallel_pricing_identical_to_serial():
    positions = random_portfolio(300, SETTLE, seed=99)
    build_plan.cache_clear()

    def price(p):
        return analyze(p.bond, SETTLE, p.convention, p.quote_type, p.quote_value)

    serial = [price(p) for p in positions]
    build_plan.cache_clear()  # force threads to race on cache population too
    with ThreadPoolExecutor(max_workers=16) as pool:
        parallel = list(pool.map(price, positions))
    assert parallel == serial


def _flat(level: float) -> ZeroCurve:
    # every pillar carries the same value, so a torn read would show mixed values
    return ZeroCurve.from_rates(SETTLE, [0.5, 1, 2, 5, 10, 30], [level] * 6)


def test_no_torn_reads_and_monotonic_versions_under_contention():
    store = MarketDataStore()
    store.upsert_curve("C", _flat(0.01))
    stop = threading.Event()
    problems: list[str] = []

    def writer(wid: int):
        for i in range(300):
            store.upsert_curve("C", _flat(0.01 + (wid * 1000 + i) * 1e-6))

    def reader():
        last = 0
        while not stop.is_set():
            snap = store.get_curve("C")
            if len(set(snap.curve.rates)) != 1:
                problems.append("torn curve")
            if snap.version < last:
                problems.append("version went backwards")
            last = snap.version

    readers = [threading.Thread(target=reader) for _ in range(4)]
    writers = [threading.Thread(target=writer, args=(w,)) for w in range(4)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()
    assert not problems
    assert store.get_curve("C").version == 1 + 4 * 300  # no lost updates


def test_optimistic_concurrency_exactly_one_winner():
    store = MarketDataStore()
    store.upsert_curve("C", _flat(0.05))
    barrier = threading.Barrier(12)
    results = []

    def contender(i):
        barrier.wait()
        try:
            store.upsert_curve("C", _flat(0.05 + i * 1e-4), expected_version=1)
            results.append("ok")
        except VersionConflictError:
            results.append("conflict")

    threads = [threading.Thread(target=contender, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 1 and results.count("conflict") == 11
    assert store.get_curve("C").version == 2


def test_concurrent_api_requests():
    gsec = {"bond_id": "G", "issue_date": "2023-08-14", "maturity_date": "2033-08-14", "coupon_rate": 0.0718,
            "frequency": 2, "day_count": "30/360"}
    with TestClient(create_app()) as client:
        def call(i):
            y = 0.05 + (i % 10) * 0.001
            r = client.post("/api/v1/bonds/analytics", json={
                "bond": gsec, "settlement_date": "2026-12-07", "quote": {"type": "yield", "value": y},
                "include_cashflows": False})
            return y, r.status_code, r.json()["yield_to_maturity"]

        with ThreadPoolExecutor(max_workers=12) as pool:
            out = list(pool.map(call, range(120)))
    assert all(status == 200 for _, status, _ in out)
    assert all(y == pytest.approx(got, abs=0) for y, _, got in out)
