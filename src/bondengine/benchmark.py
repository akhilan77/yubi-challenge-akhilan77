"""Reproducible benchmarks. Every number written by this module is measured
on the machine that runs it; nothing is estimated or hardcoded.

    python -m bondengine bench [--quick] [--output DIR]
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import socket
import statistics
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .cashflows import build_plan
from .elasticity import estimate_demand_elasticity
from .portfolio import price_portfolio
from .pricing import analyze, price_from_yield, yield_from_clean_price, yield_from_dirty_price
from .reference import reference_dirty_price
from .schedule import build_schedule
from .synthetic import demand_observations, random_portfolio

SETTLE = date(2026, 12, 7)


def _pct(samples_us: list[float]) -> dict:
    a = np.asarray(samples_us)
    return {
        "n": int(a.size),
        "mean_us": float(a.mean()),
        "p50_us": float(np.percentile(a, 50)),
        "p95_us": float(np.percentile(a, 95)),
        "p99_us": float(np.percentile(a, 99)),
        "max_us": float(a.max()),
    }


def _clear_caches() -> None:
    build_plan.cache_clear()
    build_schedule.cache_clear()


def bench_scalar_latency(n: int) -> dict:
    positions = random_portfolio(n, SETTLE, seed=101)
    _clear_caches()
    cold, warm_price, warm_yield, iters = [], [], [], []
    for p in positions:
        t0 = time.perf_counter_ns()
        plan = build_plan(p.bond, SETTLE, p.convention)
        res = price_from_yield(plan, 0.065)
        cold.append((time.perf_counter_ns() - t0) / 1e3)
        t0 = time.perf_counter_ns()
        price_from_yield(plan, 0.065)
        warm_price.append((time.perf_counter_ns() - t0) / 1e3)
        t0 = time.perf_counter_ns()
        r = yield_from_clean_price(plan, res.clean_price)
        warm_yield.append((time.perf_counter_ns() - t0) / 1e3)
        iters.append(r.solver_iterations)
    return {
        "description": "single bond, random term sheets; cold = schedule+plan build + price",
        "cold_price_from_yield": _pct(cold),
        "warm_price_from_yield": _pct(warm_price),
        "warm_yield_from_price": _pct(warm_yield),
        "solver_iterations": {"p50": float(np.percentile(iters, 50)), "p99": float(np.percentile(iters, 99)),
                              "max": int(max(iters))},
    }


def bench_batch_scaling(sizes: list[int], scalar_cap: int) -> list[dict]:
    rows = []
    for n in sizes:
        positions = random_portfolio(n, SETTLE, seed=202)
        _clear_caches()
        gc.collect()
        t0 = time.perf_counter()
        res = price_portfolio(positions, SETTLE)
        cold = time.perf_counter() - t0
        warm_runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            price_portfolio(positions, SETTLE)
            warm_runs.append(time.perf_counter() - t0)
        warm = min(warm_runs)
        row = {
            "positions": n,
            "priced": len(res.rows),
            "rejected": len(res.errors),
            "avg_cashflows": float(np.mean([len(build_plan(p.bond, SETTLE, p.convention).amounts) for p in positions])),
            "cold_seconds": cold,
            "warm_seconds_best_of_3": warm,
            "warm_throughput_per_s": n / warm,
            "cold_throughput_per_s": n / cold,
        }
        if n <= scalar_cap:
            t0 = time.perf_counter()
            for p in positions:
                try:
                    analyze(p.bond, SETTLE, p.convention, p.quote_type, p.quote_value)
                except Exception:  # noqa: BLE001 - same rejects as batch
                    pass
            scalar = time.perf_counter() - t0
            row["scalar_loop_warm_seconds"] = scalar
            row["vectorised_speedup_vs_scalar"] = scalar / warm
        rows.append(row)
    return rows


def bench_memory(n: int) -> dict:
    positions = random_portfolio(n, SETTLE, seed=303)
    _clear_caches()
    gc.collect()
    tracemalloc.start()
    price_portfolio(positions, SETTLE)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"positions": n, "peak_traced_mb": peak / 2**20, "bytes_per_position": peak / n,
            "note": "tracemalloc peak during one cold batch (includes plan cache population)"}


def bench_accuracy(n: int) -> dict:
    positions = random_portfolio(n, SETTLE, seed=404)
    max_parity = max_rt = 0.0
    for p in positions:
        plan = build_plan(p.bond, SETTLE, p.convention)
        y = 0.065
        fast = price_from_yield(plan, y).dirty_price
        exact = float(reference_dirty_price(plan, "0.065"))
        max_parity = max(max_parity, abs(fast - exact) / max(1.0, exact))
        back = yield_from_dirty_price(plan, fast).yield_to_maturity
        max_rt = max(max_rt, abs(back - y))
    return {"bonds": n, "max_rel_error_float64_vs_decimal50": max_parity, "max_abs_yield_roundtrip_error": max_rt}


def bench_calibration(trials: int) -> dict:
    true_eps, covered, widths = -6.0, 0, []
    for seed in range(trials):
        prices, qty = demand_observations(30, true_eps, seed=10_000 + seed, noise_sd=0.2)
        est = estimate_demand_elasticity(prices, qty, 0.95)
        covered += est.ci_low <= true_eps <= est.ci_high
        widths.append(est.ci_high - est.ci_low)
    cov = covered / trials
    return {"trials": trials, "nominal": 0.95, "empirical_coverage": cov,
            "binomial_se": math.sqrt(0.95 * 0.05 / trials), "mean_ci_width": statistics.fmean(widths)}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def bench_api(requests: int, concurrency_levels: list[int]) -> list[dict]:
    import httpx
    import uvicorn

    from .api.app import create_app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error",
                                           access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        return [{"error": "server failed to start"}]

    body = {
        "bond": {"bond_id": "G", "issue_date": "2023-08-14", "maturity_date": "2033-08-14", "coupon_rate": 0.0718,
                 "frequency": 2, "day_count": "30/360", "calendar": "IN"},
        "settlement_date": "2026-12-07", "quote": {"type": "clean_price", "value": 103.5}, "include_cashflows": False,
    }
    url = f"http://127.0.0.1:{port}/api/v1/bonds/analytics"
    results = []
    try:
        # baseline: framework + HTTP stack cost with no pricing work
        with httpx.Client(timeout=10) as client:
            client.get(f"http://127.0.0.1:{port}/health")
            base = []
            for _ in range(min(requests, 1000)):
                t0 = time.perf_counter_ns()
                client.get(f"http://127.0.0.1:{port}/health")
                base.append((time.perf_counter_ns() - t0) / 1e3)
        results.append({"endpoint": "GET /health (baseline)", "concurrency": 1, "requests": len(base),
                        "throughput_rps": float("nan"), "server_p50_us": float("nan"), **_pct(base)})
        for conc in concurrency_levels:
            per_worker = max(1, requests // conc)
            latencies: list[float] = []
            server_us: list[float] = []
            lock = threading.Lock()

            # bind loop-local state explicitly (the pool finishes before the next iteration anyway)
            def worker(_, per_worker=per_worker, lock=lock, latencies=latencies, server_us=server_us):
                local, srv = [], []
                with httpx.Client(timeout=10) as client:
                    client.post(url, json=body)  # warm connection
                    for _ in range(per_worker):
                        t0 = time.perf_counter_ns()
                        r = client.post(url, json=body)
                        local.append((time.perf_counter_ns() - t0) / 1e3)
                        srv.append(float(r.headers["x-process-time-ms"]) * 1e3)
                        if r.status_code != 200:
                            raise RuntimeError(r.text)
                with lock:
                    latencies.extend(local)
                    server_us.extend(srv)

            t0 = time.perf_counter()
            with ThreadPoolExecutor(conc) as pool:
                list(pool.map(worker, range(conc)))
            wall = time.perf_counter() - t0
            results.append({"endpoint": "POST /api/v1/bonds/analytics", "concurrency": conc,
                            "requests": len(latencies), "throughput_rps": len(latencies) / wall,
                            "server_p50_us": float(np.percentile(server_us, 50)), **_pct(latencies)})
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    return results


def environment() -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_version": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
    }


def run_benchmarks(output_dir: Path, quick: bool = False) -> int:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("benchmarking (quick)" if quick else "benchmarking (full)", flush=True)
    results = {"environment": environment(), "mode": "quick" if quick else "full"}
    results["scalar_latency"] = bench_scalar_latency(1000 if quick else 5000)
    print("  scalar latency done", flush=True)
    sizes = [100, 1000, 10_000] if quick else [100, 1000, 10_000, 100_000]
    results["batch_scaling"] = bench_batch_scaling(sizes, scalar_cap=10_000)
    print("  batch scaling done", flush=True)
    results["memory"] = bench_memory(10_000 if quick else 100_000)
    results["accuracy"] = bench_accuracy(300 if quick else 2000)
    print("  accuracy done", flush=True)
    results["ci_calibration"] = bench_calibration(300 if quick else 2000)
    results["api_latency"] = bench_api(500 if quick else 4000, [1, 8])
    print("  api done", flush=True)
    results["total_seconds"] = time.perf_counter() - t0

    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "RESULTS.md").write_text(render_markdown(results), encoding="utf-8")
    print(render_markdown(results))
    return 0


def render_markdown(r: dict) -> str:
    env = r["environment"]
    lines = [
        "# Benchmark results (measured)",
        "",
        f"Generated by `python -m bondengine bench{' --quick' if r['mode'] == 'quick' else ''}` at {env['timestamp_utc']}.",
        f"Environment: {env['os']}, {env['processor']} ({env['logical_cpus']} logical CPUs), "
        f"{env['implementation']} {env['python']}, NumPy {env['numpy']}. Single process.",
        "Workload: seeded random term sheets (all day counts, frequencies 0/1/2/4/12, stubs, calendars, "
        "both yield conventions), settlement 2026-12-07.",
        "",
        "## Single-bond latency (microseconds)",
        "",
        "| operation | p50 | p95 | p99 | max |",
        "|---|---|---|---|---|",
    ]
    s = r["scalar_latency"]
    for key, label in [("cold_price_from_yield", "cold: schedule + plan + price"),
                       ("warm_price_from_yield", "warm: price from yield (+risk)"),
                       ("warm_yield_from_price", "warm: yield from price (solver)")]:
        m = s[key]
        lines.append(f"| {label} | {m['p50_us']:.1f} | {m['p95_us']:.1f} | {m['p99_us']:.1f} | {m['max_us']:.1f} |")
    it = s["solver_iterations"]
    lines += ["", f"Solver iterations: p50 {it['p50']:.0f}, p99 {it['p99']:.0f}, max {it['max']}.", "",
              "## Batch pricing throughput (vectorised engine)", "",
              "| positions | avg flows | cold s | warm s | warm pos/s | scalar loop s | speedup |",
              "|---|---|---|---|---|---|---|"]
    for b in r["batch_scaling"]:
        sc = f"{b['scalar_loop_warm_seconds']:.3f}" if "scalar_loop_warm_seconds" in b else "n/a"
        sp = f"{b['vectorised_speedup_vs_scalar']:.2f}x" if "vectorised_speedup_vs_scalar" in b else "n/a"
        lines.append(f"| {b['positions']:,} | {b['avg_cashflows']:.1f} | {b['cold_seconds']:.3f} | "
                     f"{b['warm_seconds_best_of_3']:.3f} | {b['warm_throughput_per_s']:,.0f} | {sc} | {sp} |")
    m, a, c = r["memory"], r["accuracy"], r["ci_calibration"]
    lines += [
        "", "## Memory, accuracy, calibration", "",
        f"- Peak traced memory, cold batch of {m['positions']:,}: {m['peak_traced_mb']:.1f} MiB "
        f"({m['bytes_per_position']:,.0f} B/position).",
        f"- Max relative error float64 vs 50-digit Decimal ({a['bonds']} bonds): {a['max_rel_error_float64_vs_decimal50']:.2e}.",
        f"- Max yield round-trip error: {a['max_abs_yield_roundtrip_error']:.2e}.",
        f"- Elasticity 95% CI empirical coverage over {c['trials']} simulations: {c['empirical_coverage']:.3f} "
        f"(binomial s.e. {c['binomial_se']:.3f}).",
        "", "## REST API latency (client-measured round trip; price->yield; uvicorn, 1 worker, loopback)", "",
        "Server time = middleware-measured handler time (`x-process-time-ms`), excluding HTTP client/socket cost.", "",
        "| endpoint | concurrency | requests | throughput rps | p50 us | p95 us | p99 us | server p50 us |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in r["api_latency"]:
        if "error" in x:
            lines.append(f"| error: {x['error']} | | | | | |")
            continue
        rps = "n/a" if math.isnan(x["throughput_rps"]) else f"{x['throughput_rps']:,.0f}"
        srv = "n/a" if math.isnan(x["server_p50_us"]) else f"{x['server_p50_us']:.0f}"
        lines.append(f"| {x['endpoint']} | {x['concurrency']} | {x['requests']} | {rps} | {x['p50_us']:.0f} | "
                     f"{x['p95_us']:.0f} | {x['p99_us']:.0f} | {srv} |")
    lines += ["", f"Total benchmark wall time: {r['total_seconds']:.1f} s.", ""]
    return "\n".join(lines)
