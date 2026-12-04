"""Command-line entry point.

    python -m bondengine demo   # end-to-end run on sample data (default)
    python -m bondengine serve  # REST API + web UI on :8000
    python -m bondengine bench  # benchmarks -> tests/benchmarks/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from datetime import date
from pathlib import Path

from .cashflows import build_plan
from .curve import curve_dirty_price, solve_z_spread
from .dataio import DATA_DIR, load_curve, load_demand, load_positions
from .elasticity import estimate_demand_elasticity
from .logging_config import configure_logging
from .portfolio import price_portfolio
from .pricing import price_from_yield, yield_from_dirty_price
from .reference import reference_dirty_price

log = logging.getLogger("bondengine.cli")
DEMO_SETTLEMENT = date(2026, 12, 7)


def run_demo(output_dir: Path, settlement: date = DEMO_SETTLEMENT) -> int:
    """Price the sample portfolio, cross-check invariants, write results. Returns exit code."""
    t0 = time.perf_counter()
    positions, parse_errors = load_positions(DATA_DIR / "sample_bonds.csv")
    result = price_portfolio(positions, settlement)

    print(f"\n=== Portfolio pricing  (settlement {settlement}, {len(positions)} positions) ===")
    header = f"{'bond_id':<24}{'conv':<15}{'yield%':>9}{'clean':>11}{'dirty':>11}{'accrued':>9}{'modDur':>8}{'convex':>9}{'DV01':>8}"
    print(header)
    print("-" * len(header))
    for r in result.rows:
        print(
            f"{r['bond_id']:<24}{r['convention']:<15}{r['yield_to_maturity'] * 100:>9.4f}{r['clean_price']:>11.5f}"
            f"{r['dirty_price']:>11.5f}{r['accrued_interest']:>9.5f}{r['modified_duration']:>8.3f}"
            f"{r['convexity']:>9.2f}{r['dv01']:>8.4f}"
        )
    for e in parse_errors + result.errors:
        print(f"  [rejected] {e.get('bond_id')}: {e['error']}")
    t = result.totals
    print(
        f"\nPortfolio MV {t['market_value']:,.2f} | DV01 {t['dv01']:,.2f} per bp | "
        f"MV-weighted mod. duration {t['mv_weighted_modified_duration']:.3f} | batch {result.elapsed_ms:.1f} ms"
    )

    # ---- invariant cross-checks on every priced bond ------------------------
    failures = []
    max_roundtrip = max_parity = 0.0
    by_index = {r["index"]: r for r in result.rows}
    for idx, row in by_index.items():
        pos = positions[idx]
        plan = build_plan(pos.bond, settlement, pos.convention)
        y = row["yield_to_maturity"]
        rt = yield_from_dirty_price(plan, price_from_yield(plan, y).dirty_price).yield_to_maturity
        max_roundtrip = max(max_roundtrip, abs(rt - y))
        ref = float(reference_dirty_price(plan, repr(y)))
        max_parity = max(max_parity, abs(ref - row["dirty_price"]))
        if abs(row["dirty_price"] - row["clean_price"] - row["accrued_interest"]) > 1e-9:
            failures.append(f"{row['bond_id']}: dirty != clean + accrued")
        if not row["convexity"] > 0:
            failures.append(f"{row['bond_id']}: convexity not positive")
        up = price_from_yield(plan, y + 1e-4).dirty_price
        if not up < row["dirty_price"]:
            failures.append(f"{row['bond_id']}: price not decreasing in yield")
    if max_roundtrip > 1e-10:
        failures.append(f"yield round-trip error {max_roundtrip:.2e} > 1e-10")
    if max_parity > 1e-8:
        failures.append(f"float64 vs 50-digit parity error {max_parity:.2e} > 1e-8")
    print(f"\nInvariants: yield round-trip max err {max_roundtrip:.2e} | float64 vs Decimal-50 max err {max_parity:.2e}")

    # ---- curve pricing + z-spread -------------------------------------------
    curve_id, curve = load_curve(DATA_DIR / "sample_curve.json")
    print(f"\n=== Curve pricing vs {curve_id} (z-spread solved from market price) ===")
    curve_rows = []
    for r in result.rows:
        if not r["bond_id"].startswith("IN-"):
            continue
        pos = positions[r["index"]]
        plan = build_plan(pos.bond, settlement, pos.convention)
        z, _ = solve_z_spread(curve, plan, r["dirty_price"])
        repriced = curve_dirty_price(curve, plan, z)
        if abs(repriced - r["dirty_price"]) > 1e-8:
            failures.append(f"{r['bond_id']}: z-spread reprice mismatch")
        curve_rows.append({"bond_id": r["bond_id"], "z_spread_bp": z * 1e4, "curve_price_at_zero_spread": curve_dirty_price(curve, plan)})
        print(f"{r['bond_id']:<24} z-spread {z * 1e4:>9.2f} bp   fair dirty @0bp {curve_rows[-1]['curve_price_at_zero_spread']:>10.5f}")

    # ---- demand elasticity --------------------------------------------------
    prices, qty = load_demand(DATA_DIR / "sample_demand.csv")
    est = estimate_demand_elasticity(prices, qty)
    print(
        f"\n=== Price elasticity of demand (n={est.n_observations}) ===\n"
        f"epsilon = {est.elasticity:.3f}  95% CI [{est.ci_low:.3f}, {est.ci_high:.3f}]  "
        f"R^2 = {est.r_squared:.3f}  p = {est.p_value:.2e}  elastic: {est.demand_is_elastic}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "settlement_date": settlement.isoformat(),
        "portfolio": {"rows": result.rows, "errors": parse_errors + result.errors, "totals": result.totals},
        "curve_pricing": curve_rows,
        "demand_elasticity": est.to_dict(),
        "invariants": {"max_yield_roundtrip_error": max_roundtrip, "max_decimal_parity_error": max_parity, "failures": failures},
    }
    (output_dir / "demo_results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    _write_csv(output_dir / "demo_portfolio.csv", result.rows)
    elapsed = time.perf_counter() - t0
    print(f"\nWrote {output_dir / 'demo_results.json'} and demo_portfolio.csv in {elapsed:.2f}s")
    if failures:
        print("INVARIANT FAILURES:\n  " + "\n  ".join(failures))
        return 1
    print("All invariant checks passed.")
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.12g}" if isinstance(v, float) and math.isfinite(v) else v) for k, v in r.items()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bondengine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    demo = sub.add_parser("demo", help="run end-to-end on sample data")
    demo.add_argument("--output", type=Path, default=Path("output"))
    serve = sub.add_parser("serve", help="start the REST API and web UI")
    serve.add_argument("--host", default=os.environ.get("BONDENGINE_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.environ.get("BONDENGINE_PORT", "8000")))
    serve.add_argument("--workers", type=int, default=1)
    bench = sub.add_parser("bench", help="run benchmarks")
    bench.add_argument("--quick", action="store_true", help="smaller workloads (CI / docker)")
    bench.add_argument("--output", type=Path, default=Path("tests/benchmarks"))
    args = parser.parse_args(argv)

    configure_logging("WARNING" if args.command in (None, "demo", "bench") else None)
    if args.command in (None, "demo"):
        return run_demo(getattr(args, "output", Path("output")))
    if args.command == "serve":
        import uvicorn

        uvicorn.run("bondengine.api.app:create_app", factory=True, host=args.host, port=args.port, workers=args.workers)
        return 0
    if args.command == "bench":
        from .benchmark import run_benchmarks

        return run_benchmarks(args.output, quick=args.quick)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
