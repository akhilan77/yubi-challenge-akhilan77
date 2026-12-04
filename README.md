# Yubi Bond Pricing Engine — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing engine. It turns a bond **term sheet** plus **market data**
(a yield, a price, or a zero curve) into prices, accrued interest, cash-flow schedules and risk measures. It also
estimates the **price elasticity of demand** from bid data.

It ships as a Python library, a REST API, a browser UI and a CLI. Docker runs it end to end on sample data.

## One-command execution

```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

The build installs hash-locked dependencies and **runs the automated test suite. A failing test fails the build.**
The container then prices the sample portfolio (`src/data/sample_bonds.csv`). It cross-checks every invariant,
solves z-spreads against the sample curve, estimates demand elasticity and exits non-zero if any check fails.
`make run` does the same. Measured: a fully cold build (base image pull, hash-verified install, test gate) plus the demo run takes about 25 s with Docker Desktop 4.x on Windows 11.

API and web UI: `docker run --rm -p 8000:8000 yubi-bond-engine serve`, then open <http://localhost:8000>
(interactive API docs: <http://localhost:8000/docs>).

## What it handles

| Area | Supported |
|---|---|
| Day counts | ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA, 30/360 (ISDA bond basis), 30E/360. Exact rationals. |
| Schedules | Annual, semi-annual, quarterly, monthly, zero-coupon; short front / short back stubs; end-of-month rule; no day drift |
| Business days | Following, Modified Following, Preceding, Modified Preceding, Unadjusted; weekend + rule-based holiday calendars (`WEEKENDS_ONLY`, `IN`) |
| Coupons | FIXED (rate/frequency per regular period) or ACCRUAL (rate × year fraction, e.g. ACT/365F NCDs) |
| Yield conventions | `STREET` (ICMA periodic compounding, fractional first period) and `ANNUAL_ACT365` (SEBI/XIRR-style) |
| Analytics | Clean/dirty price, accrued, YTM (price→yield solver), Macaulay & modified duration, convexity, DV01, yield elasticity |
| Market data | Zero curves (linear-zero or log-linear-DF), forward valuation to settlement, z-spread solver, versioned thread-safe curve store with optimistic concurrency |
| Demand | Constant-elasticity demand `ln Q = α + ε ln P`: OLS estimate, standard error, exact Student-t CI, p-value |
| Precision | float64 fast paths, plus a 50-digit `Decimal` reference engine (`high_precision: true` in the API) |

## Architecture and execution flow

```
             term sheet (CSV / JSON)            market data (quotes, curves)
                       │                                   │
          ┌────────────▼────────────┐          ┌───────────▼───────────┐
          │ bond.py  (validated,     │          │ market_data.py         │
          │ immutable, hashable)     │          │ copy-on-write, versioned│
          └────────────┬────────────┘          └───────────┬───────────┘
   calendar.py ──► schedule.py ──► cashflows.py (CashflowPlan, LRU-cached)
   daycount.py ────────┘                │  P(y) = Σ A_i (1+y/k)^-X_i
                        ┌───────────────┼──────────────────┬───────────────┐
                        ▼               ▼                  ▼               ▼
                 pricing.py        batch.py           reference.py      curve.py
                 scalar float64    NumPy vectorised   50-digit Decimal  zero curve, z-spread
                 + solver.py       bucketed Newton    (parity oracle)
                        └───────┬───────┴──────────────────┘
                                ▼
          portfolio.py (per-position validation, partial failure, totals)
                                ▼
          api/app.py (FastAPI + UI)   ·   cli.py (demo / serve / bench)
```

1. **Term sheet → `Bond`.** The `Bond` value object is frozen. Bad input such as maturity ≤ issue, frequency 3,
   coupon outside 0–100 %, an unknown calendar or NaN raises `InvalidTermSheetError`.
2. **`Bond` → schedule.** Coupon dates are rolled from an anchor (`anchor ± k·step`, never by repeated
   stepping), with stubs and the EOM rule. Accrual uses unadjusted dates; payment dates are business-day adjusted.
3. **(Bond, settlement, convention) → `CashflowPlan`.** Every convention reduces to the same formula:
   `P(y) = Σ Aᵢ (1 + y/k)^(−Xᵢ)`. For `STREET`, k = frequency and X = fractional quasi-coupon periods.
   For `ANNUAL_ACT365`, k = 1 and X = days/365. Plans are memoised.
4. **Plan → numbers.** Price, risk and the yield solve run in the scalar engine, the vectorised engine (bonds
   bucketed by cash-flow count) or the 50-digit reference. Tests require all three to agree.
5. **Portfolio / API.** Invalid positions are reported one by one and never abort a batch. Every response
   carries `x-request-id` and `x-process-time-ms`.

## Technology stack

Python 3.13, NumPy (vectorised batch), FastAPI + Pydantic v2 (validated REST API), Uvicorn (ASGI server),
vanilla HTML/JS/SVG UI (no build step), pytest + Hypothesis (property-based invariant testing),
Docker (`python:3.13.18-slim-bookworm`). Every dependency, including transitive ones, is pinned with sha256
hashes in `requirements.lock`.

## Prerequisites and local installation (without Docker)

You need Python ≥ 3.12. The full suite and demo are verified on CPython 3.13.1 and 3.14.0 (Windows 11), and inside the
Docker image (CPython 3.13 on Debian). The lock carries wheel hashes for each of these versions.

If you switch Python versions, delete `.venv` and create it again. A venv created over an existing one keeps the
old compiled wheels, and NumPy then fails with `No module named 'numpy._core._multiarray_umath'`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install --require-hashes --no-deps -r requirements.lock
```

Commands (from the repository root; set `PYTHONPATH=src`, or `pip install -e .`):

```bash
PYTHONPATH=src python -m bondengine demo     # end-to-end run on sample data -> output/
PYTHONPATH=src python -m bondengine serve    # API + UI on http://127.0.0.1:8000
PYTHONPATH=src python -m bondengine bench    # full benchmarks (several minutes) -> tests/benchmarks/RESULTS.md
PYTHONPATH=src python -m bondengine bench --quick --output output/bench   # ~30 s, leaves the committed results alone
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --require-hashes --no-deps -r requirements.lock
$env:PYTHONPATH="src"
python -m bondengine demo
```

## Testing

```bash
python -m pytest -q                                   # full suite (~30 s): 151 tests
python -m pytest -q -m "not slow"                     # what the Docker build runs
python -m pytest -q --hypothesis-profile=thorough     # 2,000 random cases per property
```

| Suite | What it proves |
|---|---|
| `tests/unit` | Day counts vs ISDA reference values; Excel `PRICE`/`YIELD`/`DURATION` examples; closed forms; calendars; schedules; curves; t-distribution; every validation error |
| `tests/invariants` | Property-based (Hypothesis) on random term sheets: round trip yield→price→yield ≤ 1e-10; P strictly decreasing and convex; dirty = clean + accrued; analytic duration/convexity = finite differences; float64 = 50-digit Decimal; vectorised = scalar; bit-for-bit determinism; pull-to-par; par bond = 100; Newton = independent Decimal bisection |
| `tests/concurrency` | 16-thread pricing = serial; no torn curve reads and no lost updates under 4 writers + 4 readers; exactly one winner under optimistic concurrency; concurrent API calls |
| `tests/stress` | Any float input (NaN, ±inf, ±1e6) gives a correct answer or a clean error; 2,000-bond out-of-sample portfolio; garbage quotes per row; 20k-position throughput floor |
| `tests/integration` | Every endpoint, plus HTTP 400/404/409/413/422 paths, CSV partial failure and the UI assets |

## API

Errors are JSON: `{"error", "request_id", ...}`. The status codes are: 422 schema violation, 400 domain error
(for example settlement after maturity), 404 unknown curve, 409 version conflict, 413 body over 6 MB.

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness and version |
| `GET /api/v1/conventions` | Supported enums |
| `POST /api/v1/bonds/analytics` | Price/yield/risk for one bond; `quote.type` ∈ `yield`, `clean_price`, `dirty_price`; optional `high_precision`, `include_cashflows` |
| `POST /api/v1/bonds/schedule` | Full coupon schedule with stubs and payment dates |
| `POST /api/v1/bonds/price-yield-profile` | Exact price vs duration and duration+convexity approximations |
| `POST /api/v1/bonds/curve-price` | Price off a stored (`curve_id`) or inline curve at a z-spread, or solve the z-spread from `clean_price` |
| `POST /api/v1/portfolio/price` | Batch (≤ 20,000 positions, JSON), vectorised; per-position errors |
| `POST /api/v1/portfolio/price-csv` | Same, from CSV text (columns as `src/data/sample_bonds.csv`) |
| `GET/PUT /api/v1/market/curves/{id}` | Read / upsert a curve; `expected_version` enables optimistic concurrency |
| `POST /api/v1/analytics/demand-elasticity` | Elasticity estimate with confidence interval |
| `POST /api/v1/daycount` | Year fraction (float + exact rational) |

Sample usage:

```bash
curl -s localhost:8000/api/v1/bonds/analytics -H 'content-type: application/json' -d '{
  "bond": {"bond_id": "IN-GSEC-0718-2033", "issue_date": "2023-08-14", "maturity_date": "2033-08-14",
           "coupon_rate": 0.0718, "frequency": 2, "day_count": "30/360", "calendar": "IN", "end_of_month": false},
  "settlement_date": "2026-12-07",
  "quote": {"type": "clean_price", "value": 103.5},
  "include_cashflows": false, "high_precision": true }'
```

```python
from datetime import date
from bondengine.bond import Bond
from bondengine.cashflows import build_plan, YieldConvention
from bondengine.pricing import yield_from_clean_price

bond = Bond("IN-GSEC-0718-2033", date(2023, 8, 14), date(2033, 8, 14), "0.0718", 2, "30/360", calendar="IN")
res = yield_from_clean_price(build_plan(bond, date(2026, 12, 7), YieldConvention.STREET), 103.5)
print(res.yield_to_maturity, res.modified_duration, res.dv01)
```

## Measured performance (summary)

Full tables and the environment are in [`tests/benchmarks/RESULTS.md`](tests/benchmarks/RESULTS.md).
Regenerate them with `python -m bondengine bench`. Measured on a 16-thread Intel laptop, Windows 11, CPython 3.13.1:

- Warm single-bond price + risk: p50 8.9 µs, p99 78.7 µs. Warm price→yield: p50 56.9 µs, p99 576 µs.
- Batch, warm: about 19–27k positions/s up to 100,000 positions. Cold 100k (building every schedule): 42 s.
- Accuracy: float64 vs 50-digit Decimal, max relative error 1.9e-15. Yield round trip, max error 8.7e-16.
- Elasticity 95 % CI: empirical coverage 0.949 over 2,000 simulations.

## Repository layout

```
src/bondengine/   engine: daycount, calendar, bond, schedule, cashflows, solver, pricing, batch,
                  reference, curve, market_data, elasticity, portfolio, dataio, synthetic, benchmark, cli
src/bondengine/api/   FastAPI app, schemas, static UI
src/data/         synthetic sample portfolio, INR zero curve, demand observations (illustrative, not live data)
tests/            unit, invariants, concurrency, stress, integration; benchmarks/ = measured results
Dockerfile, requirements.lock (hash-pinned), requirements.in, pyproject.toml, Makefile
```

## Known limitations

These are deliberate scope choices:

- Option-free bulleted bonds only: no call/put schedules, sinking funds or floating coupons.
- No ex-dividend (record-date) periods.
- Long stubs are not supported.
- The `IN` calendar has fixed-date holidays only. Lunar holidays must be supplied as extra dates.
- Curves are supplied as zero rates; there is no bootstrapping from par instruments.
- The curve store is in memory, per process.
