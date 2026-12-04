**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** T K Akhilan
**Institution & Roll Identifier:** VIT Chennai | 23BCE1557
**GitHub Repository Link:** https://github.com/akhilan77/yubi-challenge-akhilan77
**Target Commit Hash:** a1b11137c15c7c615d4de4e7e127e0914b9d8138

## 1. Problem Definition
Turn term sheets (dates, coupon, frequency, day count, business-day and stub rules) and market data (yield,
price or zero curve) into prices, accrued interest, cash flows and risk. Results must be deterministic,
convention-exact, adversarially robust and fast. "Price elasticity" covers yield
elasticity of price and demand elasticity estimated from bids.

## 2. Solution Approach with use case
An analyst reprices an INR book:
1. Uploads a CSV or sends JSON term sheets.
2. Positions are validated one by one; bad rows are rejected without aborting the batch.
3. Yields and prices are solved; duration, convexity, DV01 and totals are returned.
4. Z-spreads are solved against a versioned curve; bids yield an elasticity with a CI.

Trade-offs: Python + NumPy over C++ (auditability, delivery speed; hot loops vectorised). Option-free bonds
only, so every supported convention is provably exact.

## 3. User Interface Design
One-page UI, no build step. Tabs: Price & Risk (metrics, price–yield chart vs duration/convexity
approximations, cash flows, 50-digit mode), Portfolio (CSV, totals, rejects), Curve & Z-spread (versioned
edits), Demand Elasticity (scatter + fit). All numbers come from the API.

## 4. System Architecture & Technical Approach
Every convention reduces to **P(y) = Σ Aᵢ(1+y/k)^−Xᵢ**. STREET (ICMA) uses k = frequency and Xᵢ = fractional
quasi-coupon periods; ANNUAL_ACT365 (SEBI/XIRR) uses k = 1 and Xᵢ = days/365. Risk measures are closed-form
derivatives: D_mod = −P′/P, C = P″/P, DV01 = −P′·10⁻⁴.
- Day counts use exact `Fraction`s; schedules come from `anchor ± k·step`, so dates never drift.
- Immutable plans are LRU-cached.
- Safeguarded Newton keeps a root bracket, so convergence is guaranteed.
- The vectorised batch uses CSR storage and buckets bonds by cash-flow count, capping padding at 2×.
  Its analytic bracket comes from S·b^−X_first and S·b^−X_last.
- A 50-digit `Decimal` oracle checks parity.
- The curve store is copy-on-write and versioned.

## 5. Invariants, Concurrency & Edge Conditions
Hypothesis properties over random term sheets (150 cases in CI, 2,000 verified):
- yield→price→yield round trip ≤ 1e-10;
- P strictly decreasing and convex;
- dirty = clean + accrued;
- analytic risk = finite differences;
- float64 = Decimal-50;
- vectorised = scalar;
- bit-identical reruns;
- par bond = 100; pull-to-par.

Concurrency: 16 threads match serial pricing; no torn reads or lost curve updates; under optimistic locking,
exactly one of 12 writers wins.
Adversarial cases: NaN/±inf, domain-bound yields, Feb-29 EOM, 1-day and 100-year bonds, malformed CSV.

## 6. Empirical Benchmarks & Performance Metrics
Measured (`tests/benchmarks/RESULTS.md`) on Windows 11, Intel 16-thread laptop, CPython 3.13.1,
NumPy 2.5.5, single process, with seeded random term sheets:

| Metric | Result |
|---|---|
| Warm price+risk | p50 8.9 µs, p99 78.7 µs |
| Warm price→yield | p50 56.9 µs, p99 576 µs |
| Batch warm, 10k / 100k | 18,986 / 21,454 pos/s |
| Vectorised vs scalar (10k) | 1.85× |
| float64 vs Decimal-50 | 1.9e-15 max rel. error |
| Elasticity 95% CI coverage | 0.949 (2,000 sims) |
| API, 1 worker | p50 2.28 ms (server 0.90 ms), 413 rps |

## 7. Trade-Off Analysis & Scalability Limits
- Exact rationals are auditable but slow: about 65% of cold build time. The fast path uses floats, and exact
  terms are built lazily.
- Cached plans cost about 5 KB per position and make warm reprices 8–9× faster.
- At 10× scale (1M positions): cold schedule generation takes about 7 minutes single-threaded; the plan cache
  needs about 6 GB; the API is GIL-bound (concurrency 8 gives the same throughput as 1).
- Remediation: shard books across processes; precompute daily plans into columnar storage (Arrow); run
  multi-worker uvicorn; move curves to Redis; compile schedule generation (Rust/Cython).

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5) for scaffolding, tests and docs; all output verified by tests.
- **Wrong reference value:** The AI's ISDA test expected 0.506625 for 30-Jul-1999→30-Jan-2000. A manual count
  gives 155/365 + 29/366 = 0.503893; the engine was right and the test was fixed.
- **Type bug:** The schedule endpoint added a `Decimal` to a `Fraction` (`TypeError`), caught by an
  integration test.
- **Ill-conditioning:** Hypothesis found a 20-day zero priced at 301 (y ≈ −99.9999998%). There, one ulp of
  yield moves the price by 1e-4, so a 1e-14 relative stop left visible error. Fix: stop within 4 ulps, and
  test the backward-stability bound |ΔP| ≤ 16·|P′|·ulp(y).
- **Cache thrash:** A 100k warm reprice took 44 s (as long as cold): the 65k LRU thrashed. Resized: 4.7 s.
