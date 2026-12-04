"""HTTP API integration tests (in-process via Starlette TestClient)."""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from bondengine.api.app import create_app
from bondengine.dataio import DATA_DIR

GSEC = {
    "bond_id": "IN-GSEC-0718-2033", "issue_date": "2023-08-14", "maturity_date": "2033-08-14",
    "coupon_rate": 0.0718, "frequency": 2, "day_count": "30/360", "calendar": "IN", "end_of_month": False,
}


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def analytics(client, **over):
    body = {"bond": GSEC, "settlement_date": "2026-12-07", "quote": {"type": "yield", "value": 0.0652}}
    body.update(over)
    return client.post("/api/v1/bonds/analytics", json=body)


def test_health_and_ui(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "Bond Pricing Engine" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/favicon.svg").status_code == 200


def test_conventions(client):
    data = client.get("/api/v1/conventions").json()
    assert "ACT/ACT-ICMA" in data["day_counts"] and "ANNUAL_ACT365" in data["yield_conventions"]


def test_analytics_happy_path_with_cashflows_and_headers(client):
    r = analytics(client)
    assert r.status_code == 200
    d = r.json()
    assert d["accrued_interest"] == pytest.approx(7.18 * 113 / 360, abs=1e-12)
    assert d["dirty_price"] == pytest.approx(d["clean_price"] + d["accrued_interest"], abs=1e-12)
    assert len(d["cashflows"]) == 14
    assert sum(c["present_value"] for c in d["cashflows"]) == pytest.approx(d["dirty_price"], abs=1e-9)
    assert r.headers["x-request-id"] and float(r.headers["x-process-time-ms"]) >= 0


def test_price_quote_round_trip_via_api(client):
    y = analytics(client).json()
    p = analytics(client, quote={"type": "clean_price", "value": y["clean_price"]}).json()
    assert p["yield_to_maturity"] == pytest.approx(0.0652, abs=1e-12)


def test_high_precision_mode(client):
    d = analytics(client, quote={"type": "clean_price", "value": 103.5}, high_precision=True).json()
    hp = d["high_precision"]
    assert Decimal(hp["clean_price"]) == pytest.approx(Decimal("103.5"), abs=Decimal("1e-30"))
    assert float(hp["yield_to_maturity"]) == pytest.approx(d["yield_to_maturity"], abs=1e-13)


@pytest.mark.parametrize(
    "mutate,status",
    [
        (lambda b: b["bond"].update(frequency=3), 422),
        (lambda b: b["bond"].update(coupon_rate=-0.1), 422),
        (lambda b: b["bond"].update(maturity_date="2020-01-01"), 400),  # domain rule
        (lambda b: b.update(settlement_date="2040-01-01"), 400),  # after maturity
        (lambda b: b["quote"].update(value=-3), 400),  # yield -300%: 1 + y/2 <= 0 -> domain error
        (lambda b: b["quote"].update(type="spread"), 422),
        (lambda b: b.update(unknown_field=1), 422),
        (lambda b: b["bond"].update(bond_id="<script>"), 422),
        (lambda b: b["bond"].update(day_count="ACT/999"), 422),
    ],
)
def test_validation_and_domain_errors(client, mutate, status):
    body = {"bond": dict(GSEC), "settlement_date": "2026-12-07", "quote": {"type": "yield", "value": 0.0652}}
    mutate(body)
    r = client.post("/api/v1/bonds/analytics", json=body)
    assert r.status_code == status, r.text
    assert "error" in r.json() and "request_id" in r.json()


def test_non_finite_json_rejected(client):
    raw = '{"bond": %s, "settlement_date": "2026-12-07", "quote": {"type": "yield", "value": NaN}}' % (
        str(GSEC).replace("'", '"').replace("False", "false")
    )
    r = client.post("/api/v1/bonds/analytics", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_oversized_body_rejected(client):
    r = client.post("/api/v1/portfolio/price-csv", content=b"x" * 10, headers={"content-length": str(50_000_000),
                                                                             "content-type": "application/json"})
    assert r.status_code == 413


def test_schedule_endpoint(client):
    d = client.post("/api/v1/bonds/schedule", json={"bond": GSEC}).json()
    assert d["count"] == 20 and d["periods"][-1]["cashflow_per_100"] == pytest.approx(103.59)


def test_profile_endpoint_brackets_exact_price(client):
    d = client.post("/api/v1/bonds/price-yield-profile",
                    json={"bond": GSEC, "settlement_date": "2026-12-07", "center_yield": 0.0652, "points": 21}).json()
    pts = d["points"]
    assert len(pts) == 21
    prices = [p["dirty_price"] for p in pts]
    assert prices == sorted(prices, reverse=True)
    # duration+convexity approximation beats duration-only away from the centre
    edge = pts[0]
    assert abs(edge["duration_convexity_approx"] - edge["dirty_price"]) < abs(edge["duration_approx"] - edge["dirty_price"])


def test_portfolio_json_with_partial_failure(client):
    good = {"bond": GSEC, "quote": {"type": "yield", "value": 0.065}, "notional": 1e7}
    matured = {"bond": {**GSEC, "bond_id": "OLD", "issue_date": "2015-01-01", "maturity_date": "2020-01-01"},
               "quote": {"type": "yield", "value": 0.05}}
    unattainable = {"bond": {**GSEC, "bond_id": "HUGE"}, "quote": {"type": "yield", "value": -5}}
    d = client.post("/api/v1/portfolio/price", json={"settlement_date": "2026-12-07",
                                                     "positions": [good, matured, unattainable]}).json()
    assert [r["bond_id"] for r in d["rows"]] == ["IN-GSEC-0718-2033"]
    assert {e["bond_id"] for e in d["errors"]} == {"OLD", "HUGE"}
    assert d["totals"]["market_value"] == pytest.approx(d["rows"][0]["dirty_price"] / 100 * 1e7)


def test_portfolio_csv_sample(client):
    csv_text = (DATA_DIR / "sample_bonds.csv").read_text()
    d = client.post("/api/v1/portfolio/price-csv", json={"settlement_date": "2026-12-07", "csv": csv_text}).json()
    assert len(d["rows"]) == 20 and len(d["errors"]) == 1


def test_portfolio_csv_malformed_rows(client):
    csv_text = (
        "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,quote_type,quote_value\n"
        "A,2020-01-01,2030-01-01,0.05,2,30/360,yield,0.05\n"
        "B,not-a-date,2030-01-01,0.05,2,30/360,yield,0.05\n"
        "C,2020-01-01,2030-01-01,abc,2,30/360,yield,0.05\n"
        "D,2020-01-01,2030-01-01,0.05,2,30/360,yield,\n"
        "E,2020-01-01,2030-01-01,0.05,7,30/360,yield,0.05\n"
    )
    d = client.post("/api/v1/portfolio/price-csv", json={"settlement_date": "2026-12-07", "csv": csv_text}).json()
    assert [r["bond_id"] for r in d["rows"]] == ["A"]
    assert {e["bond_id"] for e in d["errors"]} == {"B", "C", "D", "E"}
    r = client.post("/api/v1/portfolio/price-csv", json={"settlement_date": "2026-12-07", "csv": "a,b\n1,2"})
    assert r.status_code == 400


def test_curve_crud_and_optimistic_concurrency(client):
    assert client.get("/api/v1/market/curves/INR-GSEC-ZERO").json()["version"] == 1
    body = {"as_of": "2026-12-07", "tenors": [1, 5, 10], "rates": [0.06, 0.065, 0.07], "compounding": "ANNUAL"}
    assert client.put("/api/v1/market/curves/TEST", json=body).json()["version"] == 1
    assert client.put("/api/v1/market/curves/TEST", json={**body, "expected_version": 1}).json()["version"] == 2
    stale = client.put("/api/v1/market/curves/TEST", json={**body, "expected_version": 1})
    assert stale.status_code == 409
    assert client.get("/api/v1/market/curves/NOPE").status_code == 404
    bad = client.put("/api/v1/market/curves/TEST", json={**body, "tenors": [5, 1, 10]})
    assert bad.status_code == 400
    assert client.put("/api/v1/market/curves/bad%20id", json=body).status_code == 400


def test_curve_price_z_spread(client):
    d = client.post("/api/v1/bonds/curve-price", json={
        "bond": GSEC, "settlement_date": "2026-12-07", "curve_id": "INR-GSEC-ZERO", "clean_price": 103.0}).json()
    assert d["clean_price"] == pytest.approx(103.0, abs=1e-9) and d["curve_version"] == 1
    again = client.post("/api/v1/bonds/curve-price", json={
        "bond": GSEC, "settlement_date": "2026-12-07", "curve_id": "INR-GSEC-ZERO", "z_spread": d["z_spread"]}).json()
    assert again["clean_price"] == pytest.approx(103.0, abs=1e-9)
    both = client.post("/api/v1/bonds/curve-price", json={"bond": GSEC, "settlement_date": "2026-12-07"})
    assert both.status_code == 400


def test_elasticity_and_daycount_endpoints(client):
    obs = [{"price": p, "quantity": 1000 * (p / 100) ** -3} for p in (96, 98, 100, 102, 104)]
    d = client.post("/api/v1/analytics/demand-elasticity", json={"observations": obs}).json()
    assert d["elasticity"] == pytest.approx(-3, abs=1e-9)
    dc = client.post("/api/v1/daycount", json={"convention": "ACT/ACT-ISDA", "start": "2003-11-01",
                                                "end": "2004-05-01"}).json()
    assert dc["year_fraction"] == pytest.approx(0.497724380567, abs=1e-12)
    assert client.post("/api/v1/daycount", json={"convention": "ACT/ACT-ICMA", "start": "2003-11-01",
                                                  "end": "2004-05-01"}).status_code == 400
    assert client.post("/api/v1/analytics/demand-elasticity",
                       json={"observations": obs[:2]}).status_code == 422
