"use strict";
// Vanilla JS front-end. All numbers come from the API; nothing is computed or
// faked client-side except chart scaling. User text is always escaped.

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (x, d = 4) => (x === null || x === undefined || !isFinite(x) ? "—" : Number(x).toFixed(d));
const money = (x) => (isFinite(x) ? Number(x).toLocaleString(undefined, { maximumFractionDigits: 2 }) : "—");

async function api(path, body, method) {
  const res = await fetch(path, {
    method: method || (body ? "POST" : "GET"),
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) {
    let msg = data.error || `HTTP ${res.status}`;
    if (data.details) msg += "\n" + data.details.map((d) => `• ${d.loc.slice(1).join(".")}: ${d.msg}`).join("\n");
    throw new Error(msg);
  }
  return data;
}

function showError(el, err) { el.textContent = err ? err.message || String(err) : ""; el.hidden = !err; }
async function withBusy(btn, fn) { btn.disabled = true; try { await fn(); } finally { btn.disabled = false; } }

// ------------------------------------------------------------------ tabs + boot
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
  if (t.dataset.tab === "curve") loadCurves();
}));

async function boot() {
  try {
    const h = await api("/health");
    $("#health").textContent = `API ok · v${h.version}`; $("#health").className = "pill ok";
    const conv = await api("/api/v1/conventions");
    document.querySelectorAll("select[data-enum]").forEach((sel) => {
      sel.innerHTML = conv[sel.dataset.enum].map((v) => `<option>${esc(v)}</option>`).join("");
    });
    $("#bond-form [name=day_count]").value = "30/360";
    $("#bond-form [name=calendar]").value = "IN";
    $("#bond-form [name=business_day_convention]").value = "FOLLOWING";
  } catch (e) { $("#health").textContent = "API unreachable"; $("#health").className = "pill bad"; }
}

// ------------------------------------------------------------------ price tab
function bondFromForm() {
  const f = new FormData($("#bond-form"));
  const comp = f.get("compounding_frequency");
  return {
    bond_id: f.get("bond_id"),
    issue_date: f.get("issue_date"),
    maturity_date: f.get("maturity_date"),
    coupon_rate: Number(f.get("coupon_pct")) / 100,
    frequency: Number(f.get("frequency")),
    day_count: f.get("day_count"),
    business_day_convention: f.get("business_day_convention"),
    calendar: f.get("calendar"),
    stub: f.get("stub"),
    coupon_basis: f.get("coupon_basis"),
    compounding_frequency: comp ? Number(comp) : null,
    end_of_month: f.get("end_of_month") === "on",
  };
}

function cards(el, items) {
  el.innerHTML = items.map(([k, v]) => `<div class="card"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("");
}

$("#bond-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = ev.submitter || $("#bond-form button");
  await withBusy(btn, async () => {
    showError($("#price-error"), null);
    try {
      const f = new FormData($("#bond-form"));
      const qtype = f.get("quote_type");
      let qval = Number(f.get("quote_value"));
      if (qtype === "yield") qval /= 100;
      const req = {
        bond: bondFromForm(), settlement_date: f.get("settlement_date"),
        quote: { type: qtype, value: qval }, yield_convention: f.get("yield_convention"),
        include_cashflows: true, high_precision: f.get("high_precision") === "on",
      };
      const r = await api("/api/v1/bonds/analytics", req);
      cards($("#metric-cards"), [
        ["Yield to maturity", fmt(r.yield_to_maturity * 100, 6) + " %"],
        ["Clean price", fmt(r.clean_price, 6)], ["Dirty price", fmt(r.dirty_price, 6)],
        ["Accrued", fmt(r.accrued_interest, 6)], ["Macaulay dur.", fmt(r.macaulay_duration, 4) + " y"],
        ["Modified dur.", fmt(r.modified_duration, 4)], ["Convexity", fmt(r.convexity, 3)],
        ["DV01 /100", fmt(r.dv01, 6)], ["Yield elasticity", fmt(r.yield_elasticity, 4)],
        ["Solver iters", r.solver_iterations],
      ]);
      const hp = $("#hp-box");
      if (r.high_precision) {
        hp.hidden = false;
        hp.textContent = Object.entries(r.high_precision).map(([k, v]) => `${k.padEnd(18)} ${v}`).join("\n");
      } else hp.hidden = true;
      $("#cf-table").innerHTML = "<tr><th>Payment date</th><th>Amount /100</th><th>Periods (X)</th><th>Discount factor</th><th>PV</th></tr>" +
        r.cashflows.map((c) => `<tr><td>${esc(c.payment_date)}</td><td>${fmt(c.amount, 6)}</td><td>${fmt(c.periods, 6)}</td><td>${fmt(c.discount_factor, 8)}</td><td>${fmt(c.present_value, 6)}</td></tr>`).join("");
      $("#price-result").hidden = false;
      const prof = await api("/api/v1/bonds/price-yield-profile", {
        bond: req.bond, settlement_date: req.settlement_date, yield_convention: req.yield_convention,
        center_yield: r.yield_to_maturity, shift_bp: 300, points: 61,
      });
      drawProfile(prof);
    } catch (e) { showError($("#price-error"), e); }
  });
});

// ------------------------------------------------------------------ charts (SVG)
function lineChart(svg, series, opts) {
  const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height, m = { l: 56, r: 16, t: 14, b: 34 };
  const xs = series.flatMap((s) => s.pts.map((p) => p[0])), ys = series.flatMap((s) => s.pts.map((p) => p[1])).filter(isFinite);
  if (!xs.length) { svg.innerHTML = ""; return; }
  let [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  if (x1 === x0) x1 = x0 + 1; if (y1 === y0) { y1 += 1; y0 -= 1; }
  const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
  const X = (x) => m.l + ((x - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (y) => H - m.b - ((y - y0) / (y1 - y0)) * (H - m.t - m.b);
  let out = "";
  for (let i = 0; i <= 4; i++) {
    const yv = y0 + ((y1 - y0) * i) / 4, xv = x0 + ((x1 - x0) * i) / 4;
    out += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${Y(yv)}" y2="${Y(yv)}"/>`;
    out += `<text x="${m.l - 6}" y="${Y(yv) + 4}" text-anchor="end">${esc(opts.yfmt(yv))}</text>`;
    out += `<text x="${X(xv)}" y="${H - m.b + 16}" text-anchor="middle">${esc(opts.xfmt(xv))}</text>`;
  }
  out += `<text x="${(W + m.l) / 2}" y="${H - 4}" text-anchor="middle">${esc(opts.xlabel)}</text>`;
  series.forEach((s, i) => {
    if (s.dots) s.pts.forEach((p) => { out += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${s.r || 2.4}" fill="${s.color}" opacity="${s.opacity || 0.55}" stroke="#fff" stroke-width="${s.r ? 1 : 0}"/>`; });
    else out += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dash ? 'stroke-dasharray="5 4"' : ""} points="${s.pts.filter((p) => isFinite(p[1])).map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")}"/>`;
    out += `<rect x="${m.l + 10 + i * 190}" y="${m.t}" width="10" height="10" fill="${s.color}"/><text x="${m.l + 24 + i * 190}" y="${m.t + 9}">${esc(s.name)}</text>`;
  });
  svg.innerHTML = out;
}

function drawProfile(p) {
  const pts = p.points;
  lineChart($("#profile-chart"), [
    { name: "Exact dirty price", color: "var(--s1)", pts: pts.map((q) => [q.yield * 100, q.dirty_price]), width: 2.5 },
    { name: "Duration only", color: "var(--s2)", dash: true, pts: pts.map((q) => [q.yield * 100, q.duration_approx]) },
    { name: "Duration + convexity", color: "var(--s3)", dash: true, pts: pts.map((q) => [q.yield * 100, q.duration_convexity_approx]) },
  ], { xlabel: "Yield (%)", xfmt: (v) => v.toFixed(2), yfmt: (v) => v.toFixed(2) });
}

// ------------------------------------------------------------------ portfolio tab
$("#pf-sample").addEventListener("click", async () => {
  try { const s = await api("/api/v1/sample/portfolio-csv"); $("#pf-csv").value = s.csv; $("#pf-settle").value = s.settlement_date; }
  catch (e) { showError($("#pf-error"), e); }
});
$("#pf-file").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  if (file.size > 5_000_000) { showError($("#pf-error"), new Error("file larger than 5 MB")); return; }
  $("#pf-csv").value = await file.text();
});
$("#pf-run").addEventListener("click", (ev) => withBusy(ev.target, async () => {
  showError($("#pf-error"), null);
  try {
    const r = await api("/api/v1/portfolio/price-csv", { settlement_date: $("#pf-settle").value, csv: $("#pf-csv").value });
    const t = r.totals || {};
    cards($("#pf-totals"), [
      ["Positions priced", t.positions_priced ?? 0], ["Rejected", r.errors.length],
      ["Market value", money(t.market_value)], ["Portfolio DV01", money(t.dv01)],
      ["MV-wtd mod. dur.", fmt(t.mv_weighted_modified_duration, 3)], ["Engine time", fmt(r.elapsed_ms, 2) + " ms"],
    ]);
    $("#pf-table").innerHTML = "<tr><th>Bond</th><th>Convention</th><th>Yield %</th><th>Clean</th><th>Dirty</th><th>Accrued</th><th>Mod. dur</th><th>Convexity</th><th>DV01</th><th>Market value</th></tr>" +
      r.rows.map((x) => `<tr><td>${esc(x.bond_id)}</td><td>${esc(x.convention)}</td><td>${fmt(x.yield_to_maturity * 100, 4)}</td><td>${fmt(x.clean_price, 5)}</td><td>${fmt(x.dirty_price, 5)}</td><td>${fmt(x.accrued_interest, 5)}</td><td>${fmt(x.modified_duration, 3)}</td><td>${fmt(x.convexity, 2)}</td><td>${fmt(x.dv01, 5)}</td><td>${money(x.market_value)}</td></tr>`).join("");
    $("#pf-errors").innerHTML = r.errors.length
      ? `<h3>Rejected positions</h3><div class="error">${r.errors.map((e) => esc(`[${e.stage}] ${e.bond_id || "line " + e.line}: ${e.error}`)).join("\n")}</div>` : "";
  } catch (e) { showError($("#pf-error"), e); }
}));

// ------------------------------------------------------------------ curve tab
async function loadCurves() {
  try {
    const list = await api("/api/v1/market/curves");
    const sel = $("#curve-select"), keep = sel.value;
    sel.innerHTML = list.map((c) => `<option>${esc(c.curve_id)}</option>`).join("");
    if (keep && list.some((c) => c.curve_id === keep)) sel.value = keep;
    if (list.length) await showCurve(sel.value);
  } catch (e) { showError($("#zs-error"), e); }
}
let currentCurve = null;
async function showCurve(id) {
  const c = await api("/api/v1/market/curves/" + encodeURIComponent(id));
  currentCurve = c;
  $("#curve-version").textContent = "v" + c.version;
  $("#curve-tenors").value = c.tenors.join(", ");
  $("#curve-rates").value = c.rates_continuous.map((r) => ((Math.exp(r) - 1) * 100).toFixed(4)).join(", ");
  lineChart($("#curve-chart"), [
    { name: "Zero rate (cont., %)", color: "var(--s1)", pts: c.sampled.map((p) => [p.t, p.zero_rate * 100]) },
    { name: "Pillars", color: "var(--s2)", dots: true, r: 4, opacity: 1, pts: c.tenors.map((t, i) => [t, c.rates_continuous[i] * 100]) },
  ], { xlabel: "Tenor (years)", xfmt: (v) => v.toFixed(1), yfmt: (v) => v.toFixed(2) });
}
$("#curve-select").addEventListener("change", (e) => showCurve(e.target.value).catch((err) => showError($("#zs-error"), err)));
$("#curve-save").addEventListener("click", (ev) => withBusy(ev.target, async () => {
  const msg = $("#curve-msg");
  try {
    const nums = (s) => s.split(",").map((x) => x.trim()).filter((x) => x !== "").map(Number);
    const snap = await api("/api/v1/market/curves/" + encodeURIComponent(currentCurve.curve_id), {
      as_of: currentCurve.as_of, tenors: nums($("#curve-tenors").value), rates: nums($("#curve-rates").value).map((r) => r / 100),
      compounding: "ANNUAL", interpolation: currentCurve.interpolation, expected_version: currentCurve.version,
    }, "PUT");
    msg.textContent = `Saved as version ${snap.version}.`;
    await showCurve(snap.curve_id);
  } catch (e) { msg.textContent = "Rejected: " + e.message; }
}));
$("#zs-run").addEventListener("click", (ev) => withBusy(ev.target, async () => {
  showError($("#zs-error"), null);
  try {
    const f = new FormData($("#bond-form"));
    const r = await api("/api/v1/bonds/curve-price", {
      bond: bondFromForm(), settlement_date: f.get("settlement_date"), curve_id: $("#curve-select").value,
      clean_price: Number($("#zs-price").value), yield_convention: f.get("yield_convention"),
    });
    cards($("#zs-result"), [
      ["Z-spread", fmt(r.z_spread_bp, 3) + " bp"], ["Curve version", "v" + r.curve_version],
      ["Dirty price", fmt(r.dirty_price, 6)], ["Accrued", fmt(r.accrued_interest, 6)],
      ["Equivalent YTM", fmt(r.yield_to_maturity * 100, 5) + " %"], ["Modified dur.", fmt(r.modified_duration, 4)],
    ]);
  } catch (e) { showError($("#zs-error"), e); }
}));

// ------------------------------------------------------------------ demand tab
$("#dm-sample").addEventListener("click", async () => {
  try { $("#dm-data").value = (await api("/api/v1/sample/demand-csv")).csv; }
  catch (e) { showError($("#dm-error"), e); }
});
$("#dm-run").addEventListener("click", (ev) => withBusy(ev.target, async () => {
  showError($("#dm-error"), null);
  try {
    const rows = $("#dm-data").value.trim().split(/\r?\n/).filter((l) => l && !/^\s*price/i.test(l));
    const obs = rows.map((l, i) => {
      const [p, q] = l.split(",").map(Number);
      if (!isFinite(p) || !isFinite(q)) throw new Error(`line ${i + 1}: expected "price,quantity"`);
      return { price: p, quantity: q };
    });
    const r = await api("/api/v1/analytics/demand-elasticity", { observations: obs, confidence: 0.95 });
    cards($("#dm-result"), [
      ["Elasticity ε", fmt(r.elasticity, 4)], ["95% CI", `[${fmt(r.ci_low, 3)}, ${fmt(r.ci_high, 3)}]`],
      ["Std. error", fmt(r.std_error, 4)], ["R²", fmt(r.r_squared, 4)], ["p-value", Number(r.p_value).toExponential(2)],
      ["n", r.n_observations], ["Elastic demand?", r.demand_is_elastic ? "yes (|ε|>1)" : "not proven"],
    ]);
    const xs = obs.map((o) => o.price), lo = Math.min(...xs), hi = Math.max(...xs);
    const fit = Array.from({ length: 40 }, (_, i) => { const p = lo + ((hi - lo) * i) / 39; return [p, Math.exp(r.intercept + r.elasticity * Math.log(p))]; });
    lineChart($("#dm-chart"), [
      { name: "Observed bids", color: "var(--s2)", dots: true, pts: obs.map((o) => [o.price, o.quantity]) },
      { name: "Fitted Q = e^α P^ε", color: "var(--s1)", pts: fit },
    ], { xlabel: "Price", xfmt: (v) => v.toFixed(2), yfmt: (v) => Math.round(v).toLocaleString() });
  } catch (e) { showError($("#dm-error"), e); }
}));

boot();
