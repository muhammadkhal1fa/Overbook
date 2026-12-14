/* Hotel Analytics — frontend (plain JavaScript, no external libraries, so the app also works offline).
   Pages are chosen from the address hash: #/overview, #/regression, #/regression/<model id>, #/classification,
   #/comparison, #/clustering. All data comes from the FastAPI backend (/api/...).
   The app shows no data until the user uploads a CSV of bookings on the Overview page; that upload stays loaded
   (its id is kept in sessionStorage) while moving between pages. */
"use strict";

const view = document.getElementById("view");
const cache = {};

/* ---------- helpers ---------- */
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf = new Intl.NumberFormat("en-US");
const int = (v) => (v == null ? "–" : nf.format(Math.round(v)));
const eur = (v, d = 2) => (v == null ? "–" : "€" + Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
const pct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const dec = (v, d = 3) => (v == null ? "–" : Number(v).toFixed(d));

async function api(path, options) {
  if (!options && cache[path]) return cache[path];
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const err = new Error(body.detail || `Request failed (${r.status})`);
    err.status = r.status;
    throw err;
  }
  if (!options) cache[path] = body;
  return body;
}

/* ---------- icons (inline SVG, stroke = currentColor) ---------- */
const svg = (inner, size = 18, sw = 2) =>
  `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
const ICONS = {
  overview: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
  regression: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
  classification: '<rect x="4" y="4" width="6" height="6" rx="1.5"/><rect x="14" y="4" width="6" height="6" rx="1.5"/><rect x="4" y="14" width="6" height="6" rx="1.5"/><circle cx="17" cy="17" r="3"/>',
  comparison: '<path d="M3 21h18M6 17v-6M11 17V5M16 17V9M21 17v-3"/>',
  clustering: '<circle cx="7" cy="7" r="2"/><circle cx="11" cy="13" r="2"/><circle cx="17" cy="7" r="2"/><circle cx="17" cy="16" r="2"/><circle cx="6" cy="18" r="2"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v4h1"/>',
  check: '<path d="M5 12l5 5L20 7"/>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
  alert: '<path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
  x: '<path d="M18 6L6 18M6 6l12 12"/>',
  download: '<path d="M12 4v12M7 11l5 5 5-5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
};
const MODEL_ICONS = {
  forest: `<svg width="40" height="40" viewBox="0 0 38 38" fill="none" aria-hidden="true"><g stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M19 9v6M19 15l-8 7M19 15l8 7M11 22v5M27 22v5"/></g><circle cx="19" cy="7" r="4" fill="currentColor"/><circle cx="11" cy="29" r="3.5" fill="currentColor" opacity=".55"/><circle cx="27" cy="29" r="3.5" fill="currentColor"/><circle cx="19" cy="15" r="3" fill="currentColor" opacity=".75"/></svg>`,
  linear: `<svg width="42" height="42" viewBox="0 0 40 40" fill="none" aria-hidden="true"><path d="M6 6v28h28" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" opacity=".5"/><g fill="var(--pink)"><circle cx="14" cy="14" r="2.6"/><circle cx="22" cy="10" r="2.6"/><circle cx="19" cy="21" r="2.6"/><circle cx="29" cy="17" r="2.6"/><circle cx="12" cy="25" r="2.6"/></g><path d="M9 29L32 9" stroke="var(--blue)" stroke-width="3" stroke-linecap="round"/><path d="M26 8.5h6.5V15" stroke="var(--blue)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
};
const modelIcon = (m) => MODEL_ICONS[m.family] || svg(ICONS.regression, 34);

document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = svg(ICONS[el.dataset.icon])));

/* ---------- theme ---------- */
const toggle = document.getElementById("theme-toggle");
function paintToggle() {
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  toggle.innerHTML = `${svg(dark ? ICONS.sun : ICONS.moon, 16)}<span>${dark ? "Light mode" : "Dark mode"}</span>`;
}
toggle.addEventListener("click", () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("theme", next);
  paintToggle();
});
paintToggle();

/* ---------- explanations: every card has a "How to read this" block; one switch shows or hides them all ---------- */
const explainOn = () => localStorage.getItem("hints") === "on";
const explain = (body, title = "How to read this") =>
  `<details class="explain"${explainOn() ? " open" : ""}><summary>${svg(ICONS.info, 15)}<span>${title}</span></summary><div class="explain-body">${body}</div></details>`;
const explainToggle = document.getElementById("explain-toggle");
function paintExplainToggle() {
  explainToggle.innerHTML = `${svg(ICONS.info, 16)}<span>Explanations: ${explainOn() ? "on" : "off"}</span>`;
}
explainToggle.addEventListener("click", () => {
  localStorage.setItem("hints", explainOn() ? "off" : "on");
  document.querySelectorAll("details.explain").forEach((d) => (d.open = explainOn()));
  paintExplainToggle();
});
paintExplainToggle();

/* ---------- the uploaded dataset (kept for this browser tab) ---------- */
const dataset = {
  id: () => sessionStorage.getItem("dataset"),
  set(d) {
    sessionStorage.setItem("dataset", d.id);
    sessionStorage.setItem("dataset-name", d.summary.name);
    cache[`/api/datasets/${d.id}`] = d;
    paintChip();
  },
  clear() {
    const id = this.id();
    if (id) delete cache[`/api/datasets/${id}`];
    sessionStorage.removeItem("dataset");
    sessionStorage.removeItem("dataset-name");
    paintChip();
  },
};
const chip = document.getElementById("dataset-chip");
function paintChip() {
  const name = sessionStorage.getItem("dataset-name");
  chip.hidden = !name;
  chip.innerHTML = name ? `${svg(ICONS.file, 15)}<span title="${esc(name)}">${esc(name)}</span>` : "";
}
paintChip();

/* ---------- charts (hand-drawn SVG) ---------- */
function niceScale(max, ticks = 4) {
  if (!(max > 0)) return { top: 1, step: 0.25 };
  const raw = max / ticks;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s * ticks >= max);
  return { top: step * ticks, step };
}

function frame(W, H, top, step, yfmt) {
  const L = 46, R = 8, T = 10, B = 26;
  const pw = W - L - R, ph = H - T - B;
  let g = "";
  for (let v = 0; v <= top + 1e-9; v += step) {
    const y = T + ph * (1 - v / top);
    g += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${yfmt(v)}</text>`;
  }
  return { L, T, pw, ph, g };
}

/** Vertical bars; several series are stacked. series: [{values, cls}] */
function barChart({ labels, series, height = 230, yfmt = int, tip, labelEvery = 1 }) {
  const W = 560, H = height, n = labels.length;
  const totals = labels.map((_, i) => series.reduce((a, s) => a + (s.values[i] || 0), 0));
  const { top, step } = niceScale(Math.max(...totals));
  const f = frame(W, H, top, step, yfmt);
  const slot = f.pw / n, bw = Math.max(4, slot * 0.68);
  let bars = "";
  labels.forEach((lab, i) => {
    const x = f.L + i * slot + (slot - bw) / 2;
    let base = 0, rects = "";
    series.forEach((s) => {
      const v = s.values[i] || 0;
      const h = (f.ph * v) / top, y = f.T + f.ph * (1 - (base + v) / top);
      rects += `<rect class="${s.cls}" x="${x}" y="${y}" width="${bw}" height="${Math.max(0, h)}" rx="${Math.min(3, bw / 4)}"/>`;
      base += v;
    });
    const label = i % labelEvery === 0 ? `<text x="${x + bw / 2}" y="${H - 8}" text-anchor="middle">${esc(lab)}</text>` : "";
    bars += `<g class="item"><title>${esc(tip ? tip(i) : lab)}</title>${rects}${label}</g>`;
  });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img">${f.g}${bars}</svg>`;
}

/** Line with dots and value labels (zero-based axis, so differences are not exaggerated). */
function lineChart({ labels, values, height = 230, yfmt = int, vfmt = int }) {
  const W = 560, H = height, n = labels.length;
  const { top, step } = niceScale(Math.max(...values.filter((v) => v != null)));
  const f = frame(W, H, top, step, yfmt);
  const slot = f.pw / n;
  const pts = values.map((v, i) => (v == null ? null : [f.L + slot * (i + 0.5), f.T + f.ph * (1 - v / top)]));
  const path = pts.filter(Boolean).map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
  let dots = "";
  pts.forEach((p, i) => {
    if (!p) return;
    dots += `<g class="item"><title>${esc(labels[i])}: ${vfmt(values[i])}</title><circle class="dot" cx="${p[0]}" cy="${p[1]}" r="4"/>
      <text class="value" x="${p[0]}" y="${p[1] - 10}" text-anchor="middle">${Math.round(values[i])}</text>
      <text x="${p[0]}" y="${H - 8}" text-anchor="middle">${esc(labels[i])}</text></g>`;
  });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img">${f.g}<path class="line" d="${path}"/>${dots}</svg>`;
}

/** Predicted against actual, one dot per booking; dots on the dashed diagonal are perfect predictions. */
function scatterChart({ actual, predicted, after, max = 400 }) {
  const W = 560, H = 380, step = 100;
  const f = frame(W, H - 14, max, step, (v) => "€" + v);
  const X = (v) => f.L + (f.pw * Math.min(Math.max(v, 0), max)) / max;
  const Y = (v) => f.T + f.ph * (1 - Math.min(Math.max(v, 0), max) / max);
  let xt = "";
  for (let v = 0; v <= max; v += step) xt += `<text x="${X(v)}" y="${H - 22}" text-anchor="middle">€${v}</text>`;
  const order = actual.map((_, i) => i).sort((a, b) => (after && after[a] ? 1 : 0) - (after && after[b] ? 1 : 0));
  const dots = order.map((i) => `<circle class="pt${after && after[i] ? " after" : ""}" cx="${X(actual[i]).toFixed(1)}" cy="${Y(predicted[i]).toFixed(1)}" r="2.6"/>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted against actual ADR">${f.g}
    <line class="diag" x1="${X(0)}" y1="${Y(0)}" x2="${X(max)}" y2="${Y(max)}"/>${dots}${xt}
    <text class="axis-title" x="${f.L + f.pw / 2}" y="${H - 3}" text-anchor="middle">Actual ADR</text>
    <text class="axis-title" transform="translate(11 ${f.T + f.ph / 2}) rotate(-90)" text-anchor="middle">Predicted ADR</text></svg>`;
}

/* ---------- page pieces ---------- */
const kpi = (label, value, note = "", cls = "") =>
  `<div class="kpi ${cls}"><div class="kpi-label">${esc(label)}</div><div class="kpi-value">${value}</div>${note ? `<div class="kpi-note">${note}</div>` : ""}</div>`;

const head = (eyebrow, title, sub, right = "") =>
  `<div class="page-head"><div><div class="eyebrow">${eyebrow}</div><h1>${title}</h1>${sub ? `<p class="sub">${sub}</p>` : ""}</div>${right}</div>`;

const empty = (icon, title, text) =>
  `<div class="empty"><div class="empty-icon">${svg(ICONS[icon], 26)}</div><h2>${esc(title)}</h2><p>${text}</p></div>`;

function loading(n = 4) {
  view.innerHTML = `<div class="page"><div class="grid kpis">${'<div class="skeleton"></div>'.repeat(n)}</div></div>`;
}

function showError(e) {
  view.innerHTML = `<div class="page"><div class="error"><b>Could not load this page.</b><br>${esc(e.message)}</div></div>`;
}

/* ---------- Overview: upload, then analysis ---------- */
function pickFile() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".csv,text/csv";
  input.addEventListener("change", () => input.files[0] && uploadFile(input.files[0]));
  input.click();
}

async function uploadFile(file) {
  if (!/\.csv$/i.test(file.name)) {
    renderUpload(`“${esc(file.name)}” is not a CSV file. Choose a .csv file of bookings.`);
    return;
  }
  view.innerHTML = `<div class="page">${head("Dataset", "Overview", "")}
    <div class="dropzone" style="cursor:default"><div class="spinner"></div><h2>Analysing ${esc(file.name)}</h2>
    <p>${(file.size / 1e6).toFixed(1)} MB · reading the rows and computing the statistics</p></div></div>`;
  try {
    const d = await api("/api/datasets", { method: "POST", body: file,
      headers: { "Content-Type": "text/csv", "X-Filename": encodeURIComponent(file.name) } });
    dataset.set(d);
    if (location.hash === "#/overview" || location.hash === "" || location.hash === "#/") renderAnalysis(d);
    else location.hash = "#/overview";
  } catch (e) {
    renderUpload(esc(e.message));
  }
}

function renderUpload(error = "") {
  view.innerHTML = `<div class="page">
    ${head("Dataset", "Overview", "Upload a CSV of bookings to see its statistics and charts, and to predict with the saved models.")}
    ${error ? `<div class="error" style="margin-bottom:14px">${error}</div>` : ""}
    <div class="dropzone" id="drop" role="button" tabindex="0">
      <div class="empty-icon">${svg(ICONS.upload, 26)}</div>
      <h2>Drop a CSV file here</h2>
      <p>Bookings in the H2.csv format, for example H2.csv itself. Extra columns are fine; the file stays on this computer.</p>
      <span class="btn primary">${svg(ICONS.file, 16)}Choose file</span>
    </div></div>`;
  const drop = document.getElementById("drop");
  drop.addEventListener("click", pickFile);
  drop.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && pickFile());
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && uploadFile(e.dataTransfer.files[0]));
}

function renderAnalysis(d) {
  const s = d.summary, c = d.charts, reg = d.regression;
  const missingCols = d.columns.filter((x) => x.missing > 0);
  const kpis = [
    kpi("Bookings", int(s.rows), `${s.columns} columns`),
    kpi("Exact duplicate rows", int(s.duplicates), `${pct(s.duplicates / s.rows)} of all rows`),
    kpi("Missing cells", pct(s.missing_share, 2), `${int(s.missing_cells)} cells in ${missingCols.length} column${missingCols.length === 1 ? "" : "s"}`),
    s.cancel_rate != null ? kpi("Cancellation rate", pct(s.cancel_rate), "IsCanceled = 1", "warm") : "",
    s.adr_median != null ? kpi("Median ADR", eur(s.adr_median), `mean ${eur(s.adr_mean)}`, "accent") : "",
    s.lead_median != null ? kpi("Median lead time", `${int(s.lead_median)} days`, "booking to arrival") : "",
  ].join("");

  const cards = [];
  if (c.adr_hist) {
    const h = c.adr_hist, labels = h.labels.map((l, i) => (i === h.labels.length - 1 ? `${l}+` : l));
    cards.push(`<div class="card"><div class="card-head"><div><h2>ADR distribution</h2><div class="muted">Bookings per €20 price band</div></div></div>
      ${barChart({ labels, series: [{ values: h.values, cls: "bar" }], labelEvery: 2,
                   tip: (i) => `€${h.labels[i]}${i === h.labels.length - 1 ? "+" : "–" + (Number(h.labels[i]) + 20)}: ${int(h.values[i])} bookings` })}
      ${explain(`Most bookings cost €60–160 a night; a few are much more expensive.`)}</div>`);
  }
  if (c.by_month) {
    const m = c.by_month, hasCancel = Array.isArray(m.canceled);
    const kept = hasCancel ? m.bookings.map((b, i) => b - m.canceled[i]) : m.bookings;
    const series = hasCancel ? [{ values: kept, cls: "bar" }, { values: m.canceled, cls: "bar-2" }] : [{ values: kept, cls: "bar" }];
    cards.push(`<div class="card"><div class="card-head"><div><h2>Bookings by arrival month</h2><div class="muted">All years combined</div></div>
      ${hasCancel ? '<div class="legend"><span><i style="background:var(--bar)"></i>Kept</span><span><i style="background:var(--bar-2);opacity:.55"></i>Canceled</span></div>' : ""}</div>
      ${barChart({ labels: m.labels, series, tip: (i) => `${m.labels[i]}: ${int(m.bookings[i])} bookings` +
        (hasCancel && m.bookings[i] ? `, ${int(m.canceled[i])} canceled (${pct(m.canceled[i] / m.bookings[i])})` : "") })}
      </div>`);
    if (Array.isArray(m.adr) && m.adr.some((v) => v != null)) {
      cards.push(`<div class="card"><div class="card-head"><div><h2>Mean ADR by arrival month</h2><div class="muted">Bookings with a room price, all years combined</div></div></div>
        ${lineChart({ labels: m.labels, values: m.adr, yfmt: (v) => "€" + v, vfmt: (v) => eur(v) })}
        ${explain(`Cheapest November–March, most expensive May–June: the seasonality the models learn.`)}</div>`);
    }
  }
  if (c.segments) {
    const max = Math.max(...c.segments.map((x) => x.bookings));
    cards.push(`<div class="card"><div class="card-head"><div><h2>Market segments</h2><div class="muted">Bookings per segment</div></div></div>
      <div class="hbars">${c.segments.map((x) => `
        <div class="hbar" title="${esc(x.name)}: ${int(x.bookings)} bookings${x.cancel_rate != null ? `, ${pct(x.cancel_rate)} canceled` : ""}">
          <span>${esc(x.name)}</span><div class="hbar-track"><div class="hbar-fill" style="width:${(100 * x.bookings) / max}%"></div></div>
          <span class="hbar-num">${int(x.bookings)}</span></div>`).join("")}</div>
      ${explain(`<b>TA</b> travel agent · <b>TO</b> tour operator · <b>Aviation</b> airline crews · <b>Complementary</b> free rooms (left out of training).`)}</div>`);
  }

  const ready = reg.ready
    ? `<div class="note">${svg(ICONS.check, 16)}<div><b>Ready for ADR prediction.</b> ${esc(reg.message)}
        <a href="#/regression">Choose a model ${svg(ICONS.arrow, 13)}</a></div></div>`
    : `<div class="warn">${svg(ICONS.alert, 16)}<div><b>Not ready for ADR prediction.</b> ${esc(reg.message)}</div></div>`;
  const period = s.first_arrival ? `arrivals ${esc(s.first_arrival)} to ${esc(s.last_arrival)}` : "no arrival dates found";

  view.innerHTML = `<div class="page">
    ${head("Dataset", esc(s.name), `${int(s.rows)} bookings · ${period}`,
      `<div class="actions"><button class="btn" id="replace">${svg(ICONS.upload, 15)}Replace file</button>
       <button class="btn ghost" id="remove">${svg(ICONS.x, 15)}Remove</button></div>`)}
    <div style="margin-bottom:14px">${ready}</div>
    <div class="grid kpis">${kpis}</div>
    <div style="margin:-6px 0 14px">${explain(`<b>Duplicates</b> are removed before training. Missing cells are mostly <b>Company</b> and <b>Agent</b> (none given). <b>ADR</b> = price per night, what the regression models predict.`, "What these numbers mean")}</div>
    ${cards.length ? `<div class="grid two">${cards.join("")}</div>` : ""}
    <div class="card">
      <div class="card-head"><div><h2>Columns</h2><div class="muted">Type, number of distinct values and missing values for each of the ${s.columns} columns</div></div></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Column</th><th>Type</th><th class="num">Distinct values</th><th class="num">Missing</th><th>Example</th></tr></thead>
        <tbody>${d.columns.map((x) => `<tr><td class="code">${esc(x.name)}</td><td><span class="pill">${x.type}</span></td>
          <td class="num">${int(x.unique)}</td>
          <td class="num">${x.missing ? `<span class="pill ${x.missing / s.rows > 0.5 ? "bad" : "warm"}">${int(x.missing)} · ${pct(x.missing / s.rows)}</span>` : '<span class="muted">0</span>'}</td>
          <td class="muted">${esc(x.example)}</td></tr>`).join("")}</tbody>
      </table></div>
      
    </div>
    ${s.adr_excluded ? `<p class="muted" style="margin-top:12px">Price charts leave out ${int(s.adr_excluded)} bookings without a room price (0 nights, ADR of 0 or above 1,000).</p>` : ""}
  </div>`;
  document.getElementById("replace").addEventListener("click", pickFile);
  document.getElementById("remove").addEventListener("click", async () => {
    const id = dataset.id();
    dataset.clear();
    if (id) fetch(`/api/datasets/${id}`, { method: "DELETE" }).catch(() => {});
    renderUpload();
  });
}

async function pageOverview() {
  const id = dataset.id();
  if (!id) return renderUpload();
  loading(6);
  try {
    renderAnalysis(await api(`/api/datasets/${id}`));
  } catch (e) {
    if (e.status === 404) {
      dataset.clear();
      return renderUpload(esc(e.message));
    }
    throw e;
  }
}

/* ---------- Regression / Classification ---------- */
function modelCard(task, m) {
  const t = m.test || {};
  return `<a class="model-card" href="#/${task}/${encodeURIComponent(m.id)}">
    <div class="model-icon">${modelIcon(m)}</div>
    <div style="display:flex;align-items:center;gap:8px"><span class="model-name">${esc(m.name)}</span><span class="pill accent">${esc(m.variant)}</span></div>
    <div class="model-sum">${esc(m.summary || "")}</div>
    <div class="model-stats">
      <div><span>Test MAE</span><b>${eur(t.MAE)}</b></div>
      <div><span>Test RMSE</span><b>${eur(t.RMSE)}</b></div>
      <div><span>Test R²</span><b>${dec(t.R2)}</b></div>
    </div>
    <div class="model-foot"><span class="muted">Validation MAE ${eur(m.validation && m.validation.MAE)}</span>
      <span class="model-open">Open ${svg(ICONS.arrow, 14)}</span></div>
  </a>`;
}

async function pageTask(task) {
  const meta = {
    regression: ["Task A", "Regression", "Predict the average daily rate (ADR) of a booking. Choose a model."],
    classification: ["Task B", "Classification", "Predict whether a booking will be canceled (IsCanceled)."],
  }[task];
  loading(2);
  const d = await api(`/api/models/${task}`);
  let body;
  if (!d.models.length) {
    body = task === "classification"
      ? empty("classification", "No classification models yet", "Cancellation models appear here as soon as they are exported and registered in <span class=\"code\">models/registry.json</span>.")
      : empty(task, "No saved models yet", `${esc(d.message || "")}`);
  } else {
    body = `<div class="grid models">${d.models.map((m) => modelCard(task, m)).join("")}</div>
      <p class="muted" style="margin-top:14px">Test scores are on the held-out test set (arrivals May–Aug 2017), which was never used for tuning. Lower MAE and RMSE are better; higher R² is better.</p>`;
  }
  view.innerHTML = `<div class="page">${head(meta[0], meta[1], meta[2])}${body}</div>`;
}

const PARAM_LABELS = {
  max_depth: "Maximum tree depth", max_features: "Columns tried per split", max_samples: "Rows per tree",
  min_samples_leaf: "Minimum bookings per leaf", n_estimators: "Number of trees", random_state: "Random seed",
  target: "Target", combined_feature: "Combined feature (tuning option)", penalty: "Penalty", alpha_used: "Ridge α used",
};
const paramValue = (v) => (v === null ? "no limit" : esc(v));
const PARAM_HELP = {
  n_estimators: (v) => `How many trees are built and averaged. More trees give a steadier average; ${v} was enough for the score to stop moving.`,
  max_depth: (v) => v == null ? "No limit on how many questions a tree may ask in a row." :
    `The most questions a tree may ask on one path from the top to a leaf. Every tree here reaches ${v}, so this limit is what stops them growing.`,
  max_features: (v) => typeof v === "number" ? `At every question the tree looks at only ${v} randomly chosen columns (of the 96 it has) and picks the best question among those. This makes the trees different from each other, which is what makes their average better than any one tree.`
    : `Share of the columns a tree looks at for each question.`,
  max_samples: (v) => v == null ? "Each tree gets a random sample as big as the training set, drawn with replacement (bootstrap): some bookings appear twice or more, about 37% are left out." : `Each tree is trained on ${v} of the bookings.`,
  min_samples_leaf: (v) => `A leaf (end of a path) must hold at least ${v} training booking${v === 1 ? "" : "s"}. With ${v}, trees may keep splitting until the depth limit.`,
  random_state: () => "Fixes the random choices so the same forest is built every time (the results can be reproduced).",
  target: (v) => /log/.test(v) ? "The model predicts the logarithm of the price, then turns it back into euros. So each input changes the price by a percentage, not by a fixed number of euros." : "The model predicts the price directly.",
  combined_feature: (v) => v === "none" ? "Tuning also tried adding a combined column (room × month or room × segment) so the model could learn, say, a summer price per room. None of them helped on validation, so none is used." : `Extra combined column: ${v}.`,
  penalty: () => "Ridge penalty: it pulls every weight towards 0, so rare categories cannot get extreme weights. Its strength is set per training booking so it scales with the amount of data.",
  alpha_used: (v) => `The actual penalty strength: 0.01 per booking × 41,089 training bookings ≈ ${Number(v).toFixed(0)}.`,
};

const predCache = {};
const COLUMN_LABELS = { ReservedRoomType: "Room", MarketSegment: "Segment", LeadTime: "Lead time",
  StaysInWeekNights: "Week nights", StaysInWeekendNights: "Weekend nights" };

async function renderUploadTab(task, m, box) {
  const id = dataset.id(), name = sessionStorage.getItem("dataset-name");
  if (!id) {
    box.innerHTML = `<div class="placeholder">No file uploaded yet.<br><a class="btn primary" style="margin-top:14px" href="#/overview">${svg(ICONS.upload, 15)}Upload a CSV on the Overview page</a></div>`;
    return;
  }
  const key = `${id}/${task}/${m.id}`;
  if (!predCache[key]) {
    box.innerHTML = `<div class="placeholder"><div class="spinner"></div>Predicting every booking in <b>${esc(name)}</b> with ${esc(m.name)}…</div>`;
    try {
      predCache[key] = await api(`/api/datasets/${id}/predict/${task}/${m.id}`, { method: "POST" });
    } catch (e) {
      if (e.status === 404) dataset.clear();
      box.innerHTML = `<div class="warn">${svg(ICONS.alert, 16)}<div><b>Cannot predict this file.</b> ${esc(e.message)}
        ${e.status === 404 ? ' <a href="#/overview">Upload again</a>' : ""}</div></div>`;
      return;
    }
  }
  const p = predCache[key], s = p.stats;
  const after = (p.scores || []).find((x) => x.key === "after");
  const train = (p.scores || []).find((x) => x.key === "train");
  const unknown = Object.entries(p.unknown || {});

  let scoreBlock = "";
  if (p.scores) {
    const overlap = p.in_training_period > 0 && train
      ? `<div class="warn" style="margin-bottom:12px">${svg(ICONS.alert, 16)}<div>${pct(p.in_training_period, 0)} of these bookings are from the training period, so their scores are optimistic.${after ? ` Honest score: <b>MAE ${eur(after.MAE)}</b>.` : ""}</div></div>` : "";
    const match = after && Math.abs(after.MAE - m.test.MAE) < 0.005 && after.rows === 15081
      ? `<div class="note" style="margin-top:12px">${svg(ICONS.check, 16)}<div>Matches the report's test MAE (${int(after.rows)} test bookings).</div></div>` : "";
    scoreBlock = `<div class="card" style="margin-top:14px"><div class="card-head"><div><h2>Accuracy against the file's real ADR</h2>
        <div class="muted">Bookings with a real room price only (the report's cleaning rules), ${int(p.excluded)} left out</div></div></div>
      ${overlap}
      <div class="table-wrap"><table><thead><tr><th>Bookings</th><th class="num">Count</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">R²</th><th class="num">Bias</th></tr></thead>
      <tbody>${p.scores.map((x) => `<tr class="${x.key === "after" ? "highlight" : ""}"><td>${esc(x.group)}${x.key === "after" ? ' <span class="pill accent">honest score</span>' : ""}</td>
        <td class="num">${int(x.rows)}</td><td class="num"><b>${eur(x.MAE)}</b></td><td class="num">${eur(x.RMSE)}</td><td class="num">${dec(x.R2)}</td>
        <td class="num">${x.Bias >= 0 ? "+" : "−"}${eur(Math.abs(x.Bias))}</td></tr>`).join("")}</tbody></table></div>
      ${match}
      ${explain(`<b>Honest score</b> = bookings from May 2017 on, never seen by the model. <b>MAE</b> average miss per night · <b>RMSE</b> big misses count more · <b>R²</b> share of price differences explained (1 = perfect) · <b>Bias</b> average of predicted − real (negative = too low).`)}</div>`;
  }

  const charts = [];
  if (p.scatter) {
    charts.push(`<div class="card"><div class="card-head"><div><h2>Predicted against actual</h2><div class="muted">${int(p.scatter.actual.length)} bookings sampled · dashed line = perfect prediction</div>
      ${p.scatter.after ? '<div class="legend" style="margin-top:8px"><span><i style="background:var(--bar);opacity:.5"></i>Training period</span><span><i style="background:var(--warm)"></i>From May 2017 (unseen)</span></div>' : ""}</div></div>
      ${scatterChart(p.scatter)}
      ${explain(`Each dot is a booking. On the dashed line = exact; above = predicted too high, below = too low.`)}</div>`);
  }
  const h = p.hist, hl = h.labels.map((l, i) => (i === h.labels.length - 1 ? `${l}+` : l));
  charts.push(`<div class="card"><div class="card-head"><div><h2>Predicted ADR</h2><div class="muted">Bookings per €20 band of the prediction</div></div></div>
    ${barChart({ labels: hl, series: [{ values: h.values, cls: "bar-warm" }], labelEvery: 2,
                 tip: (i) => `Predicted €${h.labels[i]}${i === h.labels.length - 1 ? "+" : "–" + (Number(h.labels[i]) + 20)}: ${int(h.values[i])} bookings` })}
    </div>`);

  const cols = p.preview.columns, hasActual = p.preview.rows.length && "Actual" in p.preview.rows[0];
  const err = (r) => !r.Scored ? '<span class="pill" title="No real room price (0 nights, ADR 0, Complementary or no guests), so not scored">not scored</span>'
    : (r.Predicted - r.Actual >= 0 ? "+" : "−") + eur(Math.abs(r.Predicted - r.Actual));
  const preview = `<div class="card" style="margin-top:14px"><div class="card-head"><div><h2>First ${p.preview.rows.length} bookings</h2>
      <div class="muted">The download has every booking, with all original columns</div></div></div>
    <div class="table-wrap"><table class="nowrap"><thead><tr>${cols.map((c) => `<th${/^(Adults|LeadTime|Stays)/.test(c) ? ' class="num"' : ""}>${esc(COLUMN_LABELS[c] || c)}</th>`).join("")}<th class="num">Predicted ADR</th>
      ${hasActual ? '<th class="num">Actual ADR</th><th class="num">Error</th>' : ""}</tr></thead>
    <tbody>${p.preview.rows.map((r) => `<tr>${cols.map((c) => `<td${/^(Adults|LeadTime|Stays)/.test(c) ? ' class="num"' : ""}>${esc(r[c])}</td>`).join("")}<td class="num"><b>${eur(r.Predicted)}</b></td>
      ${hasActual ? `<td class="num">${eur(r.Actual)}</td><td class="num muted">${err(r)}</td>` : ""}</tr>`).join("")}</tbody>
    </table></div>
    </div>`;

  box.innerHTML = `<div class="result-head"><div><b>${esc(name)}</b> <span class="muted">· ${int(p.rows)} bookings predicted in ${p.seconds} s</span></div>
      <a class="btn primary" href="${esc(p.download)}" download>${svg(ICONS.download, 15)}Download predictions (CSV)</a></div>
    <div class="grid kpis" style="margin-bottom:0">
      ${kpi("Mean predicted ADR", eur(s.mean), "per night", "accent")}
      ${kpi("Median predicted ADR", eur(s.median))}
      ${kpi("Lowest prediction", eur(s.min))}
      ${kpi("Highest prediction", eur(s.max))}
    </div>
    
    ${unknown.length ? `<div class="muted" style="margin-top:10px">Values never seen in training (treated as "none of the known values"): ${unknown.map(([c, v]) => `${esc(c)} ${v.map(esc).join(", ")}`).join(" · ")}</div>` : ""}
    ${scoreBlock}
    <div class="grid two" style="margin-top:14px;margin-bottom:0">${charts.join("")}</div>
    ${preview}`;
}

/* ---------- Single booking: live prediction ---------- */
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const single = JSON.parse(sessionStorage.getItem("booking") || "null") || {
  date: "2017-07-14", StaysInWeekNights: 2, StaysInWeekendNights: 1, LeadTime: 60, Adults: 2, Children: 0,
  ReservedRoomType: "A", Meal: "BB", MarketSegment: "Online TA", DistributionChannel: "TA/TO", Agent: "9", PreviousBookingsNotCanceled: 0,
};
const view_ = { tree: 0, seq: 0, timer: null, shown: null, whatif: "LeadTime" };

function isoWeek(y, m, d) {
  const t = new Date(Date.UTC(y, m, d)), day = t.getUTCDay() || 7;
  t.setUTCDate(t.getUTCDate() + 4 - day);
  return Math.ceil(((t - Date.UTC(t.getUTCFullYear(), 0, 1)) / 864e5 + 1) / 7);
}
function bookingForModel() {
  const [y, m, d] = single.date.split("-").map(Number);
  const { date, ...rest } = single;
  return { ...rest, ArrivalDateYear: y, ArrivalDateMonth: MONTHS[m - 1], ArrivalDateWeekNumber: isoWeek(y, m - 1, d) };
}

const stepper = (name, label, min, max, hint = "") => `<div class="field"><label for="f-${name}">${label}${hint ? `<span class="hint">${hint}</span>` : ""}</label>
  <div class="stepper"><button type="button" data-step="${name}" data-d="-1" aria-label="Less">−</button>
  <input id="f-${name}" name="${name}" type="number" min="${min}" max="${max}" step="1" value="${esc(single[name])}">
  <button type="button" data-step="${name}" data-d="1" aria-label="More">+</button></div></div>`;

function choice(name, label, spec, total) {
  const opts = spec.values.map((v, i) => {
    const share = spec.counts ? ` · ${pct(spec.counts[i] / total, spec.counts[i] / total < 0.01 ? 1 : 0)}` : "";
    return `<option value="${esc(v)}"${String(single[name]) === String(v) ? " selected" : ""}>${esc(v)}${share}</option>`;
  }).join("");
  return `<div class="field"><label for="f-${name}">${label}</label><select id="f-${name}" name="${name}">${opts}</select></div>`;
}

async function renderSingleTab(task, m, box) {
  const [sch, list] = await Promise.all([api(`/api/schema/${task}`), api(`/api/models/${task}`)]);
  const c = sch.columns, total = c.ReservedRoomType.counts.reduce((a, b) => a + b, 0);
  const other = list.models.find((x) => x.id !== m.id);
  const agents = c.Agent.values.map((v, i) => `<option value="${esc(v)}">${v === "none" ? "no travel agent" : `${int(c.Agent.counts[i])} bookings`}</option>`).join("");
  box.innerHTML = `<div class="live">
    <form class="card" id="booking-form" autocomplete="off" style="margin:0" onsubmit="return false">
      <div class="form-group"><div class="group-title">Stay</div><div class="fields">
        <div class="field"><label for="f-date">Arrival date</label><input id="f-date" name="date" type="date" value="${esc(single.date)}" required>
          <div class="derived" id="derived"></div></div>
        ${stepper("StaysInWeekNights", "Week nights", 0, 30, "Mon–Fri")}
        ${stepper("StaysInWeekendNights", "Weekend nights", 0, 15, "Sat–Sun")}
        <div class="field wide"><label for="f-LeadTime">Lead time<span class="hint" id="lead-out"></span></label>
          <input id="f-LeadTime-range" type="range" min="0" max="400" step="1" value="${esc(Math.min(400, single.LeadTime))}" aria-label="Lead time in days">
          <input id="f-LeadTime" name="LeadTime" type="number" min="0" max="800" step="1" value="${esc(single.LeadTime)}"></div>
      </div></div>
      <div class="form-group"><div class="group-title">Guests</div><div class="fields">
        ${stepper("Adults", "Adults", 0, 10)}${stepper("Children", "Children", 0, 10)}
        ${stepper("PreviousBookingsNotCanceled", "Earlier stays kept", 0, 80, "loyalty")}
      </div></div>
      <div class="form-group" style="margin-bottom:0"><div class="group-title">Booking</div><div class="fields">
        ${choice("ReservedRoomType", "Room type", c.ReservedRoomType, total)}
        ${choice("Meal", "Meal plan", c.Meal, total)}
        ${choice("MarketSegment", "Market segment", c.MarketSegment, total)}
        ${choice("DistributionChannel", "Channel", c.DistributionChannel, total)}
        <div class="field"><label for="f-Agent">Agent ID<span class="hint">or “none”</span></label>
          <input id="f-Agent" name="Agent" list="agent-list" value="${esc(single.Agent)}"><datalist id="agent-list">${agents}</datalist></div>
      </div></div>
      ${explain(`Meal: <b>BB</b> breakfast · <b>HB</b> + dinner · <b>FB</b> all meals · <b>SC</b> none. <b>TA/TO</b> travel agent / tour operator · <b>GDS</b> agents' booking systems. Room letters are anonymised in the data.`, "Field codes")}
    </form>
    <div class="card result" style="margin:0">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <div class="muted">Predicted ADR · ${esc(m.name)}</div><div class="live-dot" id="live-dot"><i></i><span>Live</span></div></div>
      <div class="price" id="price">–<small>per night</small></div>
      <div class="delta" id="delta" aria-live="polite">Change any field; the price updates as you type.</div>
      <div class="result-rows" id="result-rows"></div>
      <div id="result-note"></div>
      ${explain(`<b>ADR</b> = price per night. <b>Typical error</b> = the model's average miss on the test set.`)}
    </div>
  </div>
  <div class="card" id="whatif" style="margin:12px 0 0"></div>
  <div class="card" id="why" style="margin:12px 0 0"></div>`;

  const form = document.getElementById("booking-form");
  const range = document.getElementById("f-LeadTime-range"), lead = document.getElementById("f-LeadTime");
  const paintDerived = () => {
    const b = bookingForModel();
    const inRange = b.ArrivalDateYear >= 2015 && b.ArrivalDateYear <= 2017;
    document.getElementById("derived").innerHTML = `Week ${b.ArrivalDateWeekNumber} · ${b.ArrivalDateMonth} ${b.ArrivalDateYear}` +
      (inRange ? "" : ` <span class="pill warm" title="The training data has arrivals from 2015 to 2017 only">outside 2015–2017</span>`);
    document.getElementById("lead-out").textContent = `${single.LeadTime} days before arrival`;
  };
  const read = () => {
    const fd = new FormData(form);
    for (const [k, v] of fd.entries()) {
      if (k === "date") { if (/^\d{4}-\d{2}-\d{2}$/.test(v)) single.date = v; }
      else if (["ReservedRoomType", "Meal", "MarketSegment", "DistributionChannel", "Agent"].includes(k)) single[k] = String(v).trim() || "none";
      else if (v !== "" && Number.isFinite(Number(v))) single[k] = Math.max(0, Math.round(Number(v)));
    }
    sessionStorage.setItem("booking", JSON.stringify(single));
    paintDerived();
    schedule(task, m, other);
  };
  form.addEventListener("input", (e) => {
    if (e.target === range) lead.value = range.value;
    if (e.target === lead) range.value = Math.min(400, Number(lead.value) || 0);
    read();
  });
  form.addEventListener("click", (e) => {
    const b = e.target.closest("[data-step]");
    if (!b) return;
    const inp = document.getElementById(`f-${b.dataset.step}`);
    inp.value = Math.max(Number(inp.min), Math.min(Number(inp.max), (Number(inp.value) || 0) + Number(b.dataset.d)));
    read();
  });
  view_.shown = null;
  paintDerived();
  schedule(task, m, other, 0);
}

function schedule(task, m, other, wait = 70) {
  clearTimeout(view_.timer);
  view_.timer = setTimeout(() => livePredict(task, m, other), wait);
}

async function livePredict(task, m, other) {
  const seq = ++view_.seq, dot = document.getElementById("live-dot");
  if (!dot) return;
  dot.classList.add("busy");
  const body = (tree) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ booking: bookingForModel(), tree }) });
  try {
    const [r, o, w] = await Promise.all([
      api(`/api/predict/${task}/${m.id}`, body(view_.tree)),
      other ? api(`/api/predict/${task}/${other.id}`, body(0)).catch(() => null) : null,
      api(`/api/whatif/${task}`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ booking: bookingForModel(), feature: view_.whatif }) }).catch(() => null),
    ]);
    if (seq !== view_.seq || !document.getElementById("price")) return; // a newer change is already on its way
    paintResult(m, other, r, o);
    if (w) paintWhatIf(task, m, other, w, r.prediction);
    paintWhy(task, m, other, r.explain);
    dot.classList.remove("busy");
    dot.querySelector("span").textContent = `Live · ${Math.round(r.ms)} ms`;
  } catch (e) {
    if (seq !== view_.seq) return;
    dot.classList.remove("busy");
    document.getElementById("result-note").innerHTML = `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>${esc(e.message)}</div></div>`;
  }
}

function tween(el, to) {
  const from = view_.shown == null ? to : view_.shown, start = performance.now();
  view_.shown = to;
  const step = (now) => {
    const k = Math.min(1, (now - start) / 320), v = from + (to - from) * (1 - Math.pow(1 - k, 3));
    el.firstChild.nodeValue = eur(v);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  if (Math.abs(from - to) > 0.005) { el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); }
}

function paintResult(m, other, r, o) {
  const prev = view_.shown;
  tween(document.getElementById("price"), r.prediction);
  const delta = document.getElementById("delta"), d = prev == null ? 0 : r.prediction - prev;
  if (prev != null && Math.abs(d) >= 0.005) {
    delta.className = `delta ${d > 0 ? "up" : "down"}`;
    delta.innerHTML = `${d > 0 ? "▲" : "▼"} ${d > 0 ? "+" : "−"}${eur(Math.abs(d))} <span>from your last change</span>`;
    void delta.offsetWidth; delta.classList.add("pop");
  } else if (prev != null) {
    delta.className = "delta";
    delta.innerHTML = `No change in price <span>from your last change</span>`;
  }
  const nights = single.StaysInWeekNights + single.StaysInWeekendNights;
  document.getElementById("result-rows").innerHTML = `
    <div><span>Whole stay · ${nights} night${nights === 1 ? "" : "s"}</span><b>${nights ? eur(r.prediction * nights) : "–"}</b></div>
    ${o ? `<div><span>${esc(other.name)} says</span><b>${eur(o.prediction)} <span class="muted" style="font-weight:400">(${o.prediction >= r.prediction ? "+" : "−"}${eur(Math.abs(o.prediction - r.prediction))})</span></b></div>` : ""}
    <div><span>Typical error of this model</span><b>± ${eur(m.test.MAE)} <span class="muted" style="font-weight:400">test MAE</span></b></div>`;
  const unknown = Object.entries(r.unknown || {});
  document.getElementById("result-note").innerHTML = (nights === 0 ? `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>A stay of 0 nights has no room price; the training data left such bookings out.</div></div>` : "") +
    (unknown.length ? `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>Never seen in training: ${unknown.map(([k, v]) => `${esc(k)} ${v.map(esc).join(", ")}`).join("; ")}. The model treats it as “none of the known values”.</div></div>` : "");
}

/* ----- explanation: forest ----- */
function paintWhy(task, m, other, ex) {
  // m (the model's registry entry) is used by the explanations for its settings
  const box = document.getElementById("why");
  if (!ex) { box.innerHTML = `<h2>How this model decided</h2><p class="muted">This model has no explanation view yet.</p>`; return; }
  if (ex.kind === "contributions") return paintContributions(box, ex);
  const fresh = box.dataset.tree !== String(ex.tree) || !box.querySelector(".tree-svg");
  if (fresh) {
    box.dataset.tree = ex.tree;
    box._allSteps = false;
    box.innerHTML = `<div class="card-head"><div><h2>How the forest decided</h2>
        <div class="muted">One of the ${ex.trees} trees; your booking's path is in orange.</div></div>
        <div class="tree-nav"><button class="btn" data-tree="prev" aria-label="Previous tree">‹</button><b id="tree-name" style="min-width:110px;text-align:center"></b>
          <button class="btn" data-tree="next" aria-label="Next tree">›</button><button class="btn ghost" data-tree="typical">Most typical tree</button></div></div>
      ${treeSvg(ex)}
      ${explain(`Each circle is a question: <b>left = yes</b>, right = no. The € under it is the average price of training bookings that reached it. Orange = your booking's path; the ring is this tree's answer. Use ‹ › to see other trees.`, "How to read the tree")}
      <div class="grid two" style="margin:14px 0 0">
        <div><h2 style="font-size:14px">The questions this tree asked</h2><ol class="path-list" id="path-list"></ol>
          </div>
        <div><h2 style="font-size:14px">All ${ex.trees} trees' answers</h2><div class="muted" id="votes-note" style="margin-bottom:6px"></div><div id="votes"></div>
          ${explain(`Bars count trees by their answer. Dashed line = their average = the prediction. A wide spread means the trees disagree.`)}</div>
      </div>`;
    box.querySelector(".tree-nav").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tree]");
      if (!b) return;
      const cur = Number(box.dataset.tree), n = ex.trees;
      if (b.dataset.tree === "prev") view_.tree = (cur - 1 + n) % n;
      else if (b.dataset.tree === "next") view_.tree = (cur + 1) % n;
      else view_.tree = box._typical ?? 0;
      schedule(task, m, other, 0);
    });
  }
  updateTree(box, ex);
}

function treeLayout(ex) {
  const W = 960, top = 34, gap = 74;
  const pos = (d, s) => [W * (s + 0.5) / Math.pow(2, d), top + d * gap];
  return { W, top, gap, pos };
}

function treeSvg(ex) {
  const { W, top, gap, pos } = treeLayout(ex);
  const H = top + (ex.draw_depth + 1) * gap + 70;
  const byKey = new Map(ex.nodes.map((n) => [`${n.depth}:${n.slot}`, n]));
  let edges = "", nodes = "";
  ex.nodes.forEach((n) => {
    const [x, y] = pos(n.depth, n.slot);
    if (n.depth > 0) {
      const parent = byKey.get(`${n.depth - 1}:${n.slot >> 1}`), [px, py] = pos(n.depth - 1, n.slot >> 1);
      edges += `<path class="edge" data-edge="${parent.id}-${n.id}" d="M${px} ${py} C${px} ${(py + y) / 2}, ${x} ${(py + y) / 2}, ${x} ${y}"/>`;
      if (n.depth === 1) edges += `<text class="yesno" x="${(px + x) / 2 + (n.slot ? 14 : -14)}" y="${(py + y) / 2 - 2}" text-anchor="middle">${n.slot ? "no" : "yes"}</text>`;
    }
    const showLabel = n.depth <= 1;
    nodes += `<g class="node" data-id="${n.id}"><title>${esc(n.label || "Leaf: the tree's answer")} · average ADR ${eur(n.value)} over ${int(n.bookings)} training samples</title>
      <circle cx="${x}" cy="${y}" r="${n.depth === 0 ? 11 : 8}"/>
      <text class="q" x="${x}" y="${y - 15}" text-anchor="middle" ${showLabel ? "" : 'data-hide="1" opacity="0"'}>${esc(n.label || "")}</text>
      <text class="val" x="${x}" y="${y + 21}" text-anchor="middle">${eur(n.value, 0)}</text></g>`;
  });
  return `<svg class="tree-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Decision path through one tree">${edges}${nodes}<g id="tree-tail"></g></svg>`;
}

function updateTree(box, ex) {
  const { top, gap, pos } = treeLayout(ex);
  const on = new Set(ex.nodes.filter((n) => n.on_path).map((n) => n.id));
  const deepest = ex.nodes.filter((n) => n.on_path).sort((a, b) => b.depth - a.depth)[0];
  box.querySelectorAll(".node[data-id]").forEach((g) => {
    const id = Number(g.dataset.id), isOn = on.has(id);
    g.classList.toggle("on", isOn);
    g.classList.toggle("leaf", isOn && id === ex.leaf.node);
    const q = g.querySelector(".q");
    if (q.dataset.hide) q.setAttribute("opacity", isOn ? "1" : "0");
  });
  box.querySelectorAll(".edge").forEach((p) => {
    const [a, b] = p.dataset.edge.split("-").map(Number);
    p.classList.toggle("on", on.has(a) && on.has(b));
  });
  const [x, y] = pos(deepest.depth, deepest.slot);
  const more = ex.leaf.depth - deepest.depth;
  let tail;
  if (more > 0) {
    const ly = top + (ex.draw_depth + 1) * gap + 12;
    tail = `<path class="more" d="M${x} ${y + 10} L${x} ${ly - 12}"/>
      <text class="leaf-note" x="${x + 10}" y="${(y + ly) / 2 + 4}">+${more} more question${more === 1 ? "" : "s"}</text>
      <g class="node on leaf"><circle cx="${x}" cy="${ly}" r="11"/></g>
      <text class="leaf-label" x="${x + 18}" y="${ly + 5}">${eur(ex.leaf.value)}</text>
      <text class="leaf-note" x="${x + 18}" y="${ly + 21}">this tree's answer · average of ${int(ex.leaf.bookings)} training sample${ex.leaf.bookings === 1 ? "" : "s"} in this leaf</text>`;
  } else {
    tail = `<text class="leaf-label" x="${x + 16}" y="${y + 40}">${eur(ex.leaf.value)}</text>
      <text class="leaf-note" x="${x + 16}" y="${y + 56}">this tree's answer · average of ${int(ex.leaf.bookings)} training samples in this leaf</text>`;
  }
  box.querySelector("#tree-tail").innerHTML = tail;
  box.querySelector("#tree-name").textContent = `Tree ${ex.tree + 1} of ${ex.trees}`;
  const SHOW = 6, all = box._allSteps, steps = all || ex.path.length <= SHOW + 1 ? ex.path : ex.path.slice(0, SHOW);
  box.querySelector("#path-list").innerHTML = steps.map((s) => `<li>${esc(s.text)}</li>`).join("") +
    (steps.length < ex.path.length ? `<li class="no-count"><button class="btn ghost" id="all-steps" type="button">Show all ${ex.path.length} questions</button></li>` : "") +
    `<li class="leaf"><b>Answer ${eur(ex.leaf.value)}</b><span>${int(ex.leaf.bookings)} training sample${ex.leaf.bookings === 1 ? "" : "s"}</span></li>`;
  const allBtn = box.querySelector("#all-steps");
  if (allBtn) allBtn.addEventListener("click", () => { box._allSteps = true; updateTree(box, ex); });
  paintVotes(box, ex);
}

function paintVotes(box, ex) {
  const v = ex.votes, sorted = [...v].sort((a, b) => a - b), q = (p) => sorted[Math.floor(p * (sorted.length - 1))];
  box._typical = v.reduce((best, x, i) => (Math.abs(x - ex.average) < Math.abs(v[best] - ex.average) ? i : best), 0);
  const lo = Math.floor(sorted[0] / 10) * 10, hi = Math.max(lo + 10, Math.ceil(sorted[sorted.length - 1] / 10) * 10);
  const bins = Math.min(40, Math.max(8, (hi - lo) / 5)), w = (hi - lo) / bins, counts = new Array(bins).fill(0);
  v.forEach((x) => counts[Math.min(bins - 1, Math.floor((x - lo) / w))]++);
  const mine = Math.min(bins - 1, Math.floor((v[ex.tree] - lo) / w));
  const W = 460, H = 150, L = 8, B = 22, max = Math.max(...counts), bw = (W - 2 * L) / bins, X = (val) => L + ((val - lo) / (hi - lo)) * (W - 2 * L);
  const bars = counts.map((c, i) => `<rect class="vote${i === mine ? " this" : ""}" x="${L + i * bw + 1}" y="${H - B - (c / max) * (H - B - 26)}" width="${Math.max(1, bw - 2)}" height="${(c / max) * (H - B - 26)}" rx="2"><title>${eur(lo + i * w, 0)}–${eur(lo + (i + 1) * w, 0)}: ${c} trees</title></rect>`).join("");
  box.querySelector("#votes").innerHTML = `<svg class="chart votes" viewBox="0 0 ${W} ${H}">${bars}
    <line class="avg" x1="${X(ex.average)}" x2="${X(ex.average)}" y1="16" y2="${H - B}"/>
    <text class="avg-label" x="${Math.min(W - 70, Math.max(4, X(ex.average) - 34))}" y="12">avg ${eur(ex.average)}</text>
    <text x="${L}" y="${H - 6}">${eur(lo, 0)}</text><text x="${W - L}" y="${H - 6}" text-anchor="end">${eur(hi, 0)}</text></svg>`;
  box.querySelector("#votes-note").innerHTML = `80% of trees say <b>${eur(q(0.1))}</b> – <b>${eur(q(0.9))}</b>`;
}

/* ----- what-if curve: the model's price as one input sweeps its range ----- */
function paintWhatIf(task, m, other, w, price) {
  const box = document.getElementById("whatif");
  if (!box) return;
  if (!box.querySelector(".whatif-controls")) {
    box.innerHTML = `<div class="card-head"><div><h2>What if one thing changes</h2>
        <div class="muted" id="whatif-sub"></div></div>
        <div class="whatif-controls" role="group" aria-label="Input to vary">
          <button type="button" data-f="LeadTime">Lead time</button><button type="button" data-f="ArrivalDateMonth">Arrival month</button></div></div>
      <div id="whatif-plot"></div>
      ${explain(`Same booking, only this input changes. Solid = this model, dashed = the other model, dot = your booking.`)}`;
    box.querySelector(".whatif-controls").addEventListener("click", (e) => {
      const b = e.target.closest("[data-f]");
      if (!b || b.dataset.f === view_.whatif) return;
      view_.whatif = b.dataset.f;
      schedule(task, m, other, 0);
    });
  }
  box.querySelectorAll(".whatif-controls button").forEach((b) => b.classList.toggle("on", b.dataset.f === w.feature));
  const mine = w.curves.find((c) => c.id === m.id) || w.curves[0], rest = w.curves.filter((c) => c !== mine);
  box.querySelector("#whatif-sub").textContent = `Only ${w.feature === "LeadTime" ? "lead time" : "arrival month"} changes; the rest stays as in the form.`;
  const W = 900, H = 250, L = 54, R = 16, T = 16, B = 30, n = w.x.length;
  const all = w.curves.flatMap((c) => c.y).concat([price]);
  const lo = Math.max(0, Math.floor(Math.min(...all) / 20) * 20 - 20), hi = Math.ceil(Math.max(...all) / 20) * 20 + 20;
  const X = (i) => L + (i / (n - 1)) * (W - L - R), Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const step = (hi - lo) / 4;
  let grid = "";
  for (let k = 0; k <= 4; k++) { const v = lo + k * step, y = Y(v); grid += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">€${Math.round(v)}</text>`; }
  const every = w.feature === "LeadTime" ? 5 : 1;
  const xt = w.labels.map((l, i) => (i % every === 0 ? `<text x="${X(i)}" y="${H - 8}" text-anchor="middle">${esc(l)}</text>` : "")).join("");
  const path = (c) => c.y.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join(" ");
  let cur;
  if (w.feature === "LeadTime") cur = Math.min(single.LeadTime, 400) / 10;
  else cur = Number(single.date.split("-")[1]) - 1;
  const cx = X(cur), cy = Y(price);
  box.querySelector("#whatif-plot").innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="What-if curve">${grid}${xt}
    ${rest.map((c) => `<path class="curve-other" d="${path(c)}"><title>${esc(c.name)}</title></path>`).join("")}
    <path class="curve-line" d="${path(mine)}"/>
    <line class="curve-guide" x1="${cx}" x2="${cx}" y1="${T}" y2="${H - B}"/>
    <circle class="curve-dot" cx="${cx}" cy="${cy}" r="6"><title>This booking: ${eur(price)}</title></circle>
    <text class="curve-label" x="${cx + (cx > W - 140 ? -10 : 10)}" y="${cy - 10}" text-anchor="${cx > W - 140 ? "end" : "start"}">${eur(price)}</text>
    <text class="axis-title" x="${W - R}" y="${T + 2}" text-anchor="end">${esc(w.label)} →</text></svg>`;
}

/* ----- price staircase: typical booking → one step per input → this booking ----- */
function staircase(ex) {
  const moved = ex.items.filter((d) => Math.abs(d.log) > 0.0005).sort((a, b) => Math.abs(b.log) - Math.abs(a.log));
  const main = moved.slice(0, 6), extra = moved.slice(6);
  const steps = main.map((d) => ({ label: d.label, log: d.log }));
  if (extra.length) steps.push({ label: `${extra.length} more`, log: extra.reduce((a, d) => a + d.log, 0) });
  let p = ex.typical_price;
  const bars = steps.map((s) => { const from = p; p = p * Math.exp(s.log); return { ...s, from, to: p }; });
  const W = 900, H = 230, T = 22, B = 34, n = bars.length + 2, slot = (W - 20) / n, bw = Math.min(70, slot * 0.62);
  const top = Math.max(ex.typical_price, ex.price, ...bars.map((b) => Math.max(b.from, b.to))) * 1.12;
  const Y = (v) => T + (1 - v / top) * (H - T - B), x = (i) => 10 + i * slot + (slot - bw) / 2;
  let g = `<rect class="stair-base" x="${x(0)}" y="${Y(ex.typical_price)}" width="${bw}" height="${H - B - Y(ex.typical_price)}"/>
    <text x="${x(0) + bw / 2}" y="${Y(ex.typical_price) - 6}" text-anchor="middle" class="value">${eur(ex.typical_price, 0)}</text>
    <text x="${x(0) + bw / 2}" y="${H - 12}" text-anchor="middle">Typical</text>`;
  bars.forEach((b, i) => {
    const up = b.to >= b.from, y = Y(Math.max(b.from, b.to)), h = Math.max(2, Math.abs(Y(b.from) - Y(b.to)));
    g += `<line class="stair-link" x1="${x(i) + bw}" x2="${x(i + 1)}" y1="${Y(b.from)}" y2="${Y(b.from)}"/>
      <rect class="${up ? "stair-up" : "stair-down"}" x="${x(i + 1)}" y="${y}" width="${bw}" height="${h}"><title>${esc(b.label)}: ${up ? "+" : "−"}${eur(Math.abs(b.to - b.from))}</title></rect>
      <text x="${x(i + 1) + bw / 2}" y="${y - 6}" text-anchor="middle" class="value">${up ? "+" : "−"}${eur(Math.abs(b.to - b.from), 0)}</text>
      <text x="${x(i + 1) + bw / 2}" y="${H - 12}" text-anchor="middle">${esc(b.label)}</text>`;
  });
  const last = bars.length + 1, endFrom = bars.length ? bars[bars.length - 1].to : ex.typical_price;
  g += `<line class="stair-link" x1="${x(last - 1) + bw}" x2="${x(last)}" y1="${Y(endFrom)}" y2="${Y(endFrom)}"/>
    <rect class="stair-final" x="${x(last)}" y="${Y(ex.price)}" width="${bw}" height="${H - B - Y(ex.price)}"/>
    <text x="${x(last) + bw / 2}" y="${Y(ex.price) - 6}" text-anchor="middle" class="curve-label">${eur(ex.price, 0)}</text>
    <text x="${x(last) + bw / 2}" y="${H - 12}" text-anchor="middle">This booking</text>`;
  return `<svg class="chart stair" viewBox="0 0 ${W} ${H}" role="img" aria-label="Price staircase"><line class="grid-line" x1="0" x2="${W}" y1="${H - B}" y2="${H - B}"/>${g}</svg>`;
}

/* ----- explanation: linear contributions ----- */
const CONTRIB_ORDER = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "LeadTime", "StaysInWeekNights",
  "StaysInWeekendNights", "Adults", "Children", "PreviousBookingsNotCanceled", "ReservedRoomType", "Meal", "MarketSegment",
  "DistributionChannel", "Agent"];
const CONTRIB_SCALE = 0.4; // a bar reaching the edge = ×1.49 or ×0.67; fixed, so bars keep the same scale between changes

/** Linear model: one fixed row per input, updated in place so bars slide and the row you changed lights up. */
function paintContributions(box, ex) {
  const show = (v) => (v === "none" ? "no agent" : v);
  const byKey = Object.fromEntries(ex.items.map((d) => [d.feature, d]));
  const order = [...CONTRIB_ORDER.filter((k) => byKey[k]), ...ex.items.map((d) => d.feature).filter((k) => !CONTRIB_ORDER.includes(k))];
  if (!box.querySelector(".contrib")) {
    box.dataset.tree = "";
    box.innerHTML = `<div class="card-head"><div><h2>Why this price <span class="live-dot" style="margin-left:8px;vertical-align:middle"><i></i><span>Live</span></span></h2>
        <div class="muted">How each input moves the price away from a typical booking.</div></div></div>
      <div id="stair"></div>
      <h2 style="font-size:13px;margin:14px 0 8px">Every input</h2>
      <div class="contrib-ends"><span>Typical booking <b>${eur(ex.typical_price)}</b></span><span>This booking <b id="contrib-price" style="color:var(--accent)">${eur(ex.price)}</b></span></div>
      <div class="contrib">${order.map((k) => `<div class="row-wrap" data-f="${k}" style="display:contents">
          <div class="name"><b>${esc(byKey[k].label)}</b><small></small></div>
          <div class="track"><div class="fill"></div></div>
          <div class="pctv"></div></div>`).join("")}</div>
      <p class="muted" id="contrib-math" style="margin:12px 0 0"></p>
      ${explain(`Grey = a typical booking. Each input then raises (green) or lowers (red) the price, ending at yours (orange). Effects multiply; the line above the bars is the exact calculation.`)}`;
    box._last = {};
  }
  order.forEach((k) => {
    const d = byKey[k], row = box.querySelector(`[data-f="${k}"]`);
    const same = Math.abs(d.log) <= 0.0005, up = d.log > 0, w = Math.min(50, (50 * Math.abs(d.log)) / CONTRIB_SCALE);
    const fill = row.querySelector(".fill"), pctv = row.querySelector(".pctv");
    fill.className = `fill ${same ? "" : up ? "up" : "down"}`;
    fill.style.left = `${same ? 50 : up ? 50 : 50 - w}%`;
    fill.style.width = `${same ? 0 : w}%`;
    pctv.className = `pctv ${same ? "" : up ? "up" : "down"}`;
    pctv.textContent = same ? "no effect" : `${up ? "+" : "−"}${Math.abs((d.factor - 1) * 100).toFixed(1)}%`;
    row.querySelector("small").textContent = `${show(d.value)} · typical ${show(d.typical)}`;
    row.classList.toggle("same", same);
    const sig = `${d.value}|${d.log.toFixed(5)}`;
    if (box._last[k] !== undefined && box._last[k] !== sig) {
      row.querySelectorAll(".name, .track, .pctv").forEach((el) => { el.classList.remove("changed"); void el.offsetWidth; el.classList.add("changed"); });
    }
    box._last[k] = sig;
  });
  const priceEl = box.querySelector("#contrib-price"), from = box._price ?? ex.price, t0 = performance.now();
  box._price = ex.price;
  const step = (now) => { const q = Math.min(1, (now - t0) / 320); priceEl.textContent = eur(from + (ex.price - from) * (1 - Math.pow(1 - q, 3))); if (q < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
  box.querySelector("#stair").innerHTML = staircase(ex);
  const moved = order.map((k) => byKey[k]).filter((d) => Math.abs(d.log) > 0.0005);
  box.querySelector("#contrib-math").textContent = `${eur(ex.typical_price)} × ${moved.map((d) => d.factor.toFixed(3)).join(" × ") || "1"} = ${eur(ex.price)}`;
}

async function pageModel(task, id) {
  loading(6);
  const m = await api(`/api/models/${task}/${encodeURIComponent(id)}`);
  const t = m.test, u = m.untuned_test || {}, v = m.validation || {};
  const delta = u.MAE != null ? t.MAE - u.MAE : null; // > 0: the tuned model is worse than the untuned one on test
  const taskName = task[0].toUpperCase() + task.slice(1);
  view.innerHTML = `<div class="page">
    <div class="page-head"><div style="display:flex;gap:16px;align-items:center">
      <div class="model-icon" style="margin:0">${modelIcon(m)}</div>
      <div><div class="eyebrow"><a href="#/${task}">${taskName}</a> / ${esc(m.name)}</div>
        <div style="display:flex;gap:10px;align-items:center"><h1>${esc(m.name)}</h1><span class="pill">${esc(m.variant)}</span></div>
        <p class="sub">${esc(m.summary || "")}</p></div></div></div>
    <div class="grid kpis">
      ${kpi("Test MAE", eur(t.MAE), "average error per night", "accent")}
      ${kpi("Test RMSE", eur(t.RMSE), "punishes large errors")}
      ${kpi("Test R²", dec(t.R2), "share of price variation explained")}
      ${kpi("Validation MAE", eur(v.MAE), `mean of ${v.windows || "?"} time-based windows`)}
      ${kpi("Tuned vs untuned, test MAE", delta == null ? "–" : (delta > 0 ? "+" : "−") + eur(Math.abs(delta)),
            delta == null ? "" : `${delta > 0 ? "tuned is worse" : "tuned is better"} on test · untuned ${eur(u.MAE)}`,
            delta == null ? "" : delta > 0 ? "bad" : "good")}
      ${kpi("Training bookings", int(m.training_rows), `fitted in ${m.training_time_s} s`)}
    </div>
    <div style="margin:-6px 0 14px">${explain(`<b>MAE</b> average miss per night on unseen test bookings (May–Aug 2017) · <b>RMSE</b> big misses count more · <b>R²</b> share of price differences explained · <b>Validation MAE</b> score used to choose the settings.${delta > 0 ? ` Tuning won on validation but is ${eur(delta)} worse on test.` : ""}`, "What these numbers mean")}</div>
    ${howItWorks(m)}
    <div class="card" style="margin-bottom:14px">
      <div class="tabs" role="tablist"><button class="tab active" data-tab="upload">Uploaded file</button><button class="tab" data-tab="single">Single booking</button></div>
      <div id="tab-body"></div>
    </div>
    <div class="grid two">
      <div class="card"><h2>Settings</h2><div class="muted" style="margin-bottom:8px">Hover a name for its meaning</div>
        <table><tbody>${Object.entries(m.params || {}).map(([k, val]) =>
          `<tr><td><span class="has-tip" title="${PARAM_HELP[k] ? esc(PARAM_HELP[k](val)) : ""}">${esc(PARAM_LABELS[k] || k)}</span></td><td class="num code">${paramValue(val)}</td></tr>`).join("")}</tbody></table>
      </div>
      <div class="card"><h2>How it was chosen</h2><p class="sub" style="margin-bottom:14px">${esc(m.selection || "")}</p>
        <div class="note">${svg(ICONS.check, 16)}<div>The saved model reproduces the test-set predictions in the report exactly
          (largest difference ${esc(Number(m.verified.max_abs_difference).toExponential(1))} €, over every test booking).</div></div>
        <table style="margin-top:12px"><tbody>
          <tr><td>Saved file</td><td class="num code">${esc(m.file)} · ${m.file_mb >= 0.1 ? `${m.file_mb} MB` : "under 0.1 MB"}</td></tr>
          <tr><td>One prediction takes</td><td class="num">${m.single_prediction_ms} ms</td></tr>
          ${m.trees ? `<tr><td>Tree size</td><td class="num">${int(m.trees.mean_nodes)} nodes on average, depth ${m.trees.max_depth}</td></tr>` : ""}
          <tr><td>Exported</td><td class="num">${esc(m.exported_at)}</td></tr>
        </tbody></table>
        
      </div>
    </div>
    <div class="card" id="tuning"><h2>Tuning results</h2><div class="muted">Loading…</div></div>
  </div>`;
  api(`/api/tuning/${task}/${encodeURIComponent(id)}`).then((t) => paintTuning(t)).catch((e) =>
    (document.getElementById("tuning").innerHTML = `<h2>Tuning results</h2><p class="muted">${esc(e.message)}</p>`));
  const tabs = view.querySelectorAll(".tab");
  const show = (name) => {
    tabs.forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    const box = document.getElementById("tab-body");
    if (name === "upload") return renderUploadTab(task, m, box);
    return renderSingleTab(task, m, box).catch((e) => (box.innerHTML = `<div class="error">${esc(e.message)}</div>`));
  };
  tabs.forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
  show(dataset.id() ? "upload" : "single");
}



/* ---------- "How this model works": a drawing and the steps, from the model's real settings ---------- */
function howItWorks(m) {
  const p = m.params || {}, n = int(m.training_rows);
  if (m.family === "forest") {
    const trees = p.n_estimators || 300;
    const mini = (x, y, path) => {  // a tiny 3-level tree with one path lit
      const pts = [[0, 0], [-28, 22], [28, 22], [-42, 44], [-14, 44], [14, 44], [42, 44]], kids = [[1, 2], [3, 4], [5, 6]];
      let g = "";
      kids.forEach(([a, b], i) => [a, b].forEach((k) => (g += `<line class="mini" x1="${x + pts[i][0]}" y1="${y + pts[i][1]}" x2="${x + pts[k][0]}" y2="${y + pts[k][1]}"${path.includes(i) && path.includes(k) ? ' style="stroke:var(--accent);stroke-width:2"' : ""}/>`)));
      pts.forEach((q, i) => (g += `<circle class="mini-dot${path.includes(i) ? " on" : ""}" cx="${x + q[0]}" cy="${y + q[1]}" r="4"/>`));
      return g;
    };
    const rows = [[22, "Tree 1", [0, 1, 4], "€112"], [92, "Tree 2", [0, 2, 5], "€131"], [178, `Tree ${trees}`, [0, 1, 3], "€104"]];
    const svgHow = `<svg class="how-svg" viewBox="0 0 960 250" role="img" aria-label="How a random forest predicts">
      <defs><marker id="how-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--text-3)"/></marker></defs>
      <rect class="box" x="6" y="88" width="170" height="74" rx="6"/><text class="t" x="20" y="114">Training bookings</text>
      <text x="20" y="134">${n} before May 2017</text><text x="20" y="151">with their real price</text>
      ${rows.map(([y, name, path, ans]) => `
        <path class="arrow" d="M178 125 C 230 125, 230 ${y + 28}, 270 ${y + 28}"/>
        <rect class="box" x="272" y="${y}" width="262" height="58" rx="6"/>
        <text class="t" x="284" y="${y + 20}">${name}</text><text x="284" y="${y + 38}" style="font-size:11px">own random sample</text>
        <text x="284" y="${y + 52}" style="font-size:11px">${p.max_features ?? 2} random columns per question</text>
        ${mini(484, y + 7, path)}
        <path class="arrow" d="M536 ${y + 28} L 584 ${y + 28}"/>
        <rect class="box" x="586" y="${y + 12}" width="70" height="32" rx="6"/><text class="t" x="621" y="${y + 33}" text-anchor="middle">${ans}</text>
        <path class="arrow" d="M658 ${y + 28} C 692 ${y + 28}, 692 125, 724 125"/>`).join("")}
      <text x="403" y="164" text-anchor="middle" style="font-size:18px;fill:var(--text-3)">⋮</text>
      <text x="621" y="164" text-anchor="middle" style="font-size:18px;fill:var(--text-3)">⋮</text>
      <rect class="box accent" x="726" y="82" width="228" height="86" rx="6"/>
      <text class="t" x="740" y="108">Prediction</text><text x="740" y="128">average of all ${trees} answers</text>
      <text class="big" x="740" y="154" style="font-size:14px">(€112 + … + €104) ÷ ${trees}</text>
      <text x="621" y="245" text-anchor="middle" style="font-size:11px;fill:var(--text-3)">example answers</text>
    </svg>`;
    return `<div class="card" style="margin-bottom:14px"><div class="card-head"><div><h2>How a Random Forest works</h2>
        </div></div>
      ${svgHow}
      <ol class="how-steps">
        <li><b>Columns.</b> The 14 inputs become 96 columns (one yes/no column per category value).</li>
        <li><b>Own sample.</b> Each tree learns from its own random sample of the ${n} bookings.</li>
        <li><b>Questions.</b> Each split picks the best yes/no question among ${p.max_features ?? 2} random columns, up to ${p.max_depth ?? "no limit"} deep.</li>
        <li><b>Leaf.</b> Where a branch ends, it stores the average price of its bookings.</li>
        <li><b>Average.</b> The prediction is the mean of the ${trees} trees' answers.</li>
      </ol>
      ${explain(`Averaging many different trees cancels their individual mistakes. Limit: it never predicts outside the prices it learned from.`, "Why it works")}
    </div>`;
  }
  if (m.family === "linear") {
    const box = (x, w, title, a, b, cls = "") => `<rect class="box ${cls}" x="${x}" y="40" width="${w}" height="92" rx="6"/>
      <text class="t" x="${x + 12}" y="66">${title}</text><text x="${x + 12}" y="90">${a}</text><text x="${x + 12}" y="108">${b}</text>`;
    const arrow = (x1, x2) => `<path class="arrow" d="M${x1} 86 L${x2} 86"/>`;
    const svgHow = `<svg class="how-svg" viewBox="0 0 960 170" role="img" aria-label="How the linear model predicts">
      <defs><marker id="how-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--text-3)"/></marker></defs>
      ${box(4, 160, "The booking", "14 inputs", "room, month, lead time…")}${arrow(166, 196)}
      ${box(198, 190, "107 columns", "categories → yes/no", "numbers → standardised")}${arrow(390, 420)}
      ${box(422, 190, "Weighted sum", "intercept +", "Σ weight × column")}${arrow(614, 644)}
      ${box(646, 120, "log(price)", "a number like", "4.86")}${arrow(768, 798)}
      ${box(800, 154, "Price", "e^(log price)", "e.g. €129.74", "accent")}
      <text x="480" y="158" text-anchor="middle" style="font-size:11px;fill:var(--text-3)">one weight per column, learned from ${n} training bookings with a Ridge penalty</text>
    </svg>`;
    return `<div class="card" style="margin-bottom:14px"><div class="card-head"><div><h2>How this Linear Regression works</h2>
        </div></div>
      ${svgHow}
      <ol class="how-steps">
        <li><b>Columns.</b> Categories become yes/no columns; numbers are standardised.</li>
        <li><b>Weighted sum.</b> Intercept + weight × column gives the log of the price.</li>
        <li><b>Back to euros.</b> e<sup>log price</sup>, so each input changes the price by a %.</li>
        <li><b>Ridge penalty.</b> Keeps weights small so rare values cannot dominate.</li>
      </ol>
      ${explain(`The log turns each input into a % effect on the price. Limit: one effect per input, and trends continue in a straight line.`, "Why it works")}
    </div>`;
  }
  return "";
}

/* ---------- tuning results (model page) ---------- */
function paintTuning(t) {
  const box = document.getElementById("tuning");
  if (!box) return;
  const chosen = t.rows.find((r) => r.chosen), best = t.rows[0];
  const W = 900, H = 180, L = 50, R = 12, T = 12, B = 26, n = t.rows.length;
  const lo = Math.floor(Math.min(...t.rows.map((r) => r.MAE)) - 0.5), hi = Math.ceil(Math.max(...t.rows.map((r) => r.MAE)) + 0.5);
  const X = (i) => L + (n === 1 ? 0 : (i / (n - 1)) * (W - L - R)), Y = (v) => T + ((v - lo) / (hi - lo)) * (H - T - B);
  let grid = "";
  for (let k = 0; k <= 3; k++) { const v = lo + ((hi - lo) * k) / 3, y = Y(v); grid += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">€${v.toFixed(1)}</text>`; }
  const dots = t.rows.map((r, i) => `<circle cx="${X(i)}" cy="${Y(r.MAE)}" r="${r.chosen ? 6 : 3}" style="fill:${r.chosen ? "var(--accent)" : "var(--bar)"};opacity:${r.chosen ? 1 : 0.7}"><title>#${r.rank} ${esc(r.setting)}: ${eur(r.MAE)}</title></circle>`).join("");
  const cx = X(t.rows.indexOf(chosen)), cy = Y(chosen.MAE);
  const top = t.rows.slice(0, 8);
  if (!top.includes(chosen)) top.push(chosen);
  box.innerHTML = `<div class="card-head"><div><h2>Tuning results</h2>
      <div class="muted">${t.settings} settings tried, ranked by mean validation MAE over ${t.windows} time-based windows (lower is better). The test set was not used.</div></div>
      <div class="legend"><span><i style="background:var(--accent)"></i>Chosen</span><span><i style="background:var(--bar)"></i>Other settings</span></div></div>
    <svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Validation MAE of every tuning setting">${grid}${dots}
      <text class="curve-label" x="${Math.min(cx + 10, W - 200)}" y="${cy - 10}">chosen · #${chosen.rank} · ${eur(chosen.MAE)}</text>
      <text x="${L}" y="${H - 6}">best</text><text x="${W - R}" y="${H - 6}" text-anchor="end">worst</text></svg>
    ${chosen.rank !== 1 ? `<div class="note" style="margin-top:12px">${svg(ICONS.info, 16)}<div>#1 (${eur(best.MAE)}) used a fixed penalty; the chosen per-booking penalty is ${eur(chosen.MAE - best.MAE)} behind (report §16.5).</div></div>` : ""}
    <div class="table-wrap"><table><thead><tr><th class="num">Rank</th><th>Setting</th><th>Search</th><th class="num">Validation MAE</th></tr></thead>
      <tbody>${top.map((r) => `<tr class="${r.chosen ? "highlight" : ""}"><td class="num">${r.rank}</td><td>${esc(r.setting)}${r.chosen ? ' <span class="pill accent">chosen</span>' : ""}</td>
        <td class="muted">${esc(r.search)}</td><td class="num">${eur(r.MAE)}</td></tr>`).join("")}</tbody></table></div>
    ${explain(`Each dot is one setting; higher = lower validation error. Orange = the setting in use.`)}`;
}

/* ---------- comparison page ---------- */
function multiLine({ labels, series, height = 230 }) {
  const W = 560, H = height, L = 46, R = 10, T = 12, B = 28, n = labels.length;
  const vals = series.flatMap((s) => s.values.filter((v) => v != null));
  const { top, step } = niceScale(Math.max(...vals));
  const X = (i) => L + ((i + 0.5) / n) * (W - L - R), Y = (v) => T + (1 - v / top) * (H - T - B);
  let g = "";
  for (let v = 0; v <= top + 1e-9; v += step) g += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">€${v}</text>`;
  labels.forEach((l, i) => (g += `<text x="${X(i)}" y="${H - 8}" text-anchor="middle">${esc(l)}</text>`));
  series.forEach((s) => {
    const pts = s.values.map((v, i) => (v == null ? null : [X(i), Y(v)])).filter(Boolean);
    g += `<path d="${pts.map((p, i) => `${i ? "L" : "M"}${p[0]} ${p[1]}`).join(" ")}" style="fill:none;stroke:${s.color};stroke-width:2;${s.dash ? "stroke-dasharray:5 4" : ""}"/>`;
    s.values.forEach((v, i) => { if (v != null) g += `<circle cx="${X(i)}" cy="${Y(v)}" r="3.5" style="fill:var(--panel);stroke:${s.color};stroke-width:2"><title>${esc(s.name)} · ${esc(labels[i])}: ${eur(v)}</title></circle>`; });
  });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img">${g}</svg>`;
}

async function pageComparison() {
  loading(3);
  const c = await api("/api/comparison/regression");
  const rules = c.rows.filter((r) => r.kind === "rule"), models = c.rows.filter((r) => r.kind === "model");
  const bestRule = rules.length ? Math.min(...rules.map((r) => r.MAE)) : null;
  const best = models.reduce((a, b) => (b.MAE < a.MAE ? b : a));
  const all = [...rules, ...models].sort((a, b) => b.MAE - a.MAE);
  const max = Math.max(...all.map((r) => r.MAE));
  const colorOf = (s) => (s.id === "random_forest" ? "var(--accent)" : "var(--text-2)");
  const lineSeries = (key) => c.series.map((s) => ({ name: `${s.name} · ${s.variant.toLowerCase()}`, values: s[key], color: colorOf(s), dash: s.variant === "Untuned" }));
  const legend = c.series.map((s) => `<span><i style="background:${colorOf(s)};${s.variant === "Untuned" ? "opacity:.45" : ""}"></i>${esc(s.name)} · ${s.variant.toLowerCase()}${s.variant === "Untuned" ? " (dashed)" : ""}</span>`).join("");
  const tunedWorse = c.series.filter((s) => s.variant === "Tuned").map((s) => {
    const u = models.find((r) => r.id === s.id && r.variant === "Untuned"), t = models.find((r) => r.id === s.id && r.variant === "Tuned");
    return { name: s.name, d: t.MAE - u.MAE };
  });
  view.innerHTML = `<div class="page">
    ${head("Models", "Comparison", `Simple rules, untuned and tuned models on the same ${int(c.test_rows)} test bookings (arrivals May–Aug 2017), never used for training or tuning.`)}
    <div class="grid kpis">
      ${kpi("Lowest test MAE", eur(best.MAE), `${esc(best.name)} · ${best.variant.toLowerCase()}`, "accent")}
      ${bestRule != null ? kpi("Best simple rule", eur(bestRule), "room type × month × segment average") : ""}
      ${bestRule != null ? kpi("Gain over the best rule", pct((bestRule - best.MAE) / bestRule, 0), "lower error than the rule", "good") : ""}
      ${tunedWorse.map((x) => kpi(`${x.name}: tuned vs untuned`, `${x.d > 0 ? "+" : "−"}${eur(Math.abs(x.d))}`, x.d > 0 ? "tuned is worse on test" : "tuned is better on test", x.d > 0 ? "bad" : "good")).join("")}
    </div>
    <div class="card" style="margin-bottom:12px"><div class="card-head"><div><h2>Test MAE, every approach</h2><div class="muted">Average error per night on the test bookings. Lower is better.</div></div></div>
      <div class="hbars">${all.map((r) => `<div class="hbar" style="grid-template-columns:260px 1fr 70px">
        <span>${esc(r.name)} <span class="muted">${r.kind === "rule" ? "rule" : r.variant.toLowerCase()}</span></span>
        <div class="hbar-track"><div class="hbar-fill" style="width:${(100 * r.MAE) / max}%;background:${r === best ? "var(--accent)" : r.kind === "rule" ? "var(--bar-2)" : "var(--bar)"}"></div></div>
        <span class="hbar-num">${eur(r.MAE)}</span></div>`).join("")}</div>
      ${explain(`Same test bookings for all. Rules are simple baselines, such as the average price per room type; a model has to beat them.`)}</div>
    <div class="grid two">
      <div class="card"><div class="card-head"><div><h2>Error by arrival month</h2><div class="muted">Test MAE per month</div></div></div>${multiLine({ labels: c.months, series: lineSeries("by_month") })}
        <div class="legend" style="margin-top:8px">${legend}</div>
        </div>
      <div class="card"><div class="card-head"><div><h2>Error by room price</h2><div class="muted">Test MAE per band of the real ADR</div></div></div>${multiLine({ labels: c.bands, series: lineSeries("by_band") })}
        <div class="legend" style="margin-top:8px">${legend}</div>
        ${explain(`Very cheap and very expensive rooms are missed most: the models pull towards typical prices.`)}</div>
    </div>
    <div class="card"><h2>All scores</h2><div class="table-wrap"><table>
      <thead><tr><th>Approach</th><th>Kind</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">R²</th><th class="num">Bias</th><th class="num">vs best rule</th></tr></thead>
      <tbody>${[...rules, ...models].map((r) => `<tr class="${r === best ? "highlight" : ""}"><td>${esc(r.name)}</td><td class="muted">${r.kind === "rule" ? "simple rule" : r.variant.toLowerCase()}</td>
        <td class="num"><b>${eur(r.MAE)}</b></td><td class="num">${eur(r.RMSE)}</td><td class="num">${dec(r.R2)}</td><td class="num">${r.Bias >= 0 ? "+" : "−"}${eur(Math.abs(r.Bias))}</td>
        <td class="num">${bestRule == null ? "–" : r.MAE === bestRule ? '<span class="muted">reference</span>' : `<span class="${r.MAE < bestRule ? "up-t" : r.MAE > bestRule ? "down-t" : ""}">${r.MAE <= bestRule ? "−" : "+"}${pct(Math.abs(r.MAE - bestRule) / bestRule, 0)}</span>`}</td></tr>`).join("")}</tbody></table></div>
      ${explain(`<b>Bias</b> = average of predicted − real (negative = too low). <b>vs best rule</b> = % change in MAE.`)}</div>
  </div>`;
}

function pageEmpty(route) {
  const pages = {
    comparison: ["Models", "Comparison", "Baseline against tuned results for every model family.", "comparison",
      "Comparison tables are coming", "Baseline and tuned scores for each regression model, side by side, are added in a later step."],
    clustering: ["Task C", "Clustering", "Booking segments discovered without using any outcome.", "clustering",
      "No clustering results yet", "Clustering results appear here as soon as they are exported and registered."],
  }[route];
  view.innerHTML = `<div class="page">${head(pages[0], pages[1], pages[2])}${empty(pages[3], pages[4], pages[5])}</div>`;
}

/* ---------- router ---------- */
async function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  const page = parts[0] || "overview";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === page));
  try {
    if (page === "overview") await pageOverview();
    else if ((page === "regression" || page === "classification") && parts[1]) await pageModel(page, parts[1]);
    else if (page === "regression" || page === "classification") await pageTask(page);
    else if (page === "comparison") await pageComparison();
    else if (page === "clustering") pageEmpty(page);
    else location.hash = "#/overview";
  } catch (e) {
    showError(e);
  }
  view.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
