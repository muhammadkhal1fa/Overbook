/* Shared by every page: number formats, the API helper, icons, charts, page building blocks, theme and
   explanation switches, and the loaded dataset. */

/* Hotel Analytics — frontend (plain JavaScript, no external libraries, so the app also works offline).
   Pages are chosen from the address hash: #/overview, #/regression, #/regression/<model id>, #/classification,
   #/comparison, #/clustering. All data comes from the FastAPI backend (/api/...).
   The app shows no data until the user uploads a CSV of bookings on the Data page; that upload stays loaded
   (its id is kept in sessionStorage) while moving between pages. */

export const view = document.getElementById("view");
export const cache = {};

/* ---------- helpers ---------- */
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const nf = new Intl.NumberFormat("en-US");
export const int = (v) => (v == null ? "–" : nf.format(Math.round(v)));
export const eur = (v, d = 2) => (v == null ? "–" : "€" + Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
export const pct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
export const dec = (v, d = 3) => (v == null ? "–" : Number(v).toFixed(d));

export async function api(path, options) {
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
export const svg = (inner, size = 18, sw = 2) =>
  `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
export const ICONS = {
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
export const MODEL_ICONS = {
  forest: `<svg width="40" height="40" viewBox="0 0 38 38" fill="none" aria-hidden="true"><g stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M19 9v6M19 15l-8 7M19 15l8 7M11 22v5M27 22v5"/></g><circle cx="19" cy="7" r="4" fill="currentColor"/><circle cx="11" cy="29" r="3.5" fill="currentColor" opacity=".55"/><circle cx="27" cy="29" r="3.5" fill="currentColor"/><circle cx="19" cy="15" r="3" fill="currentColor" opacity=".75"/></svg>`,
  linear: `<svg width="42" height="42" viewBox="0 0 40 40" fill="none" aria-hidden="true"><path d="M6 6v28h28" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" opacity=".5"/><g fill="var(--pink)"><circle cx="14" cy="14" r="2.6"/><circle cx="22" cy="10" r="2.6"/><circle cx="19" cy="21" r="2.6"/><circle cx="29" cy="17" r="2.6"/><circle cx="12" cy="25" r="2.6"/></g><path d="M9 29L32 9" stroke="var(--blue)" stroke-width="3" stroke-linecap="round"/><path d="M26 8.5h6.5V15" stroke="var(--blue)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  boosting: `<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true"><path d="M7 32h26M10 32V22M17 32V15M24 32V19M31 32V9" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/><g fill="var(--blue)"><circle cx="10" cy="20" r="2.4"/><circle cx="17" cy="13" r="2.4"/><circle cx="24" cy="17" r="2.4"/><circle cx="31" cy="7" r="2.4"/></g><path d="M7 19l7-7 7 4 10-10" stroke="var(--accent)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="3 3"/></svg>`,
};
MODEL_ICONS.centroid = `<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true"><g fill="currentColor" opacity=".45"><circle cx="9" cy="11" r="2.2"/><circle cx="15" cy="8" r="2.2"/><circle cx="13" cy="16" r="2.2"/><circle cx="27" cy="27" r="2.2"/><circle cx="31" cy="21" r="2.2"/><circle cx="24" cy="32" r="2.2"/><circle cx="29" cy="9" r="2.2"/><circle cx="33" cy="13" r="2.2"/></g><g stroke="var(--blue)" stroke-width="2.6" stroke-linecap="round"><path d="M12 9.5v5M9.5 12h5M28 24.5v5M25.5 27h5M30.5 8.5v5M28 11h5"/></g></svg>`;
MODEL_ICONS.mixture = `<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true"><circle cx="15" cy="16" r="9" stroke="currentColor" stroke-width="2.2" opacity=".55"/><circle cx="25" cy="17" r="8" stroke="var(--blue)" stroke-width="2.6"/><circle cx="20" cy="27" r="7" stroke="currentColor" stroke-width="2.2"/></svg>`;
MODEL_ICONS.density = `<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true"><circle cx="15" cy="15" r="8.5" stroke="var(--blue)" stroke-width="2" stroke-dasharray="3 3"/><g fill="currentColor"><circle cx="13" cy="13" r="2"/><circle cx="17" cy="15" r="2"/><circle cx="14" cy="18" r="2"/><circle cx="26" cy="27" r="2"/><circle cx="29" cy="24" r="2"/><circle cx="25" cy="31" r="2"/></g><circle cx="33" cy="9" r="2" fill="currentColor" opacity=".35"/></svg>`;
MODEL_ICONS.hierarchy = `<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true"><g stroke="currentColor" stroke-width="2.2" stroke-linecap="round" fill="none"><path d="M8 32V24h8v8M24 32V20h8v12" opacity=".55"/><path d="M12 24V14h16v6" stroke="var(--blue)" stroke-width="2.6"/><path d="M20 14V7"/></g></svg>`;
export const modelIcon = (m) => MODEL_ICONS[m.family] || svg(ICONS.regression, 34);

document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = svg(ICONS[el.dataset.icon])));

/* ---------- theme ---------- */
export const toggle = document.getElementById("theme-toggle");
export function paintToggle() {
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
export const explainOn = () => localStorage.getItem("hints") === "on";
export const explain = (body, title = "How to read this") =>
  `<details class="explain"${explainOn() ? " open" : ""}><summary>${svg(ICONS.info, 15)}<span>${title}</span></summary><div class="explain-body">${body}</div></details>`;
export const explainToggle = document.getElementById("explain-toggle");
export function paintExplainToggle() {
  explainToggle.innerHTML = `${svg(ICONS.info, 16)}<span>Explanations: ${explainOn() ? "on" : "off"}</span>`;
}
explainToggle.addEventListener("click", () => {
  localStorage.setItem("hints", explainOn() ? "off" : "on");
  document.querySelectorAll("details.explain").forEach((d) => (d.open = explainOn()));
  paintExplainToggle();
});
paintExplainToggle();

/* ---------- the uploaded dataset (kept for this browser tab) ---------- */
export const dataset = {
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
export const chip = document.getElementById("dataset-chip");
export function paintChip() {
  const name = sessionStorage.getItem("dataset-name");
  chip.hidden = !name;
  chip.innerHTML = name ? `${svg(ICONS.file, 15)}<span title="${esc(name)}">${esc(name)}</span>` : "";
}
paintChip();

/* ---------- charts (hand-drawn SVG) ---------- */
export function niceScale(max, ticks = 4) {
  if (!(max > 0)) return { top: 1, step: 0.25 };
  const raw = max / ticks;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s * ticks >= max);
  return { top: step * ticks, step };
}

export function frame(W, H, top, step, yfmt) {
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
export function barChart({ labels, series, height = 230, yfmt = int, tip, labelEvery = 1 }) {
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
export function lineChart({ labels, values, height = 230, yfmt = int, vfmt = int }) {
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
export function scatterChart({ actual, predicted, after, max = 400 }) {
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
export const kpi = (label, value, note = "", cls = "") =>
  `<div class="kpi ${cls}"><div class="kpi-label">${esc(label)}</div><div class="kpi-value">${value}</div>${note ? `<div class="kpi-note">${note}</div>` : ""}</div>`;

export const head = (eyebrow, title, sub, right = "") =>
  `<div class="page-head"><div><div class="eyebrow">${eyebrow}</div><h1>${title}</h1>${sub ? `<p class="sub">${sub}</p>` : ""}</div>${right}</div>`;

/* Shown instead of model results until a file is uploaded: the scores belong to the data, not to the page. */
export const uploadFirst = (text) =>
  `<div class="empty"><div class="empty-icon">${svg(ICONS.upload, 26)}</div><h2>Upload a file first</h2><p>${text}</p>
    <a class="btn primary" style="margin-top:20px" href="#/overview">${svg(ICONS.upload, 15)}Go to Data</a></div>`;

export const empty = (icon, title, text) =>
  `<div class="empty"><div class="empty-icon">${svg(ICONS[icon], 26)}</div><h2>${esc(title)}</h2><p>${text}</p></div>`;

export function loading(n = 4) {
  view.innerHTML = `<div class="page"><div class="grid kpis">${'<div class="skeleton"></div>'.repeat(n)}</div></div>`;
}

export function showError(e) {
  view.innerHTML = `<div class="page"><div class="error"><b>Could not load this page.</b><br>${esc(e.message)}</div></div>`;
}


