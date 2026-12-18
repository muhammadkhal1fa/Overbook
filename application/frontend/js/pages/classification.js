/* A classification model page: report scores, predictions for the uploaded file (probabilities, flagged
   bookings, accuracy against the file's IsCanceled), and a live single-booking form generated from the schema. */
import { ICONS, api, barChart, dataset, dec, esc, explain, head, int, kpi, loading, modelIcon, pct, svg, uploadFirst, view } from "../core.js";
import { getPredictions, MONTHS, treeLayout } from "./model.js";

const DATE_FIELDS = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDayOfWeek", "ArrivalDateDayOfMonth"];
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const LABELS = {
  ArrivalDateYear: "Arrival year", ArrivalDateMonth: "Arrival month", ArrivalDayOfWeek: "Arrival day of week",
  ArrivalDateDayOfMonth: "Arrival day", StaysInWeekendNights: "Weekend nights", StaysInWeekNights: "Week nights",
  Adults: "Adults", Children: "Children", Babies: "Babies", Meal: "Meal plan",
  MarketSegment: "Market segment", DistributionChannel: "Channel", ReservedRoomType: "Room type",
  Agent: "Agent ID", CustomerType: "Customer type",
  ADR: "Average daily rate (€)",
  IsCompany: "Company booking", LeadTime: "Lead time (days)",
};
const GROUPS = [
  ["Stay", ["date", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights"]],
  ["Guests", ["Adults", "Children", "Babies", "CustomerType", "IsCompany"]],
  ["Booking", ["ReservedRoomType", "Meal", "MarketSegment", "DistributionChannel", "Agent", "ADR"]],
];
const state = JSON.parse(sessionStorage.getItem("clf-booking") || "null") || {};
let date = /^\d{4}-\d{2}-\d{2}$/.test(sessionStorage.getItem("clf-date") || "") ? sessionStorage.getItem("clf-date") : "2017-07-14";
const ui = { timer: null, seq: 0, shown: null, treeIndex: 0 };

const label = (c) => LABELS[c] || c.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/^./, (s) => s.toUpperCase());

function fromDate(value) {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
  const [y, m, d] = value.split("-").map(Number);
  if (!y || m < 1 || m > 12 || d < 1 || d > 31) return null;
  const dt = new Date(Date.UTC(y, m - 1, d));
  if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== m - 1 || dt.getUTCDate() !== d) return null;
  return { ArrivalDateYear: y, ArrivalDateMonth: MONTHS[m - 1], ArrivalDayOfWeek: DAYS[dt.getUTCDay()], ArrivalDateDayOfMonth: d };
}

function formBooking(sch) {
  const parsed = fromDate(date);
  const out = {};
  for (const c of sch.features) {
    if (DATE_FIELDS.includes(c)) out[c] = parsed ? parsed[c] : sch.columns[c]?.default;
    else out[c] = state[c] ?? sch.columns[c].default;
  }
  return out;
}

function field(c, spec) {
  const id = `f-${c}`, v = state[c] ?? spec.default;
  if (spec.kind === "number") {
    const step = c === "ADR" ? "0.01" : "1";
    return `<div class="field"><label for="${id}">${esc(label(c))}</label>
      <input id="${id}" name="${c}" type="number" min="0" step="${step}" value="${esc(v)}"></div>`;
  }
  if (spec.values.length <= 14 && c !== "Agent") {
    return `<div class="field"><label for="${id}">${esc(label(c))}</label><select id="${id}" name="${c}">
      ${spec.values.map((x) => `<option value="${esc(x)}"${String(v) === String(x) ? " selected" : ""}>${esc(x)}</option>`).join("")}
    </select></div>`;
  }
  const listId = `dl-${c}`;
  const shown = spec.values.slice(0, 400).map((x, i) => `<option value="${esc(x)}">${spec.counts ? int(spec.counts[i]) + " bookings" : ""}</option>`).join("");
  return `<div class="field${spec.note ? " wide" : ""}"><label for="${id}">${esc(label(c))}${spec.note ? `<span class="hint">${esc(spec.note)}</span>` : ""}</label>
    <input id="${id}" name="${c}" list="${listId}" value="${esc(v)}"><datalist id="${listId}">${shown}</datalist></div>`;
}

function formHtml(sch) {
  const done = new Set(["date", ...DATE_FIELDS]);
  const known = new Set([...GROUPS.flatMap(([, cs]) => cs), ...DATE_FIELDS]);
  const groups = GROUPS
    .map(([title, cols]) => [title, cols.filter((c) => c === "date" || sch.features.includes(c))])
    .filter(([, cols]) => cols.length > 0);
  const rest = sch.features.filter((c) => !known.has(c));
  if (rest.length) groups.push(["Other", rest]);
  return groups.map(([title, cols]) => `<div class="form-group"><div class="group-title">${title}</div><div class="fields">
    ${cols.map((c) => {
      if (c === "date") return `<div class="field"><label for="f-clf-date">Arrival date</label>
        <input id="f-clf-date" type="date" value="${esc(date)}"><div class="derived" id="clf-derived"></div></div>`;
      done.add(c);
      return field(c, sch.columns[c]);
    }).join("")}
  </div></div>`).join("");
}

function calibrationChart(rows) {
  const W = 560, H = 250, L = 46, R = 14, T = 12, B = 34, pw = W - L - R, ph = H - T - B;
  const X = (v) => L + pw * v, Y = (v) => T + ph * (1 - v);
  let grid = "";
  for (let k = 0; k <= 4; k++) {
    const v = k / 4, y = Y(v);
    grid += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>
      <text x="${L - 8}" y="${y + 4}" text-anchor="end">${Math.round(v * 100)}%</text>
      <text x="${X(v)}" y="${H - 10}" text-anchor="middle">${Math.round(v * 100)}%</text>`;
  }
  const dots = rows.map((r) => `<g class="item"><title>${esc(r.bin)}: predicted ${pct(r.predicted, 0)}, actual ${pct(r.actual, 0)} (${int(r.rows)} bookings)</title>
    <circle cx="${X(r.predicted).toFixed(1)}" cy="${Y(r.actual).toFixed(1)}" r="${Math.min(14, 4 + Math.sqrt(r.rows) / 12).toFixed(1)}" style="fill:var(--accent);opacity:.75"/></g>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Calibration: predicted probability against observed cancellation rate">
    ${grid}<line x1="${L}" y1="${Y(1)}" x2="${W - R}" y2="${Y(0)}" stroke="currentColor" stroke-dasharray="4 4" opacity=".35"/>${dots}
    <text x="${L + pw / 2}" y="${H - 1}" text-anchor="middle" style="font-size:11px">Mean predicted probability</text></svg>`;
}

export async function renderClfFile(task, m, box) {
  const id = dataset.id(), name = sessionStorage.getItem("dataset-name");
  if (!id) {
    box.innerHTML = `<div class="placeholder">No file uploaded yet.<br><a class="btn primary" style="margin-top:14px" href="#/overview">${svg(ICONS.upload, 15)}Upload a CSV on the Data page</a></div>`;
    return;
  }
  box.innerHTML = `<div class="placeholder"><div class="spinner"></div>Scoring every booking in <b>${esc(name)}</b> with ${esc(m.name)}…</div>`;
  let p;
  try {
    p = await getPredictions(task, m);
  } catch (e) {
    if (e.status === 404) dataset.clear();
    box.innerHTML = `<div class="warn">${svg(ICONS.alert, 16)}<div><b>Cannot predict this file.</b> ${esc(e.message)}
      ${e.status === 404 ? ' <a href="#/overview">Upload again</a>' : ""}</div></div>`;
    return;
  }
  const s = p.stats, thr = p.threshold, unknown = Object.entries(p.unknown || {});
  const after = (p.scores || []).find((x) => x.key === "unseen");
  const train = (p.scores || []).find((x) => x.key === "seen" && x.rows > 0);
  const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "–" : dec(v, d));

  let scoreBlock = "";
  if (p.scores) {
    const overlap = train
      ? `<div class="warn" style="margin-bottom:12px">${svg(ICONS.alert, 16)}<div>${pct(p.seen_in_training, 0)} of these bookings were in the training data, so their scores are optimistic.${after ? ` Fair test (never seen): <b>ROC-AUC ${fmt(after.ROC_AUC)}</b>, <b>F1 ${fmt(after.F1)}</b>.` : ""}</div></div>`
      : p.seen_in_training === 0 ? `<div class="note" style="margin-bottom:12px">${svg(ICONS.check, 16)}<div>None of these bookings were used in training, so every score here is a fair test.</div></div>` : "";
    scoreBlock = `<div class="card" style="margin-top:14px"><div class="card-head"><div><h2>Accuracy against the file's real IsCanceled</h2>
        <div class="muted">Flagged at probability ≥ ${pct(thr, 1)}${p.excluded ? ` · ${int(p.excluded)} row(s) with no usable IsCanceled left out` : ""}</div></div></div>
      ${overlap}
      <div class="table-wrap"><table><thead><tr><th>Bookings</th><th class="num">Count</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th><th class="num">F1</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">Brier</th></tr></thead>
      <tbody>${p.scores.map((x) => `<tr class="${x.key === "unseen" ? "highlight" : ""}"><td>${esc(x.group)}${x.key === "unseen" ? ' <span class="pill accent">fair test</span>' : ""}</td>
        <td class="num">${int(x.rows)}</td><td class="num"><b>${fmt(x.ROC_AUC)}</b></td><td class="num">${fmt(x.PR_AUC)}</td><td class="num"><b>${fmt(x.F1)}</b></td>
        <td class="num">${fmt(x.Precision)}</td><td class="num">${fmt(x.Recall)}</td><td class="num">${fmt(x.Brier)}</td></tr>`).join("")}</tbody></table></div>
      <div class="muted" style="margin-top:10px">${p.scores.map((x) => `${esc(x.group)}: flagged ${int(x.Flagged)} of ${int(x.rows)} (${int(x.TP)} true positives, ${int(x.FP)} false alarms, ${int(x.FN)} missed cancellations, ${int(x.TN)} correct stays)`).join(" · ")}</div>
      ${explain(`<b>ROC-AUC</b> = chance the model gives a canceled booking a higher risk than a kept one (0.5 = coin flip, 1 = perfect). <b>F1</b> balances precision (of the bookings flagged, how many really canceled) and recall (of the real cancellations, how many were flagged). <b>Brier</b> = average squared error of the probability (lower is better). <b>Fair test</b> = bookings never seen in training.`)}</div>`;
  }

  const h = p.hist, hl = h.labels.map((l) => `${Math.round(Number(l) * 100)}–${Math.round(Number(l) * 100 + 5)}%`);
  const charts = [`<div class="card"><div class="card-head"><div><h2>Predicted cancellation risk</h2><div class="muted">Bookings per 5-point probability band</div></div></div>
    ${barChart({ labels: hl, series: [{ values: h.values, cls: "bar-warm" }], labelEvery: 2, tip: (i) => `Risk ${hl[i]}: ${int(h.values[i])} bookings` })}
    ${explain(`Bookings at or above the threshold (${pct(thr, 1)}) are flagged as likely to cancel.`)}</div>`];
  if (p.calibration && p.calibration.length) {
    charts.push(`<div class="card"><div class="card-head"><div><h2>Calibration</h2><div class="muted">When the model says X%, how often did the booking really cancel?</div></div></div>
      ${calibrationChart(p.calibration)}
      ${explain(`Dots near the dashed diagonal mean the probabilities can be taken at face value. Dot size = number of bookings in that band.`)}</div>`);
  }

  const cols = p.preview.columns, hasActual = p.preview.rows.length && "Actual" in p.preview.rows[0];
  const preview = `<div class="card" style="margin-top:14px"><div class="card-head"><div><h2>First ${p.preview.rows.length} bookings</h2>
      <div class="muted">The download has every booking, with the original columns plus the probability and the flag</div></div></div>
    <div class="table-wrap"><table class="nowrap"><thead><tr>${cols.map((c) => `<th>${esc(c === "ReservedRoomType" ? "Room" : c === "MarketSegment" ? "Segment" : c === "LeadTime" ? "Lead time" : c === "StaysInWeekNights" ? "Week nights" : c === "StaysInWeekendNights" ? "Weekend nights" : c)}</th>`).join("")}
      <th class="num">Risk</th><th>Predicted</th>${hasActual ? "<th>Actual</th>" : ""}</tr></thead>
    <tbody>${p.preview.rows.map((r) => `<tr>${cols.map((c) => `<td>${esc(r[c])}</td>`).join("")}
      <td class="num"><b>${pct(r.Predicted, 1)}</b></td><td>${(r.PredictedLabel != null ? (r.PredictedLabel === 1 || r.PredictedLabel === "Canceled") : r.Predicted >= thr) ? '<span class="pill warm">Canceled</span>' : '<span class="pill">Not canceled</span>'}</td>
      ${hasActual ? `<td>${r.Actual == null ? '<span class="pill">not scored</span>' : r.Actual ? "Canceled" : "Not canceled"}</td>` : ""}</tr>`).join("")}</tbody></table></div></div>`;

  box.innerHTML = `<div class="result-head"><div><b>${esc(name)}</b> <span class="muted">· ${int(p.rows)} bookings scored in ${p.seconds} s</span></div>
      <a class="btn primary" href="${esc(p.download)}" download>${svg(ICONS.download, 15)}Download predictions (CSV)</a></div>
    <div class="grid kpis" style="margin-bottom:0">
      ${kpi("Flagged as likely to cancel", pct(p.flagged.share, 1), `${int(p.flagged.rows)} bookings at ≥ ${pct(thr, 1)}`, "accent")}
      ${kpi("Mean risk", pct(s.mean, 1), `median ${pct(s.median, 1)}`)}
      ${kpi("Lowest risk", pct(s.min, 1))}
      ${kpi("Highest risk", pct(s.max, 1))}
      ${p.cancel_rate != null ? kpi("Real cancellation rate", pct(p.cancel_rate, 1), "in this file") : ""}
    </div>
    ${unknown.length ? `<div class="muted" style="margin-top:10px">Values never seen in training: ${unknown.map(([c, v]) => `${esc(c)} ${v.map(esc).slice(0, 5).join(", ")}`).join(" · ")}</div>` : ""}
    ${scoreBlock}
    <div class="grid two" style="margin-top:14px;margin-bottom:0">${charts.join("")}</div>
    ${preview}`;
}

async function renderClfSingle(m, box) {
  const sch = await api("/api/schema/classification");
  for (const c of sch.features) if (state[c] === undefined && !DATE_FIELDS.includes(c)) state[c] = sch.columns[c].default;
  box.innerHTML = `<div class="live">
    <form class="card" id="clf-form" autocomplete="off" style="margin:0" onsubmit="return false">${formHtml(sch)}</form>
    <div class="card result" style="margin:0">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <div class="muted">Cancellation risk · ${esc(m.name)}</div><div class="live-dot" id="clf-dot"><i></i><span>Live</span></div></div>
      <div class="price" id="clf-prob">–</div>
      <div id="clf-label" style="margin:8px 0 4px"></div>
      <div class="muted" id="clf-sub">Change any field; the risk updates as you type.</div>
      <div style="margin:14px 0 4px;position:relative;height:10px;border-radius:999px;background:var(--line-2);overflow:hidden" aria-hidden="true">
        <div id="clf-gauge" style="height:100%;width:0;background:var(--accent);transition:width .2s"></div>
        <div id="clf-cut" title="Decision threshold" style="position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--text-2)"></div></div>
      <div class="muted" id="clf-threshold"></div>
      <div id="clf-unknown" class="muted" style="margin-top:8px"></div>
      ${explain(`The bar shows the model's probability that this booking ends canceled or as a no-show. Bookings to the right of the cut-off line are flagged as likely to cancel.`)}
    </div>
  </div>
  <div class="card" id="clf-why" style="margin:12px 0 0"></div>`;

  const form = document.getElementById("clf-form");
  const paintDerived = () => {
    const d = fromDate(date);
    const el = document.getElementById("clf-derived");
    if (el) el.innerHTML = d ? `${d.ArrivalDayOfWeek} · ${d.ArrivalDateMonth} ${d.ArrivalDateYear}` +
      (d.ArrivalDateYear >= 2015 && d.ArrivalDateYear <= 2017 ? "" : ' <span class="pill warm" title="The training data covers 2015–2017 only">outside 2015–2017</span>') : "";
  };
  const read = () => {
    for (const c of sch.features) {
      if (DATE_FIELDS.includes(c)) continue;
      const el = document.getElementById(`f-${c}`);
      if (!el) continue;
      const raw = el.value;
      if (sch.columns[c].kind === "number") {
        const num = Number(raw);
        if (Number.isFinite(num)) state[c] = c === "ADR" ? num : Math.round(num);
      } else state[c] = String(raw).trim();
    }
    sessionStorage.setItem("clf-booking", JSON.stringify(state));
    paintDerived();
    schedule(m);
  };
  form.addEventListener("input", (e) => {
    if (e.target.id === "f-clf-date") {
      if (/^\d{4}-\d{2}-\d{2}$/.test(e.target.value)) {
        date = e.target.value;
        sessionStorage.setItem("clf-date", date);
        paintDerived();
        schedule(m);
      }
      return;
    }
    read();
  });
  paintDerived();
  schedule(m, 0);
}

function paintResult(m, r) {
  document.getElementById("clf-prob").textContent = pct(r.probability, 1);
  const flagged = r.label === 1;
  document.getElementById("clf-label").innerHTML = flagged
    ? '<span class="pill warm">Likely to cancel</span>'
    : '<span class="pill good">Likely to keep the booking</span>';
  document.getElementById("clf-sub").innerHTML = `${esc(m.name)} gives this booking a <b>${pct(r.probability, 1)}</b> chance of being canceled.`;
  document.getElementById("clf-gauge").style.width = `${Math.max(0, Math.min(100, r.probability * 100))}%`;
  document.getElementById("clf-cut").style.left = `calc(${r.threshold * 100}% - 1px)`;
  document.getElementById("clf-threshold").innerHTML = `Decision threshold: <b>${pct(r.threshold, 1)}</b> · flagged when the probability is at or above it · ${r.ms} ms`;
  const unk = Object.entries(r.unknown || {});
  document.getElementById("clf-unknown").innerHTML = unk.length
    ? `Values never seen in training: ${unk.map(([c, v]) => `${esc(c)} ${v.map(esc).slice(0, 5).join(", ")}`).join(" · ")}` : "";
  paintClfWhy(m, r.explain);
}

const fmtLog = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;
const showVal = (v) => (v === "Missing" ? "no agent" : v === "__OTHER__" ? "rare value" : v);

function clfTreeSvg(ex, kind) {
  const { W, top, gap, pos } = treeLayout(ex);
  const H = top + (ex.draw_depth + 1) * gap + 70;
  const byKey = new Map(ex.nodes.map((n) => [`${n.depth}:${n.slot}`, n]));
  const fmtNode = (v) => (kind === "trees" ? pct(v, 0) : fmtLog(v));
  const tipNode = (n) => (kind === "trees"
    ? `${n.label || "Leaf: the tree's answer"} · cancel rate ${pct(n.value, 1)} over ${int(n.bookings)} training samples`
    : `${n.label || "Leaf: tree contribution"} · log-odds ${fmtLog(n.value)} (${int(n.bookings)} training samples)`);
  let edges = "", nodes = "";
  ex.nodes.forEach((n) => {
    const [x, y] = pos(n.depth, n.slot);
    if (n.depth > 0) {
      const parent = byKey.get(`${n.depth - 1}:${n.slot >> 1}`);
      if (parent) {
        const [px, py] = pos(n.depth - 1, n.slot >> 1);
        edges += `<path class="edge" data-edge="${parent.id}-${n.id}" d="M${px} ${py} C${px} ${(py + y) / 2}, ${x} ${(py + y) / 2}, ${x} ${y}"/>`;
        if (n.depth === 1) edges += `<text class="yesno" x="${(px + x) / 2 + (n.slot ? 14 : -14)}" y="${(py + y) / 2 - 2}" text-anchor="middle">${n.slot ? "no" : "yes"}</text>`;
      }
    }
    const showLabel = n.depth <= 1;
    nodes += `<g class="node" data-id="${n.id}"><title>${esc(tipNode(n))}</title>
      <circle cx="${x}" cy="${y}" r="${n.depth === 0 ? 11 : 8}"/>
      <text class="q" x="${x}" y="${y - 15}" text-anchor="middle" ${showLabel ? "" : 'data-hide="1" opacity="0"'}>${esc(n.label || "")}</text>
      <text class="val" x="${x}" y="${y + 21}" text-anchor="middle">${fmtNode(n.value)}</text></g>`;
  });
  return `<svg class="tree-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Decision path through one tree">${edges}${nodes}<g id="clf-tree-tail"></g></svg>`;
}

function clfUpdateTree(box, ex) {
  const { top, gap, pos } = treeLayout(ex);
  const isBoost = ex.kind === "boosted_trees";
  const fmtLeaf = (v) => (isBoost ? `${fmtLog(v)} log-odds` : pct(v, 1));
  const on = new Set(ex.nodes.filter((n) => n.on_path).map((n) => n.id));
  const deepest = ex.nodes.filter((n) => n.on_path).sort((a, b) => b.depth - a.depth)[0];
  box.querySelectorAll(".node[data-id]").forEach((g) => {
    const id = Number(g.dataset.id), isOn = on.has(id);
    g.classList.toggle("on", isOn);
    g.classList.toggle("leaf", isOn && id === ex.leaf.node);
    const q = g.querySelector(".q");
    if (q && q.dataset.hide) q.setAttribute("opacity", isOn ? "1" : "0");
  });
  box.querySelectorAll(".edge").forEach((p) => {
    const [a, b] = p.dataset.edge.split("-").map(Number);
    p.classList.toggle("on", on.has(a) && on.has(b));
  });
  const [x, y] = pos(deepest.depth, deepest.slot);
  const more = ex.leaf.depth - deepest.depth;
  const leafNote = isBoost
    ? `this tree's contribution · ${int(ex.leaf.bookings)} training sample${ex.leaf.bookings === 1 ? "" : "s"}`
    : `this tree's cancel rate · ${int(ex.leaf.bookings)} training sample${ex.leaf.bookings === 1 ? "" : "s"} in this leaf`;
  let tail;
  if (more > 0) {
    const ly = top + (ex.draw_depth + 1) * gap + 12;
    tail = `<path class="more" d="M${x} ${y + 10} L${x} ${ly - 12}"/>
      <text class="leaf-note" x="${x + 10}" y="${(y + ly) / 2 + 4}">+${more} more question${more === 1 ? "" : "s"}</text>
      <g class="node on leaf"><circle cx="${x}" cy="${ly}" r="11"/></g>
      <text class="leaf-label" x="${x + 18}" y="${ly + 5}">${fmtLeaf(ex.leaf.value)}</text>
      <text class="leaf-note" x="${x + 18}" y="${ly + 21}">${leafNote}</text>`;
  } else if (m.id === "lgbm_pca") {
    step2 = `<b>PCA + Boosting.</b> Standardised one-hot booking features are compressed via PCA (retaining 95% variance into orthogonal components), then ${esc(alg)} builds leaf-wise gradient-boosted trees on those components.`;
    step3 = `<b>Probability.</b> The trees' sum is turned into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `PCA reduces correlated one-hot features into orthogonal principal components before LightGBM boosts over them.`;
  } else if (m.id === "lgbm_lda") {
    step2 = `<b>LDA + Boosting.</b> Standardised one-hot booking features are projected onto a single supervised Linear Discriminant axis separating canceled and kept stays, then ${esc(alg)} builds boosted trees along that axis.`;
    step3 = `<b>Probability.</b> The trees' sum is turned into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `LDA compresses all features into one class-separating axis before LightGBM boosts along it.`;
  } else {
    tail = `<text class="leaf-label" x="${x + 16}" y="${y + 40}">${fmtLeaf(ex.leaf.value)}</text>
      <text class="leaf-note" x="${x + 16}" y="${y + 56}">${leafNote}</text>`;
  }
  box.querySelector("#clf-tree-tail").innerHTML = tail;
  box.querySelector("#clf-tree-name").textContent = `Tree ${ex.tree + 1} of ${ex.trees}`;
  const SHOW = 6, all = box._allSteps, steps = all || ex.path.length <= SHOW + 1 ? ex.path : ex.path.slice(0, SHOW);
  box.querySelector("#clf-path-list").innerHTML = steps.map((s) => `<li>${esc(s.text)}</li>`).join("") +
    (steps.length < ex.path.length ? `<li class="no-count"><button class="btn ghost" id="clf-all-steps" type="button">Show all ${ex.path.length} questions</button></li>` : "") +
    `<li class="leaf"><b>Answer ${fmtLeaf(ex.leaf.value)}</b><span>${int(ex.leaf.bookings)} training sample${ex.leaf.bookings === 1 ? "" : "s"}</span></li>`;
  const allBtn = box.querySelector("#clf-all-steps");
  if (allBtn) allBtn.addEventListener("click", () => { box._allSteps = true; clfUpdateTree(box, ex); });
  if (ex.kind === "trees") clfPaintVotes(box, ex);
  else clfPaintShap(box, ex);
}

function clfPaintVotes(box, ex) {
  const v = ex.votes, sorted = [...v].sort((a, b) => a - b), q = (p) => sorted[Math.floor(p * (sorted.length - 1))];
  box._typical = ex.typical_tree ?? v.reduce((best, x, i) => (Math.abs(x - ex.average) < Math.abs(v[best] - ex.average) ? i : best), 0);
  const lo = 0, hi = 1, bins = 20, w = (hi - lo) / bins, counts = new Array(bins).fill(0);
  v.forEach((x) => counts[Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / w)))]++);
  const mine = Math.min(bins - 1, Math.max(0, Math.floor((v[ex.tree] - lo) / w)));
  const W = 460, H = 150, L = 8, B = 22, max = Math.max(1, ...counts), bw = (W - 2 * L) / bins;
  const X = (val) => L + ((val - lo) / (hi - lo)) * (W - 2 * L);
  const bars = counts.map((c, i) => `<rect class="vote${i === mine ? " this" : ""}" x="${L + i * bw + 1}" y="${H - B - (c / max) * (H - B - 26)}" width="${Math.max(1, bw - 2)}" height="${(c / max) * (H - B - 26)}" rx="2"><title>${pct(lo + i * w, 0)}–${pct(lo + (i + 1) * w, 0)}: ${c} trees</title></rect>`).join("");
  box.querySelector("#clf-votes").innerHTML = `<svg class="chart votes" viewBox="0 0 ${W} ${H}">${bars}
    <line class="avg" x1="${X(ex.average)}" x2="${X(ex.average)}" y1="16" y2="${H - B}"/>
    <text class="avg-label" x="${Math.min(W - 80, Math.max(4, X(ex.average) - 34))}" y="12">avg ${pct(ex.average, 1)}</text>
    <text x="${L}" y="${H - 6}">0%</text><text x="${W - L}" y="${H - 6}" text-anchor="end">100%</text></svg>`;
  box.querySelector("#clf-votes-note").innerHTML = `80% of trees say <b>${pct(q(0.1), 1)}</b> – <b>${pct(q(0.9), 1)}</b>`;
}

function clfPaintShap(box, ex) {
  box._influential = ex.most_influential_tree ?? 0;
  const items = ex.contributions || [];
  const scale = Math.max(0.6, ...items.map((d) => Math.abs(d.log_odds)));
  const ends = box.querySelector("#clf-shap-ends");
  if (ends) ends.innerHTML = `<span>Base risk <b>${pct(ex.base_prob, 1)}</b></span><span>This booking <b style="color:var(--accent)">${pct(ex.prob, 1)}</b></span>`;
  const grid = box.querySelector("#clf-shap");
  if (!grid) return;
  grid.innerHTML = items.map((d) => {
    const same = Math.abs(d.log_odds) <= 0.0005, up = d.log_odds > 0;
    const w = Math.min(50, (50 * Math.abs(d.log_odds)) / scale);
    const left = same ? 50 : up ? 50 : 50 - w;
    return `<div class="row-wrap${same ? " same" : ""}" style="display:contents">
      <div class="name"><b>${esc(d.label)}</b><small>${esc(showVal(d.value))}</small></div>
      <div class="track"><div class="fill ${same ? "" : up ? "up" : "down"}" style="left:${left.toFixed(2)}%;width:${(same ? 0 : w).toFixed(2)}%"></div></div>
      <div class="pctv ${same ? "" : up ? "up" : "down"}">${same ? "0.00" : fmtLog(d.log_odds)}</div>
    </div>`;
  }).join("");
}

function clfPaintContributions(box, ex) {
  const items = ex.items || [];
  const scale = Math.max(0.6, ...items.map((d) => Math.abs(d.log_odds)));
  if (box.dataset.kind !== "contributions" || !box.querySelector("#clf-contrib")) {
    box.dataset.kind = "contributions";
    box.dataset.tree = "";
    box._last = {};
    box.innerHTML = `<div class="card-head"><div><h2>Feature Drivers <span class="muted" style="font-weight:400">· odds shift vs. typical booking</span></h2>
        <div class="muted">How each input multiplies the cancellation odds relative to a typical booking.</div></div></div>
      <div class="contrib-ends"><span>Typical booking <b>${pct(ex.typical_prob, 1)}</b></span><span>This booking <b id="clf-contrib-prob" style="color:var(--accent)">${pct(ex.prob, 1)}</b></span></div>
      <div class="contrib" id="clf-contrib">${items.map((d) => `<div class="row-wrap" data-f="${esc(d.feature)}" style="display:contents">
        <div class="name"><b>${esc(d.label)}</b><small></small></div>
        <div class="track"><div class="fill"></div></div>
        <div class="pctv"></div></div>`).join("")}</div>
      <p class="muted" id="clf-contrib-math" style="margin:12px 0 0"></p>
      ${explain(`Each input shifts the log-odds up (raises cancellation risk) or down (lowers risk) from a typical booking. The right column shows the exact odds multiplier (<b>×1.35</b> raises odds by 35%; <b>×0.74</b> lowers odds by 26%).`)}`;
  }
  items.forEach((d) => {
    const row = box.querySelector(`[data-f="${d.feature}"]`);
    if (!row) return;
    const same = Math.abs(d.log_odds) <= 0.0005, up = d.log_odds > 0;
    const w = Math.min(50, (50 * Math.abs(d.log_odds)) / scale);
    const fill = row.querySelector(".fill"), pctv = row.querySelector(".pctv");
    fill.className = `fill ${same ? "" : up ? "up" : "down"}`;
    fill.style.left = `${same ? 50 : up ? 50 : 50 - w}%`;
    fill.style.width = `${same ? 0 : w}%`;
    pctv.className = `pctv ${same ? "" : up ? "up" : "down"}`;
    pctv.textContent = same ? "no effect" : `×${d.odds_factor.toFixed(2)}`;
    row.querySelector("small").textContent = `${showVal(d.value)} · typical ${showVal(d.typical)}`;
    row.classList.toggle("same", same);
    const sig = `${d.value}|${d.log_odds.toFixed(5)}`;
    if (box._last[d.feature] !== undefined && box._last[d.feature] !== sig) {
      row.querySelectorAll(".name, .track, .pctv").forEach((el) => { el.classList.remove("changed"); void el.offsetWidth; el.classList.add("changed"); });
    }
    box._last[d.feature] = sig;
  });
  const probEl = box.querySelector("#clf-contrib-prob");
  if (probEl) probEl.textContent = pct(ex.prob, 1);
  const moved = items.filter((d) => Math.abs(d.log_odds) > 0.0005);
  box.querySelector("#clf-contrib-math").textContent =
    `Typical (${pct(ex.typical_prob, 1)}) × ${moved.slice(0, 6).map((d) => d.odds_factor.toFixed(2)).join(" × ") || "1"}${moved.length > 6 ? ` × (${moved.length - 6} more)` : ""} → ${pct(ex.prob, 1)}`;
}

function paintClfWhy(m, ex) {
  const box = document.getElementById("clf-why");
  if (!box) return;
  if (!ex) {
    box.innerHTML = `<h2>How this model decided</h2><p class="muted">This model has no explanation view yet.</p>`;
    return;
  }
  if (ex.kind === "contributions") return clfPaintContributions(box, ex);
  const isBoost = ex.kind === "boosted_trees";
  const fresh = box.dataset.kind !== ex.kind || box.dataset.tree !== String(ex.tree) || !box.querySelector(".tree-svg");
  if (fresh) {
    box.dataset.kind = ex.kind;
    box.dataset.tree = String(ex.tree);
    box._allSteps = false;
    const title = isBoost ? "How the boosted trees decided" : "How the forest decided";
    const sub = isBoost
      ? `One of the ${ex.trees} sequential trees (adding log-odds); your booking's path is highlighted.`
      : `One of the ${ex.trees} trees; your booking's path is highlighted.`;
    const jumpLabel = isBoost ? "Most influential tree" : "Most typical tree";
    const jumpKey = isBoost ? "influential" : "typical";
    const rightCol = isBoost
      ? `<div><h2 style="font-size:14px">Feature Drivers (SHAP log-odds)</h2>
          <div class="contrib-ends" id="clf-shap-ends" style="margin:6px 0 10px"></div>
          <div class="contrib" id="clf-shap"></div>
          ${explain(`Exact SHAP contributions in log-odds for this booking. Positive values (+) push cancellation risk up; negative values (−) push it down.`)}</div>`
      : `<div><h2 style="font-size:14px">All ${ex.trees} trees' answers</h2><div class="muted" id="clf-votes-note" style="margin-bottom:6px"></div><div id="clf-votes"></div>
          ${explain(`Bars count trees by their cancel rate. Dashed line = their average = the prediction. A wide spread means the trees disagree.`)}</div>`;
    const treeHelp = isBoost
      ? `Each circle is a question: <b>left = yes</b>, right = no. The number under it is the log-odds contribution of bookings that reached it; the ring is this tree's answer added to the ensemble sum.`
      : `Each circle is a question: <b>left = yes</b>, right = no. The % under it is the cancellation rate of training bookings that reached it; the ring is this tree's answer.`;
    box.innerHTML = `<div class="card-head"><div><h2>${title}</h2><div class="muted">${sub}</div></div>
        <div class="tree-nav"><button class="btn" data-tree="prev" aria-label="Previous tree">‹</button><b id="clf-tree-name" style="min-width:110px;text-align:center"></b>
          <button class="btn" data-tree="next" aria-label="Next tree">›</button><button class="btn ghost" data-tree="${jumpKey}">${jumpLabel}</button></div></div>
      ${clfTreeSvg(ex, ex.kind)}
      ${explain(treeHelp, "How to read the tree")}
      <div class="grid two" style="margin:14px 0 0">
        <div><h2 style="font-size:14px">The questions this tree asked</h2><ol class="path-list" id="clf-path-list"></ol></div>
        ${rightCol}
      </div>`;
    box.querySelector(".tree-nav").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tree]");
      if (!b) return;
      const cur = Number(box.dataset.tree), n = ex.trees;
      if (b.dataset.tree === "prev") ui.treeIndex = (cur - 1 + n) % n;
      else if (b.dataset.tree === "next") ui.treeIndex = (cur + 1) % n;
      else if (b.dataset.tree === "influential") ui.treeIndex = box._influential ?? 0;
      else ui.treeIndex = box._typical ?? 0;
      schedule(m, 0);
    });
  }
  clfUpdateTree(box, ex);
}

function schedule(m, wait = 70) {
  clearTimeout(ui.timer);
  ui.timer = setTimeout(async () => {
    const box = document.getElementById("clf-prob");
    if (!box) return;
    const seq = ++ui.seq, dot = document.getElementById("clf-dot");
    dot?.classList.add("busy");
    try {
      const sch = await api("/api/schema/classification");
      const r = await api(`/api/predict/classification/${encodeURIComponent(m.id)}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ booking: formBooking(sch), tree: ui.treeIndex }),
      });
      if (seq === ui.seq) paintResult(m, r);
    } catch (e) {
      if (seq === ui.seq) {
        document.getElementById("clf-label").innerHTML = `<div class="warn">${svg(ICONS.alert, 16)}<div>${esc(e.message)}</div></div>`;
      }
    } finally {
      if (seq === ui.seq) dot?.classList.remove("busy");
    }
  }, wait);
}

function howItWorks(m) {
  const alg = m.algorithm || "Model";
  let step2, step3, tip;
  if (m.family === "linear" || alg === "LogisticRegression") {
    step2 = `<b>Linear model.</b> ${esc(alg)} assigns one weight to each scaled numeric column and one-hot encoded category, then sums them into log-odds.`;
    step3 = `<b>Probability.</b> The logistic (sigmoid) function converts those log-odds into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `Logistic regression is a linear probability model: each input shifts the log-odds up or down, and the sigmoid turns the total into a probability between 0% and 100%.`;
  } else if (m.family === "forest" || alg === "RandomForestClassifier") {
    step2 = `<b>Bagging.</b> ${esc(alg)} grows hundreds of independent decision trees on bootstrap samples of the training bookings and averages their predictions.`;
    step3 = `<b>Probability.</b> Each tree outputs a leaf cancellation rate and the forest averages them into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `A random forest averages many de-correlated trees to reduce variance. It predicts a probability, not the final outcome; the cut-off decides which bookings get flagged.`;
  } else if (m.id && m.id.startsWith("xgboost") || alg === "XGBClassifier") {
    step2 = `<b>Boosting.</b> ${esc(alg)} builds gradient-boosted trees one after another depth-wise with native categorical splits; each tree corrects the mistakes of the ones before it.`;
    step3 = `<b>Probability.</b> The trees' sum is passed through a logistic link to produce a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `Boosting starts from a simple guess and adds small trees that fix the remaining errors. It predicts a probability, not the final outcome; the cut-off decides which bookings get flagged.`;
  } else if (m.id === "lgbm_pca") {
    step2 = `<b>PCA + Boosting.</b> Standardised one-hot booking features are compressed via PCA (retaining 95% variance into orthogonal components), then ${esc(alg)} builds leaf-wise gradient-boosted trees on those components.`;
    step3 = `<b>Probability.</b> The trees' sum is turned into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `PCA reduces correlated one-hot features into orthogonal principal components before LightGBM boosts over them.`;
  } else if (m.id === "lgbm_lda") {
    step2 = `<b>LDA + Boosting.</b> Standardised one-hot booking features are projected onto a single supervised Linear Discriminant axis separating canceled and kept stays, then ${esc(alg)} builds boosted trees along that axis.`;
    step3 = `<b>Probability.</b> The trees' sum is turned into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `LDA compresses all features into one class-separating axis before LightGBM boosts along it.`;
  } else {
    step2 = `<b>Boosting.</b> ${esc(alg)} builds many small trees one after another; each tree corrects the mistakes of the ones before it. LightGBM grows trees leaf-first, which suits these dense, mostly categorical booking tables.`;
    step3 = `<b>Probability.</b> The trees' sum is turned into a chance of cancellation between 0% and 100%. The cut-off (${pct(m.threshold, 1)}) was chosen on out-of-fold training predictions to maximise F1; the test set was not used.`;
    tip = `Boosting starts from a simple guess and adds small trees that fix the remaining errors. It predicts a probability, not the final outcome; the cut-off decides which bookings get flagged.`;
  }
  return `<div class="card" style="margin-bottom:14px"><div class="card-head"><div><h2>How this model works</h2></div></div>
    <ol class="how-steps">
      <li><b>Features.</b> Of the 17 raw pre-booking fields, 16 are passed through and <code>ArrivalDateYear</code> is used only to derive <code>ArrivalDayOfWeek</code> and grouping keys. With 6 engineered features (<code>TotalNights</code>, <code>TotalStayCost</code>, <code>ArrivalMonthSin</code>, <code>ArrivalMonthCos</code>, <code>ArrivalDayOfWeek</code>, and <code>Agent_MarketSegment</code>), the model uses 22 model columns.</li>
      <li>${step2}</li>
      <li>${step3}</li>
      <li><b>Inputs used.</b> Only information known when the guest books: no post-booking fields (assigned room, booking changes, reservation status) are ever shown to the model.</li>
    </ol>
    ${explain(tip)}</div>`;
}

async function paintKpis(task, m) {
  const box = document.getElementById("file-kpis");
  if (!box || !dataset.id()) return;
  let p;
  try {
    p = await getPredictions(task, m);
  } catch (e) {
    box.outerHTML = `<div class="warn" style="margin-bottom:14px">${svg(ICONS.alert, 16)}<div>${esc(e.message)}</div></div>`;
    return;
  }
  const fair = (p.scores || []).find((x) => x.key === "unseen" && x.rows > 0);
  const seen = p.seen_in_training;
  box.innerHTML = [
    kpi("Bookings in your file", int(p.rows), esc(sessionStorage.getItem("dataset-name") || "")),
    kpi("Flagged as likely to cancel", pct(p.flagged.share, 1), `${int(p.flagged.rows)} bookings at ≥ ${pct(p.threshold, 1)}`, "accent"),
    fair ? kpi("ROC-AUC · fair test", dec(fair.ROC_AUC), `${int(fair.rows)} bookings never seen in training`, "accent")
         : kpi("Mean risk", pct(p.stats.mean, 1), p.scores ? "no never-seen bookings to score" : "the file has no IsCanceled column, so no score", "accent"),
    fair ? kpi("F1 · fair test", dec(fair.F1), `precision ${dec(fair.Precision)} · recall ${dec(fair.Recall)}`) : "",
    kpi("Seen in training", seen == null ? "–" : pct(seen, 0), seen === 0 ? "a fully fair test" : "scored separately below"),
  ].join("");
}

function modelSwitcher(task, currentId, models) {
  if (!models || models.length <= 1) return "";
  return `<div class="tabs" role="navigation" aria-label="Classification models" style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:14px">
    ${models.map((x) => `<a class="tab${x.id === currentId ? " active" : ""}" href="#/${task}/${encodeURIComponent(x.id)}" style="text-decoration:none;white-space:nowrap">${esc(x.name)}${x.default ? ' <span class="pill good" style="margin-left:4px">Champion</span>' : ""}</a>`).join("")}
  </div>`;
}

export async function pageClassification(id) {
  loading(5);
  ui.treeIndex = 0;
  const task = "classification";
  const [m, list] = await Promise.all([
    api(`/api/models/${task}/${encodeURIComponent(id)}`),
    api(`/api/models/${task}`).catch(() => ({ models: [] })),
  ]);
  const t = m.test || {};
  const cv = m.cv || {};
  const hasHoldout = Boolean(m.test && m.test.roc_auc != null && m.test_source === "locked_holdout");
  const reportMetrics = hasHoldout ? t : cv;
  const metricPrefix = hasHoldout ? "Holdout" : "Cross-val";
  const reportSubtitle = hasHoldout
    ? "Locked holdout test set · fixed, does not change with your file"
    : m.test_source === "cv_only"
      ? "5-fold out-of-fold CV (locked holdout reserved for CV champion LightGBM)"
      : "Development split, out-of-fold over 3 seeds × 5 folds" +
        (t.status === "pending_final_audit" ? " (final holdout audit pending)" : "") +
        " · fixed, does not change with your file";
  const switcher = modelSwitcher(task, m.id, list.models);
  const pillTone = m.variant === "Tuned" ? " accent" : (m.variant === "PCA" || m.variant === "LDA" ? " warm" : "");
  const variantPill = `<span class="pill${pillTone}">${esc(m.variant)}</span>`;
  const championPill = m.default ? '<span class="pill good">Champion</span>' : "";
  if (!dataset.id()) {
    view.innerHTML = `<div class="page">
      <div class="page-head"><div style="display:flex;gap:16px;align-items:center">
        <div class="model-icon" style="margin:0">${modelIcon(m)}</div>
        <div><div class="eyebrow"><a href="#/${task}">Classification</a> / ${esc(m.name)}</div>
          <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><h1>${esc(m.name)}</h1>${variantPill}${championPill}</div>
          <p class="sub">${esc(m.summary || "")}</p></div></div></div>
      ${switcher}
      ${uploadFirst("Upload a CSV of bookings on the Data page. This model's scores, live prediction and accuracy on your file then appear here.")}</div>`;
    return;
  }
  view.innerHTML = `<div class="page">
    <div class="page-head"><div style="display:flex;gap:16px;align-items:center">
      <div class="model-icon" style="margin:0">${modelIcon(m)}</div>
      <div><div class="eyebrow"><a href="#/${task}">Classification</a> / ${esc(m.name)}</div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><h1>${esc(m.name)}</h1>${variantPill}${championPill}</div>
        <p class="sub">${esc(m.summary || "")}</p></div></div></div>
    ${switcher}
    <div class="grid kpis" id="file-kpis">${'<div class="skeleton"></div>'.repeat(4)}</div>
    ${howItWorks(m)}
    <div class="card" style="margin-bottom:14px">
      <div class="tabs" role="tablist"><button class="tab active" data-tab="upload">Uploaded file</button><button class="tab" data-tab="single">Single booking</button></div>
      <div id="tab-body"></div>
    </div>
    <div class="card" style="margin-bottom:14px"><div class="card-head"><div><h2>From the report</h2>
      <div class="muted">${reportSubtitle}</div></div></div>
    <div class="grid kpis" style="margin:0;box-shadow:none">
      ${kpi(`${metricPrefix} ROC-AUC`, dec(reportMetrics.roc_auc), "ranking quality: 0.5 coin flip, 1 perfect")}
      ${kpi(`${metricPrefix} F1`, dec(reportMetrics.f1), `at the ${pct(m.threshold, 1)} cut-off`)}
      ${kpi(`${metricPrefix} Brier`, dec(reportMetrics.brier), "average squared probability error (lower is better)")}
      ${kpi(`${metricPrefix} log-loss`, dec(reportMetrics.log_loss), "punishes confident wrong probabilities")}
      ${kpi("Training bookings", int(m.training_rows), "fitted without the holdout")}
      ${kpi("Flag threshold", pct(m.threshold, 1), "chosen on out-of-fold training predictions")}
    </div>
    ${hasHoldout && cv.roc_auc != null ? `<div class="muted" style="margin-top:10px">Development cross-validation (3 seeds × 5 folds): ROC-AUC <b>${dec(cv.roc_auc)}</b> · F1 <b>${dec(cv.f1)}</b> · Brier <b>${dec(cv.brier)}</b> · log-loss <b>${dec(cv.log_loss)}</b></div>` : ""}
    ${explain(`<b>ROC-AUC</b> is the chance a random canceled booking gets a higher predicted risk than a random kept one. <b>F1</b> balances precision and recall at the flag cut-off. <b>Brier</b> and <b>log-loss</b> judge the probabilities themselves. These fixed numbers are from the report; your file's own scores are above.`, "What these numbers mean")}</div>
    <div class="grid two">
      <div class="card"><h2>Model</h2>
        <table><tbody>
          <tr><td>Algorithm</td><td class="num code">${esc(m.algorithm || "–")}</td></tr>
          <tr><td>Inputs</td><td class="num">${int(m.features)} pre-booking columns</td></tr>
          <tr><td>Training bookings</td><td class="num">${int(m.training_rows)}</td></tr>
          <tr><td>Flag threshold</td><td class="num">${pct(m.threshold, 1)}</td></tr>
          <tr><td>Saved file</td><td class="num code">${esc(m.file)}</td></tr>
          <tr><td>Exported</td><td class="num">${esc(m.exported_at)}</td></tr>
        </tbody></table>
        <div class="note" style="margin-top:12px">${svg(ICONS.check, 16)}<div>${esc(m.threshold_note || "Threshold chosen without the test set.")}</div></div>
        <div class="note" style="margin-top:10px">${svg(ICONS.check, 16)}<div>${hasHoldout
          ? "The saved model reproduces the classification script's probabilities exactly (locked holdout audit: 16,087 bookings, <code>lock_verified: true</code>)."
          : "Evaluated via 5-fold grouped cross-validation on 63,073 development bookings; the locked holdout is reserved for the CV champion LightGBM."}</div></div>
      </div>
      <div class="card"><h2>What the model is used for</h2>
        <p class="sub">Score a booking the moment it is made and flag the risky ones for an earlier confirmation call or overbooking planning. The model ranks bookings by cancellation risk; it does not decide policy — the cut-off (${pct(m.threshold, 1)}) balances catching cancellations against false alarms.</p>
        <p class="sub" style="margin-top:10px">Upload a file on the <a href="#/overview">Data page</a> to score your own bookings, see accuracy against real outcomes, or type one booking under "Single booking".</p>
      </div>
    </div>
  </div>`;
  const tabs = view.querySelectorAll(".tab");
  const show = (name) => {
    tabs.forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    const box = document.getElementById("tab-body");
    if (name === "upload") return renderClfFile(task, m, box);
    return renderClfSingle(m, box).catch((e) => (box.innerHTML = `<div class="error">${esc(e.message)}</div>`));
  };
  tabs.forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
  show("upload");
  paintKpis(task, m);
}
