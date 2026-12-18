/* Clustering pages: the task page (one card per model) and a model page with the uploaded file's groups, a live
   single-booking form, and the report's fixed numbers. Groups are shown by their description, because the models
   number their groups differently. DBSCAN and agglomerative clustering cannot place a new booking themselves; the
   page says which rule the app uses for them (the registry's "how"). */
import { ICONS, api, dataset, dec, esc, explain, head, int, kpi, loading, modelIcon, pct, svg, uploadFirst, view } from "../core.js";

const TASK = "clustering";
const SHORT = { advance: "Advance", short: "Short", requests: "Online TA" };  // column headings (K-Means, GMM)
const short = (g) => g.short || SHORT[g.key] || g.name;
const realGroups = (m) => m.groups.filter((g) => !g.noise);
const sw = (key) => `<i class="clu-sw clu-${key}"></i>`;
const LABELS = {
  ArrivalDateMonth: "Arrival month", StaysInWeekNights: "Week nights", StaysInWeekendNights: "Weekend nights",
  LeadTime: "Lead time", Adults: "Adults", Children: "Children", Babies: "Babies", MarketSegment: "Market segment",
  CustomerType: "Customer type", Meal: "Meal plan", ReservedRoomType: "Room type", TotalOfSpecialRequests: "Special requests",
  IsRepeatedGuest: "Repeated guest", PreviousCancellations: "Earlier cancellations",
};
const SEGMENT_SHADES = ["#27272a", "#52525b", "#71717a", "#a1a1aa", "#d4d4d8"];

/* ---------- task page ---------- */
function card(m) {
  const t = m.test || {};
  return `<a class="model-card" href="#/${TASK}/${encodeURIComponent(m.id)}">
    <div class="model-icon">${modelIcon(m)}</div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"><span class="model-name">${esc(m.name)}</span><span class="pill accent">${esc(m.variant)}</span></div>
    <div class="model-sum">${esc(m.summary || "")}</div>
    ${dataset.id() ? `<div class="model-stats"><div><span>Groups</span><b>${realGroups(m).length}</b></div>
      <div><span>Test silhouette</span><b>${dec(t.Silhouette)}</b></div><div><span>Davies–Bouldin</span><b>${dec(t.DaviesBouldin, 2)}</b></div></div>` : ""}
    <div class="model-foot"><span class="muted">${dataset.id() ? `${m.fitted_label ? "Run on" : "Trained on"} ${int(m.training_rows)} bookings` : "Scores appear after you upload a file"}</span>
      <span class="model-open">Open ${svg(ICONS.arrow, 14)}</span></div></a>`;
}

export async function pageClusteringTask() {
  loading(2);
  const d = await api(`/api/models/${TASK}`);
  const top = head("Task C", "Clustering", "Groups of similar bookings, found without using any outcome (cancellation or price).");
  if (!d.models.length) {
    view.innerHTML = `<div class="page">${top}<div class="empty"><h2>No clustering models yet</h2><p>Run <span class="code">python "general clustering/export_for_app.py"</span>.</p></div></div>`;
    return;
  }
  view.innerHTML = `<div class="page">${top}
    <div class="grid models">${d.models.map(card).join("")}</div>
    <p class="muted" style="margin-top:14px">K-Means and GMM find the same three kinds of booking; DBSCAN and agglomerative split mostly by the number of adults. Each group is shown by its description.</p></div>`;
}

/* ---------- uploaded file ---------- */
const fileCache = {};
function getFile(m) {
  const key = `${dataset.id()}/${m.id}`;
  fileCache[key] ||= api(`/api/${TASK}/${m.id}/file/${dataset.id()}`, { method: "POST" }).catch((e) => { delete fileCache[key]; throw e; });
  return fileCache[key];
}

const mainSegments = (segs) => segs.slice(0, 2).map((s) => s.name).join(", ");

function profileTable(f) {
  const rows = [
    ["Booked ahead (median days)", "lead_median", (v) => int(v)],
    ["Nights (median)", "nights_median", (v) => int(v)],
    ["Adults (average)", "adults_mean", (v) => dec(v, 1)],
    ["With kids", "kids_pct", (v) => `${Math.round(v)}%`],
    ["With special requests", "requests_pct", (v) => `${Math.round(v)}%`],
    ["Online travel agency", "online_ta_pct", (v) => `${Math.round(v)}%`],
    ["Repeated guest", "repeated_pct", (v) => `${Math.round(v)}%`],
  ];
  const num = (s) => Number(String(s).replace(/[^0-9.]/g, ""));
  const gs = f.groups;
  return `<table class="clu-prof"><thead><tr><th></th>${gs.map((g) => `<th>${sw(g.key)}${esc(short(g))}</th>`).join("")}<th>All</th></tr></thead><tbody>
    ${rows.map(([label, k, fmt]) => {
      const shown = gs.map((g) => (g.profile ? fmt(g.profile[k]) : null));
      const best = Math.max(...shown.filter((v) => v != null).map(num));
      return `<tr><td>${label}</td>${shown.map((v) => `<td class="${v != null && num(v) === best ? "top" : ""}">${v ?? "–"}</td>`).join("")}<td class="all">${fmt(f.all[k])}</td></tr>`;
    }).join("")}</tbody></table>`;
}

function segmentBars(f) {
  return f.groups.map((g) => {
    const top = g.segments.slice(0, 4), rest = 1 - top.reduce((a, s) => a + s.share, 0);
    return `<div class="clu-seg-name">${sw(g.key)}${esc(g.name)}</div><div class="clu-seg">
      ${top.map((s, i) => `<div style="width:${(s.share * 100).toFixed(1)}%;background:${SEGMENT_SHADES[i]};${i >= 3 ? "color:#18181b" : ""}" title="${esc(s.name)}: ${pct(s.share, 0)}">${s.share >= 0.1 ? `${esc(s.name)} ${pct(s.share, 0)}` : ""}</div>`).join("")}
      ${rest > 0.005 ? `<div style="width:${(rest * 100).toFixed(1)}%;background:var(--panel-2)" title="Other segments: ${pct(rest, 0)}"></div>` : ""}</div>`;
  }).join("");
}

function seasonChart(f) {
  return `<div class="clu-months">${f.by_month.map((mo) => `<div><div class="clu-mcol" title="${mo.month}: ${int(mo.bookings)} bookings">
      ${mo.bookings ? f.groups.map((g, i) => `<div class="clu-${g.key}" style="height:${(mo.share[i] * 100).toFixed(1)}%" title="${esc(g.name)}: ${pct(mo.share[i], 0)} of ${mo.month}"></div>`).join("") : ""}
    </div><div class="clu-mlab">${mo.month}</div></div>`).join("")}</div>`;
}

function afterwards(f) {
  const a = f.afterwards || {};
  if (!a.canceled_pct && !a.adr_mean) return "";
  const block = (title, values, fmt, max) => values ? `<div class="clu-sub">${title}</div>${f.groups.map((g, i) => `<div class="clu-hbar"><span>${sw(g.key)}${esc(g.name)}</span>
      <div class="t"><div class="clu-${g.key}" style="width:${values[i] == null ? 0 : (100 * values[i] / max).toFixed(1)}%"></div></div><b>${values[i] == null ? "–" : fmt(values[i])}</b></div>`).join("")}` : "";
  const adrMax = Math.max(...(a.adr_mean || [1]).filter((v) => v != null));
  return `<div class="card"><h2>What happened afterwards</h2><div class="muted">From the file's IsCanceled and ADR · the models never use these</div>
    ${block("Canceled", a.canceled_pct, (v) => `${v.toFixed(1)}%`, 100)}
    ${block("Average price per night", a.adr_mean, (v) => `€${Math.round(v)}`, adrMax)}
    ${explain("The groups were found without these columns. Comparing them afterwards shows whether the groups mean something for the hotel.")}</div>`;
}

async function renderFile(m, box) {
  box.innerHTML = `<div class="placeholder"><div class="spinner"></div>Grouping every booking with ${esc(m.name)}…</div>`;
  let f;
  try {
    f = await getFile(m);
  } catch (e) {
    if (e.status === 404) dataset.clear();
    box.innerHTML = `<div class="warn">${svg(ICONS.alert, 16)}<div><b>Cannot group this file.</b> ${esc(e.message)}</div></div>`;
    return;
  }
  const byKey = Object.fromEntries(f.groups.map((g) => [g.key, g]));
  const name = (k) => (byKey[k] ? byKey[k].name : "");
  box.innerHTML = `<div class="result-head"><div><b>${esc(sessionStorage.getItem("dataset-name") || "")}</b> <span class="muted">· ${int(f.grouped)} bookings grouped in ${f.seconds} s</span></div>
      <a class="btn primary" href="${esc(f.download)}" download>${svg(ICONS.download, 15)}Download groups (CSV)</a></div>
    <div class="card"><h2>How your bookings split</h2><div class="muted">Share of the ${int(f.grouped)} grouped bookings</div>
      <div class="clu-stack">${f.groups.map((g) => `<div class="clu-${g.key}" style="width:${(g.share * 100).toFixed(2)}%" title="${esc(g.name)}: ${int(g.bookings)}">${g.share >= 0.06 ? pct(g.share, 0) : ""}</div>`).join("")}</div>
      <div>${f.groups.map((g) => `<span class="clu-chip">${sw(g.key)}${esc(g.name)} · ${int(g.bookings)}</span>`).join("")}</div></div>
    <div class="clu-groups">${f.groups.map((g) => `<div class="card clu-gcard"><span class="clu-chip">${sw(g.key)}${g.noise ? "No group" : `Group ${g.number}`}</span><h3>${esc(g.name)}</h3>
      ${g.profile ? `<div class="clu-big">${pct(g.share, 0)}<span>${int(g.bookings)} bookings</span></div>
        <div class="clu-line">Typically <b>${int(g.profile.lead_median)} days</b> ahead, <b>${int(g.profile.nights_median)} nights</b></div>
        <div class="clu-line">Mostly <b>${esc(mainSegments(g.segments))}</b></div>` : `<p class="muted">No bookings in this group.</p>`}</div>`).join("")}</div>
    <div class="grid two" style="margin-top:14px">
      <div class="card"><h2>What sets each group apart</h2><div class="muted">The group with the highest value in each row is in blue</div>${profileTable(f)}</div>
      <div class="card"><h2>Booking channel per group</h2><div class="muted">Market segment mix</div>${segmentBars(f)}</div></div>
    <div class="grid two" style="margin-top:14px">
      <div class="card"><h2>Season mix</h2><div class="muted">Share of each month's bookings in each group</div>${seasonChart(f)}
        ${explain("Each column is one arrival month (100% of its bookings), split by group.")}</div>
      ${afterwards(f)}</div>
    <div class="card" style="margin-top:14px"><h2>First ${f.preview.length} bookings</h2><div class="muted">The download adds the group${m.family === "mixture" ? " and its probabilities" : m.family === "hierarchy" ? " and the nearest bookings' vote" : ""} to every booking</div>
      <div class="table-wrap"><table class="nowrap"><thead><tr><th>Arrival</th><th class="num">Lead time</th><th class="num">Nights</th><th class="num">Adults</th><th>Segment</th><th class="num">Requests</th><th>Group</th></tr></thead>
      <tbody>${f.preview.map((r) => `<tr><td>${esc(r.Arrival)}</td><td class="num">${r.LeadTime}</td><td class="num">${r.Nights}</td><td class="num">${r.Adults}</td><td>${esc(r.Segment)}</td><td class="num">${r.Requests}</td><td>${sw(r.group)}<b>${esc(name(r.group))}</b></td></tr>`).join("")}</tbody></table></div></div>`;
}

async function paintKpis(m) {
  const box = document.getElementById("clu-kpis");
  try {
    const f = await getFile(m);
    const big = [...f.groups].sort((a, b) => b.bookings - a.bookings)[0];
    const left = f.dropped.unreadable + f.dropped.no_adult_or_nights;
    box.innerHTML = [
      kpi("Bookings in your file", int(f.rows), esc(sessionStorage.getItem("dataset-name") || "")),
      kpi("Grouped", int(f.grouped), left ? `${int(left)} not grouped: no adult, 0 nights or unreadable values` : "every booking", "accent"),
      kpi("Largest group", pct(big.share, 0), esc(big.name)),
      kpi(m.seen_label || "Seen in training", f.seen_in_training == null ? "–" : pct(f.seen_in_training, 0), "of the grouped bookings"),
    ].join("");
  } catch (e) {
    box.outerHTML = `<div class="warn" style="margin-bottom:14px">${svg(ICONS.alert, 16)}<div>${esc(e.message)}</div></div>`;
  }
}

/* ---------- single booking, live ---------- */
const ui = { timer: null, seq: 0, whatif: "LeadTime" };
let booking = JSON.parse(sessionStorage.getItem("clu-booking") || "null");

function stepperField(c, min, max, hint = "") {
  return `<div class="field"><label for="c-${c}">${LABELS[c]}${hint ? `<span class="hint">${hint}</span>` : ""}</label>
    <div class="stepper"><button type="button" data-step="${c}" data-d="-1" aria-label="Less">−</button>
    <input id="c-${c}" name="${c}" type="number" min="${min}" max="${max}" step="1" value="${esc(booking[c])}">
    <button type="button" data-step="${c}" data-d="1" aria-label="More">+</button></div></div>`;
}
function selectField(c, spec, total, show = (v) => v) {
  return `<div class="field"><label for="c-${c}">${LABELS[c]}</label><select id="c-${c}" name="${c}">
    ${spec.values.map((v, i) => `<option value="${esc(v)}"${String(booking[c]) === String(v) ? " selected" : ""}>${esc(show(v))}${spec.counts && total ? ` · ${pct(spec.counts[i] / total, spec.counts[i] / total < 0.01 ? 1 : 0)}` : ""}</option>`).join("")}</select></div>`;
}

async function renderSingle(m, box) {
  const sch = await api(`/api/schema/${TASK}`);
  const c = sch.columns;
  if (!booking) booking = Object.fromEntries(Object.entries(c).map(([k, s]) => [k, s.kind === "number" ? Math.round(s.default) : s.default]));
  const total = c.MarketSegment.counts.reduce((a, b) => a + b, 0);
  ui.whatif = ["density", "hierarchy"].includes(m.family) ? "Adults" : "LeadTime";  // what moves each model's groups
  box.innerHTML = `<div class="live">
    <form class="card" id="clu-form" autocomplete="off" style="margin:0" onsubmit="return false">
      <div class="form-group"><div class="group-title">Stay</div><div class="fields">
        ${selectField("ArrivalDateMonth", { values: c.ArrivalDateMonth.values }, 0)}
        ${stepperField("StaysInWeekNights", 0, 30, "Mon–Fri")}${stepperField("StaysInWeekendNights", 0, 15, "Sat–Sun")}
        <div class="field wide"><label for="c-LeadTime">Lead time<span class="hint" id="clu-lead"></span></label>
          <input id="c-LeadTime-range" type="range" min="0" max="400" step="1" value="${esc(Math.min(400, booking.LeadTime))}" aria-label="Lead time in days">
          <input id="c-LeadTime" name="LeadTime" type="number" min="0" max="800" step="1" value="${esc(booking.LeadTime)}"></div></div></div>
      <div class="form-group"><div class="group-title">Guests</div><div class="fields">
        ${stepperField("Adults", 0, 10)}${stepperField("Children", 0, 10)}${stepperField("Babies", 0, 10)}
        ${selectField("IsRepeatedGuest", { values: ["0", "1"] }, 0, (v) => (v === "1" ? "Yes" : "No"))}
        ${stepperField("PreviousCancellations", 0, 30)}</div></div>
      <div class="form-group" style="margin-bottom:0"><div class="group-title">Booking</div><div class="fields">
        ${selectField("MarketSegment", c.MarketSegment, total)}${selectField("CustomerType", c.CustomerType, total)}
        ${selectField("Meal", c.Meal, total)}${selectField("ReservedRoomType", c.ReservedRoomType, total)}
        ${stepperField("TotalOfSpecialRequests", 0, 5)}</div></div>
    </form>
    <div class="card result" style="margin:0">
      <div style="display:flex;justify-content:space-between;align-items:center"><div class="muted">This booking belongs to · ${esc(m.name)}</div>
        <div class="live-dot" id="clu-dot"><i></i><span>Live</span></div></div>
      <div id="clu-result"><div class="muted" style="margin-top:12px">Change any field; the group updates as you type.</div></div>
    </div></div>
  <div class="grid two" style="margin-top:12px">
    <div class="card" id="clu-whatif"><div class="card-head"><div><h2>What if one thing changes</h2><div class="muted" id="clu-whatif-sub"></div></div>
      <div class="whatif-controls" role="group" aria-label="Input to vary">
        <button type="button" data-f="LeadTime">Lead time</button><button type="button" data-f="TotalOfSpecialRequests">Special requests</button><button type="button" data-f="StaysInWeekNights">Week nights</button><button type="button" data-f="Adults">Adults</button></div></div>
      <div id="clu-strip"></div>${explain("Same booking, only this input changes. The bar shows which group the booking would fall in at each value; the blue line is your booking.")}</div>
    <div class="card" id="clu-compare"><h2>Your booking against its group</h2><div class="muted" id="clu-typical">Typical = the group's training bookings</div><div id="clu-compare-body"></div></div></div>`;

  const form = document.getElementById("clu-form"), range = document.getElementById("c-LeadTime-range"), lead = document.getElementById("c-LeadTime");
  const read = () => {
    for (const [k, v] of new FormData(form).entries()) {
      if (["ArrivalDateMonth", "MarketSegment", "CustomerType", "Meal", "ReservedRoomType"].includes(k)) booking[k] = v;
      else if (v !== "" && Number.isFinite(Number(v))) booking[k] = Math.max(0, Math.round(Number(v)));
    }
    sessionStorage.setItem("clu-booking", JSON.stringify(booking));
    document.getElementById("clu-lead").textContent = `${booking.LeadTime} days before arrival`;
    schedule(m);
  };
  form.addEventListener("input", (e) => {
    if (e.target === range) lead.value = range.value;
    if (e.target === lead) range.value = Math.min(400, Number(lead.value) || 0);
    read();
  });
  form.addEventListener("click", (e) => {
    const b = e.target.closest("[data-step]");
    if (!b) return;
    const inp = document.getElementById(`c-${b.dataset.step}`);
    inp.value = Math.max(Number(inp.min), Math.min(Number(inp.max), (Number(inp.value) || 0) + Number(b.dataset.d)));
    read();
  });
  document.querySelector("#clu-whatif .whatif-controls").addEventListener("click", (e) => {
    const b = e.target.closest("[data-f]");
    if (b) { ui.whatif = b.dataset.f; schedule(m, 0); }
  });
  document.getElementById("clu-lead").textContent = `${booking.LeadTime} days before arrival`;
  schedule(m, 0);
}

function schedule(m, wait = 70) {
  clearTimeout(ui.timer);
  ui.timer = setTimeout(() => live(m), wait);
}

async function live(m) {
  const seq = ++ui.seq, dot = document.getElementById("clu-dot");
  if (!dot) return;
  dot.classList.add("busy");
  const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  try {
    const [r, w] = await Promise.all([post(`/api/${TASK}/${m.id}/predict`, { booking }),
      post(`/api/${TASK}/${m.id}/whatif`, { booking, feature: ui.whatif }).catch(() => null)]);
    if (seq !== ui.seq || !document.getElementById("clu-result")) return;  // a newer change is already on its way
    paintResult(m, r);
    if (w) paintStrip(m, w);
    dot.classList.remove("busy");
    dot.querySelector("span").textContent = `Live · ${Math.round(r.ms)} ms`;
  } catch (e) {
    if (seq !== ui.seq) return;
    dot.classList.remove("busy");
    document.getElementById("clu-result").innerHTML = `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>${esc(e.message)}</div></div>`;
  }
}

function paintResult(m, r) {
  const out = document.getElementById("clu-result"), cmp = document.getElementById("clu-compare-body");
  if (!r.grouped) {
    out.innerHTML = `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>${esc(r.message)}</div></div>`;
    cmp.innerHTML = "";
    return;
  }
  const how = r.probabilities
    ? `<div class="clu-sub">${esc(m.live_label || "Probability of each group")}</div>${r.probabilities.map((p) => `<div class="clu-prob${p.key === r.key ? " me" : ""}"><span>${sw(p.key)}${esc(p.name)}</span>
        <div class="t"><div style="width:${(p.p * 100).toFixed(1)}%"></div></div><b>${(p.p * 100).toFixed(p.p >= 0.995 || p.p < 0.005 ? 1 : 0)}%</b></div>`).join("")}`
    : r.radius != null
    ? `<div class="clu-sub">${esc(m.live_label)} · joins within ${r.radius}</div>${r.distances.map((d) => `<div class="clu-prob${d.key === r.key ? " me" : ""}"><span>${sw(d.key)}${esc(d.name)}</span>
        <div class="t"><div style="width:${Math.min(100, (100 * d.d) / (2 * r.radius)).toFixed(1)}%"></div><i class="clu-eps" title="eps = ${r.radius}"></i></div><b>${dec(d.d, 2)}</b></div>`).join("")}`
    : `<div class="clu-facts" style="margin-top:14px"><span>Next closest group</span><b>${esc(r.next.name)}</b></div>`;
  const others = (r.others || []).map((o) => `<span class="clu-other">${esc(o.name)}: ${sw(o.key)}<b>${esc(o.group)}</b></span>`).join("");
  const text = m.how || (r.probabilities ? "The mixture gives every booking a probability for each group; the group is the most likely one." : "K-Means puts the booking in the group whose centre is nearest, after turning the 14 inputs into 32 numbers.");
  out.innerHTML = `<div class="clu-name">${esc(r.name)}</div>
    <div class="muted">${esc(m.name)} · ${r.key === "noise" ? "no group" : `group ${r.number} of ${realGroups(m).length}`}</div>${how}
    ${others ? `<div class="clu-sub">Other models</div><div class="clu-others">${others}</div>` : ""}
    ${explain(text)}`;
  const t = r.typical, b = r.booking;
  if (m.fitted_label) document.getElementById("clu-typical").textContent = "Typical = the group's bookings the model was run on";
  cmp.innerHTML = `<table class="clu-cmp"><thead><tr><th></th><th>Your booking</th><th>Typical in group</th></tr></thead><tbody>
    <tr><td>Booked ahead</td><td><b>${int(b.lead)} days</b></td><td>${int(t.lead_median)} days</td></tr>
    <tr><td>Nights</td><td><b>${b.nights}</b></td><td>${int(t.nights_median)}</td></tr>
    <tr><td>Adults</td><td><b>${b.adults}</b></td><td>${dec(t.adults_mean, 1)}</td></tr>
    <tr><td>Kids</td><td><b>${b.kids ? "Yes" : "No"}</b></td><td>${Math.round(t.kids_pct)}% have kids</td></tr>
    <tr><td>Special requests</td><td><b>${b.requests}</b></td><td>${Math.round(t.requests_pct)}% have any</td></tr>
    <tr><td>Segment</td><td><b>${esc(b.segment)}</b></td><td>${esc(t.top_segment)}</td></tr></tbody></table>`;
}

function paintStrip(m, w) {
  document.querySelectorAll("#clu-whatif [data-f]").forEach((b) => b.classList.toggle("on", b.dataset.f === w.feature));
  document.getElementById("clu-whatif-sub").textContent = `Same booking, ${w.label.toLowerCase()} ${w.x[0]} → ${w.x[w.x.length - 1]}`;
  const names = Object.fromEntries(m.groups.map((g) => [g.key, g.name]));
  const runs = [];
  w.groups.forEach((k, i) => (runs.length && runs[runs.length - 1].k === k ? runs[runs.length - 1].n++ : runs.push({ k, n: 1, from: w.x[i] })));
  const n = w.x.length, cur = Number(booking[w.feature]);
  const pos = Math.max(0, Math.min(1, (cur - w.x[0] + 0.5 * (w.x[1] - w.x[0])) / (w.x[n - 1] - w.x[0] + (w.x[1] - w.x[0]))));
  const ticks = w.feature === "LeadTime" ? [0, 100, 200, 300, 400] : w.x;
  document.getElementById("clu-strip").innerHTML = `<div class="clu-strip">
      ${runs.map((r) => `<div class="${r.k ? `clu-${r.k}` : "clu-none"}" style="width:${(100 * r.n / n).toFixed(2)}%" title="${r.k ? esc(names[r.k]) : "Not grouped (no adult or 0 nights)"} from ${r.from}">${r.n / n >= 0.3 ? esc(r.k ? names[r.k] : "Not grouped") : ""}</div>`).join("")}
      <div class="clu-marker" style="left:calc(${(pos * 100).toFixed(2)}% - 1.5px)"></div></div>
    <div class="clu-ticks${w.feature === "LeadTime" ? "" : " even"}" style="--n:${ticks.length}">${ticks.map((t) => `<span>${t}</span>`).join("")}</div>
    <div style="margin-top:8px">${[...new Set(w.groups)].map((k) => `<span class="clu-chip">${k ? sw(k) + esc(names[k]) : '<i class="clu-sw clu-none"></i>Not grouped'}</span>`).join("")}</div>`;
}

/* ---------- report card and page ---------- */
const PARAMS = { n_clusters: "Groups", n_components: "Groups", n_init: "Starts (best kept)", init: "Start method",
  covariance_type: "Covariance type", reg_covar: "Regularisation", random_state: "Random seed",
  eps: "Radius (eps)", min_samples: "Bookings to form a crowd", linkage: "Linkage", new_bookings: "New bookings" };

function reportCard(m) {
  const t = m.test, b = m.baseline || {};
  const gain = b.Silhouette != null ? t.Silhouette - b.Silhouette : null;
  return `<div class="card" style="margin:14px 0"><div class="card-head"><div><h2>From the report</h2>
      <div class="muted">${int(m.test_rows)} test bookings ${m.fitted_label ? "(the algorithm was run on them, as in his results)" : "the model never saw"} · fixed, does not change with your file</div></div></div>
    <div class="grid kpis" style="margin:0;box-shadow:none">
      ${kpi("Test silhouette", dec(t.Silhouette), "−1 to 1, higher = better separated")}
      ${kpi("Davies–Bouldin", dec(t.DaviesBouldin, 2), "lower = better separated")}
      ${gain == null ? "" : kpi("Tuned vs default", `${gain >= 0 ? "+" : "−"}${dec(Math.abs(gain))}`, `silhouette · ${esc(b.label || "default")} ${dec(b.Silhouette)}`, gain >= 0 ? "good" : "bad")}
      ${t.NoisePct != null ? kpi("Fits no group", `${dec(t.NoisePct, 1)}%`, "noise, left out of the scores") : ""}
      ${kpi(m.fitted_label || "Training bookings", int(m.training_rows), m.fitted_note || `fitted in ${m.training_time_s} s`)}
      ${kpi("Inputs", `14 → ${m.inputs_transformed}`, "fields → numbers after encoding")}
    </div>
    ${explain("<b>Silhouette</b> compares each booking's distance to its own group with the nearest other group. <b>Davies–Bouldin</b> compares how spread out the groups are with how far apart they are. Both were measured on test bookings kept aside from training.", "What these numbers mean")}</div>
  <div class="grid two">
    <div class="card"><h2>Settings</h2><table><tbody>${Object.entries(m.params).map(([k, v]) => `<tr><td>${esc(PARAMS[k] || k)}</td><td class="num code">${esc(v)}</td></tr>`).join("")}</tbody></table></div>
    <div class="card"><h2>How it was chosen</h2><p class="sub" style="margin-bottom:14px">${esc(m.selection)}</p>
      <div class="note">${svg(ICONS.check, 16)}<div>Same group as ${esc(m.verified.source || "Mohamed's code (general clustering)")} for ${pct(m.verified.same_share, m.verified.same_share < 1 ? 1 : 0)} of the test bookings.</div></div>
      ${m.how ? `<div class="note" style="margin-top:8px">${svg(ICONS.alert, 16)}<div><b>New bookings.</b> ${esc(m.how)}</div></div>` : ""}
      <table style="margin-top:12px"><tbody><tr><td>Saved file</td><td class="num code">${esc(m.file)}</td></tr>
        <tr><td>One booking takes</td><td class="num">${m.single_prediction_ms} ms</td></tr><tr><td>Exported</td><td class="num">${esc(m.exported_at)}</td></tr></tbody></table></div></div>`;
}

export async function pageClusteringModel(id) {
  loading(4);
  const m = await api(`/api/models/${TASK}/${encodeURIComponent(id)}`);
  const top = `<div class="page-head"><div style="display:flex;gap:16px;align-items:center"><div class="model-icon" style="margin:0">${modelIcon(m)}</div>
    <div><div class="eyebrow"><a href="#/${TASK}">Clustering</a> / ${esc(m.name)}</div>
      <div style="display:flex;gap:10px;align-items:center"><h1>${esc(m.name)}</h1><span class="pill">${esc(m.variant)}</span></div>
      <p class="sub">${esc(m.summary || "")}</p></div></div></div>`;
  if (!dataset.id()) {
    view.innerHTML = `<div class="page">${top}${uploadFirst("Upload a CSV of bookings on the Data page. This model's groups, live grouping and scores then appear here.")}</div>`;
    return;
  }
  view.innerHTML = `<div class="page">${top}
    <div class="grid kpis" id="clu-kpis">${'<div class="skeleton"></div>'.repeat(4)}</div>
    <div class="card" style="margin-bottom:14px"><div class="tabs" role="tablist"><button class="tab active" data-tab="file">Uploaded file</button><button class="tab" data-tab="single">Single booking</button></div>
      <div id="clu-tab"></div></div>
    ${reportCard(m)}</div>`;
  const tabs = view.querySelectorAll(".tab");
  const show = (name) => {
    tabs.forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    const box = document.getElementById("clu-tab");
    if (name === "file") return renderFile(m, box);
    return renderSingle(m, box).catch((e) => (box.innerHTML = `<div class="error">${esc(e.message)}</div>`));
  };
  tabs.forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
  show("file");
  paintKpis(m);
}
