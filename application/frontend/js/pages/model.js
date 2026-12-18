/* A model page: scores, predictions for the uploaded file, the live single-booking form, the model's
   explanation (tree path, votes, price staircase), the what-if curve and its tuning results. */
import { ICONS, api, barChart, dataset, uploadFirst, dec, esc, eur, explain, head, int, kpi, loading, modelIcon, pct, scatterChart, svg, toggle, view } from "../core.js";

export const PARAM_LABELS = {
  max_depth: "Maximum tree depth", max_features: "Columns tried per split", max_samples: "Rows per tree",
  min_samples_leaf: "Minimum bookings per leaf", n_estimators: "Number of trees", random_state: "Random seed",
  target: "Target", combined_feature: "Combined feature (tuning option)", penalty: "Penalty", alpha_used: "Ridge α used",
};
export const paramValue = (v) => (v === null ? "no limit" : esc(v));
export const PARAM_HELP = {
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

/* Models scored on a random split (registry "evaluation.split"): their scores are labelled, never compared. */
export const isRandomSplit = (m) => (m.evaluation || {}).split === "random";
const fairWord = (m) => (isRandomSplit(m) ? "never seen" : "fair test");

export const predCache = {};
const predPending = {};
/* Predictions for the uploaded file, fetched once and shared by the top cards and the "Uploaded file" tab. */
export function getPredictions(task, m) {
  const key = `${dataset.id()}/${task}/${m.id}`;
  if (predCache[key]) return Promise.resolve(predCache[key]);
  predPending[key] ||= api(`/api/datasets/${dataset.id()}/predict/${task}/${m.id}`, { method: "POST" })
    .then((r) => (predCache[key] = r)).finally(() => delete predPending[key]);
  return predPending[key];
}
export const COLUMN_LABELS = { ReservedRoomType: "Room", MarketSegment: "Segment", LeadTime: "Lead time",
  StaysInWeekNights: "Week nights", StaysInWeekendNights: "Weekend nights" };

export async function renderUploadTab(task, m, box) {
  const id = dataset.id(), name = sessionStorage.getItem("dataset-name");
  if (!id) {
    box.innerHTML = `<div class="placeholder">No file uploaded yet.<br><a class="btn primary" style="margin-top:14px" href="#/overview">${svg(ICONS.upload, 15)}Upload a CSV on the Data page</a></div>`;
    return;
  }
  const key = `${id}/${task}/${m.id}`;
  if (!predCache[key]) {
    box.innerHTML = `<div class="placeholder"><div class="spinner"></div>Predicting every booking in <b>${esc(name)}</b> with ${esc(m.name)}…</div>`;
    try {
      await getPredictions(task, m);
    } catch (e) {
      if (e.status === 404) dataset.clear();
      box.innerHTML = `<div class="warn">${svg(ICONS.alert, 16)}<div><b>Cannot predict this file.</b> ${esc(e.message)}
        ${e.status === 404 ? ' <a href="#/overview">Upload again</a>' : ""}</div></div>`;
      return;
    }
  }
  const p = predCache[key], s = p.stats;
  const after = (p.scores || []).find((x) => x.key === "unseen");
  const train = (p.scores || []).find((x) => x.key === "seen" && x.rows > 0);
  const unknown = Object.entries(p.unknown || {});

  let scoreBlock = "";
  if (p.scores) {
    const overlap = train
      ? `<div class="warn" style="margin-bottom:12px">${svg(ICONS.alert, 16)}<div>${pct(p.seen_in_training, 0)} of these bookings were in the training data, so their scores are optimistic.${after ? ` ${isRandomSplit(m) ? "Never seen" : "Fair test (never seen)"}: <b>MAE ${eur(after.MAE)}</b>.` : ""}</div></div>`
      : p.seen_in_training === 0 ? `<div class="note" style="margin-bottom:12px">${svg(ICONS.check, 16)}<div>None of these bookings were used in training, so every score here is a fair test.</div></div>` : "";
    const match = after && Math.abs(after.MAE - m.test.MAE) < 0.005 && after.rows === 15081
      ? `<div class="note" style="margin-top:12px">${svg(ICONS.check, 16)}<div>Matches the report's test MAE (${int(after.rows)} test bookings).</div></div>` : "";
    scoreBlock = `<div class="card" style="margin-top:14px"><div class="card-head"><div><h2>Accuracy against the file's real ADR</h2>
        <div class="muted">Bookings with a real room price only (the report's cleaning rules), ${int(p.excluded)} left out</div></div></div>
      ${overlap}
      <div class="table-wrap"><table><thead><tr><th>Bookings</th><th class="num">Count</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">R²</th><th class="num">Bias</th></tr></thead>
      <tbody>${p.scores.map((x) => `<tr class="${x.key === "unseen" ? "highlight" : ""}"><td>${esc(x.group)}${x.key === "unseen" && !isRandomSplit(m) ? ' <span class="pill accent">fair test</span>' : ""}</td>
        <td class="num">${int(x.rows)}</td><td class="num"><b>${eur(x.MAE)}</b></td><td class="num">${eur(x.RMSE)}</td><td class="num">${dec(x.R2)}</td>
        <td class="num">${x.Bias >= 0 ? "+" : "−"}${eur(Math.abs(x.Bias))}</td></tr>`).join("")}</tbody></table></div>
      ${match}
      ${explain(`<b>Fair test</b> = bookings the model never saw in training (matched booking by booking). <b>MAE</b> average miss per night · <b>RMSE</b> big misses count more · <b>R²</b> share of price differences explained (1 = perfect) · <b>Bias</b> average of predicted − real (negative = too low).`)}</div>`;
  }

  const charts = [];
  if (p.scatter) {
    charts.push(`<div class="card"><div class="card-head"><div><h2>Predicted against actual</h2><div class="muted">${int(p.scatter.actual.length)} bookings sampled · dashed line = perfect prediction</div>
      ${p.scatter.after ? `<div class="legend" style="margin-top:8px"><span><i style="background:var(--bar);opacity:.5"></i>Seen in training</span><span><i style="background:var(--warm)"></i>Never seen${isRandomSplit(m) ? "" : " (fair test)"}</span></div>` : ""}</div></div>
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
export const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
export const single = JSON.parse(sessionStorage.getItem("booking") || "null") || {
  date: "2017-07-14", StaysInWeekNights: 2, StaysInWeekendNights: 1, LeadTime: 60, Adults: 2, Children: 0,
  ReservedRoomType: "A", Meal: "BB", MarketSegment: "Online TA", DistributionChannel: "TA/TO", Agent: "9", PreviousBookingsNotCanceled: 0,
};
// inputs used only by the random-split models (Decision Tree, XGBoost); older saved bookings lack them
Object.entries({ Country: "PRT", DepositType: "No Deposit", CustomerType: "Transient", IsRepeatedGuest: 0 })
  .forEach(([k, v]) => { if (!(k in single)) single[k] = v; });
const CATEGORY_FIELDS = ["ReservedRoomType", "Meal", "MarketSegment", "DistributionChannel", "Agent", "Country", "DepositType", "CustomerType"];
export const view_ = { tree: 0, seq: 0, timer: null, shown: null, whatif: "LeadTime" };

export function isoWeek(y, m, d) {
  const t = new Date(Date.UTC(y, m, d)), day = t.getUTCDay() || 7;
  t.setUTCDate(t.getUTCDate() + 4 - day);
  return Math.ceil(((t - Date.UTC(t.getUTCFullYear(), 0, 1)) / 864e5 + 1) / 7);
}
export function bookingForModel() {
  const [y, m, d] = single.date.split("-").map(Number);
  const { date, ...rest } = single;
  return { ...rest, ArrivalDateYear: y, ArrivalDateMonth: MONTHS[m - 1], ArrivalDateWeekNumber: isoWeek(y, m - 1, d), ArrivalDateDayOfMonth: d };
}

export const stepper = (name, label, min, max, hint = "") => `<div class="field"><label for="f-${name}">${label}${hint ? `<span class="hint">${hint}</span>` : ""}</label>
  <div class="stepper"><button type="button" data-step="${name}" data-d="-1" aria-label="Less">−</button>
  <input id="f-${name}" name="${name}" type="number" min="${min}" max="${max}" step="1" value="${esc(single[name])}">
  <button type="button" data-step="${name}" data-d="1" aria-label="More">+</button></div></div>`;

export function choice(name, label, spec, total) {
  const opts = spec.values.map((v, i) => {
    const share = spec.counts ? ` · ${pct(spec.counts[i] / total, spec.counts[i] / total < 0.01 ? 1 : 0)}` : "";
    return `<option value="${esc(v)}"${String(single[name]) === String(v) ? " selected" : ""}>${esc(v)}${share}</option>`;
  }).join("");
  return `<div class="field"><label for="f-${name}">${label}</label><select id="f-${name}" name="${name}">${opts}</select></div>`;
}

export async function renderSingleTab(task, m, box) {
  const [sch, list] = await Promise.all([api(`/api/schema/${task}?model=${encodeURIComponent(m.id)}`), api(`/api/models/${task}`)]);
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
        ${c.PreviousBookingsNotCanceled ? stepper("PreviousBookingsNotCanceled", "Earlier stays kept", 0, 80, "loyalty") : ""}
        ${c.IsRepeatedGuest ? stepper("IsRepeatedGuest", "Repeated guest", 0, 1, "0 no · 1 yes") : ""}
        ${c.Country ? choice("Country", "Country", c.Country, total) : ""}
      </div></div>
      <div class="form-group" style="margin-bottom:0"><div class="group-title">Booking</div><div class="fields">
        ${choice("ReservedRoomType", "Room type", c.ReservedRoomType, total)}
        ${choice("Meal", "Meal plan", c.Meal, total)}
        ${choice("MarketSegment", "Market segment", c.MarketSegment, total)}
        ${choice("DistributionChannel", "Channel", c.DistributionChannel, total)}
        <div class="field"><label for="f-Agent">Agent ID<span class="hint">or “none”</span></label>
          <input id="f-Agent" name="Agent" list="agent-list" value="${esc(single.Agent)}"><datalist id="agent-list">${agents}</datalist></div>
        ${c.DepositType ? choice("DepositType", "Deposit", c.DepositType, total) : ""}
        ${c.CustomerType ? choice("CustomerType", "Customer type", c.CustomerType, total) : ""}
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
      else if (CATEGORY_FIELDS.includes(k)) single[k] = String(v).trim() || "none";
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

export function schedule(task, m, other, wait = 70) {
  clearTimeout(view_.timer);
  view_.timer = setTimeout(() => livePredict(task, m, other), wait);
}

export async function livePredict(task, m, other) {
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

export function tween(el, to) {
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

export function paintResult(m, other, r, o) {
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
    <div><span>Typical error of this model</span><b>± ${eur(m.test.MAE)} <span class="muted" style="font-weight:400">${isRandomSplit(m) ? "random-split MAE" : "test MAE"}</span></b></div>`;
  const unknown = Object.entries(r.unknown || {});
  document.getElementById("result-note").innerHTML = (nights === 0 ? `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>A stay of 0 nights has no room price; the training data left such bookings out.</div></div>` : "") +
    (unknown.length ? `<div class="warn" style="margin-top:12px">${svg(ICONS.alert, 16)}<div>Never seen in training: ${unknown.map(([k, v]) => `${esc(k)} ${v.map(esc).join(", ")}`).join("; ")}. The model treats it as “none of the known values”.</div></div>` : "");
}

/* ----- explanation: forest ----- */
export function paintWhy(task, m, other, ex) {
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

export function treeLayout(ex) {
  const W = 960, top = 34, gap = 74;
  const pos = (d, s) => [W * (s + 0.5) / Math.pow(2, d), top + d * gap];
  return { W, top, gap, pos };
}

export function treeSvg(ex) {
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

export function updateTree(box, ex) {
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

export function paintVotes(box, ex) {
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
export function paintWhatIf(task, m, other, w, price) {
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
export function staircase(ex) {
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
export const CONTRIB_ORDER = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "LeadTime", "StaysInWeekNights",
  "StaysInWeekendNights", "Adults", "Children", "PreviousBookingsNotCanceled", "ReservedRoomType", "Meal", "MarketSegment",
  "DistributionChannel", "Agent"];
export const CONTRIB_SCALE = 0.4; // a bar reaching the edge = ×1.49 or ×0.67; fixed, so bars keep the same scale between changes

/** Linear model: one fixed row per input, updated in place so bars slide and the row you changed lights up. */
export function paintContributions(box, ex) {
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

export async function pageModel(task, id) {
  loading(6);
  const m = await api(`/api/models/${task}/${encodeURIComponent(id)}`);
  const t = m.test, u = m.untuned_test || {}, v = m.validation || {};
  const delta = u.MAE != null ? t.MAE - u.MAE : null; // > 0: the tuned model is worse than the untuned one on test
  const rs = isRandomSplit(m);
  const taskName = task[0].toUpperCase() + task.slice(1);
  if (!dataset.id()) {  // nothing about the model's results until the user has given it data
    view.innerHTML = `<div class="page">
      <div class="page-head"><div style="display:flex;gap:16px;align-items:center">
        <div class="model-icon" style="margin:0">${modelIcon(m)}</div>
        <div><div class="eyebrow"><a href="#/${task}">${taskName}</a> / ${esc(m.name)}</div>
          <div style="display:flex;gap:10px;align-items:center"><h1>${esc(m.name)}</h1><span class="pill">${esc(m.variant)}</span></div>
          <p class="sub">${esc(m.summary || "")}</p></div></div></div>
      ${uploadFirst("Upload a CSV of bookings on the Data page. This model's scores, live prediction and explanation then appear here.")}</div>`;
    return;
  }
  view.innerHTML = `<div class="page">
    <div class="page-head"><div style="display:flex;gap:16px;align-items:center">
      <div class="model-icon" style="margin:0">${modelIcon(m)}</div>
      <div><div class="eyebrow"><a href="#/${task}">${taskName}</a> / ${esc(m.name)}</div>
        <div style="display:flex;gap:10px;align-items:center"><h1>${esc(m.name)}</h1><span class="pill">${esc(m.variant)}</span>${rs ? `<span class="pill warm">${esc(m.evaluation.label)}</span>` : ""}</div>
        <p class="sub">${esc(m.summary || "")}</p></div></div></div>
    <div class="grid kpis" id="file-kpis">${'<div class="skeleton"></div>'.repeat(4)}</div>
    ${howItWorks(m)}
    <div class="card" style="margin-bottom:14px">
      <div class="tabs" role="tablist"><button class="tab active" data-tab="upload">Uploaded file</button><button class="tab" data-tab="single">Single booking</button></div>
      <div id="tab-body"></div>
    </div>
    ${rs ? randomSplitCard(m, delta) : `<div class="card" style="margin-bottom:14px"><div class="card-head"><div><h2>From the report</h2>
      <div class="muted">City Hotel (H2) test set, 15,081 bookings from May–Aug 2017 · fixed, does not change with your file</div></div></div>
    <div class="grid kpis" style="margin:0;box-shadow:none">
      ${kpi("Test MAE", eur(t.MAE), "average error per night")}
      ${kpi("Test RMSE", eur(t.RMSE), "punishes large errors")}
      ${kpi("Test R²", dec(t.R2), "share of price variation explained")}
      ${kpi("Validation MAE", eur(v.MAE), `mean of ${v.windows || "?"} time-based windows`)}
      ${kpi("Tuned vs untuned, test MAE", delta == null ? "–" : (delta > 0 ? "+" : "−") + eur(Math.abs(delta)),
            delta == null ? "" : `${delta > 0 ? "tuned is worse" : "tuned is better"} on test · untuned ${eur(u.MAE)}`,
            delta == null ? "" : delta > 0 ? "bad" : "good")}
      ${kpi("Training bookings", int(m.training_rows), `fitted in ${m.training_time_s} s`)}
    </div>
    ${explain(`<b>MAE</b> average miss per night on unseen test bookings (May–Aug 2017) · <b>RMSE</b> big misses count more · <b>R²</b> share of price differences explained · <b>Validation MAE</b> score used to choose the settings.${delta > 0 ? ` Tuning won on validation but is ${eur(delta)} worse on test.` : ""}`, "What these numbers mean")}</div>`}
    <div class="grid two">
      <div class="card"><h2>Settings</h2><div class="muted" style="margin-bottom:8px">Hover a name for its meaning</div>
        <table><tbody>${Object.entries(m.params || {}).map(([k, val]) =>
          `<tr><td><span class="has-tip" title="${PARAM_HELP[k] ? esc(PARAM_HELP[k](val)) : ""}">${esc(PARAM_LABELS[k] || k)}</span></td><td class="num code">${paramValue(val)}</td></tr>`).join("")}</tbody></table>
      </div>
      <div class="card"><h2>How it was chosen</h2><p class="sub" style="margin-bottom:14px">${esc(m.selection || "")}</p>
        ${rs ? `<div class="note">${svg(ICONS.info, 16)}<div>Re-saved for this app's scikit-learn version. Same prediction as the original file for
          ${pct(m.verified.same_share, 1)} of their test bookings (largest difference ${eur(m.verified.max_abs_difference)}).</div></div>`
        : `<div class="note">${svg(ICONS.check, 16)}<div>The saved model reproduces the test-set predictions in the report exactly
          (largest difference ${esc(Number(m.verified.max_abs_difference).toExponential(1))} €, over every test booking).</div></div>`}
        <table style="margin-top:12px"><tbody>
          <tr><td>Saved file</td><td class="num code">${esc(m.file)} · ${m.file_mb >= 0.1 ? `${m.file_mb} MB` : "under 0.1 MB"}</td></tr>
          <tr><td>One prediction takes</td><td class="num">${m.single_prediction_ms} ms</td></tr>
          ${m.trees ? `<tr><td>Tree size</td><td class="num">${int(m.trees.mean_nodes)} nodes on average, depth ${m.trees.max_depth}</td></tr>` : ""}
          <tr><td>Exported</td><td class="num">${esc(m.exported_at)}</td></tr>
        </tbody></table>
        
      </div>
    </div>
    ${rs ? "" : `<div class="card" id="tuning"><h2>Tuning results</h2><div class="muted">Loading…</div></div>`}
  </div>`;
  if (!rs) api(`/api/tuning/${task}/${encodeURIComponent(id)}`).then((t) => paintTuning(t)).catch((e) =>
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
  paintFileKpis(task, m);
}

/* The top cards: this model on the uploaded file (the report's fixed numbers are in their own card below). */
async function paintFileKpis(task, m) {
  const box = document.getElementById("file-kpis");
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
    fair ? kpi(`MAE · ${fairWord(m)}`, eur(fair.MAE), `${int(fair.rows)} bookings never seen in training`, "accent")
         : kpi("Mean predicted ADR", eur(p.stats.mean), p.scores ? "no never-seen bookings to score" : "the file has no ADR column, so no score", "accent"),
    fair ? kpi(`RMSE · ${fairWord(m)}`, eur(fair.RMSE), "big misses count more") : "",
    fair ? kpi(`R² · ${fairWord(m)}`, dec(fair.R2), "share of price differences explained") : "",
    kpi("Seen in training", seen == null ? "–" : pct(seen, 0), seen === 0 ? "a fully fair test" : "scored separately below"),
    fair ? kpi("Mean predicted ADR", eur(p.stats.mean), "per night") : "",
  ].join("");
}



/* ---------- "How this model works": a drawing and the steps, from the model's real settings ---------- */
export function howItWorks(m) {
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
export function paintTuning(t) {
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

/* ---------- the scores card of a random-split model (instead of "From the report") ---------- */
function randomSplitCard(m, delta) {
  const t = m.test, v = m.validation || {}, u = m.untuned_test || {};
  return `<div class="card" style="margin-bottom:14px"><div class="card-head"><div><h2>From the notebook</h2>
      <div class="muted">Random 20% test split, ${int(m.evaluation.test_rows)} bookings from all years · fixed, does not change with your file</div></div></div>
    <div class="warn" style="margin-bottom:12px">${svg(ICONS.alert, 16)}<div>${esc(m.evaluation.note)}</div></div>
    <div class="grid kpis" style="margin:0;box-shadow:none">
      ${kpi("Random-split MAE", eur(t.MAE), "average error per night")}
      ${kpi("Random-split RMSE", eur(t.RMSE), "punishes large errors")}
      ${kpi("Random-split R²", dec(t.R2), "share of price variation explained")}
      ${kpi(`${v.folds}-fold CV MAE`, eur(v.MAE), "score used to choose the settings")}
      ${kpi("Tuned vs untuned, MAE", delta == null ? "–" : (delta > 0 ? "+" : "−") + eur(Math.abs(delta)),
            delta == null ? "" : `${delta > 0 ? "tuned is worse" : "tuned is better"} · untuned ${eur(u.MAE)}`, delta == null ? "" : delta > 0 ? "bad" : "good")}
      ${kpi("Training bookings", int(m.training_rows), "random 80% of all years")}
    </div>
    ${explain(`A random split mixes all years, so the model trains on bookings from the same weeks it is tested on. A time-based test (as in the report) asks for prices of months the model has never seen, which is harder.`, "Why not comparable")}</div>`;
}
