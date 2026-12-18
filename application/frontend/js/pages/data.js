/* Data page: upload one CSV of bookings, check it, and show what is in it. */
import { ICONS, api, barChart, dataset, empty, esc, eur, explain, head, int, kpi, lineChart, loading, pct, svg, view } from "../core.js";

export function pickFile() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".csv,text/csv";
  input.addEventListener("change", () => input.files[0] && uploadFile(input.files[0]));
  input.click();
}

export async function uploadFile(file) {
  if (!/\.csv$/i.test(file.name)) {
    renderUpload(`“${esc(file.name)}” is not a CSV file. Choose a .csv file of bookings.`);
    return;
  }
  view.innerHTML = `<div class="page">${head("Dataset", "Data", "")}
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

export function renderUpload(error = "") {
  view.innerHTML = `<div class="page">
    ${head("Dataset", "Data", "Upload one CSV of bookings. Every task page then works with it.")}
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

export function renderAnalysis(d) {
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

  const clf = d.classification || { ready: false, message: "Classification is not available." };
  const readyNote = (ok, task, label, readyText) => ok
    ? `<div class="note">${svg(ICONS.check, 16)}<div><b>Ready for ${label}.</b> ${esc(readyText.message)}
        <a href="#/${task}">Choose a model ${svg(ICONS.arrow, 13)}</a></div></div>`
    : `<div class="warn">${svg(ICONS.alert, 16)}<div><b>Not ready for ${label}.</b> ${esc(readyText.message)}</div></div>`;
  const ready = readyNote(reg.ready, "regression", "ADR prediction", reg) + readyNote(clf.ready, "classification", "cancellation prediction", clf);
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

export async function pageOverview() {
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
