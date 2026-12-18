/* Comparison page: rules, untuned and tuned models on the same test bookings. */
import { ICONS, api, dataset, dec, esc, eur, explain, head, int, kpi, loading, niceScale, pct, svg, uploadFirst, view } from "../core.js";

/* ---------- comparison page ---------- */
export function multiLine({ labels, series, height = 230 }) {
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

export async function pageComparison() {
  if (!dataset.id()) {
    view.innerHTML = `<div class="page">${head("Models", "Comparison", "Rules, untuned and tuned models side by side.")}
      ${uploadFirst("Upload a CSV of bookings on the Data page. The comparison of every model then appears here.")}</div>`;
    return;
  }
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
    ${(c.other || []).length ? `<div class="card" style="margin-top:12px"><div class="card-head"><div><h2>Random-split models · not ranked</h2>
        <div class="muted">Scored on their own random 20% split (${int(c.other[0].test_rows)} bookings), not on the test bookings above</div></div></div>
      <div class="warn" style="margin-bottom:12px">${svg(ICONS.alert, 16)}<div>Their training data includes arrivals of May–Aug 2017, so these scores cannot be compared with the table above.</div></div>
      <div class="table-wrap"><table>
      <thead><tr><th>Model</th><th>Kind</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">R²</th><th class="num">Bias</th></tr></thead>
      <tbody>${c.other.map((r) => `<tr><td>${esc(r.name)}</td><td class="muted">${r.variant.toLowerCase()} · random split</td>
        <td class="num"><b>${eur(r.MAE)}</b></td><td class="num">${eur(r.RMSE)}</td><td class="num">${dec(r.R2)}</td><td class="num">${r.Bias >= 0 ? "+" : "−"}${eur(Math.abs(r.Bias))}</td></tr>`).join("")}</tbody></table></div>
      ${explain(`A random split mixes all years, so the model is tested on weeks it also trained on. To compare fairly, open the model and upload H2.csv: its "never seen" score is shown separately from the bookings it learned.`, "Why not ranked")}</div>` : ""}
  </div>`;
}
