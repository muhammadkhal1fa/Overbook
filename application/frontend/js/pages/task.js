/* A task page (regression, classification): one card per saved model. */
import { ICONS, api, dataset, dec, empty, esc, eur, head, loading, modelIcon, pct, svg, view } from "../core.js";

export function modelCard(task, m) {
  const t = m.test || {}, clf = task === "classification";
  const stats = clf
    ? `<div><span>H2 test ROC-AUC</span><b>${dec(t.roc_auc)}</b></div>
       <div><span>H2 test F1</span><b>${dec(t.f1)}</b></div>
       <div><span>H2 test Brier</span><b>${dec(t.brier)}</b></div>`
    : `<div><span>H2 test MAE</span><b>${eur(t.MAE)}</b></div>
       <div><span>H2 test RMSE</span><b>${eur(t.RMSE)}</b></div>
       <div><span>H2 test R²</span><b>${dec(t.R2)}</b></div>`;
  const foot = clf
    ? `Flag threshold ${pct(m.threshold, 1)}`
    : `Validation MAE ${eur(m.validation && m.validation.MAE)}`;
  return `<a class="model-card" href="#/${task}/${encodeURIComponent(m.id)}">
    <div class="model-icon">${modelIcon(m)}</div>
    <div style="display:flex;align-items:center;gap:8px"><span class="model-name">${esc(m.name)}</span><span class="pill accent">${esc(m.variant)}</span></div>
    <div class="model-sum">${esc(m.summary || "")}</div>
    ${dataset.id() ? `<div class="model-stats">${stats}</div>` : ""}
    <div class="model-foot"><span class="muted">${dataset.id() ? foot : "Scores appear after you upload a file"}</span>
      <span class="model-open">Open ${svg(ICONS.arrow, 14)}</span></div>
  </a>`;
}

export async function pageTask(task) {
  const meta = {
    regression: ["Task A", "Regression", "Predict the average daily rate (ADR) of a booking. Choose a model."],
    classification: ["Task B", "Classification", "Predict whether a booking will be canceled (IsCanceled)."],
  }[task];
  loading(2);
  const d = await api(`/api/models/${task}`);
  let body;
  if (!d.models.length) {
    body = task === "classification"
      ? empty("classification", "No classification models yet", "Cancellation models appear here as soon as they are exported and registered in <span class=\"code\">models/classification/registry.json</span>.")
      : empty(task, "No saved models yet", `${esc(d.message || "")}`);
  } else {
    body = `<div class="grid models">${d.models.map((m) => modelCard(task, m)).join("")}</div>
      ${dataset.id() ? `<p class="muted" style="margin-top:14px">Scores from the report, on the City Hotel (H2) test set. Your file's scores are on each model's page.${task === "classification"
        ? " Higher ROC-AUC and F1 are better; lower Brier is better."
        : " Lower MAE and RMSE are better; higher R² is better."}</p>` : ""}`;
  }
  view.innerHTML = `<div class="page">${head(meta[0], meta[1], meta[2])}${body}</div>`;
}
