/* A task page (regression, classification): one card per saved model. */
import { ICONS, api, dataset, dec, empty, esc, eur, head, loading, modelIcon, pct, svg, view } from "../core.js";

/* Models scored on a random split (registry "evaluation.split") are labelled and never ranked against the others. */
export const randomSplit = (m) => (m.evaluation || {}).split === "random";
const variantTone = (v) => (v === "Tuned" ? " accent" : (v === "PCA" || v === "LDA" ? " warm" : ""));

export function modelCard(task, m) {
  const clf = task === "classification", rs = randomSplit(m);
  const hasTest = clf && Boolean(m.test && m.test.roc_auc != null && m.test_source === "locked_holdout");
  const t = (clf ? (hasTest ? m.test : m.cv) : m.test) || {};
  const where = rs ? "Random-split" : (clf && !hasTest ? "CV" : "H2 test");
  const stats = clf
    ? `<div><span>${where} ROC-AUC</span><b>${dec(t.roc_auc)}</b></div>
       <div><span>${where} F1</span><b>${dec(t.f1)}</b></div>
       <div><span>${where} Brier</span><b>${dec(t.brier)}</b></div>`
    : `<div><span>${where} MAE</span><b>${eur(t.MAE)}</b></div>
       <div><span>${where} RMSE</span><b>${eur(t.RMSE)}</b></div>
       <div><span>${where} R²</span><b>${dec(t.R2)}</b></div>`;
  const foot = clf
    ? `Flag threshold ${pct(m.threshold, 1)}`
    : (rs ? `${m.validation.folds}-fold CV MAE ${eur(m.validation.MAE)}` : `Validation MAE ${eur(m.validation && m.validation.MAE)}`);
  return `<a class="model-card" href="#/${task}/${encodeURIComponent(m.id)}">
    <div class="model-icon">${modelIcon(m)}</div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"><span class="model-name">${esc(m.name)}</span><span class="pill${variantTone(m.variant)}">${esc(m.variant)}</span>${clf && m.default ? `<span class="pill good">Champion</span>` : ""}${rs ? `<span class="pill warm" title="${esc(m.evaluation.note)}">not comparable</span>` : ""}</div>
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
    const main = d.models.filter((m) => !randomSplit(m)), other = d.models.filter(randomSplit);
    const note = task === "classification"
      ? "Higher ROC-AUC and F1 are better; lower Brier is better."
      : "Lower MAE and RMSE are better; higher R² is better.";
    body = `<div class="grid models">${main.map((m) => modelCard(task, m)).join("")}</div>
      ${dataset.id() ? `<p class="muted" style="margin-top:14px">${task === "classification" ? "Locked H2 holdout scores are shown for the CV champion; 5-fold out-of-fold CV scores are shown for the remaining tuned and baseline models." : "Scores from the report, on the City Hotel (H2) test set (arrivals May–Aug 2017)."} Your file's scores are on each model's page. ${note}</p>` : ""}
      ${other.length ? `<h2 style="margin:26px 0 4px">Random-split models</h2>
        <p class="muted" style="margin:0 0 12px">${esc(other[0].evaluation.note)}</p>
        <div class="grid models">${other.map((m) => modelCard(task, m)).join("")}</div>` : ""}`;
  }
  view.innerHTML = `<div class="page">${head(meta[0], meta[1], meta[2])}${body}</div>`;
}
