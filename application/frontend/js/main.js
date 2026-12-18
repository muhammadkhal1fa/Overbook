/* Entry point: the router. Pages are chosen from the address hash (#/data, #/regression/<model id>, ...). */
import { dataset, showError, toggle, view } from "./core.js";
import { pageClassification } from "./pages/classification.js";
import { pageClusteringModel, pageClusteringTask } from "./pages/clustering.js";
import { pageComparison } from "./pages/comparison.js";
import { pageOverview } from "./pages/data.js";
import { pageModel } from "./pages/model.js";
import { pageTask } from "./pages/task.js";

/* ---------- router ---------- */
async function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  const page = parts[0] || "overview";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === page));
  try {
    if (page === "overview") await pageOverview();
    else if (page === "regression" && parts[1]) await pageModel(page, parts[1]);
    else if (page === "classification" && parts[1]) await pageClassification(parts[1]);
    else if (page === "regression" || page === "classification") await pageTask(page);
    else if (page === "comparison") await pageComparison();
    else if (page === "clustering" && parts[1]) await pageClusteringModel(parts[1]);
    else if (page === "clustering") await pageClusteringTask();
    else location.hash = "#/overview";
  } catch (e) {
    showError(e);
  }
  view.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
