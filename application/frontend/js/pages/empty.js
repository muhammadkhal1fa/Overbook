/* Placeholder for a task whose models are not exported yet. */
import { empty, head, view } from "../core.js";

export function pageEmpty(route) {
  const pages = {
    comparison: ["Models", "Comparison", "Baseline against tuned results for every model family.", "comparison",
      "Comparison tables are coming", "Baseline and tuned scores for each regression model, side by side, are added in a later step."],
    clustering: ["Task C", "Clustering", "Booking segments discovered without using any outcome.", "clustering",
      "No clustering results yet", "Clustering results appear here as soon as they are exported and registered."],
  }[route];
  view.innerHTML = `<div class="page">${head(pages[0], pages[1], pages[2])}${empty(pages[3], pages[4], pages[5])}</div>`;
}
