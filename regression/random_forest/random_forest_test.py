"""Final test-set evaluation of the Random Forest (decision R4 in regression_report.md).

The untuned and the tuned forest are refitted on the whole training period (arrivals before 2017-05-01,
exact duplicates dropped) and scored ONCE on the test set: arrivals May-Aug 2017, never used for any decision.

Rule fixed in advance (report §14.4): the tuned configuration chosen on the validation windows (FINAL_PARAMS in
random_forest_tuned.py) is the final model whatever this script shows. Nothing here changes a setting.
The simple rules from R2 are scored too, as reference points only.

Also: the overfitting / underfitting check on the test set, and an error analysis of the predictions
(by month, room type, segment and price level; error sizes; largest errors; actual vs predicted).

Run from anywhere:  python "random_forest_test.py"   (about 1-2 minutes)
Everything shown on the HTML page is also printed in the terminal.
Writes random_forest_test_results.html and random_forest_test_predictions.csv next to this file.
"""
import html
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import baselines as bl
import preprocessing as pp
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table
from random_forest_tuned import (CACHE, FINAL_PARAMS, N_TREES, VAL, describe, fit_check, fit_section_html,
                                 fit_verdict, forest, load_windows, print_fit, score, section)
from random_forest_untuned import untuned_forest

OUT = pp.HERE / "random_forest_test_results.html"
PREDICTIONS = pp.HERE / "random_forest_test_predictions.csv"
UNTUNED, TUNED = "Untuned Random Forest", "Tuned Random Forest"
FORESTS = {UNTUNED: untuned_forest, TUNED: lambda: forest(**FINAL_PARAMS)}
PRICE_BANDS = [-np.inf, 50, 100, 150, 200, np.inf]
PRICE_LABELS = ["under €50", "€50–100", "€100–150", "€150–200", "€200 and more"]


def by_group(keys, y, pred, order=None, min_bookings=0):
    """MAE and bias of one model's predictions per group of bookings."""
    df = pd.DataFrame({"Group": np.asarray(keys), "y": np.asarray(y), "e": np.asarray(pred) - np.asarray(y)})
    out = df.groupby("Group", observed=True).agg(
        Bookings=("y", "size"), **{"Actual mean": ("y", "mean")}, MAE=("e", lambda e: e.abs().mean()),
        Bias=("e", "mean"))
    out["Predicted mean"] = out["Actual mean"] + out.Bias
    out = out[out.Bookings >= min_bookings]
    if order is not None:
        out = out.reindex([g for g in order if g in out.index])
    else:
        out = out.sort_values("Bookings", ascending=False)
    out = out.rename_axis("Group").reset_index()
    return out[["Group", "Bookings", "Actual mean", "Predicted mean", "MAE", "Bias"]]


def scatter(actual, pred, width=820, height=440, vmax=400, n=3000):
    """Actual vs predicted ADR for a random sample of test bookings; points on the diagonal are perfect."""
    rng = np.random.default_rng(pp.RANDOM_STATE)
    pick = rng.choice(len(actual), size=min(n, len(actual)), replace=False)
    a, p = np.asarray(actual)[pick], np.asarray(pred)[pick]
    left, right, top, bottom = 56, 20, 12, 40
    pw, ph = width - left - right, height - top - bottom
    X = lambda v: left + pw * min(max(v, 0), vmax) / vmax
    Y = lambda v: top + ph * (1 - min(max(v, 0), vmax) / vmax)
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    for t in range(0, vmax + 1, 100):
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{left - 8}" y="{Y(t):.1f}" class="tick" text-anchor="end" dominant-baseline="central">€{t}</text>'
                   f'<text x="{X(t):.1f}" y="{height - 20}" class="tick" text-anchor="middle">€{t}</text>')
    out += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2" fill="var(--s1)" fill-opacity=".3"/>' for x, y in zip(a, p)]
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(vmax)}" y2="{Y(vmax)}" stroke="var(--s2)" stroke-width="1.5" '
               f'stroke-dasharray="5 4"/>'
               f'<text x="{left + pw / 2}" y="{height - 4}" class="tick" text-anchor="middle">Actual ADR</text>'
               f'<text x="14" y="{top + ph / 2}" class="tick" text-anchor="middle" '
               f'transform="rotate(-90 14 {top + ph / 2})">Predicted ADR</text></svg>')
    return "".join(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)

    cleaned, _, _ = pp.clean_target(pp.load_data())
    train, test = pp.split_train_test(cleaned)
    fit = pp.drop_training_duplicates(train)  # decision 4: training rows only; the test set keeps every booking
    assert fit.ArrivalDate.max() < pd.Timestamp(pp.TEST_START) <= test.ArrivalDate.min(), "training overlaps test"
    assert test.ArrivalDate.max() < pd.Timestamp(pp.TEST_END)
    X_fit, y_fit = pp.prepare_features(fit)
    X_test, y_test = pp.prepare_features(test)
    print(f"Training rows: {len(fit):,} (arrivals {fit.ArrivalDate.min():%Y-%m-%d} to {fit.ArrivalDate.max():%Y-%m-%d}, "
          f"duplicates dropped)\nTest rows:     {len(test):,} (arrivals {test.ArrivalDate.min():%Y-%m-%d} to "
          f"{test.ArrivalDate.max():%Y-%m-%d})\nTuned settings (frozen): {describe(FINAL_PARAMS)}, n_estimators={N_TREES}",
          flush=True)

    # 1. Validation scores again (mean of the three windows), to show next to the test scores
    print("Scoring both forests on the three validation windows (for comparison) ...", flush=True)
    windows = load_windows(train)
    validation = {name: score(make, windows).mean(numeric_only=True) for name, make in FORESTS.items()}

    # 2. The test evaluation: every model fitted on the whole training period, scored once on the test set
    print("Fitting on the whole training period and scoring on the test set ...", flush=True)
    rows, preds = [], {}
    for name, make in {**bl.LADDER, **FORESTS}.items():
        start = time.perf_counter()
        model = make().fit(X_fit, y_fit)
        seconds = time.perf_counter() - start
        preds[name] = model.predict(X_test)
        rows.append({"Model": name, **bl.regression_scores(y_test, preds[name]),
                     **{f"Train {k}": v for k, v in bl.regression_scores(y_fit, model.predict(X_fit)).items()},
                     "Training time (s)": seconds})
    results = pd.DataFrame(rows)
    res = results.set_index("Model")
    rules = res.loc[list(bl.LADDER)]
    best_rule = rules.MAE.idxmin()
    untuned, tuned = res.loc[UNTUNED], res.loc[TUNED]

    side = pd.DataFrame([{"Model": name, "Validation MAE": validation[name].MAE, "Test MAE": res.loc[name].MAE,
                          "Validation RMSE": validation[name].RMSE, "Test RMSE": res.loc[name].RMSE,
                          "Validation R2": validation[name].R2, "Test R2": res.loc[name].R2,
                          "Validation Bias": validation[name].Bias, "Test Bias": res.loc[name].Bias}
                         for name in FORESTS])

    # 3. Overfitting / underfitting on the test set (training vs out-of-bag vs test).
    #    "Would restricting the trees help?" is answered from the validation grid, never by trying settings on test.
    print("Overfitting / underfitting check on the test set ...", flush=True)
    fit_rows = pd.DataFrame([{"Model": name, **fit_check(make, X_fit, y_fit, X_test, y_test)}
                             for name, make in FORESTS.items()])
    grid = pd.read_csv(CACHE)
    grid_params = grid.params.map(json.loads)
    restricted_mae = min(mae for p, mae in zip(grid_params, grid.MAE)
                         if p["min_samples_leaf"] != 1 or p["max_depth"] == 15)
    verdict = fit_verdict(fit_rows.iloc[1], best_rule, rules.loc[best_rule], restricted_mae,
                          "min_samples_leaf 2 or 5, or max_depth 15", later_label="test",
                          chosen_val_mae=validation[TUNED].MAE)

    # 4. Error analysis of the tuned forest (with the untuned forest's MAE per month alongside)
    p_t, p_u = preds[TUNED], preds[UNTUNED]
    err = p_t - y_test.to_numpy()
    months = [m for m in pp.MONTHS if m in set(test.ArrivalDateMonth)]
    groups = {
        "Arrival month": by_group(test.ArrivalDateMonth, y_test, p_t, order=months),
        "Reserved room type (at least 100 test bookings)": by_group(test.ReservedRoomType, y_test, p_t, min_bookings=100),
        "Market segment": by_group(test.MarketSegment, y_test, p_t),
        "Actual price level": by_group(pd.cut(y_test, PRICE_BANDS, right=False, labels=PRICE_LABELS), y_test, p_t,
                                       order=PRICE_LABELS),
    }
    month_untuned = by_group(test.ArrivalDateMonth, y_test, p_u, order=months).set_index("Group").MAE
    groups["Arrival month"].insert(5, "Untuned MAE", groups["Arrival month"].Group.map(month_untuned))
    sizes = pd.DataFrame([{"Error size": f"within €{k}", "Tuned": np.mean(np.abs(err) <= k),
                           "Untuned": np.mean(np.abs(p_u - y_test.to_numpy()) <= k)} for k in (5, 10, 20, 50)])
    detail = test.assign(**{"Actual ADR": y_test, "Predicted": p_t, "Error": err})
    largest = detail.loc[detail.Error.abs().nlargest(10).index,
                         ["ArrivalDate", "ReservedRoomType", "MarketSegment", "Adults", "Children", "LeadTime",
                          "Actual ADR", "Predicted", "Error"]]
    largest["ArrivalDate"] = largest.ArrivalDate.dt.strftime("%Y-%m-%d")

    pd.DataFrame({"ArrivalDate": test.ArrivalDate.dt.strftime("%Y-%m-%d"), "ArrivalDateMonth": test.ArrivalDateMonth,
                  "ReservedRoomType": test.ReservedRoomType, "MarketSegment": test.MarketSegment,
                  "Actual ADR": y_test, "Untuned prediction": p_u, "Tuned prediction": p_t}
                 ).to_csv(PREDICTIONS, index=False)

    rule_note = ("The tuned forest scores better than the untuned forest on the test set, as on the validation windows."
                 if tuned.MAE < untuned.MAE else
                 "The tuned forest scores worse than the untuned forest on the test set. Under the rule fixed in "
                 "advance this is reported as a result; the tuned forest stays the final model.")

    # ---------- terminal: everything the HTML page shows ----------
    test_cols = ["Model"] + VAL + [f"Train {m}" for m in VAL] + ["Training time (s)"]
    section("ADR Regression — Random Forest on the TEST SET (arrivals May–Aug 2017, scored once)")
    print(f"Tuned test MAE          €{tuned.MAE:.2f}   (untuned €{untuned.MAE:.2f}; "
          f"{signed_eur(tuned.MAE - untuned.MAE)}, {tuned.MAE / untuned.MAE - 1:+.1%})")
    print(f"RMSE / R² / bias        €{tuned.RMSE:.2f} / {tuned.R2:.3f} / {signed_eur(tuned.Bias)}")
    print(f"Validation → test MAE   €{validation[TUNED].MAE:.2f} → €{tuned.MAE:.2f}")
    print(f"Best simple rule        {best_rule}: €{rules.loc[best_rule].MAE:.2f} "
          f"(tuned forest {1 - tuned.MAE / rules.loc[best_rule].MAE:.1%} lower)")
    print(rule_note)
    section("Test set — all models (simple rules are reference points)")
    print(results[test_cols].round(3).to_string(index=False))
    section("Validation (mean of 3 windows) vs test")
    print(side.round(3).to_string(index=False))
    section("Overfitting / underfitting check — training vs out-of-bag vs test")
    print_fit(fit_rows.drop(columns=["Training rows"]), fit_rows, verdict, "Test")
    section("Error analysis — tuned forest on the test set")
    for title, df in groups.items():
        print(f"\n{title}")
        print(df.round(2).to_string(index=False))
    print("\nShare of test bookings predicted within ...")
    print(sizes.round(3).to_string(index=False))
    print("\nTen largest errors (tuned forest)")
    print(largest.round(2).to_string(index=False))

    # ---------- results page ----------
    money = lambda v: f"€{v:,.2f}"
    three = lambda v: f"{v:.3f}"
    pct = lambda v: f"{v:.1%}"
    fmt = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur, "Train MAE": money, "Train RMSE": money,
           "Train R2": three, "Train Bias": signed_eur, "Training time (s)": lambda v: f"{v:.2f}",
           "Validation MAE": money, "Test MAE": money, "Validation RMSE": money, "Test RMSE": money,
           "Validation R2": three, "Test R2": three, "Validation Bias": signed_eur, "Test Bias": signed_eur,
           "Actual mean": money, "Predicted mean": money, "Untuned MAE": money, "Bookings": lambda v: f"{int(v):,}",
           "Tuned": pct, "Untuned": pct, "Actual ADR": money, "Predicted": money, "Error": signed_eur}
    kpis = "".join([
        kpi("Tuned test MAE (main metric)", money(tuned.MAE), f"untuned {money(untuned.MAE)}"),
        kpi("Tuned vs untuned", f"{tuned.MAE / untuned.MAE - 1:+.1%}", f"{signed_eur(tuned.MAE - untuned.MAE)} per night"),
        kpi("RMSE", money(tuned.RMSE), f"untuned {money(untuned.RMSE)}"),
        kpi("R²", three(tuned.R2), f"untuned {three(untuned.R2)}"),
        kpi("Bias", signed_eur(tuned.Bias), f"untuned {signed_eur(untuned.Bias)}"),
        kpi("Validation → test MAE", f"{money(validation[TUNED].MAE)} → {money(tuned.MAE)}", "tuned forest"),
        kpi("vs best simple rule", f"{1 - tuned.MAE / rules.loc[best_rule].MAE:.1%} lower",
            f"{best_rule}: {money(rules.loc[best_rule].MAE)}"),
    ])
    bars = [(r.Model, r.MAE, f"{r.Model}\nMAE €{r.MAE:.2f} · RMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias {signed_eur(r.Bias)}",
             "--s1" if r.Model == TUNED else "--s2" if r.Model == UNTUNED else "--neutral")
            for _, r in results.iterrows()]
    group_html = "".join(f"<h3>{html.escape(t)}</h3>{table(df, fmt)}" for t, df in groups.items())

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Random Forest — test set</title><style>{CSS} h3 {{ font-size:.95rem; margin:16px 0 4px; }}</style></head>
<body><main>
<h1>ADR Regression — Random Forest on the test set</h1>
<p class="meta">City Hotel (H2.csv) · trained on {len(fit):,} bookings arriving before {pp.TEST_START} · tested once on
{len(test):,} bookings arriving May–Aug 2017 · tuned settings frozen before this run: {html.escape(describe(FINAL_PARAMS))},
{N_TREES} trees · generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Test MAE of every model</h2>
<p class="sub">Lower is better. The simple rules are reference points only. {html.escape(rule_note)}</p>
{bar_chart(bars, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}", label_w=330)}
{table(results[test_cols], fmt)}
<p class="note">Training columns score each model on the bookings it learned from (always optimistic).</p></section>

<section><h2>Validation vs test</h2>
<p class="sub">Validation = mean of the three windows used for every decision. Test = bookings no decision has seen.</p>
{table(side, fmt)}</section>

{fit_section_html("Overfitting and underfitting check on the test set",
                  "Each forest's error on the bookings it learned from, on unseen bookings from the same period "
                  "(out-of-bag) and on the test bookings.",
                  fit_rows.drop(columns=["Training rows"]), fit_rows, verdict, "Test")}

<section><h2>Actual vs predicted ADR — tuned forest</h2>
<p class="sub">A random sample of 3,000 test bookings. Points on the dashed line are perfect predictions; points below it
are under-predictions.</p>
{scatter(y_test, p_t)}</section>

<section><h2>Where the tuned forest makes its errors</h2>
<p class="sub">Bias = predicted minus actual (negative = predicts too low).</p>
{group_html}
<h3>Share of test bookings predicted within …</h3>{table(sizes, fmt)}
<h3>Ten largest errors</h3>{table(largest, fmt)}</section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"\nPredictions saved in: {PREDICTIONS}\nHTML written to: {OUT}")


if __name__ == "__main__":
    main()
