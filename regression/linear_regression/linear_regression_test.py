"""Final test-set evaluation of Linear Regression (regression_report.md §16.6).

The untuned Linear Regression (§16.1) and the tuned one frozen in §16.5 (FINAL in linear_regression_tuned.py:
log(ADR), no combined feature, Ridge with a penalty of 0.01 per training booking) are refitted on the whole training
period (arrivals before 2017-05-01, exact duplicates dropped) and scored ONCE on the test set: arrivals May-Aug 2017,
never used for any decision.

Rule fixed in advance (as R4 for the Random Forest): the tuned setting chosen on the validation windows is the final
model whatever this script shows. Nothing here changes a setting. The simple rules are scored as reference points, and
the Random Forest's saved test predictions (read only) are scored on the same bookings for a fair comparison.

Also: training vs validation vs test error (overfitting / underfitting), and an error analysis of the predictions.

Run from anywhere:  python "linear_regression_test.py"
Everything shown on the HTML page is also printed in the terminal.
Writes linear_regression_test_results.html and linear_regression_test_predictions.csv next to this file.
"""
import html
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import baselines as bl
import preprocessing as pp
from linear_regression_tuned import FINAL, FULL_TRAINING_ROWS, make_tuned, plain_scores, setting_name
from linear_regression_untuned import check_copies, lr_folds, section, untuned_linear
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table

OUT = pp.HERE / "linear_regression_test_results.html"
PREDICTIONS = pp.HERE / "linear_regression_test_predictions.csv"
RF_PREDICTIONS = pp.HERE.parent / "random_forest" / "random_forest_test_predictions.csv"  # read only
UNTUNED, TUNED = "Untuned Linear Regression", "Tuned Linear Regression"
MODELS = {UNTUNED: untuned_linear, TUNED: lambda: make_tuned(*FINAL)}
VAL = ["MAE", "RMSE", "R2", "Bias"]
TEST_ROWS = 15081
EXPECTED_VALIDATION = {UNTUNED: 17.904, TUNED: 16.491}  # §16.1 and §16.5, mean of the two windows, 3 decimals
EXPECTED_RULES_TEST = {"Dummy (training mean)": 33.85, "Room type average": 30.11,
                       "Room type x month x segment average": 26.77}  # same test set and rules as §15.8
PRICE_BANDS = [-np.inf, 50, 100, 150, 200, np.inf]
PRICE_LABELS = ["under €50", "€50–100", "€100–150", "€150–200", "€200 and more"]


def by_group(keys, y, pred, order=None, min_bookings=0):
    """MAE and bias of one model's predictions per group of bookings (same table as the Random Forest test)."""
    df = pd.DataFrame({"Group": np.asarray(keys), "y": np.asarray(y), "e": np.asarray(pred) - np.asarray(y)})
    out = df.groupby("Group", observed=True).agg(
        Bookings=("y", "size"), **{"Actual mean": ("y", "mean")}, MAE=("e", lambda e: e.abs().mean()),
        Bias=("e", "mean"))
    out["Predicted mean"] = out["Actual mean"] + out.Bias
    out = out[out.Bookings >= min_bookings]
    out = out.reindex([g for g in order if g in out.index]) if order is not None else \
        out.sort_values("Bookings", ascending=False)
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


def validation_means(train):
    """Mean validation scores of both models over Linear Regression's two windows (shown next to the test)."""
    rows = []
    for _, fit, val in lr_folds(train):
        X_fit, y_fit = pp.prepare_features(fit)
        X_val, y_val = pp.prepare_features(val)
        for name, make in MODELS.items():
            rows.append({"Model": name, **bl.regression_scores(y_val, make().fit(X_fit, y_fit).predict(X_val))})
    return pd.DataFrame(rows).groupby("Model").mean()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    copy_notes = check_copies()
    checks = []

    cleaned, _, _ = pp.clean_target(pp.load_data())
    train, test = pp.split_train_test(cleaned)
    fit = pp.drop_training_duplicates(train)  # training rows only; the test set keeps every booking
    X_fit, y_fit = pp.prepare_features(fit)
    X_test, y_test = pp.prepare_features(test)
    checks.append((f"training rows = {FULL_TRAINING_ROWS:,} (got {len(fit):,})", len(fit) == FULL_TRAINING_ROWS))
    checks.append((f"test rows = {TEST_ROWS:,} (got {len(test):,})", len(test) == TEST_ROWS))
    checks.append(("every training booking arrives before every test booking",
                   fit.ArrivalDate.max() < pd.Timestamp(pp.TEST_START) <= test.ArrivalDate.min()))
    checks.append(("test bookings end before " + pp.TEST_END, test.ArrivalDate.max() < pd.Timestamp(pp.TEST_END)))
    print(f"Training rows: {len(fit):,} (arrivals {fit.ArrivalDate.min():%Y-%m-%d} to {fit.ArrivalDate.max():%Y-%m-%d}, "
          f"duplicates dropped)\nTest rows:     {len(test):,} (arrivals {test.ArrivalDate.min():%Y-%m-%d} to "
          f"{test.ArrivalDate.max():%Y-%m-%d})\nTuned setting (frozen §16.5): {setting_name(*FINAL)}", flush=True)

    # 1. Validation scores again (mean of the two windows), to show next to the test scores
    print("Scoring both models on the two validation windows (for comparison) ...", flush=True)
    validation = validation_means(train)
    for name, expected in EXPECTED_VALIDATION.items():
        got = validation.loc[name].MAE
        checks.append((f"{name}: validation MAE reproduces €{expected:.3f} (got €{got:.3f})", round(got, 3) == expected))

    # 2. The test evaluation: every model fitted on the whole training period, scored once on the test set
    print("Fitting on the whole training period and scoring ONCE on the test set ...", flush=True)
    rows, preds = [], {}
    for name, make in {**bl.LADDER, **MODELS}.items():
        start = time.perf_counter()
        model = make().fit(X_fit, y_fit)
        seconds = time.perf_counter() - start
        preds[name] = model.predict(X_test)
        s = bl.regression_scores(y_test, preds[name])
        mine = plain_scores(y_test, preds[name])
        checks.append((f"{name}: test metrics identical when recomputed with plain formulas",
                       all(abs(s[k] - mine[k]) < 1e-9 for k in s)))
        if name == TUNED:
            used = model.named_steps["reg"].regressor_.alpha_
            checks.append((f"tuned model's penalty = 0.01 × {len(fit):,} bookings = α {0.01 * len(fit):.2f} "
                           f"(got α {used:.2f})", abs(used - FINAL[2][1] * len(fit)) < 1e-9))
        rows.append({"Model": name, **s,
                     **{f"Train {k}": v for k, v in bl.regression_scores(y_fit, model.predict(X_fit)).items()},
                     "Negative predictions": int((preds[name] < 0).sum()), "Training time (s)": seconds})
    results = pd.DataFrame(rows)
    res = results.set_index("Model")
    for name, expected in EXPECTED_RULES_TEST.items():
        checks.append((f"{name}: test MAE matches the Random Forest test run €{expected:.2f} (got €{res.loc[name].MAE:.2f})",
                       round(res.loc[name].MAE, 2) == expected))
    for name in MODELS:
        p = preds[name]
        checks.append((f"{name}: predictions finite and in euros (mean €{p.mean():.2f} vs actual €{y_test.mean():.2f})",
                       bool(np.isfinite(p).all() and abs(p.mean() - y_test.mean()) < 50)))

    # 3. The Random Forest on the same bookings (its saved test predictions, read only)
    rf_rows = []
    if RF_PREDICTIONS.exists():
        rf = pd.read_csv(RF_PREDICTIONS)
        same = len(rf) == len(test) and np.allclose(rf["Actual ADR"].to_numpy(), y_test.to_numpy(), rtol=0, atol=1e-9)
        checks.append(("Random Forest predictions file covers exactly the same test bookings (actual ADR row by row)",
                       same))
        if same:
            for col, label in [("Untuned prediction", "Untuned Random Forest"), ("Tuned prediction", "Tuned Random Forest")]:
                rf_rows.append({"Model": label, **bl.regression_scores(y_test, rf[col].to_numpy())})
    rules = res.loc[list(bl.LADDER)]
    best_rule = rules.MAE.idxmin()
    untuned, tuned = res.loc[UNTUNED], res.loc[TUNED]
    comparison = pd.concat([results[["Model"] + VAL], pd.DataFrame(rf_rows)], ignore_index=True)
    comparison = comparison.sort_values("MAE").reset_index(drop=True)

    side = pd.DataFrame([{"Model": name, "Validation MAE": validation.loc[name].MAE, "Test MAE": res.loc[name].MAE,
                          "Validation RMSE": validation.loc[name].RMSE, "Test RMSE": res.loc[name].RMSE,
                          "Validation R2": validation.loc[name].R2, "Test R2": res.loc[name].R2,
                          "Validation Bias": validation.loc[name].Bias, "Test Bias": res.loc[name].Bias}
                         for name in MODELS])
    fit_rows = pd.DataFrame([{"Model": name, "Training MAE": res.loc[name]["Train MAE"],
                              "Validation MAE": validation.loc[name].MAE, "Test MAE": res.loc[name].MAE,
                              "Test − training": res.loc[name].MAE - res.loc[name]["Train MAE"]} for name in MODELS])

    # 4. Error analysis of the tuned model (untuned MAE per month alongside)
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

    failed = [n for n, ok in checks if not ok]
    rule_note = ("The tuned Linear Regression scores better than the untuned one on the test set, as on the validation "
                 "windows." if tuned.MAE < untuned.MAE else
                 "The tuned Linear Regression scores worse than the untuned one on the test set. Under the rule fixed in "
                 "advance this is reported as a result; the tuned model stays the final model.")

    # ---------- terminal: everything the HTML page shows ----------
    test_cols = ["Model"] + VAL + [f"Train {m}" for m in VAL] + ["Negative predictions", "Training time (s)"]
    section("ADR Regression — Linear Regression on the TEST SET (arrivals May–Aug 2017, scored once)")
    for note in copy_notes:
        print(note)
    print(f"Tuned test MAE          €{tuned.MAE:.2f}   (untuned €{untuned.MAE:.2f}; "
          f"{signed_eur(tuned.MAE - untuned.MAE)}, {tuned.MAE / untuned.MAE - 1:+.1%})")
    print(f"RMSE / R² / bias        €{tuned.RMSE:.2f} / {tuned.R2:.3f} / {signed_eur(tuned.Bias)}")
    print(f"Validation → test MAE   €{validation.loc[TUNED].MAE:.2f} → €{tuned.MAE:.2f}")
    print(f"Best simple rule        {best_rule}: €{rules.loc[best_rule].MAE:.2f} "
          f"(tuned Linear Regression {1 - tuned.MAE / rules.loc[best_rule].MAE:.1%} lower)")
    print(rule_note)
    section("VERIFICATION")
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"\n{'ALL ' + str(len(checks)) + ' CHECKS PASSED' if not failed else str(len(failed)) + ' CHECK(S) FAILED'}")
    section("Test set — all models (simple rules are reference points)")
    print(results[test_cols].round(3).to_string(index=False))
    section("Same test bookings — Linear Regression, Random Forest and simple rules, ranked by MAE")
    print(comparison.round(3).to_string(index=False))
    section("Validation (mean of Linear Regression's 2 windows) vs test")
    print(side.round(3).to_string(index=False))
    section("Overfitting / underfitting — training vs validation vs test")
    print(fit_rows.round(3).to_string(index=False))
    section("Error analysis — tuned Linear Regression on the test set")
    for title, df in groups.items():
        print(f"\n{title}")
        print(df.round(2).to_string(index=False))
    print("\nShare of test bookings predicted within ...")
    print(sizes.round(3).to_string(index=False))
    print("\nTen largest errors (tuned Linear Regression)")
    print(largest.round(2).to_string(index=False))

    # ---------- results page ----------
    money = lambda v: f"€{v:,.2f}"
    three = lambda v: f"{v:.3f}"
    pct = lambda v: f"{v:.1%}"
    gap = lambda v: f"−€{-v:,.2f}" if v < 0 else f"€{v:,.2f}"
    fmt = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur, "Train MAE": money, "Train RMSE": money,
           "Train R2": three, "Train Bias": signed_eur, "Training time (s)": lambda v: f"{v:.2f}",
           "Validation MAE": money, "Test MAE": money, "Validation RMSE": money, "Test RMSE": money,
           "Validation R2": three, "Test R2": three, "Validation Bias": signed_eur, "Test Bias": signed_eur,
           "Training MAE": money, "Test − training": gap,
           "Actual mean": money, "Predicted mean": money, "Untuned MAE": money, "Bookings": lambda v: f"{int(v):,}",
           "Tuned": pct, "Untuned": pct, "Actual ADR": money, "Predicted": money, "Error": signed_eur}
    kpis = "".join([
        kpi("Tuned test MAE (main metric)", money(tuned.MAE), f"untuned {money(untuned.MAE)}"),
        kpi("Tuned vs untuned", f"{tuned.MAE / untuned.MAE - 1:+.1%}", f"{signed_eur(tuned.MAE - untuned.MAE)} per night"),
        kpi("RMSE", money(tuned.RMSE), f"untuned {money(untuned.RMSE)}"),
        kpi("R²", three(tuned.R2), f"untuned {three(untuned.R2)}"),
        kpi("Bias", signed_eur(tuned.Bias), f"untuned {signed_eur(untuned.Bias)}"),
        kpi("Validation → test MAE", f"{money(validation.loc[TUNED].MAE)} → {money(tuned.MAE)}", "tuned model"),
        kpi("vs best simple rule", f"{1 - tuned.MAE / rules.loc[best_rule].MAE:.1%} lower",
            f"{best_rule}: {money(rules.loc[best_rule].MAE)}"),
    ])
    colour = {TUNED: "--s1", UNTUNED: "--s2"}
    bars = [(r.Model, r.MAE, f"{r.Model}\nMAE €{r.MAE:.2f} · RMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias {signed_eur(r.Bias)}",
             colour.get(r.Model, "--neutral")) for _, r in comparison.iterrows()]
    group_html = "".join(f"<h3>{html.escape(t)}</h3>{table(df, fmt)}" for t, df in groups.items())
    checks_html = "".join(f"<li><b>{'PASS' if ok else 'FAIL'}</b> {html.escape(n)}</li>" for n, ok in checks)
    verdict = (f"All {len(checks)} checks passed." if not failed
               else f"<b>{len(failed)} check(s) FAILED — do not use these results.</b>")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Linear Regression — test set</title><style>{CSS} h3 {{ font-size:.95rem; margin:16px 0 4px; }}</style></head>
<body><main>
<h1>ADR Regression — Linear Regression on the test set</h1>
<p class="meta">City Hotel (H2.csv) · trained on {len(fit):,} bookings arriving before {pp.TEST_START} · tested once on
{len(test):,} bookings arriving May–Aug 2017 · tuned setting frozen before this run (§16.5):
{html.escape(setting_name(*FINAL))} · generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Test MAE on the same bookings — Linear Regression, Random Forest and simple rules</h2>
<p class="sub">Lower is better. Blue = tuned Linear Regression, orange = untuned. The Random Forest rows are scored from
its saved test predictions (§15.8) on exactly the same bookings. {html.escape(rule_note)}</p>
{bar_chart(bars, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}", label_w=330)}
{table(results[test_cols], fmt)}
<p class="note">Training columns score each model on the bookings it learned from.</p></section>

<section><h2>Validation vs test</h2>
<p class="sub">Validation = mean of Linear Regression's two windows (Aug–Nov 2016, Dec 2016 – Apr 2017) used for every
decision. Test = bookings no decision has seen.</p>
{table(side, fmt)}</section>

<section><h2>Overfitting and underfitting</h2>
<p class="sub">Error on the bookings each model learned from (training), on the validation windows and on the test
bookings. A high training error means underfitting; a test error far above the training error means the model does not
carry over to later bookings.</p>
{table(fit_rows, fmt)}</section>

<section><h2>Actual vs predicted ADR — tuned Linear Regression</h2>
<p class="sub">A random sample of 3,000 test bookings. Points on the dashed line are perfect predictions; points below it
are under-predictions.</p>
{scatter(y_test, p_t)}</section>

<section><h2>Where the tuned Linear Regression makes its errors</h2>
<p class="sub">Bias = predicted minus actual (negative = predicts too low).</p>
{group_html}
<h3>Share of test bookings predicted within …</h3>{table(sizes, fmt)}
<h3>Ten largest errors</h3>{table(largest, fmt)}</section>

<section><h2>Verification</h2><p class="sub">{verdict}</p><ul>{checks_html}</ul></section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"\nPredictions saved in: {PREDICTIONS}\nHTML written to: {OUT}")


if __name__ == "__main__":
    main()
