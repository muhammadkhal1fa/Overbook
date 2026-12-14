"""Untuned Random Forest for ADR (decisions R1-R4 in regression_report.md, §14).

R1  Model: RandomForestRegressor with scikit-learn defaults, random_state=42, n_jobs=-1.
R2  Compared against the baseline ladder: Dummy -> room type -> room type x month x segment.
R3  Metrics: MAE (main), RMSE, R², bias, plus training time as a cost measure.
R4  Scored on the three validation windows only; the May-Aug 2017 test set is NOT used here.
Also shown: the same metrics on the training rows, to compare training error with validation error.

Run from anywhere:  python "random_forest_untuned.py"
H2.csv is found automatically (preprocessing.py reads data/H2.csv at the project root).
Everything shown on the HTML page is also printed in the terminal.
Writes random_forest_untuned_results.html next to this file.
"""
import sys
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

import baselines as bl
import preprocessing as pp
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table

OUT = pp.HERE / "random_forest_untuned_results.html"
FOREST = "Untuned Random Forest"
VAL = ["MAE", "RMSE", "R2", "Bias"]
TRAIN = [f"Train {m}" for m in VAL]


def untuned_forest():
    """R1: encoder + forest in one pipeline, so the encoder is fitted on training rows only."""
    return Pipeline([
        ("prep", pp.build_preprocessor()),
        ("rf", RandomForestRegressor(random_state=pp.RANDOM_STATE, n_jobs=-1)),
    ])


def train_vs_validation(df):
    """Side-by-side training and validation scores, plus the gap (validation MAE - training MAE)."""
    out = pd.DataFrame({"Model": df.Model})
    if "Window" in df:
        out["Window"] = df.Window
    for m in VAL:
        out[f"Training {m}"] = df[f"Train {m}"]
        out[f"Validation {m}"] = df[m]
    out["MAE gap"] = df.MAE - df["Train MAE"]
    return out


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    raw = pp.load_data()
    cleaned, _, _ = pp.clean_target(raw)
    train, _ = pp.split_train_test(cleaned)  # R4: the test part is deliberately thrown away here

    models = {**bl.LADDER, FOREST: untuned_forest}
    print("Training and scoring 4 models on 3 validation windows ...", flush=True)
    results = bl.evaluate_on_windows(models, train)
    results["Window"] = results.Window.str.replace(" to ", " → ")

    summary = (results.groupby("Model", sort=False)[VAL + TRAIN + ["Training time (s)"]]
               .mean().reset_index())  # equal weight per window
    forest = summary[summary.Model == FOREST].iloc[0]
    best_rule = summary[summary.Model != FOREST].sort_values("MAE").iloc[0]
    dummy = summary.iloc[0]
    tv_summary = train_vs_validation(summary)
    tv_windows = train_vs_validation(results)

    # ---------- terminal: everything the HTML page shows ----------
    section("ADR Regression — Untuned Random Forest (validation windows May 2016 – Apr 2017; test set not used)")
    print(f"MAE (main metric)             €{forest.MAE:.2f}   (best simple rule €{best_rule.MAE:.2f})")
    print(f"Better than best simple rule  {1 - forest.MAE / best_rule.MAE:.1%}   ({best_rule.Model})")
    print(f"Better than Dummy             {1 - forest.MAE / dummy.MAE:.0%}")
    print(f"RMSE                          €{forest.RMSE:.2f}")
    print(f"R²                            {forest.R2:.3f}")
    print(f"Bias                          {signed_eur(forest.Bias)}   (negative = under-predicts)")
    print(f"Training time                 {forest['Training time (s)']:.1f} s per window (varies between runs)")
    print(f"Training MAE vs validation    €{forest['Train MAE']:.2f} vs €{forest.MAE:.2f}")

    section("Validation scores — mean over the three windows")
    print(summary[["Model"] + VAL + ["Training time (s)"]].round(3).to_string(index=False))

    section("Training vs validation error — mean over the three windows")
    print(tv_summary.round(3).to_string(index=False))

    section("Per-window validation scores")
    print(results[["Model", "Window"] + VAL + ["Training time (s)"]].round(3).to_string(index=False))

    section("Per-window training vs validation error")
    print(tv_windows.round(3).to_string(index=False))

    # ---------- results page ----------
    money = lambda v: f"€{v:,.2f}"
    three = lambda v: f"{v:.3f}"
    fmt = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur, "Training time (s)": three,
           "MAE gap": money}
    for m in VAL:
        f = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur}[m]
        fmt[f"Training {m}"] = fmt[f"Validation {m}"] = f
    kpis = "".join([
        kpi("MAE (main metric)", money(forest.MAE), f"best simple rule {money(best_rule.MAE)}"),
        kpi("Better than best simple rule", f"{1 - forest.MAE / best_rule.MAE:.1%}", best_rule.Model),
        kpi("RMSE", money(forest.RMSE), "large errors weigh more"),
        kpi("R²", three(forest.R2), "1 = perfect, 0 = predicting the mean"),
        kpi("Bias", signed_eur(forest.Bias), "negative = under-predicts"),
        kpi("Training vs validation MAE", f"{money(forest['Train MAE'])} / {money(forest.MAE)}",
            "learned rows vs future rows"),
        kpi("Training time", f"{forest['Training time (s)']:.1f} s", "mean per window; varies between runs"),
    ])

    def tip(r):
        return (f"{r.Model}\nMAE €{r.MAE:.2f} · RMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias {signed_eur(r.Bias)}"
                f"\ntraining MAE €{r['Train MAE']:.2f} · training time {r['Training time (s)']:.3f} s")

    mae_items = [(r.Model, r.MAE, tip(r), "--s1" if r.Model == FOREST else "--neutral")
                 for _, r in summary.iterrows()]

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Untuned Random Forest</title><style>{CSS}</style></head>
<body><main>
<h1>ADR Regression — Untuned Random Forest</h1>
<p class="meta">City Hotel (H2.csv) · scikit-learn defaults, random_state 42 (R1) · compared with the baseline ladder (R2) ·
MAE main metric (R3) · mean of 3 time-based validation windows, May 2016 – Apr 2017; test set not used (R4) ·
generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Validation MAE: baseline ladder vs untuned forest</h2>
<p class="sub">Each rule uses more information than the one above it. Lower is better. Hover a bar for all metrics.</p>
{bar_chart(mae_items, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}")}
<p class="note">Forest MAE is {1 - forest.MAE / dummy.MAE:.0%} below the Dummy and {1 - forest.MAE / best_rule.MAE:.1%} below the best simple rule.</p></section>

<section><h2>Validation scores (mean over the three windows)</h2>
<p class="sub">Bias = mean prediction − mean actual ADR. Training time is a cost measure and is not used to rank models.</p>
{table(summary[["Model"] + VAL + ["Training time (s)"]], fmt)}
<details><summary>Per-window validation scores</summary>{table(results[["Model", "Window"] + VAL + ["Training time (s)"]], fmt)}</details></section>

<section><h2>Training vs validation error</h2>
<p class="sub">Training error is measured on the bookings the model learned from; validation error on later bookings it never saw.
Every decision uses validation error only.</p>
{table(tv_summary, fmt)}
<p class="note">Training error is always optimistic: the model is scored on rows it has already seen. A large gap can come from
memorising individual bookings, and here also from prices rising between the training period and the validation period (decision 7).</p>
<details><summary>Per-window training vs validation error</summary>{table(tv_windows, fmt)}</details></section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"\nHTML written to: {OUT}")


if __name__ == "__main__":
    main()
