"""Tuned Linear Regression for ADR: grid search (regression_report.md §16.4).

Search space (decided from the one-at-a-time evidence, §16.3), every combination tried:
    target            ADR as it is  /  log(ADR), predictions converted back to € with exp() before scoring
    combined feature  none  /  room type × market segment  /  room type × arrival month
    penalty           none (LinearRegression)  /  Ridge α = 1  /  10  /  100
    = 2 × 3 × 4 = 24 settings, each scored on Linear Regression's two validation windows (decision L2, §16.2).
Edge check (§16.4): the grid's winner used the largest α tried (100), so log(ADR) · none · Ridge α 300 / 1,000 /
3,000 are also tried.
Per-booking penalty (decision §16.5, option C): Ridge adds the same α to a sum over all training bookings, so the same
α is weaker on more data. The penalty is therefore also defined per booking, α = strength × number of training
bookings, so a strength means the same in both windows and in the final fit on all 41,089 training bookings.
Strengths 0.001 / 0.003 / 0.01 / 0.03 / 0.1 are tried for log(ADR) · none (32 settings in total).
Numeric columns are standardised in all settings (fitted on each window's training rows only, inside the
Pipeline), so the penalty treats them equally; without a penalty this changes no prediction (checked below).

Selection rule (fixed before the run): the lowest mean validation MAE over the two windows wins; under decision
§16.5 the final model is the per-booking setting with the lowest mean MAE (the absolute-α settings show how the
search got there). Per-window results and the training-vs-validation gap are reported, not used to override the
winner. The winner is then fitted on the full training data and checked there (§16.5). The May-Aug 2017 test set is
not used.

Run from anywhere:  python "linear_regression_tuned.py"
Everything shown on the HTML page is also printed in the terminal.
Writes linear_regression_tuned_results.html and linear_regression_tuning_grid.csv next to this file.
"""
import html
import itertools
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import baselines as bl
import preprocessing as pp
from linear_regression_untuned import check_copies, lr_folds, section, untuned_linear
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table

OUT = pp.HERE / "linear_regression_tuned_results.html"
GRID_CSV = pp.HERE / "linear_regression_tuning_grid.csv"
VAL = ["MAE", "RMSE", "R2", "Bias"]

LOG = [False, True]
PAIRS = {"none": (), "room × segment": (("ReservedRoomType", "MarketSegment"),),
         "room × month": (("ReservedRoomType", "ArrivalDateMonth"),)}
ALPHAS = [None, 1, 10, 100]
GRID = list(itertools.product(LOG, PAIRS, ALPHAS))
# Edge check (user's choice, §16.4): the grid's winner used the largest α tried (100), so larger values are tried for
# that setting too. The same rule picks among all settings: grid + edge check.
EDGE_GRID = [(True, "none", a) for a in (300, 1000, 3000)]
# Decision §16.5 (option C): penalty per training booking, α = strength × bookings (a tuple marks a per-booking penalty)
PER_BOOKING = [0.001, 0.003, 0.01, 0.03, 0.1]
CURVE = [(True, "none", ("per booking", s)) for s in PER_BOOKING]
SETTINGS = GRID + EDGE_GRID + CURVE
FULL_TRAINING_ROWS = 41089  # all training-period bookings before May 2017, duplicates dropped (§9)
# FROZEN by the user on 2026-12-14 (report §16.5), before the test set was used. linear_regression_test.py uses exactly
# this setting; the script warns if the search above would now pick something else.
FINAL = (True, "none", ("per booking", 0.01))

# Untuned model and one-at-a-time evidence (§16.1, §16.3), mean validation MAE over the two windows, 3 decimals.
# The same settings in this grid must reproduce them.
UNTUNED = (False, "none", None)
EXPECTED_MAE = {UNTUNED: 17.904, (True, "none", None): 16.696, (False, "none", 1): 17.913,
                (False, "none", 10): 17.980, (False, "none", 100): 18.002,
                (False, "room × segment", None): 17.892, (False, "room × month", None): 18.023}
EXPECTED_ROWS = [(20518, 14387), (30499, 14564)]  # training / validation rows per window (§16.2)


def penalty_name(alpha):
    if alpha is None:
        return "no penalty"
    if isinstance(alpha, tuple):
        return f"Ridge {alpha[1]:g} per booking"
    return f"Ridge α={alpha}"


def setting_name(log, pair, alpha):
    return f"{'log(ADR)' if log else 'ADR'} · {pair} · {penalty_name(alpha)}"


def search_part(setting):
    return "grid" if setting in GRID else ("edge check" if setting in EDGE_GRID else "per-booking curve")


class PerBookingRidge(RegressorMixin, BaseEstimator):
    """Ridge whose penalty grows with the training data: α = per_booking × number of training rows (§16.5)."""

    def __init__(self, per_booking=0.01):
        self.per_booking = per_booking

    def fit(self, X, y):
        self.alpha_ = self.per_booking * len(y)
        self.ridge_ = Ridge(alpha=self.alpha_).fit(X, y)
        self.coef_, self.intercept_ = self.ridge_.coef_, self.ridge_.intercept_
        return self

    def predict(self, X):
        return self.ridge_.predict(X)


def add_pairs(X, pairs=()):
    """Combined feature, e.g. room type 'A' and segment 'Groups' -> 'A | Groups' (one-hot encoded afterwards)."""
    X = X.copy()
    for a, b in pairs:
        X[f"{a} × {b}"] = X[a].astype(str) + " | " + X[b].astype(str)
    return X


def make_tuned(log=False, pair="none", alpha=None):
    """One grid setting as a single Pipeline (encoders and scaler fitted on training rows only)."""
    pairs = PAIRS[pair]
    categories = pp.ONE_HOT + ["ArrivalDateMonth"] + [f"{a} × {b}" for a, b in pairs]
    prep = ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
        ("agent", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=pp.AGENT_MIN_BOOKINGS,
                                sparse_output=False), ["Agent"]),
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         pp.NUMERIC),
    ])
    if alpha is None:
        reg = LinearRegression()
    elif isinstance(alpha, tuple):
        reg = PerBookingRidge(per_booking=alpha[1])
    else:
        reg = Ridge(alpha=alpha)
    if log:
        reg = TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp)
    steps = [("pairs", FunctionTransformer(add_pairs, kw_args={"pairs": pairs}))] if pairs else []
    return Pipeline(steps + [("prep", prep), ("reg", reg)])


def plain_scores(y, p):
    """The metrics written out by hand, independently of baselines.regression_scores (verification)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": np.sum(np.abs(e)) / len(e), "RMSE": np.sqrt(np.sum(e ** 2) / len(e)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "Bias": p.mean() - y.mean()}


def run_grid(train, checks):
    """Fit and score every setting on both windows. Returns per-window rows and validation predictions."""
    rows, preds = [], {}
    for w, (window, fit, val) in enumerate(lr_folds(train)):
        X_fit, y_fit = pp.prepare_features(fit)
        X_val, y_val = pp.prepare_features(val)
        checks.append((f"window {w + 1}: {len(y_fit):,} training / {len(y_val):,} validation rows",
                       (len(y_fit), len(y_val)) == EXPECTED_ROWS[w]))
        preds[("untuned", w)] = untuned_linear().fit(X_fit, y_fit).predict(X_val)
        # a per-booking strength of 300 / rows must give exactly Ridge α 300 (the edge-check setting)
        same = make_tuned(True, "none", ("per booking", 300 / len(y_fit))).fit(X_fit, y_fit).predict(X_val)
        preds[("per-booking 300", w)] = same
        for log, pair, alpha in SETTINGS:
            start = time.perf_counter()
            model = make_tuned(log, pair, alpha).fit(X_fit, y_fit)
            seconds = time.perf_counter() - start
            p, p_fit = model.predict(X_val), model.predict(X_fit)
            preds[((log, pair, alpha), w)] = p
            s = bl.regression_scores(y_val, p)
            mine = plain_scores(y_val, p)
            checks.append(("metric", all(abs(s[k] - mine[k]) < 1e-9 for k in s)))
            checks.append(("euro scale", bool(np.isfinite(p).all() and abs(p.mean() - y_val.mean()) < 50)))
            if isinstance(alpha, tuple):
                used = model.named_steps["reg"].regressor_.alpha_
                checks.append(("per booking", abs(used - alpha[1] * len(y_fit)) < 1e-9))
            rows.append({"Setting": setting_name(log, pair, alpha), "Search": search_part((log, pair, alpha)),
                         "Target": "log(ADR)" if log else "ADR",
                         "Combined feature": pair, "Penalty": penalty_name(alpha),
                         "α used": (0.0 if alpha is None else alpha[1] * len(y_fit) if isinstance(alpha, tuple)
                                    else float(alpha)),
                         "Window": window.replace(" to ", " → "), **s,
                         **{f"Train {k}": v for k, v in bl.regression_scores(y_fit, p_fit).items()},
                         "Encoded columns": len(model.named_steps["prep"].get_feature_names_out()),
                         "Negative predictions": int((p < 0).sum()), "Training time (s)": seconds})
    return pd.DataFrame(rows), preds


def full_data_check(train, selected, absolute):
    """§16.5: fit the selected per-booking setting, and the best absolute-α setting for comparison, on each window's
    training rows and on the full training data (all bookings before May 2017). Only training data is used: this
    shows whether the penalty keeps the same strength as the data grows (the lesson of §15.8)."""
    sets = [(f"Window training data (before {w.split(' to ')[0]})", fit) for w, fit, _ in lr_folds(train)]
    full = pp.drop_training_duplicates(train)
    sets.append(("FULL training data (before May 2017)", full))
    j = pp.NUMERIC.index("ArrivalDateYear")
    rows = []
    for label, key in [("selected", selected), ("best absolute α", absolute)]:
        for name, data in sets:
            X, y = pp.prepare_features(data)
            model = make_tuned(*key).fit(X, y)
            reg = model.named_steps["reg"].regressor_ if key[0] else model.named_steps["reg"]
            names = list(model.named_steps["prep"].get_feature_names_out())
            scale = model.named_steps["prep"].named_transformers_["numeric"].named_steps["scale"].scale_[j]
            per_year = reg.coef_[names.index("numeric__ArrivalDateYear")] / scale
            p = model.predict(X)
            rows.append({"Model": f"{setting_name(*key)} ({label})", "Training data": name, "Bookings": len(y),
                         "α used": getattr(reg, "alpha_", getattr(reg, "alpha", 0.0)),
                         "α per booking": getattr(reg, "alpha_", getattr(reg, "alpha", 0.0)) / len(y),
                         "Size of formula (sum of |amounts|)": np.abs(reg.coef_).sum(),
                         "Year trend (% per year)": 100 * (np.exp(per_year) - 1) if key[0] else np.nan,
                         "Training MAE": bl.regression_scores(y, p)["MAE"],
                         "Lowest prediction (€)": p.min(), "Negative predictions": int((p < 0).sum())})
    return pd.DataFrame(rows), len(full)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    copy_notes = check_copies()
    cleaned, _, _ = pp.clean_target(pp.load_data())
    train, _ = pp.split_train_test(cleaned)  # the test part is deliberately thrown away here

    checks = []
    print(f"Grid search: {len(GRID)} settings + {len(EDGE_GRID)} edge check + {len(CURVE)} per-booking × 2 windows = "
          f"{2 * len(SETTINGS)} fits (run 1 of 2) ...", flush=True)
    results, preds = run_grid(train, checks)
    print("Run 2 of 2 (must give identical scores) ...", flush=True)
    again, _ = run_grid(train, [])

    # ---------- verification ----------
    n_metric = sum(1 for n, _ in checks if n == "metric")
    named = [(n, ok) for n, ok in checks if n not in ("metric", "euro scale", "per booking")]
    named.append((f"every one of the {len(SETTINGS)} settings ({len(GRID)} grid + {len(EDGE_GRID)} edge check + "
                  f"{len(CURVE)} per-booking) scored exactly once on each of the 2 windows",
                  len(results) == 2 * len(SETTINGS) and results.groupby("Setting").Window.nunique().eq(2).all()
                  and results.Setting.nunique() == len(SETTINGS)))
    named.append((f"{n_metric} × 4 metric values identical when recomputed with plain formulas",
                   all(ok for n, ok in checks if n == "metric")))
    named.append(("every prediction is finite and in euros (mean within €50 of the actual mean; a log-scale "
                  "prediction would be about €100 off)", all(ok for n, ok in checks if n == "euro scale")))
    named.append(("run 1 = run 2 (all scores identical)",
                  np.allclose(results[VAL + ["Train MAE"]], again[VAL + ["Train MAE"]], rtol=0, atol=1e-9)))
    for w in range(2):
        diff = np.max(np.abs(preds[(UNTUNED, w)] - preds[("untuned", w)]))
        named.append((f"window {w + 1}: the 'ADR · none · no penalty' setting gives the untuned model's predictions "
                      f"(max difference €{diff:.6f})", diff < 1e-4))
    n_pb = sum(1 for n, _ in checks if n == "per booking")
    named.append((f"per-booking penalty: α used = strength × training bookings in all {n_pb} per-booking fits",
                  n_pb == 2 * len(CURVE) and all(ok for n, ok in checks if n == "per booking")))
    for w in range(2):
        diff = np.max(np.abs(preds[("per-booking 300", w)] - preds[((True, "none", 300), w)]))
        named.append((f"window {w + 1}: per-booking strength 300 ÷ training bookings gives exactly the Ridge α 300 "
                      f"predictions (max difference €{diff:.8f})", diff < 1e-6))

    summary = results.groupby(["Setting", "Search", "Target", "Combined feature", "Penalty"], sort=False).agg(
        **{"MAE Aug–Nov 2016": ("MAE", "first"), "MAE Dec 2016 – Apr 2017": ("MAE", "last")},
        **{m: (m, "mean") for m in VAL}, **{"Train MAE": ("Train MAE", "mean")},
        **{"α Aug–Nov": ("α used", "first"), "α Dec–Apr": ("α used", "last"),
           "Encoded columns": ("Encoded columns", "last"), "Negative predictions": ("Negative predictions", "sum"),
           "Training time (s)": ("Training time (s)", "mean")}).reset_index()
    named.append(("summary MAE = mean of its two windows", np.allclose(
        summary.MAE, summary[["MAE Aug–Nov 2016", "MAE Dec 2016 – Apr 2017"]].mean(axis=1), rtol=0, atol=1e-12)))
    for key, expected in EXPECTED_MAE.items():
        got = summary.loc[summary.Setting == setting_name(*key), "MAE"].iloc[0]
        named.append((f"'{setting_name(*key)}' reproduces the earlier evidence €{expected:.3f} (got €{got:.3f})",
                      round(got, 3) == expected))
    failed = [n for n, ok in named if not ok]

    untuned = summary[summary.Setting == setting_name(*UNTUNED)].iloc[0]
    summary["Change vs untuned"] = summary.MAE - untuned.MAE
    summary["Gap (val − train)"] = summary.MAE - summary["Train MAE"]
    summary = summary.sort_values("MAE", kind="stable").reset_index(drop=True)
    summary.insert(0, "Rank", range(1, len(summary) + 1))
    # decision §16.5: the final model is the best per-booking setting; the absolute-α settings show the path there
    curve_ranked = summary[summary.Search == "per-booking curve"]
    best, runner_up = curve_ranked.iloc[0], curve_ranked.iloc[1]
    best_absolute = summary[summary.Search != "per-booking curve"].iloc[0]
    keys = {setting_name(*k): k for k in SETTINGS}
    full_check, full_rows = full_data_check(train, keys[best.Setting], keys[best_absolute.Setting])
    named.append((f"full training data: {full_rows:,} bookings (all training-period bookings, duplicates dropped)",
                  full_rows == FULL_TRAINING_ROWS))
    failed = [n for n, ok in named if not ok]
    best_windows = results[results.Setting == best.Setting].reset_index(drop=True)
    untuned_windows = results[results.Setting == untuned.Setting].reset_index(drop=True)
    per_window = pd.DataFrame({
        "Window": best_windows.Window,
        "Untuned MAE": untuned_windows.MAE, "Selected MAE": best_windows.MAE,
        "Change": best_windows.MAE - untuned_windows.MAE,
        "Untuned bias": untuned_windows.Bias, "Selected bias": best_windows.Bias,
        "Selected train MAE": best_windows["Train MAE"],
        "Selected gap": best_windows.MAE - best_windows["Train MAE"]})
    # each choice averaged over all settings that contain it (how much each part of the grid matters)
    effects = pd.concat([
        summary[summary.Search == "grid"].groupby(col, sort=False).agg(**{"Mean MAE": ("MAE", "mean"), "Best MAE": ("MAE", "min"),
                                                "Mean gap": ("Gap (val − train)", "mean")})
        .reset_index().rename(columns={col: "Choice"}).assign(Part=col)
        for col in ["Target", "Combined feature", "Penalty"]])[["Part", "Choice", "Mean MAE", "Best MAE", "Mean gap"]]
    results.to_csv(GRID_CSV, index=False)
    curve_cols = ["Rank", "Setting", "α Aug–Nov", "α Dec–Apr", "MAE Aug–Nov 2016", "MAE Dec 2016 – Apr 2017", "MAE",
                  "Bias", "Train MAE", "Gap (val − train)"]
    log_none = summary[(summary.Target == "log(ADR)") & (summary["Combined feature"] == "none")]
    alpha_curve = log_none[log_none.Search != "per-booking curve"].sort_values("α Dec–Apr")[curve_cols]
    booking_curve = log_none[(log_none.Search == "per-booking curve") | (log_none.Penalty == "no penalty")
                             ].sort_values("α Dec–Apr")[curve_cols]

    # ---------- terminal: everything the HTML page shows ----------
    section("ADR Regression — Tuned Linear Regression, grid search (validation windows Aug 2016 – Apr 2017; test set not used)")
    for note in copy_notes:
        print(note)
    print(f"Settings tried                {len(GRID)} grid (every combination) + {len(EDGE_GRID)} edge check + "
          f"{len(CURVE)} per-booking penalty, × 2 windows")
    print(f"Selected (best per-booking)   {best.Setting}   (decision §16.5: penalty per booking)")
    print(f"Best absolute-α setting       {best_absolute.Setting}: €{best_absolute.MAE:.2f}")
    print(f"MAE (main metric)             €{best.MAE:.2f}   (untuned €{untuned.MAE:.2f}, change "
          f"{signed_eur(best.MAE - untuned.MAE)}, {best.MAE / untuned.MAE - 1:+.1%})")
    print(f"Runner-up                     {runner_up.Setting}: €{runner_up.MAE:.2f} "
          f"(€{runner_up.MAE - best.MAE:.2f} behind)")
    print(f"RMSE / R² / bias              €{best.RMSE:.2f} / {best.R2:.3f} / {signed_eur(best.Bias)}")
    print(f"Training vs validation MAE    €{best['Train MAE']:.2f} vs €{best.MAE:.2f}")
    print(f"Encoded columns (window 2)    {best['Encoded columns']}")
    sel_full = full_check[(full_check.Model.str.endswith("(selected)")) & full_check["Training data"].str.startswith("FULL")].iloc[0]
    print(f"Final fit (all training data) {sel_full.Bookings:,} bookings × {best.Setting.split(' · ')[-1].split(' ')[1]} "
          f"= α {sel_full['α used']:.1f}")
    if best.Setting == setting_name(*FINAL):
        print(f"Frozen final model            {setting_name(*FINAL)} (FINAL, §16.5) — matches the search")
    else:
        print(f"WARNING: the search now picks {best.Setting}, but the frozen FINAL is {setting_name(*FINAL)}")

    section("VERIFICATION")
    for n, ok in named:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"\n{'ALL ' + str(len(named)) + ' CHECKS PASSED' if not failed else str(len(failed)) + ' CHECK(S) FAILED'}")

    section(f"All {len(SETTINGS)} settings, ranked by mean validation MAE of the two windows")
    cols = ["Rank", "Setting", "Search", "MAE Aug–Nov 2016", "MAE Dec 2016 – Apr 2017", "MAE", "RMSE", "R2", "Bias",
            "Train MAE", "Gap (val − train)", "Change vs untuned", "Encoded columns", "Negative predictions",
            "Training time (s)"]
    print(summary[cols].round(3).to_string(index=False))
    section("Edge check — penalty strength for log(ADR) · none, fixed α (α 300+ added after the grid)")
    print(alpha_curve.round(3).to_string(index=False))
    section("Per-booking penalty (§16.5) — log(ADR) · none, α = strength × training bookings")
    print(booking_curve.round(3).to_string(index=False))
    section("Full training data check (§16.5) — training data only, no validation or test bookings")
    print(full_check.round(3).to_string(index=False))
    section("Each choice averaged over every grid setting that contains it (edge check excluded, so each choice "
            "is averaged over the same partners)")
    print(effects.round(3).to_string(index=False))
    section(f"Selected vs untuned, per window ({best.Setting})")
    print(per_window.round(3).to_string(index=False))

    # ---------- results page ----------
    money = lambda v: f"€{v:,.2f}"
    three = lambda v: f"{v:.3f}"
    gap = lambda v: f"−€{-v:,.2f}" if v < 0 else f"€{v:,.2f}"
    fmt = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur, "Train MAE": money,
           "MAE Aug–Nov 2016": money, "MAE Dec 2016 – Apr 2017": money, "Gap (val − train)": gap,
           "Change vs untuned": signed_eur, "Training time (s)": three, "Mean MAE": money, "Best MAE": money,
           "Mean gap": gap, "Untuned MAE": money, "Selected MAE": money, "Change": signed_eur,
           "Untuned bias": signed_eur, "Selected bias": signed_eur, "Selected train MAE": money,
           "Selected gap": gap, "α Aug–Nov": lambda v: f"{v:,.1f}", "α Dec–Apr": lambda v: f"{v:,.1f}",
           "α used": lambda v: f"{v:,.1f}", "α per booking": lambda v: f"{v:.5f}", "Bookings": lambda v: f"{int(v):,}",
           "Size of formula (sum of |amounts|)": three, "Year trend (% per year)": lambda v: f"{v:+.1f}%",
           "Training MAE": money, "Lowest prediction (€)": money}
    kpis = "".join([
        kpi("MAE (main metric)", money(best.MAE), f"untuned {money(untuned.MAE)}"),
        kpi("Change vs untuned", signed_eur(best.MAE - untuned.MAE), f"{best.MAE / untuned.MAE - 1:+.1%}"),
        kpi("RMSE", money(best.RMSE), "large errors weigh more"),
        kpi("R²", three(best.R2), "1 = perfect, 0 = predicting the mean"),
        kpi("Bias", signed_eur(best.Bias), "positive = over-predicts"),
        kpi("Training vs validation MAE", f"{money(best['Train MAE'])} / {money(best.MAE)}",
            "learned rows vs future rows"),
        kpi("Settings tried", f"{len(GRID)} + {len(EDGE_GRID)} + {len(CURVE)}",
            "grid + edge check + per-booking penalty, 2 windows each"),
        kpi("Penalty in the final fit", f"α {sel_full['α used']:,.1f}", f"{sel_full.Bookings:,} bookings × strength"),
    ])

    def tip(r):
        return (f"{r.Setting}\nmean MAE €{r.MAE:.2f} (Aug–Nov €{r['MAE Aug–Nov 2016']:.2f} · Dec–Apr "
                f"€{r['MAE Dec 2016 – Apr 2017']:.2f})\nRMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias {signed_eur(r.Bias)}"
                f" · training MAE €{r['Train MAE']:.2f}")

    color = lambda r: "--s1" if r.Setting == best.Setting else ("--s2" if r.Setting == untuned.Setting else "--neutral")
    grid_items = [(r.Setting, r.MAE, tip(r), color(r)) for _, r in summary.iterrows()]
    checks_html = "".join(f"<li><b>{'PASS' if ok else 'FAIL'}</b> {html.escape(n)}</li>" for n, ok in named)
    copy_html = "".join(f"<li>{html.escape(n)}</li>" for n in copy_notes)
    verdict = (f"All {len(named)} checks passed." if not failed
               else f"<b>{len(failed)} check(s) FAILED — do not use these results.</b>")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tuned Linear Regression — grid search</title><style>{CSS} h3 {{ font-size:.95rem; margin:16px 0 4px; }}</style></head>
<body><main>
<h1>ADR Regression — Tuned Linear Regression (grid search)</h1>
<p class="meta">City Hotel (H2.csv) · {len(GRID)} grid settings: target ADR / log(ADR) × combined feature none / room × segment /
room × month × penalty none / Ridge α 1, 10, 100, plus edge check log(ADR) · none · α 300, 1,000, 3,000, plus per-booking penalty 0.001–0.1 · numeric columns standardised · mean of Linear Regression's two
validation windows (L2), Aug 2016 – Apr 2017; test set not used · generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Selected setting: {html.escape(best.Setting)}</h2>
<p class="sub">Rule fixed before the run: the lowest mean validation MAE wins; per-window results and the
training-vs-validation gap are reported, not used to override it. Under decision §16.5 the penalty is defined per
booking, so the final model is the best per-booking setting. Runner-up among them: {html.escape(runner_up.Setting)},
{money(runner_up.MAE)} (€{runner_up.MAE - best.MAE:.2f} behind). Best fixed-α setting for comparison:
{html.escape(best_absolute.Setting)}, {money(best_absolute.MAE)}. In the final fit on all {sel_full.Bookings:,}
training bookings the penalty is α {sel_full['α used']:,.1f}.</p>
{table(per_window, fmt)}</section>

<section><h2>Edge check — penalty strength for log(ADR) · none, fixed α</h2>
<p class="sub">α 100 was the largest value in the grid and won, so 300, 1,000 and 3,000 were added. If the best α is now
inside the range (larger values get worse), the edge is resolved.</p>
{table(alpha_curve, fmt)}</section>

<section><h2>Per-booking penalty (§16.5) — log(ADR) · none</h2>
<p class="sub">Ridge adds the same α to a sum over all training bookings, so a fixed α is weaker on more data. Here
α = strength × training bookings, so a strength means the same in both windows and in the final fit.</p>
{table(booking_curve, fmt)}</section>

<section><h2>Full training data check (§16.5)</h2>
<p class="sub">The selected setting and the best fixed-α setting fitted on each window's training data and on all
training bookings before May 2017 (training data only; no validation or test bookings). With a per-booking penalty the
penalty per booking stays the same as the data grows; with a fixed α it falls.</p>
{table(full_check, fmt)}</section>

<section><h2>All {len(SETTINGS)} settings — mean validation MAE</h2>
<p class="sub">Lower is better. Blue = selected, orange = untuned model (same as "ADR · none · no penalty").
Hover a bar for both windows and all metrics.</p>
{bar_chart(grid_items, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}", label_w=330, row_h=30)}</section>

<section><h2>Full results table</h2>
<p class="sub">Gap = validation MAE − training MAE (how much worse on later bookings than on the ones learned from).</p>
{table(summary[cols], fmt)}</section>

<section><h2>Each choice averaged over every grid setting that contains it</h2>
<p class="sub">Shows which part of the grid matters. Mean gap: if a penalty fixed overfitting, the gap would shrink
as α grows.</p>
{table(effects, fmt)}</section>

<section><h2>Verification</h2><p class="sub">{verdict}</p><ul>{checks_html}</ul></section>
<section><h2>Shared files</h2><ul>{copy_html}</ul></section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"\nPer-window grid results saved: {GRID_CSV}")
    print(f"HTML written to: {OUT}")


if __name__ == "__main__":
    main()
