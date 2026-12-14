"""Random Forest with and without PCA (report §15.10, project spec §9) — validation windows only.

Decisions: P1 = try both input preparations before PCA (A: scale every encoded column; B: scale the 9 number columns
only, category flags stay 0/1). P2 = keep enough components for 80 / 90 / 95 / 99% of the spread, chosen by the lowest
mean validation MAE. P3 = run both the untuned forest (defaults) and the frozen final tuned settings, each compared
with the same forest without PCA.

PCA sits inside the pipeline, so it is refitted on each window's training bookings only. The May-Aug 2017 test set is
NOT used, and the frozen final forest (random_forest_tuned.FINAL_PARAMS) is not changed.
Prints everything and writes random_forest_pca_results.html and random_forest_pca_grid.csv.

Run from this folder:  python random_forest_pca.py
"""
import html
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import baselines as bl
import preprocessing as pp
from preprocessing_report import CSS, bar_chart, kpi, table
from random_forest_tuned import FINAL_PARAMS, N_TREES

OUT = pp.HERE / "random_forest_pca_results.html"
GRID_CSV = pp.HERE / "random_forest_pca_grid.csv"
LEVELS = [0.80, 0.90, 0.95, 0.99]           # P2: share of the spread kept
PREPARATIONS = {"A": "scale every column", "B": "scale number columns only"}
FORESTS = {"Untuned": {}, "Tuned (final settings)": {"n_estimators": N_TREES, **FINAL_PARAMS}}
# Validation MAE of the two forests without PCA, from the report (§14.2 and §15.7); reproduced here as a check
REPORTED_NO_PCA = {"Untuned": 17.44, "Tuned (final settings)": 15.68}
METRICS = ["MAE", "RMSE", "R2", "Bias"]
CHECKS = []


def check(name, ok, detail):
    CHECKS.append({"Check": name, "Result": detail, "Status": "PASS" if ok else "FAIL"})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def prepared(prep):
    """Encoded inputs ready for PCA. A: the forest's own encoder, then every column scaled.
    B: same columns in the same order, but only the 9 number columns (month 0-11 included) are scaled."""
    if prep == "A":
        return Pipeline([("encode", pp.build_preprocessor()), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), pp.ONE_HOT),
        ("agent", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=pp.AGENT_MIN_BOOKINGS,
                                sparse_output=False), ["Agent"]),
        ("month", Pipeline([("order", OrdinalEncoder(categories=[pp.MONTHS])), ("scale", StandardScaler())]),
         ["ArrivalDateMonth"]),
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), pp.NUMERIC),
    ])


def make(forest, prep=None, level=None):
    """One pipeline: inputs -> (scaling -> PCA) -> forest. Without prep/level it is the forest without PCA."""
    rf = RandomForestRegressor(random_state=pp.RANDOM_STATE, n_jobs=-1, **FORESTS[forest])
    if prep is None:
        return Pipeline([("prep", pp.build_preprocessor()), ("rf", rf)])
    return Pipeline([("prep", prepared(prep)),
                     ("pca", PCA(n_components=level, svd_solver="full", random_state=pp.RANDOM_STATE)),
                     ("rf", rf)])


def plain_mae(y, p):
    return float(np.sum(np.abs(np.asarray(p, float) - np.asarray(y, float))) / len(y))


def run(windows):
    rows = []
    versions = [(f, None, None) for f in FORESTS] + [(f, p, lv) for f in FORESTS for p in PREPARATIONS for lv in LEVELS]
    for k, (forest, prep, level) in enumerate(versions, 1):
        for window, X_fit, y_fit, X_val, y_val in windows:
            t0 = time.perf_counter()
            model = make(forest, prep, level).fit(X_fit, y_fit)
            secs = time.perf_counter() - t0
            pred = model.predict(X_val)
            scores = bl.regression_scores(y_val, pred)
            row = {"Forest": forest, "Preparation": prep or "no PCA", "Kept": level, "Window": window,
                   "Components": None, "Spread kept": None, **scores, "Training rows": len(y_fit),
                   "Fit seconds": secs, "Plain MAE": plain_mae(y_val, pred)}
            if prep:
                pca = model.named_steps["pca"]
                row.update({"Components": int(pca.n_components_),
                            "Spread kept": float(pca.explained_variance_ratio_.sum()),
                            "PCA rows": int(pca.n_samples_), "Input columns": int(pca.n_features_in_)})
            rows.append(row)
        last = rows[-1]
        label = "no PCA" if prep is None else f"{prep} · {level:.0%} · {last['Components']} components"
        mean = np.mean([r["MAE"] for r in rows[-len(windows):]])
        print(f"  [{k:2d}/{len(versions)}] {forest:<24} {label:<30} mean MAE €{mean:.3f}")
    return pd.DataFrame(rows)


def spread_curve(X, y):
    """Explained variance on all 41,089 training bookings (arrivals before May 2017), for reporting only."""
    out, first = [], {}
    for prep in PREPARATIONS:
        Z = prepared(prep).fit_transform(X, y)
        ratio = PCA(svd_solver="full", random_state=pp.RANDOM_STATE).fit(Z).explained_variance_ratio_
        cum = np.cumsum(ratio)
        first[prep] = ratio
        out.append({"Preparation": f"{prep}: {PREPARATIONS[prep]}", "Input columns": Z.shape[1],
                    **{f"Components for {lv:.0%}": int(np.searchsorted(cum, lv) + 1) for lv in LEVELS},
                    "1st component": ratio[0], "First 5 together": cum[4]})
    return pd.DataFrame(out), first


def main():
    raw = pp.load_data()
    cleaned, _, _ = pp.clean_target(raw)
    train, _ = pp.split_train_test(cleaned)  # the test part is deliberately thrown away here
    windows = []
    for window, fit, val in pp.time_validation_folds(train):
        X_fit, y_fit = pp.prepare_features(fit)
        X_val, y_val = pp.prepare_features(val)
        windows.append((window, X_fit, y_fit, X_val, y_val))

    section("Explained variance — all training bookings before May 2017 (duplicates dropped)")
    full = pp.drop_training_duplicates(train)
    X_full, y_full = pp.prepare_features(full)
    curve, ratios = spread_curve(X_full, y_full)
    print(f"{len(full):,} training bookings")
    print(curve.round(3).to_string(index=False))

    section("Validation runs — 3 windows, 2 forests × (no PCA + 2 preparations × 4 levels)")
    t0 = time.perf_counter()
    res = run(windows)
    print(f"Total run time {time.perf_counter() - t0:.0f} s")
    res.drop(columns=["Plain MAE"]).to_csv(GRID_CSV, index=False)

    keys = ["Forest", "Preparation", "Kept"]
    mean = (res.fillna({"Kept": 0}).groupby(keys, sort=False)
            .agg(**{m: (m, "mean") for m in METRICS}, Components=("Components", "mean"),
                 Spread=("Spread kept", "mean"), Seconds=("Fit seconds", "mean"))
            .reset_index())
    mean["Version"] = [("no PCA" if p == "no PCA" else f"PCA {p} · {k:.0%}") for p, k in zip(mean.Preparation, mean.Kept)]

    section("Checks")
    check("Every window ends before the test period",
          all(w[3].index.isin(train.index).all() for w in windows) and train.ArrivalDate.max() < pd.Timestamp(pp.TEST_START),
          f"last validation arrival {train.ArrivalDate.max():%Y-%m-%d}")
    check("Every version scored once on each of the 3 windows", (res.groupby(keys, dropna=False).size() == 3).all(),
          f"{len(res)} runs")
    check("MAE equals the plain formula (sum of |error| / bookings)", np.allclose(res.MAE, res["Plain MAE"]),
          f"largest difference {np.abs(res.MAE - res['Plain MAE']).max():.1e}")
    pca_rows = res[res.Preparation != "no PCA"]
    check("PCA fitted on each window's training bookings only", (pca_rows["PCA rows"] == pca_rows["Training rows"]).all(),
          "PCA rows = window training rows in every run")
    check("Kept spread reaches the requested level", (pca_rows["Spread kept"] >= pca_rows.Kept - 1e-12).all(),
          f"lowest margin {(pca_rows['Spread kept'] - pca_rows.Kept).min():+.4f}")
    more = pca_rows.sort_values("Kept").groupby(["Forest", "Preparation", "Window"]).Components.apply(
        lambda s: s.is_monotonic_increasing).all()
    check("More spread kept -> at least as many components", bool(more), "in every window")
    for forest, value in REPORTED_NO_PCA.items():
        got = mean[(mean.Forest == forest) & (mean.Preparation == "no PCA")].MAE.iloc[0]
        check(f"{forest} without PCA reproduces the report", round(got, 2) == value, f"€{got:.3f} (report €{value:.2f})")

    section("Mean over the 3 validation windows")
    show = mean[["Forest", "Version", "Components", "Spread", *METRICS, "Seconds"]]
    print(show.round(3).to_string(index=False))
    summary = []
    for forest in FORESTS:
        part = mean[mean.Forest == forest]
        base = part[part.Preparation == "no PCA"].iloc[0]
        best = part[part.Preparation != "no PCA"].sort_values("MAE").iloc[0]
        summary.append({"Forest": forest, "Without PCA": base.MAE, "Best PCA version": best.Version,
                        "Components (mean)": best.Components, "Best PCA MAE": best.MAE,
                        "Change": best.MAE - base.MAE, "Change %": (best.MAE - base.MAE) / base.MAE})
    summary = pd.DataFrame(summary)
    section("With vs without PCA")
    print(summary.round(3).to_string(index=False))
    per_window = res.pivot_table(index=["Forest", "Preparation", "Kept"], columns="Window", values="MAE", dropna=False,
                                 sort=False).reset_index()
    write_html(curve, ratios, mean, summary, res, per_window)
    failed = [c["Check"] for c in CHECKS if c["Status"] == "FAIL"]
    section("Summary")
    print(f"{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    print(f"Results in {GRID_CSV.name}; HTML written to {OUT.name}")


def variance_chart(ratios, width=820, height=340, max_comp=96):
    """Cumulative share of the spread kept by the first k components, one line per preparation (training bookings)."""
    left, right, top, bottom = 52, 150, 14, 40
    pw, ph = width - left - right, height - top - bottom
    X = lambda k: left + pw * (k - 1) / (max_comp - 1)  # noqa: E731
    Y = lambda v: top + ph * (1 - v)  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    for t in np.arange(0, 1.0001, 0.2):
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{left - 8}" y="{Y(t):.1f}" class="tick" text-anchor="end" dominant-baseline="central">{t:.0%}</text>')
    for lv in LEVELS:
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(lv):.1f}" y2="{Y(lv):.1f}" class="axis" stroke-dasharray="4 4"/>')
    for k in [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, max_comp]:
        out.append(f'<text x="{X(k):.1f}" y="{height - 20}" class="tick" text-anchor="middle">{k}</text>')
    out.append(f'<text x="{left + pw / 2:.1f}" y="{height - 4}" class="tick" text-anchor="middle">number of components kept</text>')
    for prep, color in [("A", "--s2"), ("B", "--s1")]:
        cum = np.cumsum(ratios[prep])[:max_comp]
        pts = " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in enumerate(cum, 1))
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({color})" stroke-width="2.5" stroke-linejoin="round"/>')
        for lv in LEVELS:
            k = int(np.searchsorted(cum, lv) + 1)
            out.append(f'<g class="mark"><title>{prep}: {k} components keep {cum[k - 1]:.1%} (target {lv:.0%})</title>'
                       f'<circle cx="{X(k):.1f}" cy="{Y(cum[k - 1]):.1f}" r="5" fill="var({color})" class="ring"/></g>')
        out.append(f'<text x="{left + pw + 10}" y="{Y(cum[min(len(cum), max_comp) - 1]) + (12 if prep == "A" else -12):.1f}" '
                   f'class="lbl" dominant-baseline="central">{prep}: {PREPARATIONS[prep]}</text>')
    out.append("</svg>")
    return "".join(out)


def write_html(curve, ratios, mean, summary, res, per_window):
    eur = lambda v: f"€{v:.2f}"  # noqa: E731
    pct = lambda v: f"{v:.1%}"  # noqa: E731
    colors = {"no PCA": "--s1"}
    charts = []
    for forest in FORESTS:
        part = mean[mean.Forest == forest]
        bars = [(r.Version + ("" if r.Preparation == "no PCA" else f" ({r.Components:.0f} comp.)"), r.MAE,
                 f"MAE €{r.MAE:.3f}, RMSE {r.RMSE:.2f}, R² {r.R2:.3f}, bias {r.Bias:+.2f}",
                 colors.get(r.Preparation, "--s2" if r.Preparation == "A" else "--neutral"))
                for r in part.itertuples()]
        charts.append(f"<h2 style='margin-top:18px'>{html.escape(forest)} forest</h2>"
                      f"{bar_chart(bars, eur, lambda t: f'€{t:.0f}', label_w=300)}")
    first = pd.DataFrame({"Component": range(1, 11), **{f"{p}: {PREPARATIONS[p]}": ratios[p][:10] for p in PREPARATIONS}})
    mean_cols = ["Forest", "Version", "Components", "Spread", *METRICS, "Seconds"]
    fmt = {"MAE": eur, "RMSE": eur, "Bias": lambda v: f"{v:+.2f}", "R2": lambda v: f"{v:.3f}",
           "Spread": lambda v: "—" if pd.isna(v) else pct(v), "Components": lambda v: "—" if pd.isna(v) else f"{v:.1f}",
           "Seconds": lambda v: f"{v:.1f}"}
    wcols = [c for c in per_window.columns if c not in ("Forest", "Preparation", "Kept")]
    passed = sum(c["Status"] == "PASS" for c in CHECKS)
    kpis = "".join(kpi(f"{r.Forest} forest", eur(r["Best PCA MAE"]),
                       f"best PCA ({html.escape(r['Best PCA version'])}) vs {eur(r['Without PCA'])} without PCA")
                   for _, r in summary.iterrows())
    body = f"""
<h1>ADR Regression — Random Forest with and without PCA</h1>
<p class="meta">3 time-based validation windows (May 2016 – Apr 2017) · PCA refitted inside each window's pipeline on its
training bookings · test set not used · generated {datetime.now():%Y-%m-%d %H:%M}</p>
<div class="kpis">{kpis}{kpi("Checks passed", f"{passed} / {len(CHECKS)}", "listed at the bottom")}</div>
<section><h2>With vs without PCA</h2><p class="sub">Best PCA version of each forest (lowest mean validation MAE) against
the same forest on the original 96 columns.</p>{table(summary, {"Without PCA": eur, "Best PCA MAE": eur,
 "Change": lambda v: f"{'+' if v >= 0 else '−'}€{abs(v):.2f}", "Change %": lambda v: f"{v:+.1%}",
 "Components (mean)": lambda v: f"{v:.1f}"})}</section>
<section><h2>Mean validation MAE of every version</h2><p class="sub">Blue: no PCA. Orange: preparation A (every column
scaled). Grey: preparation B (number columns scaled, category flags 0/1). Percentages = share of the spread kept.</p>
{"".join(charts)}</section>
<section><h2>Explained variance (all 41,089 training bookings)</h2><p class="sub">Components needed to keep each share
of the spread, and the share captured by the first components. Dashed lines: 80 / 90 / 95 / 99%; dots: the
component counts tried.</p>
{variance_chart(ratios)}
{table(curve, {"1st component": pct, "First 5 together": pct})}
<details><summary>First 10 components, share of the spread</summary>{table(first, {c: pct for c in first.columns[1:]})}</details></section>
<section><h2>All versions (mean of 3 windows)</h2>{table(mean[mean_cols], fmt)}
<details><summary>MAE per window</summary>{table(per_window, {**{c: eur for c in wcols}, "Kept": lambda v: "—" if pd.isna(v) else pct(v)})}</details></section>
<section><h2>Checks</h2>{table(pd.DataFrame(CHECKS))}</section>
"""
    OUT.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Random Forest with and without PCA'
                   f"</title><style>{CSS}</style></head><body><main>{body}</main></body></html>", encoding="utf-8")


if __name__ == "__main__":
    main()
