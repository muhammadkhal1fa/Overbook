"""Builds preprocessing_results.html: what each preprocessing step changed, measured with a default Random Forest.

Every step is evaluated on the three pre-test validation windows; the test set is never touched here.
"""
import html
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import preprocessing as pp

OUT = pp.HERE / "preprocessing_results.html"

# Booking-time columns that were candidates before decision 2 removed them for adding no value
EXTRA = ["Babies", "Company", "CustomerType", "PreviousCancellations", "IsRepeatedGuest", "ArrivalDateDayOfMonth"]
ALL_CANDIDATES = pp.FEATURES + EXTRA

# (label, training rows, drop duplicates?, columns, encoding) — each step adds one decision to the previous one
STAGES = [
    (f"Raw data · {len(ALL_CANDIDATES)} columns · simple codes", "raw", False, ALL_CANDIDATES, "simple"),
    ("+ Target cleaning (decision 3)", "clean", False, ALL_CANDIDATES, "simple"),
    ("+ Training duplicates dropped (decision 4)", "clean", True, ALL_CANDIDATES, "simple"),
    ("+ 14 selected features (decision 2)", "clean", True, pp.FEATURES, "simple"),
    ("+ Final encoding (decision 6)", "clean", True, pp.FEATURES, "final"),
]
DUMMY = "Dummy: always predicts training mean"


def forest():
    return RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=pp.RANDOM_STATE)


def simple_features(df, cols):
    X = df[cols].copy()
    for col in ("Agent", "Company"):
        if col in X:
            X[col] = df[col].map(lambda a: "none" if pd.isna(a) else str(int(a)))
    return X


def simple_model(X):
    """Every text column becomes an integer code (alphabetical) — the no-thought baseline encoding."""
    text = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in X.columns if c not in text]
    prep = ColumnTransformer([
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), text),
        ("numeric", SimpleImputer(strategy="median"), numeric)])
    return Pipeline([("prep", prep), ("rf", forest())])


def scores(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p), "Bias": float(np.mean(p) - np.mean(y))}


def evaluate(raw, cleaned):
    rows, monthly = [], []
    for start, end in pp.VALIDATION_WINDOWS:
        val = cleaned[(cleaned.ArrivalDate >= start) & (cleaned.ArrivalDate < end)]
        y = val[pp.TARGET]
        window = f"{start[:7]} → {pd.Timestamp(end) - pd.Timedelta(days=1):%Y-%m}"
        for i, (label, source, dedupe, cols, encoding) in enumerate(STAGES):
            tr = raw if source == "raw" else cleaned
            tr = tr[tr.ArrivalDate < start]
            if dedupe:
                tr = pp.drop_training_duplicates(tr)
            if encoding == "simple":
                X_tr = simple_features(tr, cols)
                p = simple_model(X_tr).fit(X_tr, tr[pp.TARGET]).predict(simple_features(val, cols))
            else:
                X_tr, y_tr = pp.prepare_features(tr)
                p = Pipeline([("prep", pp.build_preprocessor()), ("rf", forest())]).fit(X_tr, y_tr) \
                    .predict(pp.prepare_features(val)[0])
                monthly.append(pd.DataFrame({"month": val.ArrivalDate.dt.to_period("M"), "actual": y.values, "pred": p}))
                rows.append({"order": -1, "Step": DUMMY, "Window": window, "Training rows": len(tr),
                             **scores(y, np.full(len(y), y_tr.mean()))})
            rows.append({"order": i, "Step": label, "Window": window, "Training rows": len(tr), **scores(y, p)})
            print(f"{window}  {label:48s} MAE {rows[-1]['MAE']:.2f}", flush=True)
    return pd.DataFrame(rows), pd.concat(monthly)


# ---------- SVG charts (hover a mark for its exact values) ----------

def nice_ticks(vmax, n=5):
    rough = vmax / n
    mag = 10 ** np.floor(np.log10(rough))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= rough)
    return list(np.arange(0, vmax + 1e-9, step))


def bar_chart(items, fmt, axis_fmt, width=820, label_w=330, row_h=36):
    """items: (label, value, tooltip, css color var)."""
    vmax = max(v for _, v, _, _ in items) * 1.12
    plot_w = width - label_w - 80
    h = row_h * len(items) + 28
    out = [f'<svg viewBox="0 0 {width} {h}" class="chart" role="img">']
    for t in nice_ticks(vmax):
        x = label_w + plot_w * t / vmax
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{h - 26}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{h - 8}" class="tick" text-anchor="middle">{axis_fmt(t)}</text>')
    for i, (label, v, tip, color) in enumerate(items):
        y = i * row_h + 4
        bar_h = row_h - 12
        w = max(plot_w * v / vmax, 2)
        out.append(f'<g class="mark"><title>{html.escape(tip)}</title>'
                   f'<rect x="0" y="{y - 4}" width="{width}" height="{row_h}" class="hit"/>'
                   f'<text x="{label_w - 12}" y="{y + bar_h / 2}" class="lbl" text-anchor="end" dominant-baseline="central">{html.escape(label)}</text>'
                   f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4" fill="var({color})"/>'
                   f'<text x="{label_w + w + 8:.1f}" y="{y + bar_h / 2}" class="val" dominant-baseline="central">{fmt(v)}</text></g>')
    out.append(f'<line x1="{label_w}" x2="{label_w}" y1="0" y2="{h - 26}" class="axis"/></svg>')
    return "".join(out)


def line_chart(xlabels, series, tips, width=820, height=320):
    """series: (name, values, css color var). tips: one tooltip per x position."""
    left, right, top, bottom = 52, 100, 14, 36
    allv = [v for _, s, _ in series for v in s]
    lo, hi = np.floor(min(allv) / 20) * 20, np.ceil(max(allv) / 20) * 20
    pw, ph = width - left - right, height - top - bottom
    X = lambda i: left + pw * i / (len(xlabels) - 1)
    Y = lambda v: top + ph * (1 - (v - lo) / (hi - lo))
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    for t in np.arange(lo, hi + 1e-9, 20):
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{left - 8}" y="{Y(t):.1f}" class="tick" text-anchor="end" dominant-baseline="central">€{t:.0f}</text>')
    for i, lab in enumerate(xlabels):
        out.append(f'<text x="{X(i):.1f}" y="{height - 12}" class="tick" text-anchor="middle">{lab}</text>')
    for name, vals, color in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({color})" stroke-width="2" stroke-linejoin="round"/>')
        out += [f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" fill="var({color})" class="ring"/>' for i, v in enumerate(vals)]
        out.append(f'<text x="{X(len(vals) - 1) + 10:.1f}" y="{Y(vals[-1]):.1f}" class="lbl" dominant-baseline="central">{name}</text>')
    step = pw / (len(xlabels) - 1)
    for i, tip in enumerate(tips):
        out.append(f'<g class="col"><title>{html.escape(tip)}</title>'
                   f'<rect x="{X(i) - step / 2:.1f}" y="{top}" width="{step:.1f}" height="{ph}" class="hit"/>'
                   f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{top}" y2="{top + ph}" class="cross"/></g>')
    out.append("</svg>")
    return "".join(out)


def histogram(values, color, note, width=400, height=230):
    edges = np.arange(0, 410, 10)
    counts, _ = np.histogram(np.clip(values, 0, 399.9), edges)
    left, bottom, top = 46, 32, 10
    pw, ph = width - left - 24, height - top - bottom
    ymax = counts.max() * 1.08
    bw = pw / len(counts)
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    for t in nice_ticks(ymax, 4):
        y = top + ph * (1 - t / ymax)
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{y:.1f}" class="tick" text-anchor="end" dominant-baseline="central">{t:,.0f}</text>')
    for i, c in enumerate(counts):
        h = ph * c / ymax
        out.append(f'<g class="mark"><title>€{edges[i]:.0f}–{edges[i + 1]:.0f}: {c:,} bookings</title>'
                   f'<rect x="{left + i * bw:.1f}" y="{top}" width="{bw:.1f}" height="{ph}" class="hit"/>'
                   f'<rect x="{left + i * bw + 1:.1f}" y="{top + ph - h:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" rx="1.5" fill="var({color})"/></g>')
    for v in (0, 100, 200, 300, 400):
        out.append(f'<text x="{left + pw * v / 400:.1f}" y="{height - 12}" class="tick" text-anchor="middle">€{v}</text>')
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" class="axis"/></svg>'
               f'<p class="note">{note}</p>')
    return "".join(out)


def table(df, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(
        f"<td>{fmt[c](v) if c in fmt else html.escape(str(v))}</td>" for c, v in row.items()) + "</tr>"
                   for _, row in df.iterrows())
    return f'<div class="tbl-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def signed_eur(v):
    return f"{'+' if v >= 0 else '−'}€{abs(v):.2f}"


def kpi(label, value, sub):
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'


CSS = """
:root { color-scheme: light; --bg:#f9f9f9; --card:#ffffff; --fg:#191919; --muted:#666666; --grid:#e7e7e7;
        --axis:#c2c2c2; --border:rgba(11,11,11,0.10); --s1:#257de0; --s2:#f47230; --neutral:#a3a3a3; }
@media (prefers-color-scheme: dark) {
  :root { color-scheme: dark; --bg:#0b0b0b; --card:#191919; --fg:#efefef; --muted:#9c9c9c; --grid:#303030;
          --axis:#474747; --border:rgba(255,255,255,0.10); --s1:#338ced; --s2:#e76624; --neutral:#6b6b6b; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:900px; margin:0 auto; padding:32px 20px 64px; }
h1 { font-size:1.6rem; margin:0 0 4px; }
h2 { font-size:1.1rem; margin:0 0 4px; }
.meta, .note, .sub { color:var(--muted); }
.sub { margin:0 0 14px; font-size:.92rem; }
.note { font-size:.85rem; margin:6px 0 0; }
section { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 22px; margin-top:20px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-top:20px; }
.kpi { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }
.kpi-label { color:var(--muted); font-size:.85rem; }
.kpi-value { font-size:1.7rem; font-weight:600; margin:2px 0; }
.kpi-sub { color:var(--muted); font-size:.82rem; }
.chart { width:100%; height:auto; display:block; font-family:inherit; }
.chart .grid { stroke:var(--grid); stroke-width:1; }
.chart .axis { stroke:var(--axis); stroke-width:1; }
.chart .tick { fill:var(--muted); font-size:11px; font-variant-numeric:tabular-nums; }
.chart .lbl { fill:var(--fg); font-size:13px; }
.chart .val { fill:var(--fg); font-size:12.5px; font-variant-numeric:tabular-nums; }
.chart .hit { fill:transparent; }
.chart .ring { stroke:var(--card); stroke-width:2; }
.chart .mark:hover .hit { fill:var(--grid); fill-opacity:.45; }
.chart .cross { stroke:var(--axis); stroke-width:1; opacity:0; }
.chart .col:hover .cross { opacity:1; }
.legend { display:flex; gap:18px; font-size:.88rem; color:var(--muted); margin:0 0 6px; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }
.two { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:18px; }
.tbl-wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:.9rem; font-variant-numeric:tabular-nums; }
th, td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--grid); white-space:nowrap; }
th { color:var(--muted); font-weight:600; }
tbody tr:hover { background:var(--bg); }
details summary { cursor:pointer; color:var(--muted); margin-top:12px; }
"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    raw = pp.load_data()
    cleaned, rules, remove = pp.clean_target(raw)
    train, _ = pp.split_train_test(cleaned)
    train_fit = pp.drop_training_duplicates(train)
    n_encoded = len(pp.build_preprocessor().fit(pp.prepare_features(train_fit)[0]).get_feature_names_out())

    results, monthly = evaluate(raw, cleaned)
    summary = (results.groupby(["order", "Step"], sort=True)[["MAE", "RMSE", "R2", "Bias", "Training rows"]]
               .mean().reset_index())
    final = summary.iloc[-1]
    dummy = summary.iloc[0]
    first = summary.iloc[1]

    # KPI row
    kpis = "".join([
        kpi("MAE (final pipeline)", f"€{final.MAE:.2f}", f"from €{first.MAE:.2f} on raw data"),
        kpi("RMSE", f"€{final.RMSE:.2f}", f"from €{first.RMSE:.2f} on raw data"),
        kpi("R²", f"{final.R2:.3f}", f"from {first.R2:.3f} on raw data"),
        kpi("Bias (mean pred − mean true)", signed_eur(final.Bias), "negative = under-predicts"),
        kpi("Better than Dummy by", f"{1 - final.MAE / dummy.MAE:.0%}", f"Dummy MAE €{dummy.MAE:.2f}"),
    ])

    def tip(r):
        return (f"{r.Step}\nMAE €{r.MAE:.2f} · RMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias {signed_eur(r.Bias)}"
                f"\nmean training rows {r['Training rows']:,.0f}")

    mae_items = [(r.Step, r.MAE, tip(r), "--neutral" if r.order < 0 else "--s1") for _, r in summary.iterrows()]
    r2_items = [(r.Step, max(r.R2, 0), tip(r), "--neutral" if r.order < 0 else "--s1") for _, r in summary.iterrows()]

    metric_tbl = summary.drop(columns="order").assign(**{"Training rows": summary["Training rows"].round().astype(int)})
    money = lambda v: f"€{v:,.2f}"
    metric_html = table(metric_tbl, {"MAE": money, "RMSE": money, "R2": lambda v: f"{v:.3f}",
                                     "Bias": signed_eur, "Training rows": lambda v: f"{v:,}"})
    per_window = results.sort_values(["Window", "order"]).drop(columns="order")
    per_window_html = table(per_window, {"MAE": money, "RMSE": money, "R2": lambda v: f"{v:.3f}",
                                         "Bias": signed_eur, "Training rows": lambda v: f"{v:,}"})

    # Actual vs predicted by month (final pipeline, the three validation windows)
    m = monthly.groupby("month").agg(actual=("actual", "mean"), pred=("pred", "mean"), n=("actual", "size"))
    xl = [p.strftime("%b %y") for p in m.index]
    tips = [f"{p.strftime('%B %Y')} · {r.n:,} bookings\nActual mean €{r.actual:.1f}\nPredicted mean €{r.pred:.1f}"
            f"\nGap {signed_eur(r.pred - r.actual)}" for p, r in m.iterrows()]
    monthly_svg = line_chart(xl, [("Actual", m.actual.round(1).tolist(), "--s1"),
                                  ("Predicted", m.pred.round(1).tolist(), "--s2")], tips)

    # Data pipeline row counts
    funnel = [("Rows loaded", len(raw)), ("After target cleaning", len(cleaned)),
              ("Training period (before 2017-05-01)", len(train)),
              ("Training after dropping duplicates", len(train_fit))]
    funnel_svg = bar_chart([(lab, v, f"{lab}: {v:,} rows", "--s1") for lab, v in funnel],
                           lambda v: f"{v:,.0f}", lambda t: f"{t / 1000:.0f}k", label_w=290)

    rules_tbl = pd.DataFrame({"Rule": list(rules), "Rows matching": [int(v.sum()) for v in rules.values()]})
    rules_tbl.loc[len(rules_tbl)] = ["Removed in total (rules overlap)", int(remove.sum())]

    stats = pd.DataFrame({"": ["Before cleaning", "After cleaning"],
                          "Rows": [len(raw), len(cleaned)],
                          "Mean": [raw.ADR.mean(), cleaned.ADR.mean()],
                          "Median": [raw.ADR.median(), cleaned.ADR.median()],
                          "Std": [raw.ADR.std(), cleaned.ADR.std()],
                          "Min": [raw.ADR.min(), cleaned.ADR.min()],
                          "Max": [raw.ADR.max(), cleaned.ADR.max()],
                          "Skewness": [raw.ADR.skew(), cleaned.ADR.skew()]})
    stats_html = table(stats, {"Rows": lambda v: f"{v:,}", **{c: money for c in ["Mean", "Median", "Std", "Min", "Max"]},
                               "Skewness": lambda v: f"{v:.2f}"})

    folds = pd.DataFrame([{"Validation window": n, "Training rows (deduplicated)": len(f), "Validation rows": len(v)}
                          for n, f, v in pp.time_validation_folds(train)])

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ADR Regression — Preprocessing Results</title><style>{CSS}</style></head>
<body><main>
<h1>ADR Regression — Preprocessing Results</h1>
<p class="meta">City Hotel (H2.csv) · Random Forest, scikit-learn defaults, random_state 42 · scores averaged over 3 time-based
validation windows (May 2016 – Apr 2017) · test set (May–Aug 2017) not used · generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Validation MAE after each preprocessing step</h2>
<p class="sub">Each bar adds one decision to the bar above it. Lower is better. Hover a bar for RMSE, R² and bias.</p>
{bar_chart(mae_items, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}")}
<p class="note">Steps are cumulative, so each step's effect is measured given the steps before it.
All versions are scored on the same cleaned validation rows.</p></section>

<section><h2>Validation R² after each preprocessing step</h2>
<p class="sub">Share of ADR variation explained (1 = perfect, 0 = no better than the mean).</p>
{bar_chart(r2_items, lambda v: f"{v:.3f}", lambda t: f"{t:.1f}")}</section>

<section><h2>All metrics by step</h2>
<p class="sub">Mean over the three validation windows. Bias = mean prediction − mean actual ADR.</p>
{metric_html}
<details><summary>Per-window results</summary>{per_window_html}</details></section>

<section><h2>Mean actual vs predicted ADR by arrival month (final pipeline)</h2>
<div class="legend"><span><i style="background:var(--s1)"></i>Actual</span><span><i style="background:var(--s2)"></i>Predicted</span></div>
{monthly_svg}
<p class="note">Each month is predicted by a model trained only on earlier arrivals. Predictions stay below actual prices in most months, most of all when prices rise
(summer 2016, April 2017): the forest cannot predict prices above those it has seen (decision 7).</p></section>

<section><h2>ADR distribution before and after target cleaning</h2>
<div class="two"><div><p class="sub">Before · {len(raw):,} rows</p>
{histogram(raw.ADR, "--neutral", "Values above €400 are drawn in the last bin; the €5,400 error is among them.")}</div>
<div><p class="sub">After · {len(cleaned):,} rows</p>
{histogram(cleaned.ADR, "--s1", "€0 bookings, Complementary stays and invalid rows removed.")}</div></div>
{stats_html}</section>

<section><h2>Rows removed by each cleaning rule (decision 3)</h2>
{table(rules_tbl, {"Rows matching": lambda v: f"{v:,}"})}</section>

<section><h2>Rows at each stage of the data pipeline</h2>
{funnel_svg}
<p class="note">Test set: {len(cleaned[(cleaned.ArrivalDate >= pp.TEST_START) & (cleaned.ArrivalDate < pp.TEST_END)]):,}
rows (May–Aug 2017), kept with duplicates and used once at the end.</p></section>

<section><h2>Final feature set and encoding</h2>
<p class="sub">{len(pp.FEATURES)} features → {n_encoded} model columns.</p>
{table(pd.DataFrame({
        "Feature(s)": ["ReservedRoomType, MarketSegment, DistributionChannel, Meal", "Agent", "ArrivalDateMonth",
                       ", ".join(pp.NUMERIC)],
        "Encoding": ["One-hot", f"One-hot; agents with < {pp.AGENT_MIN_BOOKINGS} training bookings or unseen → one shared column; NULL → none",
                     "Calendar order (January = 0 … December = 11)", "Unchanged; Children: median imputation (4 missing)"]}))}
</section>

<section><h2>Time-based validation windows (decision 5)</h2>
{table(folds, {"Training rows (deduplicated)": lambda v: f"{v:,}", "Validation rows": lambda v: f"{v:,}"})}</section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"HTML written to: {OUT}")


if __name__ == "__main__":
    main()
