
import html
import json
import sys
import time
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestRegressor # random forest algorithm
from sklearn.model_selection import ParameterGrid # generates every possible combination of hyperparameters
from sklearn.pipeline import Pipeline

import baselines as bl
import preprocessing as pp
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table
from random_forest_untuned import untuned_forest # impoer the untuned model we made to compare

OUT = pp.HERE / "random_forest_tuned_results.html"
CACHE = pp.HERE / "random_forest_tuning_grid.csv"
N_TREES = 300 # we use 300 trees
GRID = {
    "max_features": [1.0, 0.5, 0.33, 0.2, "sqrt", 0.07, 0.05],
    "min_samples_leaf": [1, 2, 5],
    "max_depth": [None, 30, 15], # deeper may lead to overfitting
    "max_samples": [None, 0.8, 0.5], # training samples
}
# so 180 combinations=7x3x3x3
# Edge check: the best grid value of max_features (0.05, about 3-4 columns) was the smallest one tried,
# fixed at the values every top grid result used (leaves of 1 booking, no max_samples limit).
EDGE_GRID = {
    "max_features": [1, 2, 3],
    "min_samples_leaf": [1],
    "max_depth": [None, 30],
    "max_samples": [None],
}
#i did it because the best values where the smallest so we tested 1 , 2 ,3
FINAL_PARAMS = {"max_depth": 30, "max_features": 2, "max_samples": None, "min_samples_leaf": 1} #final hyper parameters
SETTINGS = list(GRID)
VAL = ["MAE", "RMSE", "R2", "Bias"]


def forest(**params):#**params means can receive different settings example forest(max_depth=30, max_features=2, min_samples_leaf=1, max_samples=None)
    return Pipeline([
        ("prep", pp.build_preprocessor()),
        ("rf", RandomForestRegressor(n_estimators=N_TREES, random_state=pp.RANDOM_STATE, n_jobs=-1, **params)),
    ])


def load_windows(train): # the function prepares the window
    windows = []
    for name, fit, val in pp.time_validation_folds(train):# this function is in the preprocessing.py and .fit is the historical training
        assert fit.ArrivalDate.max() < val.ArrivalDate.min() #checks the training ends before the validation
        assert val.ArrivalDate.max() < pd.Timestamp(pp.TEST_START) #checks the validation ends before the testing
        windows.append((name.replace(" to ", " → "), *pp.prepare_features(fit), *pp.prepare_features(val))) # * means unpack the two returned values in to tuple
    return windows


def score(make, windows, with_training=False):
    #we use make because we want a fresh model for every model
    #this function train the model and evaluate the prediction
    rows = []
    for name, X_fit, y_fit, X_val, y_val in windows:
        start = time.perf_counter() # measure training time
        model = make().fit(X_fit, y_fit)
        seconds = time.perf_counter() - start # how many seconds did it take to train
        row = {"Window": name, **bl.regression_scores(y_val, model.predict(X_val)), "Training time (s)": seconds}
        if with_training:
            row.update({f"Train {k}": v for k, v in bl.regression_scores(y_fit, model.predict(X_fit)).items()})
        rows.append(row)
    return pd.DataFrame(rows) # convert the result into pandas data frame
# 189 x 3 =567 model fits


def fit_check(make, X_fit, y_fit, X_new, y_new):
    #oob is the out of bag error
    #oob booking are the booking r not used
    model = make()
    model.set_params(rf__oob_score=True)# allow the oob evaluation on randomforest
    model.fit(X_fit, y_fit)
    train_mae = float((model.predict(X_fit) - y_fit).abs().mean()) #calc mae
    oob_mae = float(abs(model[-1].oob_prediction_ - y_fit.to_numpy()).mean())#calc oob mae
    new_mae = float((model.predict(X_new) - y_new).abs().mean()) # on later unseend data whatever is validatiob or test
    return {"Training rows": len(y_fit), "Train MAE": train_mae, "OOB MAE": oob_mae, "Later MAE": new_mae,
            "Memorising gap": oob_mae - train_mae, "Future gap": new_mae - oob_mae}


def fit_verdict(model_row, rule_name, rule_row, best_limited, limited_name, later_label="validation",
                chosen_val_mae=None):
    # this function answer two questions overfitting and underfitting 
    # and if we limit complexity of trees will this improve the performance
    m = model_row
    chosen_val_mae = m["Later MAE"] if chosen_val_mae is None else chosen_val_mae
    under = m["Train MAE"] >= rule_row["Train MAE"] or m["Later MAE"] >= rule_row["MAE"] # compare it with simple baseline
    limiting_helps = best_limited < chosen_val_mae # check if the restricted tree achieve lower mae than selected forest
    return [
        ("Underfitting?",
         "Yes" if under else "No",
         f"An underfitting model is poor even on the bookings it learned from, like the {rule_name} rule "
         f"(training €{rule_row['Train MAE']:.2f}, {later_label} €{rule_row['MAE']:.2f}). The forest: training "
         f"€{m['Train MAE']:.2f}, {later_label} €{m['Later MAE']:.2f}."),
        ("Overfitting (memorising)?",
         ("Yes — limiting the trees helps" if limiting_helps else
          "Mild and harmless" if m["Memorising gap"] > 0 else "No"),
         f"Training €{m['Train MAE']:.2f} → out-of-bag €{m['OOB MAE']:.2f}: the forest memorises "
         f"€{m['Memorising gap']:.2f} per night. In the tuning grid, restricting the trees ({limited_name}) gave at "
         f"best €{best_limited:.2f} validation MAE vs €{chosen_val_mae:.2f} for this forest, so "
         + ("restricting would help." if limiting_helps else "removing the memorising would make it worse.")),
        ("Main source of error",
         "Future prices" if m["Future gap"] > m["Memorising gap"] else "Memorising",
         f"Out-of-bag €{m['OOB MAE']:.2f} → {later_label} €{m['Later MAE']:.2f}: €{m['Future gap']:.2f} comes from "
         f"later bookings differing from the training period (mostly rising prices), against €{m['Memorising gap']:.2f} "
         f"from memorising."),
    ]

#htmllllllllllllll
def fit_section_html(title, sub, fit_mean, fit_rows, verdict, later_label):
    """HTML block for the overfitting / underfitting check (shared with the test-set script)."""
    money = lambda v: f"€{v:,.2f}"
    rename = {"Later MAE": f"{later_label} MAE"}
    fmt = {c: money for c in ["Train MAE", "OOB MAE", f"{later_label} MAE", "Memorising gap", "Future gap"]}
    fmt["Training rows"] = lambda v: f"{int(v):,}"
    bars = []
    for _, r in fit_mean.iterrows():
        for col, label, color in [("Train MAE", "training", "--neutral"), ("OOB MAE", "out-of-bag", "--s2"),
                                  ("Later MAE", later_label.lower(), "--s1")]:
            bars.append((f"{r.Model} — {label}", r[col], f"{r.Model}, {label} bookings: MAE €{r[col]:.2f}", color))
    verdict_rows = "".join(f"<tr><td><b>{html.escape(q)}</b></td><td><b>{html.escape(a)}</b></td>"
                           f"<td style='white-space:normal'>{html.escape(e)}</td></tr>" for q, a, e in verdict)
    return f"""<section><h2>{title}</h2>
<p class="sub">{sub}</p>
{bar_chart(bars, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}", label_w=360)}
{table(fit_mean.drop(columns=["Training rows"], errors="ignore").rename(columns=rename), fmt)}
<div class="tbl-wrap"><table><thead><tr><th>Question</th><th>Answer</th><th>Evidence</th></tr></thead>
<tbody>{verdict_rows}</tbody></table></div>
<p class="note">Training → out-of-bag = memorising (overfitting). Out-of-bag → {later_label.lower()} = later bookings
differing from the training period. Underfitting would show as high error already on the training bookings.</p>
<details><summary>Per window / details</summary>{table(fit_rows.rename(columns=rename), fmt)}</details></section>"""

#htmllllllllllll
def print_fit(fit_mean, fit_rows, verdict, later_label):
    rename = {"Later MAE": f"{later_label} MAE"}
    print(fit_mean.rename(columns=rename).round(3).to_string(index=False))
    print()
    print(fit_rows.rename(columns=rename).round(3).to_string(index=False))
    print()
    for q, a, e in verdict:
        print(f"{q:27s} {a}\n{'':27s} {e}")


def describe(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def run_grid(windows, grid_spec=GRID):# window and the hyperparameter combination we want to test
    combos = list(ParameterGrid(grid_spec))#generate all combinations 
    keys = {json.dumps(p, sort_keys=True) for p in combos}#create unique keys for combinations
    finished = set(pd.read_csv(CACHE)["params"]) & keys if CACHE.exists() else set() # to avoid repeating experiments that are already finished
    if finished:
        print(f"Continuing: {len(finished)} of {len(combos)} combinations already in {CACHE.name} "
              f"(delete that file to start from scratch)")
    start_all = time.perf_counter() # total search time
    for i, params in enumerate(combos, 1): # loop through all combinations
        key = json.dumps(params, sort_keys=True)# create unique key
        if key in finished: # skip completed
            continue
        per = score(lambda: forest(**params), windows) # to train and evaluate the current configuration once per window
        row = {"params": key, **per[VAL + ["Training time (s)"]].mean().to_dict(),
               **{f"MAE window {j + 1}": m for j, m in enumerate(per.MAE)}}
        pd.DataFrame([row]).to_csv(CACHE, mode="a", header=not CACHE.exists(), index=False)# save the result to csv
        print(f"[{i:3d}/{len(combos)}] {describe(params):75s} MAE {row['MAE']:.3f}  "
              f"windows {' / '.join(f'{m:.2f}' for m in per.MAE)}  "
              f"({per['Training time (s)'].sum():.0f} s; {time.perf_counter() - start_all:.0f} s so far)", flush=True)
    grid = pd.read_csv(CACHE)
    grid = grid[grid.params.isin(keys)].drop_duplicates(subset="params").copy()  # only this grid's combinations
    for k in grid_spec:
        grid[k] = [str(json.loads(p)[k]) for p in grid.params]# loop throgh the hyper parameter 
    return grid.sort_values("MAE").reset_index(drop=True)# sort and return the result


def section(title):
    print(f"\n{'=' * 110}\n{title}\n{'=' * 110}")


def main(grid_spec=GRID, edge_spec=EDGE_GRID): #i pass the main search and the sammal follow up search
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    cleaned, _, _ = pp.clean_target(pp.load_data())#clean target ADR
    train, _ = pp.split_train_test(cleaned)  # the test part is deliberately thrown away here
    windows = load_windows(train) # load windows

    n_combos = len(ParameterGrid(grid_spec)) # generate all combination and count them and store the total
    section(f"Grid search: {n_combos} combinations x {len(windows)} windows, {N_TREES} trees each")
    grid = run_grid(windows, grid_spec)#run the grid search
    section(f"Edge check: {len(ParameterGrid(edge_spec))} combinations with fewer columns per split")
    edge = run_grid(windows, edge_spec) # run edge grid
    candidates = pd.concat([grid.assign(Search="main grid"), edge.assign(Search="edge check")]).sort_values("MAE") # combine both searches
    best = candidates.iloc[0] # take the best
    best_params = json.loads(best.params)# represent the parameters of best search
    window_mae_cols = [f"MAE window {j + 1}" for j in range(len(windows))]
    grid["Rank"] = range(1, len(grid) + 1)
    grid_view = grid[["Rank"] + list(grid_spec) + VAL + window_mae_cols + ["Training time (s)"]]
    edge_view = edge[list(edge_spec) + VAL + window_mae_cols + ["Training time (s)"]]
    best_in_grid = grid.iloc[0]
    edge_note = (f"Best in main grid: {describe(json.loads(best_in_grid.params))} (MAE €{best_in_grid.MAE:.3f}). "
                 f"Best in edge check: {describe(json.loads(edge.iloc[0].params))} (MAE €{edge.iloc[0].MAE:.3f}). "
                 f"Selected: the lower of the two, from the {best.Search}.")

    # Final comparison: untuned vs best combination, and the best combination with the other criterion
    print("\nScoring the final comparison (untuned, tuned, tuned with absolute_error) ...", flush=True)
    finalists = {
        "Untuned Random Forest (defaults, 100 trees)": untuned_forest,
        "Tuned Random Forest (squared_error)": lambda: forest(**best_params),
        "Tuned Random Forest (absolute_error)": lambda: forest(**best_params, criterion="absolute_error"),
    }
    per_window = pd.concat([score(make, windows, with_training=True).assign(Model=name) # call score function to evaluate
                            for name, make in finalists.items()], ignore_index=True) # loop through the models in finalists then combine to make first table in html
    final = per_window.groupby("Model", sort=False).mean(numeric_only=True).reset_index()
    final["MAE gap"] = final.MAE - final["Train MAE"]
    untuned, tuned, tuned_abs = (final.iloc[i] for i in range(3))
    final_cols = ["Model"] + VAL + [f"Train {m}" for m in VAL] + ["MAE gap", "Training time (s)"]
    window_cols = ["Model", "Window"] + VAL + [f"Train {m}" for m in VAL] + ["Training time (s)"]

    # Overfitting / underfitting check: training vs out-of-bag vs validation, per window
    print("Overfitting / underfitting check (training, out-of-bag, validation) ...", flush=True)
    checked = {"Untuned Random Forest": untuned_forest, "Tuned Random Forest": lambda: forest(**best_params)}
    fit_rows = pd.DataFrame([{"Model": name, "Window": w, **fit_check(make, Xf, yf, Xv, yv)} 
                             for name, make in checked.items() for w, Xf, yf, Xv, yv in windows])
    fit_mean = fit_rows.groupby("Model", sort=False).mean(numeric_only=True).reset_index() # give avg mae
    rules = bl.evaluate_on_windows(bl.LADDER, train).groupby("Model", sort=False)[["Train MAE", "MAE"]].mean()
    best_rule = rules.MAE.idxmin() # name baseline with lowest mae
    restricted = grid[(grid.min_samples_leaf != "1") | (grid.max_depth == "15")]
    verdict = fit_verdict(fit_mean.iloc[1], best_rule, rules.loc[best_rule], restricted.MAE.min(),
                          "min_samples_leaf 2 or 5, or max_depth 15") 
    if best_params != FINAL_PARAMS: 
        print(f"WARNING: this search selects {describe(best_params)}, not the frozen FINAL_PARAMS "
              f"{describe(FINAL_PARAMS)} used by the test-set script.")

    # Effect of each setting: average and best MAE over all combinations that use that value
    effects = {k: (grid.groupby(k).MAE.agg(["mean", "min"]).reindex([str(v) for v in grid_spec[k]])
                   .reset_index().rename(columns={k: "Value", "mean": "Mean MAE", "min": "Best MAE"}))
               for k in grid_spec} # grid_spec has the four hyperparameters
    # to make the third tabble in html 
    # mean avg mae across all congigurations of this value
    # help u to know best setting for each parameter

    # ---------- terminal: everything the HTML page shows ----------
    section("ADR Regression — Tuned Random Forest (validation windows May 2016 – Apr 2017; test set not used)")
    print(f"Best combination        {describe(best_params)}, n_estimators={N_TREES} (from the {best.Search})")
    print(f"Tuned MAE               €{tuned.MAE:.2f}   (untuned €{untuned.MAE:.2f}; "
          f"€{untuned.MAE - tuned.MAE:.2f} better, {1 - tuned.MAE / untuned.MAE:.1%})")
    print(f"RMSE / R² / bias        €{tuned.RMSE:.2f} / {tuned.R2:.3f} / {signed_eur(tuned.Bias)}")
    print(f"Training vs validation  €{tuned['Train MAE']:.2f} vs €{tuned.MAE:.2f}")
    print(f"absolute_error instead  MAE €{tuned_abs.MAE:.2f}, training time {tuned_abs['Training time (s)']:.1f} s "
          f"vs {tuned['Training time (s)']:.1f} s per window")

    section("Final comparison — mean over the three windows (validation and training)")
    print(final[final_cols].round(3).to_string(index=False))
    section("Final comparison — per window")
    print(per_window[window_cols].round(3).to_string(index=False))
    section("Overfitting / underfitting check — training vs out-of-bag vs validation (mean of the windows)")
    print_fit(fit_mean, fit_rows, verdict, "Validation")
    section("Edge check — fewer columns per split than the smallest grid value")
    print(edge_view.round(3).to_string(index=False))
    print(edge_note)
    section("Effect of each setting (over all combinations that use the value)")
    for k, df in effects.items():
        print(f"\n{k}")
        print(df.round(3).to_string(index=False))
    section("Top 15 combinations")
    print(grid_view.head(15).round(3).to_string(index=False))
    section(f"All {len(grid)} combinations, best first")
    print(grid_view.round(3).to_string(index=False))

    # ---------- results page ----------
    money = lambda v: f"€{v:,.2f}"
    three = lambda v: f"{v:.3f}"
    fmt = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur, "Train MAE": money, "Train RMSE": money,
           "Train R2": three, "Train Bias": signed_eur, "MAE gap": money, "Training time (s)": lambda v: f"{v:.2f}",
           "Mean MAE": money, "Best MAE": money, **{c: money for c in window_mae_cols}}
    kpis = "".join([
        kpi("Tuned MAE (main metric)", money(tuned.MAE), f"untuned {money(untuned.MAE)}"),
        kpi("Improvement from tuning", f"{1 - tuned.MAE / untuned.MAE:.1%}", f"{money(untuned.MAE - tuned.MAE)} per night"),
        kpi("RMSE", money(tuned.RMSE), f"untuned {money(untuned.RMSE)}"),
        kpi("R²", three(tuned.R2), f"untuned {three(untuned.R2)}"),
        kpi("Bias", signed_eur(tuned.Bias), f"untuned {signed_eur(untuned.Bias)}"),
        kpi("Training vs validation MAE", f"{money(tuned['Train MAE'])} / {money(tuned.MAE)}",
            f"untuned {money(untuned['Train MAE'])} / {money(untuned.MAE)}"),
        kpi("Training time", f"{tuned['Training time (s)']:.1f} s", "mean per window; varies between runs"),
    ])
    bars = [(r.Model, r.MAE, f"{r.Model}\nMAE €{r.MAE:.2f} · RMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias "
             f"{signed_eur(r.Bias)}\ntraining time {r['Training time (s)']:.1f} s",
             "--neutral" if r.Model.startswith("Untuned") else "--s1") for _, r in final.iterrows()]
    effect_html = "".join(f"<h3>{k}</h3>{table(df, fmt)}" for k, df in effects.items())

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tuned Random Forest</title><style>{CSS} h3 {{ font-size:.95rem; margin:16px 0 4px; }}</style></head>
<body><main>
<h1>ADR Regression — Tuned Random Forest</h1>
<p class="meta">City Hotel (H2.csv) · grid search over {len(grid)} combinations, {N_TREES} trees each · ranked by mean validation MAE over
3 time-based windows, May 2016 – Apr 2017 · test set not used · generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Best combination</h2>
<p class="sub">{html.escape(describe(best_params))}, n_estimators={N_TREES}</p></section>

<section><h2>Validation MAE: untuned vs tuned</h2>
<p class="sub">Lower is better. The absolute_error version uses the same best combination with a different split criterion.</p>
{bar_chart(bars, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}", label_w=360)}
{table(final[final_cols], fmt)}
<p class="note">Training columns score each model on the bookings it learned from (always optimistic); every choice uses validation error only.</p>
<details><summary>Per window</summary>{table(per_window[window_cols], fmt)}</details></section>

{fit_section_html("Overfitting and underfitting check",
                  "Each forest's error on the bookings it learned from, on unseen bookings from the same period "
                  "(out-of-bag) and on later bookings (validation). Mean of the three windows.",
                  fit_mean, fit_rows, verdict, "Validation")}

<section><h2>Edge check: fewer columns per split</h2>
<p class="sub">The best grid value of max_features (0.05, about 3–4 columns) was the smallest tried, so 1, 2 and 3 columns
were also tested, with the other settings at the values every top grid result used.</p>
{table(edge_view, fmt)}
<p class="note">{html.escape(edge_note)}</p></section>

<section><h2>Effect of each setting</h2>
<p class="sub">For each value: the mean and the best validation MAE over all combinations that use it.</p>
{effect_html}</section>

<section><h2>Top 15 combinations</h2>
{table(grid_view.head(15), fmt)}
<details><summary>All {len(grid)} combinations</summary>{table(grid_view, fmt)}</details></section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"\nGrid results saved in: {CACHE}\nHTML written to: {OUT}")


if __name__ == "__main__":
    main()
