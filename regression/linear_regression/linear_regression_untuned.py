
import html
import sys
import time
from datetime import datetime

import pandas as pd
from sklearn.compose import ColumnTransformer # apply different preprocessing operations to diff column
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import baselines as bl
import preprocessing as pp
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table

OUT = pp.HERE / "linear_regression_untuned_results.html"
MODEL = "Untuned Linear Regression"
VAL = ["MAE", "RMSE", "R2", "Bias"]
TRAIN = [f"Train {m}" for m in VAL] # create train mae , train rmse and so onhw
SHARED_COPIES = ["preprocessing.py", "baselines.py", "preprocessing_report.py"]
GROUPS = {"ReservedRoomType": "Room type", "ArrivalDateMonth": "Arrival month", "MarketSegment": "Market segment",
          "DistributionChannel": "Distribution channel", "Meal": "Meal"} # categorical features whose coefficients we want to explain later


def lr_preprocessor():
    return ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), pp.ONE_HOT + ["ArrivalDateMonth"]),#ignore the unknow category and produces 0 for its column
        ("agent", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                min_frequency=pp.AGENT_MIN_BOOKINGS, sparse_output=False), ["Agent"]),
        ("numeric", SimpleImputer(strategy="median"), pp.NUMERIC),# fill the missing with the median
    ])
# here we encode the month as hot encoding not ordinal as in random


# Decision L2 (report §16.2): Linear Regression's own two validation windows. The first starts at the earliest month
# whose training data contains all 12 months and at least one month from two different years (checked on training
LR_WINDOWS = [("2016-08-01", "2016-12-01"), ("2016-12-01", "2017-05-01")]


def lr_folds(train):
    """Expanding windows for Linear Regression: fit on earlier arrivals (duplicates dropped), validate on the window.
    Stops with an error if a window breaks the structural rule of decision L2 or touches the test period."""
    for start, end in LR_WINDOWS: # loop through the window
        fit = pp.drop_training_duplicates(train[train.ArrivalDate < start])
        val = train[(train.ArrivalDate >= start) & (train.ArrivalDate < end)]
        assert fit.ArrivalDate.max() < val.ArrivalDate.min() # training comes before validation
        assert val.ArrivalDate.max() < pd.Timestamp(pp.TEST_START) # validation before the test
        assert fit.ArrivalDateMonth.nunique() == 12, f"window {start}: training data lacks some months"# check training contain all
        assert (fit.groupby("ArrivalDateMonth").ArrivalDateYear.nunique() > 1).any(), \
            f"window {start}: no month appears in two years, so year and month are entangled"
        # counr how many years each month appear in it
        # Check that all 12 arrival months exist in the training data.
        # Also, check that at least one month appears in more than one year.
        # This overlap helps Linear Regression distinguish the effect of the month
        # (seasonality) from the effect of the year.
        # Without this overlap, month and year effects may be difficult to separate.
        yield f"{start} to {end}", fit, val # return the window


def evaluate(models, train):
    """Like baselines.evaluate_on_windows, but on the Linear Regression windows (decision L2)."""
    rows = []
    for window, fit, val in lr_folds(train): # loop through the windows , train and validation
        X_fit, y_fit = pp.prepare_features(fit)
        X_val, y_val = pp.prepare_features(val)
        for name, make in models.items(): # models is dictionary containing models we want to compare
            start = time.perf_counter() # record the starting time before training
            model = make().fit(X_fit, y_fit) # create new model and train it using the training data
            seconds = time.perf_counter() - start # calculate how many seconds did the model take to train
            rows.append({"Model": name, "Window": window, **bl.regression_scores(y_val, model.predict(X_val)), #regression score compare prediction with actual
                         **{f"Train {k}": v for k, v in bl.regression_scores(y_fit, model.predict(X_fit)).items()},
                         "Training time (s)": seconds, "Training rows": len(y_fit), "Validation rows": len(y_val)}) # row append saves everything
    return pd.DataFrame(rows)


def untuned_linear():
    return Pipeline([("prep", lr_preprocessor()), ("lr", LinearRegression())]) # we wanna build the pipeline


def check_copies(): # We want to make sure both experiments use identical shared preprocessing and baseline code. Otherwise, differences in results might come from different code rather than differences between the models.
    """Warn if a shared file in this folder differs from the Random Forest folder's version (read only)."""
    other = pp.HERE.parent / "random_forest"
    notes = []
    for name in SHARED_COPIES: # shared copies contain preprocessing , baseline,preprocessing report
        theirs = other / name
        if not theirs.exists():
            notes.append(f"{name}: no Random Forest version found to compare with")
        elif (pp.HERE / name).read_bytes() != theirs.read_bytes():
            notes.append(f"WARNING: {name} differs from the Random Forest folder's copy — models no longer share it")
    return notes or ["Shared files identical to the Random Forest folder's copies"]


def coefficients(model):
     # model 0 is the preprocessing step and model -1 is the liner regression step
    names = model[0].get_feature_names_out() # get the name of features after preprocessing
    coef = pd.Series(model[-1].coef_, index=names) # retrieve the weights learned by linear regression
    rows = []
    for col, label in GROUPS.items(): # loop through the categorical group
        part = coef[coef.index.str.startswith(f"one_hot__{col}_")]# select only the coefficients belong to current cateorigal feature
        # ex col= market segment so the coefficients
        # MarketSegment_Online TA
        #MarketSegment_Direct
        #MarketSegment_Groups
        #It ignores coefficients belonging to other features.
        part = part - part.mean() # center them around their average
        cats = [n.split(f"one_hot__{col}_", 1)[1] for n in part.index] # remove the prefix
        if col == "ArrivalDateMonth":
            order = [cats.index(m) for m in pp.MONTHS if m in cats] # put the month in calendar order
            part, cats = part.iloc[order], [cats[i] for i in order]
        rows += [{"Group": label, "Feature": c, "Amount (€)": v} for c, v in zip(cats, part)] # add each category adn its centered coeff
    for col in pp.NUMERIC:
        rows.append({"Group": "Numbers (per +1)", "Feature": col, "Amount (€)": coef[f"numeric__{col}"]}) # add numerical coeff and not centered around avg as categorical coeff is the weight
    return pd.DataFrame(rows)


def train_vs_validation(df): # it recieves dataframe containing model evaluation results
    out = pd.DataFrame({"Model": df.Model}) # create new datframe we r building comparison table 3rd table in html
    if "Window" in df: # check if windo exists
        out["Window"] = df.Window
    for m in VAL: # loop throgh the evaluation metrics
        out[f"Training {m}"] = df[f"Train {m}"]
        out[f"Validation {m}"] = df[m]
    out["MAE gap"] = df.MAE - df["Train MAE"] # large mae gap can indicate overfitting
    return out


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    copy_notes = check_copies()
    cleaned, _, _ = pp.clean_target(pp.load_data())
    train, _ = pp.split_train_test(cleaned)  # the test part is deliberately thrown away here

    models = {**bl.LADDER, MODEL: untuned_linear}
    print("Training and scoring 4 models on 2 validation windows ...", flush=True)
    results = evaluate(models, train) # loop through the windows and train and predict adr and calc metrics 
    results["Window"] = results.Window.str.replace(" to ", " → ") # format the window name
    summary = results.groupby("Model", sort=False)[VAL + TRAIN + ["Training time (s)"]].mean().reset_index()# avg the mae
    lr = summary[summary.Model == MODEL].iloc[0] # lr contain the avg performance of linear regression
    best_rule = summary[summary.Model != MODEL].sort_values("MAE").iloc[0] # exclude the linear egression and select the baseline with lowest mae
    dummy = summary.iloc[0]
    tv_summary = train_vs_validation(summary)
    tv_windows = train_vs_validation(results)
    # to make second table

    # What the formula learned: fitted on each window's training rows (the latest window has the most data)
    coef_by_window, n_cols = [], []
    for name, fit, _ in lr_folds(train):# we dont test because this block of code study the weights learned from training
        X_fit, y_fit = pp.prepare_features(fit)
        model = untuned_linear().fit(X_fit, y_fit)
        n_cols.append(len(model[0].get_feature_names_out()))#count encoded features
        latest_coefs = coefficients(model)#extract weights
        coef_by_window.append(latest_coefs.set_index(["Group", "Feature"])["Amount (€)"].rename(
            f"Trained before {name.split(' to ')[0]}")) # store the coef for this window
    coefs = pd.concat(coef_by_window, axis=1).reset_index() # combine coef side by side
    latest = coefs.columns[-1]
    numbers = coefs[coefs.Group == "Numbers (per +1)"] # numerical features the last table
    # categories from the latest window only, in their natural order (calendar order for months)
    groups = latest_coefs[latest_coefs.Group != "Numbers (per +1)"].rename(columns={"Amount (€)": latest})
    #- Numerical coefficients: both windows.
    #Categorical coefficients: latest window only.

    # ---------- terminal: everything the HTML page shows ----------
    section("ADR Regression — Untuned Linear Regression (validation windows Aug 2016 – Apr 2017; test set not used)")
    for note in copy_notes:
        print(note)
    print(f"MAE (main metric)             €{lr.MAE:.2f}   (best simple rule €{best_rule.MAE:.2f})")
    print(f"Better than best simple rule  {1 - lr.MAE / best_rule.MAE:.1%}   ({best_rule.Model})")
    print(f"Better than Dummy             {1 - lr.MAE / dummy.MAE:.0%}")
    print(f"RMSE                          €{lr.RMSE:.2f}")
    print(f"R²                            {lr.R2:.3f}")
    print(f"Bias                          {signed_eur(lr.Bias)}   (positive = over-predicts)")
    print(f"Training time                 {lr['Training time (s)']:.3f} s per window (varies between runs)")
    print(f"Training MAE vs validation    €{lr['Train MAE']:.2f} vs €{lr.MAE:.2f}")
    print(f"Encoded columns per window    {' / '.join(map(str, n_cols))}")

    section("Validation scores — mean over the two windows")
    print(summary[["Model"] + VAL + ["Training time (s)"]].round(3).to_string(index=False))
    section("Training vs validation error — mean over the two windows")
    print(tv_summary.round(3).to_string(index=False))
    section("Per-window validation scores")
    print(results[["Model", "Window", "Training rows", "Validation rows"] + VAL + ["Training time (s)"]].round(3).to_string(index=False))
    section("Per-window training vs validation error")
    print(tv_windows.round(3).to_string(index=False))
    section("What the formula learned — numeric features, € per +1 (each window's training data)")
    print(numbers.round(2).to_string(index=False))
    section(f"What the formula learned — categories, € compared with the group's average category ({latest})")
    print(groups.round(2).to_string(index=False))

    # ---------- results page ----------
    money = lambda v: f"€{v:,.2f}"
    three = lambda v: f"{v:.3f}"
    fmt = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur, "Training time (s)": three,
           "MAE gap": lambda v: f"−€{-v:,.2f}" if v < 0 else f"€{v:,.2f}",
           "Training rows": lambda v: f"{int(v):,}", "Validation rows": lambda v: f"{int(v):,}"}
    for m in VAL:
        f = {"MAE": money, "RMSE": money, "R2": three, "Bias": signed_eur}[m]
        fmt[f"Training {m}"] = fmt[f"Validation {m}"] = f
    for c in coefs.columns[2:]:
        fmt[c] = signed_eur
    kpis = "".join([
        kpi("MAE (main metric)", money(lr.MAE), f"best simple rule {money(best_rule.MAE)}"),
        kpi("Better than best simple rule", f"{1 - lr.MAE / best_rule.MAE:.1%}", best_rule.Model),
        kpi("RMSE", money(lr.RMSE), "large errors weigh more"),
        kpi("R²", three(lr.R2), "1 = perfect, 0 = predicting the mean"),
        kpi("Bias", signed_eur(lr.Bias), "positive = over-predicts"),
        kpi("Training vs validation MAE", f"{money(lr['Train MAE'])} / {money(lr.MAE)}", "learned rows vs future rows"),
        kpi("Training time", f"{lr['Training time (s)']:.3f} s", "mean per window; varies between runs"),
    ])

    def tip(r):
        return (f"{r.Model}\nMAE €{r.MAE:.2f} · RMSE €{r.RMSE:.2f} · R² {r.R2:.3f} · bias {signed_eur(r.Bias)}"
                f"\ntraining MAE €{r['Train MAE']:.2f} · training time {r['Training time (s)']:.3f} s")

    mae_items = [(r.Model, r.MAE, tip(r), "--s1" if r.Model == MODEL else "--neutral") for _, r in summary.iterrows()]
    window_mae = results[results.Model == MODEL][["Window", "MAE"]]
    window_items = [(r.Window, r.MAE, f"{r.Window}: MAE €{r.MAE:.2f}", "--s1") for _, r in window_mae.iterrows()]
    copy_html = "".join(f"<li>{html.escape(n)}</li>" for n in copy_notes)

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Untuned Linear Regression</title><style>{CSS} h3 {{ font-size:.95rem; margin:16px 0 4px; }}</style></head>
<body><main>
<h1>ADR Regression — Untuned Linear Regression</h1>
<p class="meta">City Hotel (H2.csv) · LinearRegression with default settings, same 14 features as the Random Forest,
arrival month one-hot (L1) · same simple rules and metrics as the Random Forest · mean of its 2 time-based
validation windows (L2), Aug 2016 – Apr 2017; test set not used · generated {datetime.now():%Y-%m-%d %H:%M}</p>

<div class="kpis">{kpis}</div>

<section><h2>Validation MAE: simple rules vs untuned Linear Regression</h2>
<p class="sub">Lower is better. Hover a bar for all metrics.</p>
{bar_chart(mae_items, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}")}
<p class="note">Linear Regression MAE is {1 - lr.MAE / dummy.MAE:.0%} below the Dummy and
{1 - lr.MAE / best_rule.MAE:.1%} below the best simple rule.</p></section>

<section><h2>MAE per validation window</h2>
<p class="sub">Linear Regression's own windows (decision L2, §16.2): Aug–Nov 2016 and Dec 2016 – Apr 2017. Each window's
training data contains all 12 months and at least one month from two different years (checked automatically).</p>
{bar_chart(window_items, lambda v: f"€{v:.2f}", lambda t: f"€{t:.0f}", label_w=230)}</section>

<section><h2>Validation scores (mean over the two windows)</h2>
<p class="sub">Bias = mean prediction − mean actual ADR. Training time is a cost measure and is not used to rank models.</p>
{table(summary[["Model"] + VAL + ["Training time (s)"]], fmt)}
<details><summary>Per-window validation scores</summary>{table(results[["Model", "Window", "Training rows", "Validation rows"] + VAL + ["Training time (s)"]], fmt)}</details></section>

<section><h2>Training vs validation error</h2>
<p class="sub">Training error is measured on the bookings the model learned from; validation error on later bookings.
Every decision uses validation error only.</p>
{table(tv_summary, fmt)}
<p class="note">A small gap means the formula does not memorise individual bookings; a high training error means it cannot
represent the pattern well (underfitting).</p>
<details><summary>Per-window training vs validation error</summary>{table(tv_windows, fmt)}</details></section>

<section><h2>What the formula learned</h2>
<p class="sub">Price = a starting value + these amounts. Numeric features: € per +1 unit, from each window's training data.</p>
{table(numbers, fmt)}
<h3>Categories ({html.escape(latest)}) — € compared with the group's average category</h3>
<p class="sub">Travel agents ({n_cols[-1]} encoded columns in total, many of them agents) are left out for readability.</p>
{table(groups, fmt)}
<p class="note">With every category encoded, only the differences between categories in a group are fixed by the data,
so each amount is shown relative to the group's average category.</p></section>

<section><h2>Shared files</h2><ul>{copy_html}</ul></section>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"\nHTML written to: {OUT}")


if __name__ == "__main__":
    main()
