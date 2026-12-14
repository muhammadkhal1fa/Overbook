"""Leakage audit for the ADR regression task (report §13) — Random Forest and Linear Regression.

Checks, with numbers, every path by which information from the future (the test period) or from the target (ADR)
could reach either model:
  1. the time split                              4. the validation windows of both models
  2. the 14 input columns                        5. which scripts can see the test set
  3. preprocessing fitted on training rows only  6. the cleaning rules inside the test period (disclosure)
Part 6 refits the two frozen final models on the 41,089 training bookings, exactly as the test scripts do, to measure
what the test MAE would be if the test-period rows removed by the ADR-based cleaning rules were kept. It chooses
nothing and changes no model. Prints everything and writes leakage_audit_results.html.

Identical copies live in the 'regression/random_forest' and 'regression/linear_regression' folders; each writes its page into its own
folder. Run from either folder:  python leakage_audit.py
"""
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RF_DIR, LR_DIR = HERE.parent / "random_forest", HERE.parent / "linear_regression"
# appended, so preprocessing / baselines / preprocessing_report come from this folder (identical copies, checked in part 5)
sys.path.append(str(LR_DIR if HERE == RF_DIR else RF_DIR))

import preprocessing as pp  # noqa: E402
from linear_regression_tuned import FINAL, make_tuned  # noqa: E402
from linear_regression_untuned import lr_folds  # noqa: E402
from preprocessing_report import CSS, kpi, table  # noqa: E402
from random_forest_tuned import FINAL_PARAMS, forest  # noqa: E402

OUT = HERE / "leakage_audit_results.html"
SHARED = ["preprocessing.py", "baselines.py", "preprocessing_report.py", "leakage_audit.py"]
# Decision 2 (§6.6): columns dropped because they are not known when the booking is made
EXCLUDED_LEAKAGE = ["ReservationStatus", "ReservationStatusDate", "IsCanceled", "AssignedRoomType", "BookingChanges",
                    "DaysInWaitingList", "TotalOfSpecialRequests", "RequiredCarParkingSpaces", "DepositType", "Country"]
EXPECTED_ROWS = {"cleaned": 78057, "train_all": 62976, "train": 41089, "test": 15081}
# Which scripts may load the test set: only the two final-evaluation scripts
SCRIPTS = [(RF_DIR / "preprocessing_report.py", "preprocessing"), (RF_DIR / "baselines.py", "simple rules"),
           (RF_DIR / "random_forest_untuned.py", "selection"), (RF_DIR / "random_forest_tuned.py", "selection"),
           (RF_DIR / "random_forest_pca.py", "selection"),
           (LR_DIR / "linear_regression_untuned.py", "selection"), (LR_DIR / "linear_regression_tuned.py", "selection"),
           (RF_DIR / "random_forest_test.py", "final test"), (LR_DIR / "linear_regression_test.py", "final test")]
FROZEN_NAME = {"random_forest_test.py": "FINAL_PARAMS", "linear_regression_test.py": "FINAL"}
INPUT_RULES, TARGET_RULES = ["A", "C", "E"], ["B", "D"]  # rule letters of decision 3 (§8)

CHECKS = []


def check(part, name, ok, detail):
    CHECKS.append({"Part": part, "Check": name, "Result": detail, "Status": "PASS" if ok else "FAIL"})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def day(ts):
    return f"{pd.Timestamp(ts):%Y-%m-%d}"


def show(df):
    print(df.to_string(index=False))


def eta_squared(x, y):
    """Share of ADR variance explained by one column's group averages (a one-column model's R²)."""
    group_mean = y.groupby(x.astype(str).values).transform("mean")
    return 1 - ((y - group_mean) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def part_split(cleaned, train_all, train, test):
    section("1. Time split — every training booking arrives before every test booking")
    rows = pd.DataFrame([
        ["Cleaned data", len(cleaned), day(cleaned.ArrivalDate.min()), day(cleaned.ArrivalDate.max())],
        ["Training period, all rows", len(train_all), day(train_all.ArrivalDate.min()), day(train_all.ArrivalDate.max())],
        ["Training data of the final models (duplicates dropped)", len(train), day(train.ArrivalDate.min()),
         day(train.ArrivalDate.max())],
        ["Test set", len(test), day(test.ArrivalDate.min()), day(test.ArrivalDate.max())],
    ], columns=["Data", "Bookings", "First arrival", "Last arrival"])
    show(rows)
    counts = {"cleaned": len(cleaned), "train_all": len(train_all), "train": len(train), "test": len(test)}
    check("1", "Row counts match the report (§18)", counts == EXPECTED_ROWS,
          f"{len(cleaned):,} / {len(train_all):,} / {len(train):,} / {len(test):,}")
    check("1", "Last training arrival is before the first test arrival",
          train_all.ArrivalDate.max() < test.ArrivalDate.min(),
          f"{day(train_all.ArrivalDate.max())} < {day(test.ArrivalDate.min())}")
    shared = pd.concat([train_all.drop_duplicates(), test.drop_duplicates()]).duplicated().sum()
    check("1", "No identical booking row on both sides of the split", shared == 0, f"{shared} shared rows")
    test_copies = test.duplicated().sum()
    check("1", "Duplicates dropped from training only; the test set keeps every booking", test_copies > 0,
          f"{test_copies:,} exact copies kept in the {len(test):,} test bookings")
    return rows


def part_features(X_train, y_train):
    section("2. Inputs — known when the booking is made, none built from ADR")
    leak_in = sorted(set(pp.FEATURES) & set(EXCLUDED_LEAKAGE))
    check("2", "None of the 10 leakage columns is an input", not leak_in, ", ".join(leak_in) or "none of them")
    check("2", "ADR (the target) is not an input; the model sees exactly the 14 chosen columns",
          "ADR" not in pp.FEATURES and list(X_train.columns) == pp.FEATURES and len(pp.FEATURES) == 14,
          f"{len(X_train.columns)} input columns")
    check("2", "ArrivalDateDayOfMonth is not an input (date memorisation, §6.7)",
          "ArrivalDateDayOfMonth" not in pp.FEATURES, "excluded")
    col = "Share of ADR variance it explains alone (η²)"
    strength = pd.DataFrame([{"Input column": c, "Distinct values": X_train[c].nunique(dropna=False),
                              col: eta_squared(X_train[c], y_train)} for c in pp.FEATURES]
                            ).sort_values(col, ascending=False)
    show(strength.round(3))
    top = strength.iloc[0]
    check("2", "No single input almost determines ADR (a leaked copy of the price would explain close to 100%)",
          top[col] < 0.9, f"strongest: {top['Input column']} explains {top[col]:.1%} on its own")
    return strength


def part_preprocessing(rf, lr, X_train, X_test, y_train):
    section("3. Preprocessing — every learned value comes from the training bookings only")
    both = pd.concat([X_train, X_test])
    out = {}

    # Agent encoder (both models): which agents get their own column
    rows = []
    for name, model in [("Random Forest", rf), ("Linear Regression", lr)]:
        enc = model.named_steps["prep"].named_transformers_["agent"]
        rows.append([name, len(enc.categories_[0]) - len(enc.infrequent_categories_[0])])
    from_train = int((X_train.Agent.value_counts() >= pp.AGENT_MIN_BOOKINGS).sum())
    from_both = int((both.Agent.value_counts() >= pp.AGENT_MIN_BOOKINGS).sum())
    agents = pd.DataFrame(rows, columns=["Model", "Agents with their own column (learned)"])
    agents["If counted on training bookings"] = from_train
    agents["If counted on training + test bookings"] = from_both
    show(agents)
    check("3", "Agent columns are counted on training bookings only (both models)",
          all(r[1] == from_train for r in rows), f"{from_train} agents (training + test would give {from_both})")
    enc = rf.named_steps["prep"].named_transformers_["agent"]
    unseen = ~X_test.Agent.isin(enc.categories_[0])
    names = list(enc.get_feature_names_out())
    infrequent_col = [i for i, n in enumerate(names) if "infrequent" in n]
    to_infrequent = enc.transform(X_test.loc[unseen, ["Agent"]])[:, infrequent_col[0]] == 1
    check("3", "Test bookings from agents never seen in training go to the shared 'infrequent' column",
          len(infrequent_col) == 1 and to_infrequent.all(),
          f"{unseen.sum():,} test bookings ({unseen.mean():.1%}) from unseen agents")
    out["agents"] = agents

    # Median imputer (both models)
    rf_med = rf.named_steps["prep"].named_transformers_["numeric"].statistics_
    lr_med = lr.named_steps["prep"].named_transformers_["numeric"].named_steps["impute"].statistics_
    med = pd.DataFrame({"Numeric column": pp.NUMERIC, "Training median": X_train[pp.NUMERIC].median().values,
                        "Training + test median": both[pp.NUMERIC].median().values,
                        "Used by Random Forest": rf_med, "Used by Linear Regression": lr_med})
    show(med)
    check("3", "Missing-value fill uses training medians (both models)",
          np.allclose(rf_med, med["Training median"]) and np.allclose(lr_med, med["Training median"]),
          f"{X_train.Children.isna().sum()} training / {X_test.Children.isna().sum()} test bookings have a missing value")
    out["medians"] = med

    # Scaler (Linear Regression only)
    filled = X_train[pp.NUMERIC].fillna(X_train[pp.NUMERIC].median())
    filled_both = both[pp.NUMERIC].fillna(X_train[pp.NUMERIC].median())
    scaler = lr.named_steps["prep"].named_transformers_["numeric"].named_steps["scale"]
    sc = pd.DataFrame({"Numeric column": pp.NUMERIC, "Training mean": filled.mean().values,
                       "Training + test mean": filled_both.mean().values, "Scaler mean (learned)": scaler.mean_,
                       "Training std": filled.std(ddof=0).values, "Scaler std (learned)": scaler.scale_})
    show(sc.round(4))
    check("3", "Linear Regression scaler uses training means and spreads",
          np.allclose(scaler.mean_, sc["Training mean"]) and np.allclose(scaler.scale_, sc["Training std"]),
          f"e.g. ArrivalDateYear mean {filled.ArrivalDateYear.mean():.4f} (training + test would give "
          f"{filled_both.ArrivalDateYear.mean():.4f})")
    out["scaler"] = sc

    # Penalty (Linear Regression only): depends on the number of training bookings, nothing else
    alpha = lr.named_steps["reg"].regressor_.alpha_
    check("3", "Ridge penalty = 0.01 × number of training bookings",
          np.isclose(alpha, FINAL[2][1] * len(y_train)), f"α = {alpha:.2f} = {FINAL[2][1]} × {len(y_train):,}")
    check("3", "log(ADR) is a fixed formula (np.log / np.exp) with nothing learned from the data",
          lr.named_steps["reg"].func is np.log and lr.named_steps["reg"].inverse_func is np.exp, "no fitted values")
    return out


def part_windows(train_all):
    section("4. Validation windows — each window's model learns only from earlier arrivals")
    rows = []
    for model, folds in [("Random Forest", pp.time_validation_folds(train_all)), ("Linear Regression", lr_folds(train_all))]:
        for window, fit, val in folds:
            ok = (fit.ArrivalDate.max() < val.ArrivalDate.min()
                  and val.ArrivalDate.max() < pd.Timestamp(pp.TEST_START) and not fit.duplicated().any())
            rows.append({"Model": model, "Validation window": window, "Training bookings": len(fit),
                         "Last training arrival": day(fit.ArrivalDate.max()),
                         "First validation arrival": day(val.ArrivalDate.min()),
                         "Last validation arrival": day(val.ArrivalDate.max()), "Validation bookings": len(val),
                         "OK": "yes" if ok else "NO"})
    win = pd.DataFrame(rows)
    show(win)
    check("4", "Every window: training arrivals before validation arrivals, no test-period booking, "
               "training duplicates dropped", (win.OK == "yes").all(), f"{len(win)} windows (3 forest + 2 linear)")
    return win


def part_scripts():
    section("5. Which scripts can see the test set")
    rows = []
    for path, role in SCRIPTS:
        text = path.read_text(encoding="utf-8")
        calls = [ln.strip() for ln in text.splitlines() if "split_train_test(" in ln and "def " not in ln]
        keeps = any(not ln.startswith("train, _ =") for ln in calls)
        frozen = FROZEN_NAME.get(path.name)
        uses_frozen = bool(frozen and re.search(rf"\b{frozen}\b", text))
        ok = (not keeps) if role != "final test" else (keeps and uses_frozen)
        rows.append({"Script": f"{path.parent.name}/{path.name}", "Role": role,
                     "Loads the test bookings": "yes" if keeps else "no (thrown away)",
                     "Uses the frozen final settings": (frozen if uses_frozen else "—") if role == "final test" else "—",
                     "OK": "yes" if ok else "NO"})
    tbl = pd.DataFrame(rows)
    show(tbl)
    check("5", "Only the two final-test scripts load the test set, and they use the frozen settings",
          (tbl.OK == "yes").all(), f"{(tbl['Loads the test bookings'] == 'yes').sum()} of {len(tbl)} scripts load it")
    same = all((RF_DIR / f).read_bytes() == (LR_DIR / f).read_bytes() for f in SHARED)
    check("5", "Both model folders use identical preprocessing and audit files", same, ", ".join(SHARED))
    return tbl


def part_cleaning(raw, rules, test, rf, lr):
    section("6. Cleaning rules inside the test period (disclosure)")
    period = (raw.ArrivalDate >= pp.TEST_START) & (raw.ArrivalDate < pp.TEST_END)
    letters = {name.split(" ·")[0]: mask for name, mask in rules.items()}
    any_rule = pd.concat(rules.values(), axis=1).any(axis=1)
    by_rule = pd.DataFrame([{"Rule": name, "Decided from": "ADR (the target)" if name[0] in TARGET_RULES
                             else "inputs known at booking time",
                             "Test-period bookings matched": int((mask & period).sum())}
                            for name, mask in rules.items()])
    show(by_rule)
    from_inputs = pd.concat([letters[k] for k in INPUT_RULES], axis=1).any(axis=1)
    from_target = pd.concat([letters[k] for k in TARGET_RULES], axis=1).any(axis=1)
    only_target = period & from_target & ~from_inputs
    removed = int((period & any_rule).sum())
    check("6", "Test-period bookings = test set + removed bookings", period.sum() == len(test) + removed,
          f"{period.sum():,} = {len(test):,} + {removed}")

    # The frozen final models, fitted on the training bookings exactly as in the test scripts
    X_test, y_test = pp.prepare_features(test)
    X_gone, y_gone = pp.prepare_features(raw[only_target])
    rows = []
    for name, model, csv in [("Random Forest (final, tuned)", rf, RF_DIR / "random_forest_test_predictions.csv"),
                             ("Linear Regression (final, tuned)", lr, LR_DIR / "linear_regression_test_predictions.csv")]:
        p_test = model.predict(X_test)
        saved = pd.read_csv(csv)
        diff = max(np.abs(p_test - saved["Tuned prediction"].values).max(),
                   np.abs(y_test.values - saved["Actual ADR"].values).max())
        check("6", f"{name}: refitted model reproduces the saved test predictions", diff < 1e-6,
              f"largest difference €{diff:.2e}")
        err_test = np.abs(p_test - y_test.values)
        err_gone = np.abs(model.predict(X_gone) - y_gone.values) if len(y_gone) else np.array([])
        rows.append({"Model": name, "Test MAE (reported)": err_test.mean(),
                     "MAE on the removed bookings": err_gone.mean() if len(err_gone) else 0.0,
                     "Test MAE if they were kept": (err_test.sum() + err_gone.sum()) / (len(err_test) + len(err_gone))})
    effect = pd.DataFrame(rows)
    effect["Difference"] = effect["Test MAE if they were kept"] - effect["Test MAE (reported)"]
    print(f"\nTest-period bookings removed only because of their ADR: {only_target.sum()} "
          f"(ADR values: {', '.join(f'€{v:g}' for v in sorted(y_gone.unique()))})")
    show(effect.round(3))
    return by_rule, effect, int(only_target.sum()), removed


def write_html(parts):
    split, strength, prep, win, scripts, (by_rule, effect, n_target, n_removed) = parts
    checks = pd.DataFrame(CHECKS)
    passed = (checks.Status == "PASS").sum()
    eur = lambda v: f"€{v:.2f}"  # noqa: E731
    num = lambda v: f"{v:,.4f}"  # noqa: E731
    body = f"""
<h1>ADR Regression — Leakage audit (Random Forest and Linear Regression)</h1>
<p class="meta">Can information from the future or from the price itself reach either model? Every safeguard
checked with numbers · generated {datetime.now():%Y-%m-%d %H:%M}</p>
<div class="kpis">
{kpi("Checks passed", f"{passed} / {len(checks)}", "every check below")}
{kpi("Last training arrival", split.iloc[1, 3], "all rows the models learn from")}
{kpi("First test arrival", split.iloc[3, 2], "test used once, at the end")}
{kpi("Test bookings removed by ADR rules", str(n_target), f"of {n_removed} removed in the test period (part 6)")}
</div>
<section><h2>All checks</h2>{table(checks)}</section>
<section><h2>1. Time split</h2><p class="sub">Every training booking arrives before every test booking, so no future
price can be learned. Duplicates are dropped from the training data only.</p>{table(split)}</section>
<section><h2>2. Inputs</h2><p class="sub">The 14 inputs are raw booking fields known when the booking is made; none is
computed from ADR. A leaked copy of the price would explain close to 100% of ADR on its own — the strongest input
explains far less (training bookings).</p>{table(strength, {strength.columns[2]: lambda v: f"{v:.1%}"})}</section>
<section><h2>3. Preprocessing learned from training bookings only</h2>
<p class="sub">Agent columns (both models)</p>{table(prep["agents"])}
<p class="sub" style="margin-top:14px">Missing-value fill (both models)</p>{table(prep["medians"], {c: num for c in prep["medians"].columns[1:]})}
<p class="sub" style="margin-top:14px">Scaler (Linear Regression)</p>{table(prep["scaler"], {c: num for c in prep["scaler"].columns[1:]})}
<p class="note">Ridge penalty = 0.01 × training bookings; log(ADR) is a fixed formula with nothing learned.</p></section>
<section><h2>4. Validation windows</h2><p class="sub">Each window's model is fitted only on earlier arrivals; no window
reaches the test period.</p>{table(win)}</section>
<section><h2>5. Which scripts can see the test set</h2><p class="sub">All selection and tuning scripts throw the test
part away; only the two final-test scripts load it, with settings frozen beforehand.</p>{table(scripts)}</section>
<section><h2>6. Cleaning rules inside the test period (disclosure)</h2><p class="sub">Rules A, C and E use inputs known at
booking time and are repeated by the application. Rules B and D use ADR itself, which is unknown for a new booking,
so their effect on the test score is measured here (frozen final models, fitted on training bookings; nothing is
chosen from this).</p>{table(by_rule)}
<p class="sub" style="margin-top:14px">Effect on the test MAE</p>{table(effect, {c: eur for c in effect.columns[1:]})}</section>
"""
    OUT.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ADR leakage audit</title>'
                   f"<style>{CSS}</style></head><body><main>{body}</main></body></html>", encoding="utf-8")


def main():
    raw = pp.load_data()
    cleaned, rules, _ = pp.clean_target(raw)
    train_all, test = pp.split_train_test(cleaned)
    train = pp.drop_training_duplicates(train_all)
    X_train, y_train = pp.prepare_features(train)
    X_test, _ = pp.prepare_features(test)
    print(f"Fitting the two frozen final models on {len(train):,} training bookings "
          f"(forest {FINAL_PARAMS}; linear {FINAL}) ...")
    rf = forest(**FINAL_PARAMS).fit(X_train, y_train)
    lr = make_tuned(*FINAL).fit(X_train, y_train)

    parts = (part_split(cleaned, train_all, train, test), part_features(X_train, y_train),
             part_preprocessing(rf, lr, X_train, X_test, y_train), part_windows(train_all), part_scripts(),
             part_cleaning(raw, rules, test, rf, lr))
    write_html(parts)
    section("Summary")
    failed = [c["Check"] for c in CHECKS if c["Status"] == "FAIL"]
    print(f"{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
