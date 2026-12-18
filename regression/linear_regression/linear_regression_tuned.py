
import html
import itertools # it helps us to generate combinations of diff settings automatic
#itertools.product generate all combination for us
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin # we will use them for perbookingridge
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
# olumnTransformer: Applies different preprocessing to different feature groups.
#TransformedTargetRegressor: Transforms the target variable before training and converts predictions back afterward.
#For example, we can train using log(ADR) instead of ADR.
from sklearn.impute import SimpleImputer # to fill missing
from sklearn.linear_model import LinearRegression, Ridge # ridge Linear Regression with a penalty that discourages excessively large coefficients.
from sklearn.pipeline import Pipeline # connect the preprocessing and model into one pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
# standardscaler standardizes numerical features
import baselines as bl
import preprocessing as pp
from linear_regression_untuned import check_copies, lr_folds, section, untuned_linear
from preprocessing_report import CSS, bar_chart, kpi, signed_eur, table

OUT = pp.HERE / "linear_regression_tuned_results.html"
GRID_CSV = pp.HERE / "linear_regression_tuning_grid.csv"
VAL = ["MAE", "RMSE", "R2", "Bias"]

LOG = [False, True] # we r testing two ways of predidcting ADR false so orginal true so log adr
PAIRS = {"none": (), "room × segment": (("ReservedRoomType", "MarketSegment"),),
         "room × month": (("ReservedRoomType", "ArrivalDateMonth"),)} #This tests whether combining two categorical features helps the model learn more detailed relationships.
ALPHAS = [None, 1, 10, 100] # ridge penalty options
GRID = list(itertools.product(LOG, PAIRS, ALPHAS)) # generate all combinations
# Edge check (user's choice, §16.4): the grid's winner used the largest α tried (100), so larger values are tried for
# that setting too. The same rule picks among all settings: grid + edge check.
EDGE_GRID = [(True, "none", a) for a in (300, 1000, 3000)] #What if alpha = 300 or 1,000 gives an even better result?
PER_BOOKING = [0.001, 0.003, 0.01, 0.03, 0.1]#These are penalty strengths per booking. Instead of a fixed α, the code computes α from the size of the training data
#α = strength × number of training bookings
CURVE = [(True, "none", ("per booking", s)) for s in PER_BOOKING] # true so log none so no combine the lastone is the penalty type
# it is called curve as we plot the numbers
SETTINGS = GRID + EDGE_GRID + CURVE
FULL_TRAINING_ROWS = 41089  # all training-period bookings before May 2017, duplicates dropped (§9)

FINAL = (True, "none", ("per booking", 0.01)) #10. Final selected configuration

# Untuned model and one-at-a-time evidence (§16.1, §16.3), mean validation MAE over the two windows, 3 decimals.
# The same settings in this grid must reproduce them.
UNTUNED = (False, "none", None)
EXPECTED_MAE = {UNTUNED: 17.904, (True, "none", None): 16.696, (False, "none", 1): 17.913,
                (False, "none", 10): 17.980, (False, "none", 100): 18.002,
                (False, "room × segment", None): 17.892, (False, "room × month", None): 18.023}
#This dictionary stores previously obtained MAE results these r earlier experiments
EXPECTED_ROWS = [(20518, 14387), (30499, 14564)]  # this stores the expected number of training and validation rows in each chronological validation window.


def penalty_name(alpha):#convert the alpha configuration into a readable name.
    if alpha is None:
        return "no penalty"
    if isinstance(alpha, tuple):#check if tuple so returns ridge 0.01 per booking as example
        return f"Ridge {alpha[1]:g} per booking"
    return f"Ridge α={alpha}"#numeric value


def setting_name(log, pair, alpha):#This function creates a complete name for a model configuration.
    return f"{'log(ADR)' if log else 'ADR'} · {pair} · {penalty_name(alpha)}"


def search_part(setting):#This function tells us which experiment group a setting belongs to.
    return "grid" if setting in GRID else ("edge check" if setting in EDGE_GRID else "per-booking curve")


class PerBookingRidge(RegressorMixin, BaseEstimator):#We are creating our own estimator (model) called PerBookingRidge.
    #BaseEstimator gives:get_params() / set_params(): lets scikit-learn read and change the settings (per_booking).
    #This lets scikit-learn make a fresh, untrained copy of your model (called cloning). Tools like the log(ADR) wrapper do that. Without it, your model would crash inside them.
    #RegressorMixin gives:A label that says "I'm a regression model", so scikit-learn tools treat it correctly.
    # A ready-made .score() method that returns R².
    """Ridge whose penalty grows with the training data: α = per_booking × number of training rows (§16.5)."""
    #self refers to the current object (instance) of the class.
    def __init__(self, per_booking=0.01):#__init__ runs when we create an instance of the class.
        self.per_booking = per_booking

    def fit(self, X, y):#This method trains the model.
        self.alpha_ = self.per_booking * len(y)#calc alpha
        self.ridge_ = Ridge(alpha=self.alpha_).fit(X, y)#create and train ridge
        self.coef_, self.intercept_ = self.ridge_.coef_, self.ridge_.intercept_ #6. Save the coefficients and intercept
        return self #Returns the trained custom model.

    def predict(self, X):
        return self.ridge_.predict(X) #When we want predictions, we pass the new features to this method.


def add_pairs(X, pairs=()): #Creating combined features
    """Combined feature, e.g. room type 'A' and segment 'Groups' -> 'A | Groups' (one-hot encoded afterwards)."""
    X = X.copy()
    for a, b in pairs:
        X[f"{a} × {b}"] = X[a].astype(str) + " | " + X[b].astype(str)
    return X
# result is new column  example ReservedRoomType × MarketSegment


def make_tuned(log=False, pair="none", alpha=None): #This function builds the model. It doesn't train it ye
    """One grid setting as a single Pipeline (encoders and scaler fitted on training rows only)."""
    pairs = PAIRS[pair]
    categories = pp.ONE_HOT + ["ArrivalDateMonth"] + [f"{a} × {b}" for a, b in pairs] #This retrieves the categorical features that our preprocessing module already selected for one-hot encoding.
    #Adds the arrival month to the categorical features.
    #Because January, February, and March are categories, not numerical measurements.
    #Adds the names of the combined features we decided to create.
    prep = ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
        ("agent", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=pp.AGENT_MIN_BOOKINGS,
                                sparse_output=False), ["Agent"]),
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         pp.NUMERIC),
    ])
    #scaler This transforms numerical features so they have approximately:
    # Mean = 0
    # Standard deviation = 1
    if alpha is None:
        reg = LinearRegression()
    elif isinstance(alpha, tuple): #If alpha is a tuple, we use our custom PerBookingRidge.
        reg = PerBookingRidge(per_booking=alpha[1])
    else:
        reg = Ridge(alpha=alpha) #Fixed Ridge alpha
    if log:
        reg = TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp) # transformed target regressor t allows us to transform the target variable (y) before training and convert predictions back afterward.
        #reg is the model we selected in previous block it could be linear or fixedalpha 
        #func=np.log Apply the natural logarithm to the actual ADR values during training.
        #invers Convert predictions from log scale back to normal ADR scale.
        #Because the relationship between the features and ADR might be easier for the model to learn on a logarithmic scale.
        #We test both:
       # log=False: predict ADR directly.
      # log=True: predict log(ADR), then convert predictions back to euros.
    steps = [("pairs", FunctionTransformer(add_pairs, kw_args={"pairs": pairs}))] if pairs else [] #This line decides whether we need to create combined features.
    #This wraps our previously created add_pairs() function so it can be used inside a Scikit-learn Pipeline.
    #kw_args passes the pairs argument to that function.
    return Pipeline(steps + [("prep", prep), ("reg", reg)])
    #prep contain column transfer


def plain_scores(y, p):#Calculating evaluation metrics manually
    #We calculate the metrics independently using NumPy, then compare both results. If they match, our verification passes.
    # y is the actual and p is the predicted
    """The metrics written out by hand, independently of baselines.regression_scores (verification)."""
    y, p = np.asarray(y, float), np.asarray(p, float)#Convert to NumPy arrays
    e = p - y # calculate the prediction error
    return {"MAE": np.sum(np.abs(e)) / len(e), "RMSE": np.sqrt(np.sum(e ** 2) / len(e)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "Bias": p.mean() - y.mean()}


def run_grid(train, checks):
    #- train: the training-period dataset that we prepared earlier.
    # checks: a list where we store verification resul
    """Fit and score every setting on both windows. Returns per-window rows and validation predictions."""
    rows, preds = [], {}
    for w, (window, fit, val) in enumerate(lr_folds(train)): # loop through the windows
        X_fit, y_fit = pp.prepare_features(fit)
        X_val, y_val = pp.prepare_features(val)
        checks.append((f"window {w + 1}: {len(y_fit):,} training / {len(y_val):,} validation rows",
                       (len(y_fit), len(y_val)) == EXPECTED_ROWS[w]))
        #This block checks whether each validation window contains the expected number of training and validation bookings.
        preds[("untuned", w)] = untuned_linear().fit(X_fit, y_fit).predict(X_val) # train the original untuned
        same = make_tuned(True, "none", ("per booking", 300 / len(y_fit))).fit(X_fit, y_fit).predict(X_val)
        preds[("per-booking 300", w)] = same
        #Compare per-booking alpha with fixed alpha = 300
         # a per-booking strength of 300 / rows must give exactly Ridge α 300 (the edge-check setting)
         ##α = strength × number of training bookings
        for log, pair, alpha in SETTINGS:#So SETTINGS contains all 32 configurations.
            start = time.perf_counter() 
            model = make_tuned(log, pair, alpha).fit(X_fit, y_fit)
            seconds = time.perf_counter() - start
            p, p_fit = model.predict(X_val), model.predict(X_fit)
            #p	Predictions on validation data These are compared against the actual validation ADR values to evaluate how well the model predicts bookings it wasn't trained on.
            #p_fit	Predictions on training data These help us understand how well the model fits the data it learned from.
            #Make predictions on training and validation data
            preds[((log, pair, alpha), w)] = p #Save the validation predictions
            s = bl.regression_scores(y_val, p)
            mine = plain_scores(y_val, p)
            #- y_val = the actual ADR values from the validation data.
            # p = the ADR values predicted by the model.
            checks.append(("metric", all(abs(s[k] - mine[k]) < 1e-9 for k in s)))#Compare the two results
            #< 1e-9: check that the difference is extremely close to zero.
            checks.append(("euro scale", bool(np.isfinite(p).all() and abs(p.mean() - y_val.mean()) < 50)))#It checks that the model's predictions look like valid ADR values in euros.
           # np.isfinite(p).all()
         #Checks that every prediction is a valid finite number.
         #For example:
         #- 120.5 → valid.
         #- NaN → invalid.
         #- Infinity → invalid.
         #2. abs(p.mean() - y_val.mean()) < 50
         #- p.mean() = average predicted ADR.
         #- y_val.mean() = average actual ADR.
         #- abs(...) = absolute difference between the two averages.
        #- < 50 = the difference must be less than €50.
            if isinstance(alpha, tuple): #So this condition means: Only perform this check when we're testing PerBookingRidge.
                used = model.named_steps["reg"].regressor_.alpha_ #Get the alpha actually used
                checks.append(("per booking", abs(used - alpha[1] * len(y_fit)) < 1e-9)) #. Verify the formul
                #en(y_fit) gets the number of training rows.
            rows.append({
    # Human-readable name of the complete model configuration
    "Setting": setting_name(log, pair, alpha),

    # Identifies the experiment group: grid, edge check, or per-booking curve
    "Search": search_part((log, pair, alpha)),

    # Records whether the model uses ADR directly or log-transformed ADR
    "Target": "log(ADR)" if log else "ADR",

    # Records which combined feature was tested
    "Combined feature": pair,

    # Records the regularization method and penalty strength
    "Penalty": penalty_name(alpha),

    # Records the actual alpha used by Ridge
    # If no penalty: 0; if per-booking: strength × training rows; otherwise fixed alpha
    "α used": (
        0.0 if alpha is None
        else alpha[1] * len(y_fit) if isinstance(alpha, tuple)
        else float(alpha)
    ),

    # Records which chronological validation window was used
    "Window": window.replace(" to ", " → "),

    # Adds validation metrics: MAE, RMSE, R², and Bias
    **s,

    # Calculates and adds training metrics, with names like Train MAE and Train RMSE
    **{f"Train {k}": v for k, v in bl.regression_scores(y_fit, p_fit).items()},

    # Records how many columns were created after preprocessing and encoding
    "Encoded columns": len(model.named_steps["prep"].get_feature_names_out()),

    # Counts how many validation predictions are below zero
    "Negative predictions": int((p < 0).sum()),

    # Records how many seconds model training took
    "Training time (s)": seconds
})
            #This is where the code saves the results of each experiment after training and evaluating a model.
    return pd.DataFrame(rows), preds
#rows is a list containing the results of every experiment.
#preds this is the dictionary containing the actual predictions produced by each model configuration on each validation window.



def full_data_check(train, selected, absolute):
    # Compares the selected per-booking Ridge model with the best fixed-alpha Ridge model
    #Remember, our project uses two chronological validation windows.
    #This function investigates something different: what happens to Ridge regularization when we increase the amount of training data?
    #It compares two models:
    # selected: the selected per-booking Ridge configuration.
     # absolute: the best fixed-alpha Ridge configuration.
    sets = [(f"Window training data (before {w.split(' to ')[0]})", fit)
            for w, fit, _ in lr_folds(train)]  # Collects the training data from each chronological window

    full = pp.drop_training_duplicates(train)  # Gets all training data and removes duplicate bookings

    sets.append(("FULL training data (before May 2017)", full))  # Adds the full training dataset to our list

    j = pp.NUMERIC.index("ArrivalDateYear")  # Finds the position of ArrivalDateYear in the numeric features list
    #We need this line because the code wants to find the year coefficient later.

    rows = []  # Creates an empty list to store the results

    for label, key in [("selected", selected), ("best absolute α", absolute)]:
        # Tests two models: our selected model and the best fixed-alpha model

        for name, data in sets:
            # Tests each model using every dataset in sets

            X, y = pp.prepare_features(data)  # Separates the input features X from the target ADR values y

            model = make_tuned(*key).fit(X, y)  # Builds and trains the model using the current configuration

            reg = model.named_steps["reg"].regressor_ if key[0] else model.named_steps["reg"]
            # Gets the actual fitted regression model; regressor_ is used when the target was log-transformed
            #key[0] tells us whether log=True or log=False.

            names = list(model.named_steps["prep"].get_feature_names_out())
            # Gets the names of all features after preprocessing and encoding

            scale = model.named_steps["prep"].named_transformers_["numeric"].named_steps["scale"].scale_[j]
            # Gets the scaling value used for ArrivalDateYear by StandardScaler

            per_year = reg.coef_[names.index("numeric__ArrivalDateYear")] / scale
            # Gets the coefficient for ArrivalDateYear and converts it back to its original scale
            #how much does predicted ADR change when the booking year increases by one year

            p = model.predict(X)  # Predicts ADR for the same training data used to fit the model

            rows.append({
                "Model": f"{setting_name(*key)} ({label})",  # Saves the model configuration and its label

                "Training data": name,  # Records which training dataset was used

                "Bookings": len(y),  # Records the number of bookings in this dataset

                "α used": getattr(reg, "alpha_", getattr(reg, "alpha", 0.0)),
                # Gets the actual Ridge alpha; returns 0 if the model has no alpha attribute

                "α per booking": getattr(reg, "alpha_", getattr(reg, "alpha", 0.0)) / len(y),
                # Calculates the alpha value divided by the number of bookings

                "Size of formula (sum of |amounts|)": np.abs(reg.coef_).sum(),
                # Adds the absolute values of all coefficients to measure their total size
                #Why do we calculate this?
                #We want to investigate how much Ridge regularization shrinks the model's coefficients.
                # Smaller total absolute coefficients generally mean stronger shrinkage.
                # Larger total absolute coefficients generally mean less shrinkage.
                "Year trend (% per year)": 100 * (np.exp(per_year) - 1) if key[0] else np.nan,
                # Calculates the percentage yearly trend when using log(ADR); otherwise stores NaN

                "Training MAE": bl.regression_scores(y, p)["MAE"],
                # Calculates how far the training predictions are from the actual ADR values
                #If training MAE is very low but validation MAE is much higher, it may indicate overfitting.

                "Lowest prediction (€)": p.min(),  # Finds the lowest ADR predicted by the model

                "Negative predictions": int((p < 0).sum())
                # Counts how many predicted ADR values are below zero
            })

    return pd.DataFrame(rows), len(full)  # Returns the results as a table and the number of full training rows




def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Allows the terminal to display characters like α and €

    pd.set_option("display.width", 250)  

    pd.set_option("display.max_columns", 30)  
    pd.set_option("display.max_rows", 200) 

    copy_notes = check_copies()  # Checks the dataset for duplicate bookings

    cleaned, _, _ = pp.clean_target(pp.load_data())
    # Loads the dataset and cleans the ADR target; ignores the other two returned values

    train, _ = pp.split_train_test(cleaned)  # Splits the data and keeps the training part only

    checks = []  # Creates an empty list to store verification results

    print(f"Grid search: {len(GRID)} settings + {len(EDGE_GRID)} edge check + {len(CURVE)} per-booking × 2 windows = "
          f"{2 * len(SETTINGS)} fits (run 1 of 2) ...", flush=True)
    # Prints how many model configurations will be trained across both validation windows

    results, preds = run_grid(train, checks)  # Runs the experiments and stores their results and predictions
    # it gives the function our training dataset and the list where verification results are stored

    print("Run 2 of 2 (must give identical scores) ...", flush=True)
    # Announces the second run to check reproducibility

    again, _ = run_grid(train, [])  # Runs the experiments again and stores the results; ignores predictions 
    # make sure run 1 and 2 produce same scores

    # ---------- verification ----------
    # Starts the section that checks whether the experiments worked correctly

    n_metric = sum(1 for n, _ in checks if n == "metric")
    # Counts how many metric verification checks were performed

    named = [(n, ok) for n, ok in checks if n not in ("metric", "euro scale", "per booking")]
#This creates a new list containing the checks we haven't decided to summarize separately.
    named.append((f"every one of the {len(SETTINGS)} settings ({len(GRID)} grid + {len(EDGE_GRID)} edge check + "
                  f"{len(CURVE)} per-booking) scored exactly once on each of the 2 windows",
                  len(results) == 2 * len(SETTINGS) and results.groupby("Setting").Window.nunique().eq(2).all()
                  and results.Setting.nunique() == len(SETTINGS)))
    # Checks that every configuration was tested once in each validation window

    named.append((f"{n_metric} × 4 metric values identical when recomputed with plain formulas",
                   all(ok for n, ok in checks if n == "metric")))
    #all This checks whether every metric check passed.
    # Checks that the independently calculated MAE, RMSE, R², and Bias match

    named.append(("every prediction is finite and in euros (mean within €50 of the actual mean; a log-scale "
                  "prediction would be about €100 off)", all(ok for n, ok in checks if n == "euro scale")))
    # Checks that predictions are valid numbers and are on the euro scale

    named.append(("run 1 = run 2 (all scores identical)",
                  np.allclose(results[VAL + ["Train MAE"]], again[VAL + ["Train MAE"]], rtol=0, atol=1e-9)))
    # Checks that both experiment runs produced practically identical scores
    # as we ran the grid twice

    for w in range(2):  # Repeats the following comparison for both validation windows
        # w is the window

        diff = np.max(np.abs(preds[(UNTUNED, w)] - preds[("untuned", w)]))
        # Finds the largest difference between the original untuned model and its equivalent pipeline version
        ## Verify that the untuned Linear Regression Pipeline produces the same predictions as the original baseline.
        named.append((f"window {w + 1}: the 'ADR · none · no penalty' setting gives the untuned model's predictions "
                      f"(max difference €{diff:.6f})", diff < 1e-4))
        # Checks that both versions produce almost identical predictions

    n_pb = sum(1 for n, _ in checks if n == "per booking")
    # Counts how many per-booking alpha checks were performed

    named.append((f"per-booking penalty: α used = strength × training bookings in all {n_pb} per-booking fits",
                  n_pb == 2 * len(CURVE) and all(ok for n, ok in checks if n == "per booking")))
    # Checks that every per-booking model used the correct alpha formula

    for w in range(2):  # Repeats the comparison for both validation windows

        diff = np.max(np.abs(preds[("per-booking 300", w)] - preds[((True, "none", 300), w)]))
        # Finds the largest prediction difference between per-booking strength adjusted to alpha 300 and fixed alpha 300

        named.append((f"window {w + 1}: per-booking strength 300 ÷ training bookings gives exactly the Ridge α 300 "
                      f"predictions (max difference €{diff:.8f})", diff < 1e-6))
        # Checks that the two equivalent Ridge configurations produce almost identical predictions

    # ---------- create summary ----------
    # Starts building a summary table that combines the results from both validation windows

    summary = results.groupby(["Setting", "Search", "Target", "Combined feature", "Penalty"], sort=False).agg(
        **{"MAE Aug–Nov 2016": ("MAE", "first"), "MAE Dec 2016 – Apr 2017": ("MAE", "last")},
        # Gets the MAE from the first and second validation windows

        **{m: (m, "mean") for m in VAL},
        # Calculates the average of each validation metric across both windows

        **{"Train MAE": ("Train MAE", "mean")},
        # Calculates the average training MAE across both windows

        **{"α Aug–Nov": ("α used", "first"), "α Dec–Apr": ("α used", "last"),
           "Encoded columns": ("Encoded columns", "last"),
           "Negative predictions": ("Negative predictions", "sum"),
           "Training time (s)": ("Training time (s)", "mean")}
        # Saves alpha values, encoded columns, total negative predictions, and average training time
    ).reset_index()  # Converts the grouped columns back into normal DataFrame columns

    named.append(("summary MAE = mean of its two windows", np.allclose(
        summary.MAE, summary[["MAE Aug–Nov 2016", "MAE Dec 2016 – Apr 2017"]].mean(axis=1), rtol=0, atol=1e-12)))
    # Checks that the summary MAE equals the average of the two window MAEs

    for key, expected in EXPECTED_MAE.items():
        # Loops through the previously recorded expected MAE values

        got = summary.loc[summary.Setting == setting_name(*key), "MAE"].iloc[0]
        # Retrieves the current average MAE for the matching model configuration

        named.append((f"'{setting_name(*key)}' reproduces the earlier evidence €{expected:.3f} (got €{got:.3f})",
                      round(got, 3) == expected))
        # Checks whether the current MAE matches the earlier recorded result

    failed = [n for n, ok in named if not ok]
    # Collects the names of all verification checks that failed

    # ---------- rank models ----------
    # Starts comparing and ranking the model configurations

    untuned = summary[summary.Setting == setting_name(*UNTUNED)].iloc[0]
    # Retrieves the untuned Linear Regression result as our reference model

    summary["Change vs untuned"] = summary.MAE - untuned.MAE
    # Calculates how much each model's MAE differs from the untuned model's MAE

    summary["Gap (val − train)"] = summary.MAE - summary["Train MAE"]
    # Calculates the difference between validation MAE and training MAE

    summary = summary.sort_values("MAE", kind="stable").reset_index(drop=True)
    # Sorts the models from lowest MAE (best) to highest MAE (worst)

    summary.insert(0, "Rank", range(1, len(summary) + 1))
    # Adds a ranking column starting from 1
    # Selects the best per-booking model as the final candidate and compares it with the best fixed-alpha model

    curve_ranked = summary[summary.Search == "per-booking curve"]
    # Keeps only the per-booking Ridge configurations

    best, runner_up = curve_ranked.iloc[0], curve_ranked.iloc[1]
    # Gets the best and second-best per-booking configurations based on MAE

    best_absolute = summary[summary.Search != "per-booking curve"].iloc[0]
    # Gets the best configuration that is not part of the per-booking curve

    keys = {setting_name(*k): k for k in SETTINGS}
    # Creates a dictionary connecting each readable setting name to its original configuration tuple
    # ex (false,none,none)="ADR · none · no penalty"

    full_check, full_rows = full_data_check(train, keys[best.Setting], keys[best_absolute.Setting])
    # Compares the selected per-booking model and best fixed-alpha model on different training dataset sizes

    named.append((f"full training data: {full_rows:,} bookings (all training-period bookings, duplicates dropped)",
                  full_rows == FULL_TRAINING_ROWS))
    # Checks that the full training dataset contains the expected number of bookings

    failed = [n for n, ok in named if not ok]
    # Updates the list of failed checks, including the full training data check

    best_windows = results[results.Setting == best.Setting].reset_index(drop=True)
    # Gets the individual validation-window results for the selected model

    untuned_windows = results[results.Setting == untuned.Setting].reset_index(drop=True)
    # Gets the individual validation-window results for the untuned model

    per_window = pd.DataFrame({
        "Window": best_windows.Window,  # Saves the validation window names

        "Untuned MAE": untuned_windows.MAE,  # Saves the untuned model's MAE

        "Selected MAE": best_windows.MAE,  # Saves the selected model's MAE

        "Change": best_windows.MAE - untuned_windows.MAE,  # Calculates the MAE difference between the two models

        "Untuned bias": untuned_windows.Bias,  # Saves the untuned model's prediction bias

        "Selected bias": best_windows.Bias,  # Saves the selected model's prediction bias

        "Selected train MAE": best_windows["Train MAE"],  # Saves the selected model's training MAE

        "Selected gap": best_windows.MAE - best_windows["Train MAE"]  # Calculates the selected model's validation-training gap
    })

    # each choice averaged over all settings that contain it (how much each part of the grid matters)
    # Starts calculating the average effect of the different choices tested in the main grid

    effects = pd.concat([
        summary[summary.Search == "grid"].groupby(col, sort=False).agg(
            **{"Mean MAE": ("MAE", "mean"), "Best MAE": ("MAE", "min"),
               "Mean gap": ("Gap (val − train)", "mean")})
        .reset_index().rename(columns={col: "Choice"}).assign(Part=col)
        # Groups configurations by one choice and calculates their average MAE, best MAE, and average gap
        for col in ["Target", "Combined feature", "Penalty"]
        # Repeats this analysis for target transformation, combined features, and penalty
    ])[["Part", "Choice", "Mean MAE", "Best MAE", "Mean gap"]]
    # Combines the three analyses into one effects table

    results.to_csv(GRID_CSV, index=False)  # Saves the detailed experiment results to a CSV file

    curve_cols = ["Rank", "Setting", "α Aug–Nov", "α Dec–Apr", "MAE Aug–Nov 2016", "MAE Dec 2016 – Apr 2017", "MAE",
                  "Bias", "Train MAE", "Gap (val − train)"]
    # Chooses the columns we want to display when comparing alpha configurations

    log_none = summary[(summary.Target == "log(ADR)") & (summary["Combined feature"] == "none")]
    # Keeps models using log(ADR) without combined features

    alpha_curve = log_none[log_none.Search != "per-booking curve"].sort_values("α Dec–Apr")[curve_cols]
    # Creates a comparison table of fixed-alpha configurations, sorted by alpha

    booking_curve = log_none[(log_none.Search == "per-booking curve") | (log_none.Penalty == "no penalty")
                             ].sort_values("α Dec–Apr")[curve_cols]
    # Creates a comparison table of per-booking configurations plus the no-penalty model, sorted by alpha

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
