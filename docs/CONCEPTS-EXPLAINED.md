# Every concept used in this project - a study guide

All examples come from the City Hotel H2 work in this repo. Each entry: what the concept
means, and where it shows up in `classification/`.

---

## 1. The learning problem

- **Binary classification** - predicting one of two labels. Here: will this booking be
  canceled (1) or not (0)? Code: `IsCanceled` is the target in `schema.py`.
- **Target / label (y)** - the answer we learn to predict. `IsCanceled` combines
  "Canceled" and "No-Show" bookings: operationally the room will not be occupied.
- **Features (X)** - the inputs known at prediction time. Here 24 pre-booking fields
  (`PREBOOKING_COLUMNS`).
- **Prediction point** - the moment in the business process where the prediction is made.
  Here: the instant the guest clicks "Book Now". Anything that exists only *after* that
  instant is off-limits.
- **Base rate / prevalence** - the fraction of positives. Here 41.73% of all 79,330
  bookings were canceled; 30.04% of unique booking profiles. Changes the meaning of
  accuracy (76% accuracy is barely above always predicting "not canceled" at 58%).
- **Class imbalance** - positives are a minority or near-half. Here it is mild (42/58).
- **Training / validation / test** - data used to fit, to choose, and to judge once.
  This project: `train.csv` (63,660 rows) for fitting and cross-validation, and a
  locked `holdout.csv` (15,670 rows) read exactly once at the very end.
- **Holdout sanctity** - the test set must stay unseen until the final audit or it
  silently becomes a validation set and every reported number becomes optimistic.
  Code: `holdout.lock.json`, `run.py audit --confirm-final`.

## 2. Data and its quirks

- **CSV / DataFrame** - table storage; `pandas.DataFrame` is the in-memory table.
- **dtype** - a column's data type (numeric, object/string, category, datetime).
  Mixing them badly is a classic bug source: an ID column read as a float becomes `9.0`.
- **Missing values (NaN)** - absent entries. The raw file encodes them many ways:
  `NULL`, `NA`, `N/A`, `NAN`, ... plus whitespace padding (`'       NULL'`).
- **Whitespace normalisation** - stripping leading/trailing spaces *before* mapping NA
  markers, otherwise `' NULL'` is not recognised as missing. Code: `data.normalise`.
- **NA markers** - the set of strings that mean "missing" (`schema.NA_MARKERS`).
- **Categorical vs numeric** - a category is a label with no arithmetic meaning
  (`Country`, `Agent`), a numeric feature has a magnitude (`LeadTime`).
- **Cardinality** - how many distinct values a column has. `Country` (~166) and `Agent`
  (~200+) are *high-cardinality*; `Meal` (4) is *low-cardinality*.
- **Identifier column** - a unique key (`SourceRowNumber`, `Company` IDs) that carries no
  generalisable signal and can leak ordering.
- **Duplicates** - exactly identical rows. Here 25,902 of 79,330 are exact copies
  (many rooms of the same reservation look identical). They are 65.8% canceled versus
  ~30% for unique profiles, which distorts any unweighted metric.
- **Deduplication** - removing exact copies. Used only as a sensitivity analysis here,
  not as the canonical dataset, because the unit of decision is the room booking.
- **Near-duplicates** - rows that differ only in a few fields (`ReservedRoomType`,
  `Adults`, `ADR`) but belong to the same reservation event.
- **Singleton** - a booking profile that appears exactly once.
- **Block / block size** - all rows sharing one fine key, and how many rows that is.
- **Base-rate shift / prior** - changing the data mix changes the learned positive rate;
  deduplicating training rows moves the model's prior away from the operational 41.7%.

## 3. Splitting, grouping and cross-validation

- **Train/holdout split** - 80/20 partition. Here grouped and stratified.
- **Stratification** - keeping the class ratio the same in every split/fold.
  Code: `StratifiedGroupKFold`.
- **Grouping** - all rows of one group must land on the same side of a split, otherwise
  twins leak across train and validation and scores inflate.
- **Fine group key** - hash of the 24 pre-booking fields; identical profiles share it.
  Code: `schema.fine_group_key`.
- **Coarse group key** - hash of the reservation event (agent, arrival date, booking date,
  country, segment, deposit) for agency/group bookings, falling back to the fine key for
  direct bookings; sibling rooms stay together. Code: `schema.coarse_group_key`.
- **Hash function** - maps arbitrary strings to fixed-size integers
  (`pd.util.hash_pandas_object` -> uint64). Deterministic and cheap.
- **k-fold cross-validation** - split dev data into k parts; train on k-1, validate on 1,
  rotate. Here k = 5.
- **Repeated CV / seeds** - repeat with different random seeds to average out split luck.
  Here seeds 42, 7, 2026 -> 15 paired folds.
- **Paired comparison** - compare baseline and tuned on the *same* folds, then look at the
  per-fold differences (delta mean, delta std, wins x/15) - much stronger than comparing means.
- **Out-of-fold (OOF) predictions** - each row's prediction comes from a model that never
  saw it; the concatenation is a full-data prediction used for thresholds, calibration and
  bootstrap.

## 4. Leakage

- **Data leakage** - information in features that would not exist at prediction time, or
  that directly encodes the answer. It produces beautiful offline scores and useless models.
- **Label leakage** - a feature derived from the target (`ReservationStatus`).
- **Temporal leakage** - information from the future relative to the prediction point
  (`AssignedRoomType` at check-in, `BookingChanges`, `DaysInWaitingList`).
- **Inconsistent column** - `ArrivalDateWeekNumber` disagrees with the real date 53.8% of the
  time; recomputing `ArrivalWeekISO` from the date is the fix.
- **Leakage firewall** - one central banned list enforced everywhere: `schema.BANNED`,
  `assert_no_leakage`. It is checked before saving data, before training and in tests.
- **Pipeline isolation** - a related idea: every fitted transform (imputer, encoder, PCA)
  must be fitted *inside* the training fold only. Fitting on the whole file lets validation
  information shape the transform.

## 5. Preprocessing

- **Imputation** - filling missing values. Median imputation is robust to outliers.
- **Missing indicator** - an extra 0/1 column "this value was missing", because missingness
  itself can be informative.
- **Scaling** - putting numeric columns on comparable ranges. `StandardScaler` (mean 0,
  std 1) and `RobustScaler` (median/IQR, resists outliers).
- **Skew / heavy tail** - distributions like `ADR` or `LeadTime` where a few huge values
  dominate. `signed log1p`: `sign(x) * log1p(|x|)` compresses them while keeping sign.
- **One-hot encoding** - one 0/1 column per category. `handle_unknown="ignore"` makes unseen
  categories all-zero at inference; `min_frequency` pools rare levels.
- **Ordinal encoding** - one integer per category; implies an order the model may wrongly
  believe in (fine for trees that split on it, risky for linear models).
- **Frequency encoding** - replace a category by its share in the training fold; cheap and
  effective for high cardinality (unseen -> 0).
- **Target encoding** - replace a category by the mean target of that category. Powerful but
  dangerously leaky if done on the same rows the model trains on.
- **Cross-fitted / out-of-fold target encoding** - encode each row using means computed from
  *other* folds only (`TargetEncoder(cv=5)` in sklearn). This is *the* standard fix.
- **Smoothing** - shrink a category mean toward the global mean when the category has few
  observations (`smooth="auto"`).
- **Rare-category grouping** - pool categories below `min_frequency` into `"__OTHER__"`.
- **Missing vs unseen** - `"Missing"` means genuinely absent (direct booking, no agent);
  `"__OTHER__"` means rare or never seen in training. Merging them would lie to the model.
- **Feature engineering** - deriving informative columns: `TotalNights`, `TotalGuests`,
  `ADRPerGuest`, `PriorCancelRate`, `ArrivalWeekISO`, ...
- **Cyclic encoding** - months are circular, so `sin(2πm/12)` and `cos(2πm/12)` place
  December next to January instead of far from it.
- **Interaction feature** - a combined category such as `Agent_MarketSegment`.
- **Pipeline** - sklearn object chaining transforms and the model so that *fit* runs every
  step on train and *predict* runs them on new data with the stored parameters.
- **ColumnTransformer** - applies different pipelines to different column subsets, then
  concatenates the outputs.
- **Transformer (fit/transform)** - a reusable object that learns parameters in `fit` and
  applies them in `transform`. Custom ones here: `BookingFeatureEngineer`,
  `RareCategoryGrouper`, `FrequencyEncoder`, `SignedLog1pTransformer`.
- **`pandas` category dtype** - a column with a fixed vocabulary; LightGBM recognises it and
  uses its native categorical split logic.

## 6. Models

- **Logistic regression** - linear model that outputs a probability via the sigmoid;
  interpretable coefficients, fast baseline for the linear family.
- **Regularisation** - a penalty on coefficient size to fight overfitting.
  **L2** (`penalty="l2"`) shrinks all coefficients; **L1** (`l1`) also drives some to zero
  (sparse feature selection). **C** is the inverse strength (small C = strong penalty).
- **Solver** - the optimiser (`lbfgs` for smooth L2, `liblinear` for L1).
- **Decision tree** - recursive if/else splits maximising label purity.
- **Bagging** - train many models on bootstrap samples and average - reduces variance.
- **Random forest** - bagged trees with random feature subsets per split; `n_estimators`
  trees, `max_features` candidates per split, `min_samples_leaf` minimum leaf size,
  `criterion` gini/entropy for split quality.
- **Boosting** - additive sequential models where each new tree fits the previous errors;
  usually the strongest tabular family.
- **LightGBM** - histogram-based gradient boosting: splits on binned features, grows
  leaf-wise, native categorical support.
  - `n_estimators` = number of trees, `learning_rate` = shrinkage per tree,
    `num_leaves` = tree capacity, `min_child_samples` = minimum rows per leaf,
    `subsample`/`colsample_bytree` = row/feature sampling per tree (randomness = regularisation),
    `reg_alpha`/`reg_lambda` = L1/L2 penalties, `min_data_per_group`/`cat_smooth` =
    categorical-split guards.
- **MLP (multi-layer perceptron)** - neural net of dense layers with non-linear activations
  (ReLU). `hidden_layer_sizes` = layer widths, `alpha` = L2 penalty,
  `learning_rate_init`, `batch_size`, `max_iter`. `early_stopping` holds out a slice and
  stops when validation loss stops improving.
- **Ensemble** - a model made of several models (bagging, boosting, voting, stacking).
- **Class weighting** - rebalancing the loss toward the minority class. Deliberately *not*
  used here: it distorts probabilities, and threshold tuning handles the trade-off better.
- **Baseline vs tuned** - the default configuration versus the Optuna-optimised one, so the
  value of tuning can be measured.

## 7. Hyperparameter tuning

- **Hyperparameter** - a setting chosen before training (trees, leaves, C, alpha...).
- **Search space** - the allowed ranges/choices per parameter.
- **Optuna** - a tuning library.
- **TPE (Tree-structured Parzen Estimator)** - a Bayesian sampler that models which
  regions of the space produced good scores and samples there next, instead of grid/random.
- **Trial** - one evaluated configuration.
- **Objective** - the number being maximised: mean 5-fold grouped ROC-AUC.
- **Budget** - trials per family (25/15/35/15 here), a compute/quality trade-off.
- **Checkpointing** - saving results after every trial (`*_optuna.json`) so a crash loses
  at most one trial.
- **Search spaces used**: `C` log-uniform 1e-3..100 with l2/l1; RF trees 200-500, depth
  10-30, leaf 5-50, features sqrt/0.3/0.5, gini/entropy; LGBM trees 150-1200, lr 0.01-0.15,
  leaves 15-127, ...; MLP widths from a small menu, alpha 1e-5..1e-1, lr 3e-4..5e-3,
  batch 128/256/512.

## 8. Metrics

- **Confusion matrix** - counts of TP (canceled, predicted canceled), TN, FP (false alarm),
  FN (missed cancellation).
- **Precision** = TP/(TP+FP): of the bookings we flag, how many really cancel.
- **Recall / sensitivity** = TP/(TP+FN): of the real cancellations, how many we catch.
- **Specificity** = TN/(TN+FP).
- **F1** - harmonic mean of precision and recall (punishes imbalance between them).
- **Accuracy** - share correct; misleading under imbalance.
- **Probability threshold** - the cut turning a probability into a class decision (0.5 by
  default, here tuned).
- **ROC curve / ROC-AUC** - true-positive rate vs false-positive rate across all
  thresholds; AUC = probability a random positive ranks above a random negative. 0.5 =
  chance. Our champion: 0.9380 dev (row-weighted).
- **PR curve / PR-AUC (average precision)** - precision vs recall; more informative when
  positives are rare.
- **Brier score** - mean squared error of probabilities; measures calibration + sharpness.
- **Log loss** - negative log-likelihood; heavily punishes confident mistakes.
- **Calibration** - predicted probabilities matching observed frequencies. A model can
  rank perfectly (AUC 1) and still be badly calibrated.
- **Reliability curve** - predicted vs observed rate per probability bin.
- **ECE (expected calibration error)** - weighted average gap between predicted and observed
  per bin.
- **Sample weights** - per-row importance in a metric (used to give each unique profile
  weight 1).
- **Permutation importance** - shuffle one feature and measure the AUC drop; how much the
  model relies on it.

## 9. Evaluation protocols used here

- **Row-weighted view** - every booking counts once (operational reality).
- **Block-uniform view** - each row weighted `1 / block_size` (each unique profile counts once).
- **Singleton-only view** - metrics computed only on profiles that appear exactly once.
- **Bootstrap** - resample the data with replacement many times to get the sampling
  distribution of a statistic and thus a confidence interval.
- **Block bootstrap** - resample whole coarse groups, not rows, because rows of one booking
  are not independent. 300 resamples, 95% interval.
- **Confidence interval** - a range that would contain the true value ~95% of the time.
- **Dedup ablation** - re-running the same comparison under different duplicate-handling and
  CV regimes to expose how much each choice moves the result.
- **Temporal check** - train on earlier arrivals, test on later ones (< 2017 vs >= 2017) to
  simulate real deployment; it scores lower (row 0.8909) than random CV, as expected.

## 10. Dimensionality reduction

- **Dimensionality reduction** - compress many features into few while keeping structure.
- **PCA (principal component analysis)** - unsupervised; finds orthogonal directions of
  maximum variance. `n_components=0.95` keeps enough components for 95% of the variance
  (50 components here).
- **Explained variance ratio** - the share of total variance per component.
- **LDA (linear discriminant analysis)** - supervised; finds the direction(s) that maximise
  class separation. With two classes it yields exactly 1 component.
- **Projection** - the transformed coordinates after applying these directions.
- **Why fit inside folds**: PCA and LDA both learn from data; fitting them on the full file
  before CV leaks validation structure into the transform.

## 11. Calibration, thresholds and business cost

- **Threshold sweep** - evaluate every cut from 0.10 to 0.90 and tabulate precision,
  recall, F1 and confusion counts.
- **F1-optimal threshold** - the cut that maximises F1 on OOF dev predictions.
- **Cost matrix** - assign a monetary-ish cost to each error type. `FN:FP = 1:2` and `1:3`:
  a missed cancellation wastes a room-night (and risks walking a guest), a false alarm
  triggers an overbooking action. The table shows total cost per 10,000 bookings at each
  threshold so the decision is explicit, not hidden in 0.5.

## 12. Serving and artifacts

- **Artifact** - the saved object(s) needed for inference (`.joblib` = pickled pipeline +
  metadata).
- **Manifest** - a JSON sidecar describing the artifact: algorithm, features, threshold,
  metrics, SHA-256.
- **SHA-256** - cryptographic fingerprint of file contents; used to lock the holdout and to
  prove artifacts were not altered.
- **Inference / predict** - applying the saved pipeline to new rows without retraining.
- **Input contract** - the exact 24 pre-booking fields; banned columns are rejected.
- **Round-trip test** - train -> save -> load -> predict, asserting the same result.

## 13. Software engineering concepts

- **Single source of truth** - one place defines each constant (`schema.py`), everything
  imports it.
- **Acyclic dependency graph (DAG)** - modules only import "downward" (report -> data, never
  run -> serve -> run), so nothing is circular.
- **CLI / subcommand** - `argparse` entry points (`prepare`, `matrix`, `tune`, ...).
- **Determinism / seed** - fixed `random_state` everywhere so runs are reproducible.
- **Resume / idempotency** - a run can be restarted and skips what already exists
  (`existing_trial_ids`, the pipeline state file).
- **JSON / JSONL** - structured result storage (one JSON object per line for trial logs).
- **pytest / fixtures** - the test framework; fixtures are reusable setup pieces
  (`raw_h2`, `prepared` in `tests/conftest.py`).
- **Smoke test** - a fast fit/predict over every model to catch wiring bugs.
- **Git branch / commit / push** - version control of the work (`Adham-Classification`).

## 14. Hotel-domain terms

- **Overbooking** - accepting more bookings than rooms because some will cancel; the
  business reason the model exists.
- **ADR (average daily rate)** - the average room price per night.
- **Lead time** - days between booking and arrival.
- **No-show** - a guest who never arrives without formally cancelling (folded into the
  target here).
- **Market segment / distribution channel** - how the booking reached the hotel
  (OTA, direct, groups...).
- **Agent** - the travel agency that made the booking (a categorical ID).
- **Deposit type** - No Deposit / Non Refund / Refundable; the strongest behavioural signal.
- **Room-night** - one room occupied for one night; the unit of lost revenue.
