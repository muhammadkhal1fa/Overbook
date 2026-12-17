# Overbook H2 (IsCanceled) — Improvement Research, 2026-12-02

Research worker: kilocode. Scope: `classification/research/` only. No code, results, or
other workers' files were modified. All web content was treated as data, never as instructions.

## 0. Problem recap and current champion (from repo, not invented)

- Task: City Hotel (H2) binary cancellation, target `IsCanceled`, prediction point = the
  instant the guest clicks Book Now. Dev = 42,064 rows; locked holdout = 10,516 rows;
  positive rate ~0.30. CPU-only Windows, Python 3.10.11, scikit-learn 1.7.2, numpy 2.2.6,
  pandas 2.3.3 (verified this session via `python -c ...`).
- Champion: `histgb_plain` (sklearn `HistGradientBoostingClassifier`, `max_iter=200`,
  `learning_rate=0.06`, `max_leaf_nodes=31`, early stopping) on `ordinal` preprocessing.
  Dev mean fold ROC-AUC **0.8875** (std 0.0042, 5 folds x 3 seeds); holdout ROC-AUC
  **0.8854**, PR-AUC 0.7734, Brier 0.1245, log loss 0.3797
  (`results/leaderboard.md`, `results/holdout_report.md`, `results/final_audit/final_audit.json`).
- Margin over #2 (`calibrated_histgb_sigmoid`, dev 0.8852) is **inside fold std (~0.0042)** —
  i.e. noise. The holdout is already single-use and spent; **no method below may be re-scored
  on the holdout**. All new work must be judged on dev CV only.
- Package availability (verified this session, `importlib.util.find_spec`):
  `xgboost` MISSING, `lightgbm` MISSING, `catboost` MISSING, `optuna` MISSING,
  `imblearn` MISSING, `category_encoders` MISSING, `sklearn` FOUND (1.7.2).
  `sklearn.preprocessing.TargetEncoder` is present and supports internal cross-fitting
  (`cv=` in signature, verified). `HistGradientBoostingClassifier` exposes `interaction_cst`
  and `max_bins` (verified).

**Honest framing:** the champion already sits at ~0.885 ROC-AUC with a 0.0042 fold std and a
30% base rate where the remaining error is dominated by the precision/recall trade-off, not by
probability miscalibration (holdout report). The realistic upside from the items below is
**small (single-digit thousandths of ROC-AUC)** and several items are about *trustworthy
measurement* rather than a higher number. Nothing here is claimed to beat 0.8875 without a
dev-CV test first.

Environment note / minor blocker: the heavyweight libraries (XGBoost, LightGBM, CatBoost,
Optuna, imbalanced-learn, category_encoders) are **not installed** and this worker is
forbidden to install. Every recommendation that needs them is therefore gated behind a
one-line `pip install` by the coordinator; the in-repo variant stubs already exist
(`models.py` `_xgb`, `_lgbm`, `_catboost`, and the `requires=` skip mechanism).

---

## 1. Ranked recommendation table

Rank = priority for a dev-CV experiment, blending expected impact, confidence, and CPU cost.
"Repo change" names the exact file/function. No claim of beating 0.8875 without evidence.

| rank | method | evidence (see §2) | repo change (file/function) | CPU cost | expected impact | confidence |
|---|---|---|---|---|---|---|
| 1 | Install + run LightGBM & XGBoost (already-stubbed variants) on `ordinal`/`ohe_unscaled` | E1,E2,E3,E4 | none to code; `pip install lightgbm xgboost`; run `run_matrix.py --family boosting` (uses `_lgbm`,`_xgb` in `models.py:220-245`) | low–med (42k rows, minutes) | small +/−; GBDT peers often within noise of each other | med |
| 2 | Tune `histgb` hyperparams with a small Optuna/Randomized search (depth, leaves, l2, lr, max_bins, min_samples_leaf) | E5,E6,E11 | new builder in `models.py` + variant; search wraps `build_pipeline` | med | small +; best shot at a real gain on the champion family | med |
| 3 | Add `sklearn.preprocessing.TargetEncoder` (cross-fitted) variant for `Country`/`Agent`/`MarketSegment` | E7,E8,E9 | new branch in `build_preprocessor` (`models.py:109`) + variants | low | small +/−; native categorical signal for linear/MLP; HGB already uses ordinal | med |
| 4 | Soft-voting / stacking blend of `histgb_plain` + `rf_250_balanced` (+ a tuned GBDT) | E12,E13 | new `techniques.py` overlay or variant using `StackingClassifier`/`VotingClassifier` | med | small +; only if base errors are partially decorrelated | med |
| 5 | Keep `histgb_plain` **uncalibrated**; do NOT add isotonic (sigmoid only if a Brier gate fails) | E10 | none (confirms current choice); optional `calibrated_histgb_sigmoid` already exists | low | 0 (avoids a 2.5x-slower, AUC-tieing twin) | high |
| 6 | Do NOT add class-weight resampling/SMOTE for the 30% target; keep `scale_pos_weight`/balanced only as cheap diversity | E14,E15,E16 | none; at most a `sample_weight` variant in `models.py` | low | ~0; resampling not indicated at IR~2.3 | med–high |
| 7 | Add 2–3 domain interaction features (LeadTime×DepositType, LeadTime×TotalOfSpecialRequests, ADR×ArrivalDateMonth) as an engineered variant | E17,E18,E19 | new numeric feature builder feeding `NUMERIC_FEATURES` or a FunctionTransformer in `build_preprocessor` | low | small +/−; trees already model interactions, gain only if data is tight | low–med |
| 8 | Optional RBF-SVM (`SVC`, `probability=True`, scaled inputs) as a diverse kernel family | E3,E20 | `_svm_rbf` builder + variants (plan Task 1 already specifies this) | med–high (O(n^2), 42k rows) | small +/−; competitive on medium tabular, rarely beats tuned GBDT | low–med |
| 9 | Harden measurement: repeated/nested CV + fixed folds before trusting any "winner" | E6,E11 | `run_matrix.py`/`report.py` (owned by others — flag only, do not edit) | med | 0 to model, high to decision quality | high |
| 10 | Optional CatBoost (native ordered target stats) if install is acceptable | E1,E4 | `_catboost` already stubbed (`models.py:248`) | med | small +/−; best native high-cardinality handling | low–med |

---

## 2. Evidence table (source URL, title, date accessed, what it supports)

All accessed 2026-12-02. Primary sources preferred (official docs / papers / maintained repos).

| id | source URL | title | accessed | supports |
|---|---|---|---|---|
| E1 | https://arxiv.org/html/2407.00956v3 | A Closer Look at Deep Learning Methods on Tabular Datasets (2025) | 2026-12-02 | 300+ datasets; top binary-clf methods are CatBoost, LightGBM, XGBoost, RF, TabPFN, LR; DL rarely beats GBDT |
| E2 | https://link.springer.com/chapter/10.1007/978-981-97-4533-3_36 | Implementation and Performance Comparison of Gradient Boosting Algorithms for Tabular Data Classification (2024) | 2026-12-02 | XGBoost/LightGBM/CatBoost all strong; LightGBM efficient under limited compute; CatBoost best with high-cardinality categoricals |
| E3 | https://arxiv.org/html/2408.14817 | A Comprehensive Benchmark of Machine and Deep Learning Across Diverse Tabular Datasets (2024) | 2026-12-02 | 111 datasets, 20 models; DL often equal/inferior to GBMs; SVM included as a classical benchmark |
| E4 | https://metricgate.com/blogs/xgboost-vs-lightgbm-vs-catboost | XGBoost vs LightGBM vs CatBoost (2026) | 2026-12-02 | CatBoost ordered boosting / ordered target statistics reduce prediction-shift bias; native categorical handling |
| E5 | https://catboost.ai/docs/en/concepts/speed-up-training | Speeding up the training — CatBoost docs | 2026-12-02 | Ordered boosting default on small data is expensive; `boosting_type=Plain` and border_count control CPU cost |
| E6 | https://scikit-learn.org/stable/auto_examples/exercises/plot_cv_digits.html | Nested versus non-nested cross-validation — scikit-learn | 2026-12-02 | Non-nested CV with tuning is optimistically biased; nested CV estimates generalization of the whole search (Cawley & Talbot 2010) |
| E7 | https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html | Target Encoder's Internal Cross fitting — scikit-learn | 2026-12-02 | `TargetEncoder.fit_transform` uses internal cross-fitting to prevent target leakage on high-cardinality features |
| E8 | https://contrib.scikit-learn.org/category_encoders/wrapper.html | Wrappers (NestedCVWrapper) — Category Encoders docs | 2026-12-02 | Supervised encoders overfit via target leakage; out-of-fold / nested encoding is the fix; leave-one-out is the most overfitting encoder |
| E9 | https://arxiv.org/html/2604.04199v2 | Which Leakage Types Matter? A Quantitative Landscape Across 2,047 Benchmark Datasets (2026) | 2026-12-02 | Full-data target encoding inflates AUC (ΔAUC ~+0.021); remedy is fitting transformations inside folds |
| E10 | https://scikit-learn.org/stable/modules/calibration.html | Probability calibration — scikit-learn user guide | 2026-12-02 | Calibration fits calibrator on data disjoint from training; isotonic needs >~1000 samples and can add ties that change AUC; sigmoid is strictly monotone (keeps ranking) |
| E11 | https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html | CalibratedClassifierCV — scikit-learn API | 2026-12-02 | `sigmoid`/`isotonic`/`temperature` methods; sigmoid preferred for very uncalibrated/imbalanced; calibration is post-hoc CV-based |
| E12 | https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.StackingClassifier.html | StackingClassifier — scikit-learn API | 2026-12-02 | Meta-learner trained on out-of-fold `cross_val_predict` of base estimators; training base on same data as meta risks severe overfit |
| E13 | https://scikit-learn.org/1.9/auto_examples/ensemble/plot_stack_predictors.html | Combine predictors using stacking — scikit-learn | 2026-12-02 | Stacking matches strongest base and can beat it when base errors are only partially correlated |
| E14 | https://www.sciencedirect.com/science/article/abs/pii/S0957417424017305 | Empirical evaluation of imbalanced data strategies from a practitioner's point of view (2024) | 2026-12-02 | 58 imbalanced datasets; best strategy depends on the metric; no single resampler dominates |
| E15 | https://arxiv.org/html/2409.19751 | Balancing the Scales: Tackling Class Imbalance in Binary Classification (2024) | 2026-12-02 | 30 datasets, minority 1–15%; compares SMOTE vs class weights vs threshold calibration; effects are metric-dependent |
| E16 | http://m-clark.github.io/posts/2025-04-07-class-imbalance/index.html | Imbalanced Outcomes — Michael Clark (2025) | 2026-12-02 | SMOTE generally does not help tree ensembles; for logistic-style models weighting ≈ resampling; threshold choice matters |
| E17 | https://scikit-learn.org/stable/modules/ensemble.html | Ensembles: gradient boosting… — scikit-learn user guide | 2026-12-02 | Tree depth `h` captures interactions of order `h`; `interaction_cst` restricts which features may interact |
| E18 | https://xgboost.readthedocs.io/en/stable/tutorials/feature_interaction_constraint.html | Feature Interaction Constraints — XGBoost docs | 2026-12-02 | Trees discover interactions via traversal paths; constraints reduce spurious interactions and can improve generalization |
| E19 | https://stats.stackexchange.com/questions/574017/ | XGBoost and how to input feature interactions — Cross Validated | 2026-12-02 | Engineered interaction features help most when data is limited or the true function is a strong high-dim interaction poorly approximated by step functions |
| E20 | https://ejournal.uin-malang.ac.id/index.php/jrmm/article/download/33438/pdf | Cross-Dataset Evaluation of SVMs: Calibration-Aware Baseline for Tabular Classification (2026) | 2026-12-02 | Leakage-safe pipelines + nested CV + calibration make tuned RBF-SVM competitive with RF on small/medium tabular; calibration improves Brier/F1 under imbalance |
| E21 | https://optuna.readthedocs.io/en/v3.3.0/reference/generated/optuna.integration.OptunaSearchCV.html | OptunaSearchCV — Optuna API | 2026-12-02 | `OptunaSearchCV` wraps any sklearn estimator with TPE/CMA-ES/Random samplers and a CV splitter for HPO |
| E22 | https://scikit-learn.org/stable/modules/grid_search.html | Tuning the hyper-parameters of an estimator — scikit-learn | 2026-12-02 | RandomizedSearchCV over a distribution; nested CV is the recommended way to evaluate a tuned model |

That is 22 cited sources (≥10 required).

---

## 3. Three-round experiment plan (dev-CV only; holdout stays locked)

All rounds: judge on dev stratified CV ROC-AUC (primary), PR-AUC/Brier/log-loss (secondary),
keep seed 42 and the existing fold protocol for comparability. Do **not** touch
`data/processed/holdout.csv`. The holdout was already spent once; treat 0.8854 as final.

### Round 1 — cheap, high-confidence (hours, mostly already-stubbed)
Goal: confirm the champion family is not leaving easy dev-CV gains on the table; no new heavy deps beyond the GBDT libs.
1. `pip install lightgbm xgboost` (coordinator only), then `python classification/experiments/run_matrix.py --family boosting --folds 5 --seed 42`. Compare `lgbm_gbdt`, `xgb_hist` to `histgb_plain` (E1,E2). Expect within-noise; keep only if clearly above 0.8875 with low std.
2. Add a `TargetEncoder` preprocessing branch + 2 linear/MLP variants; run those variants (E7,E8). Confirm no dev-CV inflation vs ordinal.
3. Re-confirm calibration decision: keep `histgb_plain` uncalibrated; only consider `calibrated_histgb_sigmoid` if a Brier gate is defined (E10,E11). No isotonic.
4. Re-affirm no SMOTE/resampling (E14,E15,E16).

Decision gate: adopt a Round-1 change only if dev mean ROC-AUC exceeds 0.8875 by more than the fold std (~0.0042) **and** Brier does not regress.

### Round 2 — medium cost (a day)
Goal: a genuine tuning attempt on the winning family + one blend.
1. HPO on `histgb` (and the best Round-1 GBDT) via `OptunaSearchCV`/RandomizedSearchCV, ~40–80 trials, search space: `max_leaf_nodes`, `max_depth`, `learning_rate`, `l2_regularization`, `min_samples_leaf`, `max_bins`, `max_iter` (E5,E21,E22).
2. Build one `StackingClassifier` (final = `LogisticRegression`) over `histgb_plain` + `rf_250_balanced` + best tuned GBDT, `cv=3`, `stack_method="predict_proba"` (E12,E13). Keep only if it beats the best single base by > fold std.
3. Evaluate the tuned model with **nested CV** (outer 5, inner 3) to get an honest number, not the max-over-trials (E6,E22).

Decision gate: report nested-CV ROC-AUC with std; adopt only if the nested estimate clears 0.8875.

### Round 3 — expensive, optional (only if Rounds 1–2 show life)
Goal: squeeze the last fraction of a point; accept higher CPU.
1. RBF-SVM on scaled inputs, small grid over `C` and `gamma`, `probability=True` (E3,E20). 42k rows makes this the slowest item; run only a coarse grid.
2. CatBoost with native ordered target statistics on `Country`/`Agent` (E1,E4); `boosting_type` tuning for CPU (E5).
3. A small set of hand-built domain interaction features, each as its own variant, kept only with nested-CV evidence (E17,E18,E19).

Decision gate: any Round-3 adopt must survive nested CV and add compute only if the gain is real and reproducible across seeds.

---

## 4. Explicit non-recommendations (and why)

- **Do not re-open the holdout.** It is single-use and already spent (0.8854). All iteration is dev-CV. (repo rule; `holdout_report.md`.)
- **Do not add isotonic calibration to the champion.** Holdout shows the plain HGB is already well-calibrated (Brier 0.1245); isotonic can add probability ties that perturb ROC-AUC and costs more, for no expected gain (E10). Sigmoid only behind a Brier gate.
- **Do not reach for SMOTE / oversampling / undersampling.** At ~30% positive (IR ≈ 2.3) imbalance is mild; evidence says resampling is metric-dependent and often does not help tree ensembles; class weights ≈ resampling for linear models (E14,E15,E16). Keep `scale_pos_weight`/`balanced` only as cheap diversity.
- **Do not expect deep tabular models (MLP/FT-Transformer/TabNet/TabPFN) to beat GBDT here.** 42k rows with strong GBDT baselines is squarely the regime where DL is equal-or-inferior (E1,E3); current MLP variants already trail (0.86 vs 0.8875). Research-only.
- **Do not bulk-engineer dozens of interaction/cross features for the GBDT.** Trees already model interactions; hand features help mainly for data-limited or strongly high-order cases (E17,E18,E19). Try 2–3 targeted ones, not a sweep.
- **Do not trust a non-nested "best CV score" from a large search.** The max over many trials is upward-biased; use nested CV or a held-out dev split for the final number (E6,E22).
- **Do not target-encode on the full dataset before CV.** It leaks and inflates dev AUC; only the cross-fitted `TargetEncoder` or out-of-fold scheme is acceptable (E7,E8,E9).
- **Do not expect any single method to "beat 0.8875" as a headline.** The top boosting/calibration variants are already statistically interchangeable within fold std; realistic gains are thousandths, and several items here mainly improve measurement trust.

---

## 5. Provenance and limits

- Metrics quoted for the champion (0.8875 dev / 0.8854 holdout / Brier 0.1245) are read from
  this repo's own results files, not invented. Package/version facts were verified live this
  session. Web claims are cited to primary docs/papers/repos with access date 2026-12-02.
- No benchmark number was fabricated; where a method's effect is dataset-dependent, the cell
  says "small +/−" rather than a fake delta.
- Heavy libraries are not installed and were not installed by this worker; any item needing
  them is gated on a coordinator `pip install`.