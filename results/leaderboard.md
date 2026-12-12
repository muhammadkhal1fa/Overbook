# Experiment leaderboard

Source: `trials.jsonl` (42064 development rows, 5 stratified folds, seed 42, smoke=False).

Ranked by mean fold ROC-AUC. Complete variants are ranked first; INCOMPLETE / SKIPPED / MISSING variants are flagged, not hidden.

| rank | variant | family | preprocessing | status | folds_ok | folds_failed | folds_skipped | roc_auc_mean | roc_auc_std | pr_auc_mean | f1_mean | brier_mean | log_loss_mean | wall_s_mean | seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | histgb_plain | boosting | ordinal | OK | 15 | 0 | 0 | 0.8875 | 0.0042 | 0.7807 | 0.6799 | 0.1227 | 0.3768 | 1.2483 | 2026 |
| 2 | histgb_class_weighted | boosting | ordinal | OK | 5 | 0 | 0 | 0.8867 | 0.0061 | 0.7779 | 0.7052 | 0.1381 | 0.4168 | 1.9392 | 42 |
| 3 | calibrated_histgb_sigmoid | calibration | ordinal | OK | 15 | 0 | 0 | 0.8852 | 0.0041 | 0.7759 | 0.6730 | 0.1241 | 0.3797 | 3.1641 | 2026 |
| 4 | lgbm_leaf15_unweighted | boosting | ordinal | OK | 5 | 0 | 0 | 0.8838 | 0.0049 | 0.7739 | 0.6659 | 0.1250 | 0.3825 | 1.3784 | 42 |
| 5 | catboost_tuned | boosting | ohe_unscaled | OK | 15 | 0 | 0 | 0.8834 | 0.0223 | 0.7745 | 0.7006 | 0.1373 | 0.4170 | 11.3161 | 42 |
| 6 | rf_250_entropy | bagging | ordinal | OK | 5 | 0 | 0 | 0.8822 | 0.0054 | 0.7690 | 0.7013 | 0.1340 | 0.4135 | 13.3642 | 42 |
| 7 | ensemble_stacking | ensemble | passthrough | OK | 15 | 0 | 0 | 0.8822 | 0.0198 | 0.7745 | 0.7038 | 0.1406 | 0.4411 | 32.5075 | 42 |
| 8 | rf_250_balanced | bagging | ordinal | OK | 15 | 0 | 0 | 0.8815 | 0.0041 | 0.7666 | 0.6993 | 0.1345 | 0.4158 | 9.9047 | 2026 |
| 9 | xgb_tuned | boosting | ohe_unscaled | OK | 15 | 0 | 0 | 0.8812 | 0.0221 | 0.7715 | 0.7002 | 0.1349 | 0.4112 | 4.1919 | 42 |
| 10 | catboost_baseline | boosting | ohe_unscaled | OK | 15 | 0 | 0 | 0.8810 | 0.0183 | 0.7710 | 0.6974 | 0.1408 | 0.4255 | 4.4716 | 42 |
| 11 | histgb_regularized | boosting | ordinal | OK | 15 | 0 | 0 | 0.8809 | 0.0046 | 0.7693 | 0.6660 | 0.1263 | 0.3882 | 1.4339 | 2026 |
| 12 | lgbm_tuned | boosting | ordinal | OK | 15 | 0 | 0 | 0.8807 | 0.0311 | 0.7713 | 0.6996 | 0.1369 | 0.4181 | 2.2085 | 42 |
| 13 | rf_500_depth16 | bagging | ordinal | OK | 15 | 0 | 0 | 0.8789 | 0.0040 | 0.7628 | 0.6962 | 0.1388 | 0.4215 | 30.7967 | 2026 |
| 14 | lgbm_baseline | boosting | ordinal | OK | 15 | 0 | 0 | 0.8781 | 0.0281 | 0.7665 | 0.6960 | 0.1416 | 0.4347 | 1.0161 | 42 |
| 15 | calibrated_histgb_isotonic | calibration | ordinal | OK | 15 | 0 | 0 | 0.8778 | 0.0211 | 0.7625 | 0.6641 | 0.1275 | 0.3916 | 2.2633 | 42 |
| 16 | histgb_shallow | boosting | ordinal | OK | 5 | 0 | 0 | 0.8766 | 0.0056 | 0.7634 | 0.6560 | 0.1284 | 0.3947 | 1.7874 | 42 |
| 17 | ensemble_voting | ensemble | passthrough | OK | 15 | 0 | 0 | 0.8744 | 0.0173 | 0.7657 | 0.6893 | 0.1357 | 0.4241 | 11.1270 | 42 |
| 18 | xgb_baseline | boosting | ohe_unscaled | OK | 15 | 0 | 0 | 0.8743 | 0.0149 | 0.7606 | 0.6935 | 0.1401 | 0.4258 | 1.9885 | 42 |
| 19 | extra_trees_300 | bagging | ordinal | OK | 15 | 0 | 0 | 0.8697 | 0.0042 | 0.7545 | 0.6857 | 0.1464 | 0.4513 | 8.5218 | 2026 |
| 20 | extra_trees_300_unweighted | bagging | ordinal | OK | 5 | 0 | 0 | 0.8671 | 0.0067 | 0.7550 | 0.6220 | 0.1356 | 0.4210 | 13.5350 | 42 |
| 21 | mlp_128_64 | deep | ohe_scaled | OK | 15 | 0 | 0 | 0.8626 | 0.0045 | 0.7460 | 0.6452 | 0.1353 | 0.4163 | 7.5337 | 2026 |
| 22 | xgb_shallow_unweighted | boosting | ohe_unscaled | OK | 5 | 0 | 0 | 0.8621 | 0.0051 | 0.7382 | 0.6242 | 0.1362 | 0.4193 | 2.4122 | 42 |
| 23 | mlp_64 | deep | ohe_scaled | OK | 15 | 0 | 0 | 0.8608 | 0.0049 | 0.7431 | 0.6374 | 0.1349 | 0.4129 | 4.5830 | 2026 |
| 24 | svm_rbf_tuned | kernel | ohe_scaled | OK | 15 | 0 | 0 | 0.8111 | 0.0189 | 0.6654 | 0.5790 | 0.1566 | 0.4768 | 1.4577 | 42 |
| 25 | logreg_l1_balanced | linear | ohe_scaled | OK | 15 | 0 | 0 | 0.8090 | 0.0042 | 0.6560 | 0.6222 | 0.1791 | 0.5332 | 22.7002 | 2026 |
| 26 | calibrated_logreg_sigmoid | calibration | ohe_scaled | OK | 15 | 0 | 0 | 0.8088 | 0.0042 | 0.6555 | 0.5351 | 0.1560 | 0.4748 | 1.6224 | 2026 |
| 27 | logreg_l2_balanced | linear | ohe_scaled | OK | 15 | 0 | 0 | 0.8088 | 0.0043 | 0.6556 | 0.6221 | 0.1792 | 0.5334 | 1.1851 | 2026 |
| 28 | calibrated_logreg_isotonic | calibration | ohe_scaled | OK | 15 | 0 | 0 | 0.8088 | 0.0042 | 0.6560 | 0.5454 | 0.1559 | 0.4726 | 1.6230 | 2026 |
| 29 | logreg_l2_robust | linear | ohe_robust | OK | 15 | 0 | 0 | 0.8084 | 0.0043 | 0.6536 | 0.6217 | 0.1794 | 0.5340 | 6.9039 | 2026 |
| 30 | logreg_l2_unweighted | linear | ohe_scaled | OK | 15 | 0 | 0 | 0.8083 | 0.0045 | 0.6616 | 0.5486 | 0.1553 | 0.4749 | 1.1324 | 2026 |
| 31 | logreg_l2_rare100 | linear | ohe_rare | OK | 15 | 0 | 0 | 0.8080 | 0.0042 | 0.6537 | 0.6216 | 0.1797 | 0.5344 | 1.0679 | 2026 |
| 32 | calibrated_linearsvc | calibration | ohe_scaled | OK | 15 | 0 | 0 | 0.8067 | 0.0042 | 0.6508 | 0.5378 | 0.1569 | 0.4757 | 3.2641 | 2026 |
| 33 | svm_rbf_baseline | kernel | ohe_scaled | OK | 15 | 0 | 0 | 0.8064 | 0.0182 | 0.6431 | 0.5769 | 0.1589 | 0.4837 | 1.5554 | 42 |
| 34 | sgd_logloss | linear | ohe_scaled | OK | 15 | 0 | 0 | 0.8049 | 0.0050 | 0.6484 | 0.6161 | 0.1823 | 0.5412 | 1.4079 | 2026 |
| 35 | sgd_modified_huber | linear | ohe_scaled | OK | 15 | 0 | 0 | 0.7923 | 0.0090 | 0.6269 | 0.5978 | 0.1986 | 0.8555 | 1.8104 | 2026 |

## Flagged trials

- None. Every recorded trial succeeded.

## Overbook best-model runs (overbook-best-model)

Fixed protocol: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, seed 42, all 42,064 development rows,
dev-only CV; holdout at `data/processed/holdout.csv` untouched; no hyperparameter tuning on test; no commits.
Primary metric `roc_auc` (higher better); ties broken by lower `roc_auc_std`, then lower `wall_s_mean`.

### New variants trained this task

| variant | roc_auc_mean | roc_auc_std | folds_ok | artifacts_dir_repo_root_results | artifacts_dir_project_results | total_bytes_repo_root | per_fold_bytes_repo_root | command | exit_code |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| histgb_class_weighted | 0.8867 | 0.0061 | 5 | F:\Notes\Projects\GENERAL\Overbook\results\models\histgb_class_weighted | F:\Notes\Projects\GENERAL\Overbook\classification\experiments\results\models (prefix histgb_class_weighted__seed42__fold*) | 1410806 | fold0=299461, fold1=279533, fold2=321663, fold3=270782, fold4=239367 | `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 |
| histgb_shallow | 0.8766 | 0.0056 | 5 | F:\Notes\Projects\GENERAL\Overbook\results\models\histgb_shallow | F:\Notes\Projects\GENERAL\Overbook\classification\experiments\results\models (prefix histgb_shallow__seed42__fold*) | 517562 | fold0=103371, fold1=103550, fold2=103410, fold3=103392, fold4=103839 | `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 |
| rf_250_entropy | 0.8822 | 0.0054 | 5 | F:\Notes\Projects\GENERAL\Overbook\results\models\rf_250_entropy | F:\Notes\Projects\GENERAL\Overbook\classification\experiments\results\models (prefix rf_250_entropy__seed42__fold*) | 121818845 | fold0=24419574, fold1=24168996, fold2=24404558, fold3=24369552, fold4=24456165 | `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 |
| extra_trees_300_unweighted | 0.8671 | 0.0067 | 5 | F:\Notes\Projects\GENERAL\Overbook\results\models\extra_trees_300_unweighted | F:\Notes\Projects\GENERAL\Overbook\classification\experiments\results\models (prefix extra_trees_300_unweighted__seed42__fold*) | 186814416 | fold0=37556665, fold1=37070883, fold2=37517786, fold3=37228877, fold4=37440205 | `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 |
| xgb_shallow_unweighted | 0.8621 | 0.0051 | 5 | F:\Notes\Projects\GENERAL\Overbook\results\models\xgb_shallow_unweighted | F:\Notes\Projects\GENERAL\Overbook\classification\experiments\results\models (prefix xgb_shallow_unweighted__seed42__fold*) | 228946 | fold0=45694, fold1=45979, fold2=45759, fold3=45773, fold4=45741 | `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 |
| lgbm_leaf15_unweighted | 0.8838 | 0.0049 | 5 | F:\Notes\Projects\GENERAL\Overbook\results\models\lgbm_leaf15_unweighted | F:\Notes\Projects\GENERAL\Overbook\classification\experiments\results\models (prefix lgbm_leaf15_unweighted__seed42__fold*) | 1385520 | fold0=277547, fold1=277206, fold2=277000, fold3=276781, fold4=276986 | `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 |

### Best-model verdict

- Primary metric: `roc_auc`, higher better; tie-breakers lower `roc_auc_std`, then lower `wall_s_mean`.
- **Overall best:** `ensemble_stacking_next`, `roc_auc_mean=0.8895`, highest measured; margin `0.0010` over `histgb_tuned`, inside fold std; no statistical-superiority claim; `models_present=0/5`; verdict is leaderboard ranking only.
- **Best NEW variant trained this task:** `histgb_class_weighted`, `roc_auc_mean=0.8867`, `roc_auc_std=0.0061`; does not beat `ensemble_stacking_next`; best among added variants by measured `roc_auc`.
- On `results/leaderboard.md` main-results leaderboard only, best remains incumbent `histgb_plain`, `roc_auc_mean=0.8875`.

### Commands run for this task (exact, exit codes)

| command | exit_code | notes |
| --- | ---: | --- |
| `python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/new_models_results --folds 5 --seed 42 --variant histgb_class_weighted --variant histgb_shallow --variant rf_250_entropy --variant extra_trees_300_unweighted --variant xgb_shallow_unweighted --variant lgbm_leaf15_unweighted --save-models --no-predictions` | 0 | one combined run training all 6 new variants; 30/30 trials ok; per-variant selection can pass a single `--variant`. |
| `python F:\tmp\opencode\merge_results.py` | 0 | merge scratch trials; persist per-fold joblib to project results/models + repo-root results/models/<variant>/. |
| `python classification/experiments/report.py --top 45` | 0 | regenerate results/leaderboard.md + leaderboard.csv + failures.csv. |
| `python classification/experiments/compare.py --top 45` | 0 | regenerate results/compare/ across all results dirs + this task. |
| `python -m pytest classification/experiments/tests -q` | 0 | 16 passed in 21.83s. |
| `python -m pytest -q` | 0 | full repo: 16 passed in 49.04s. |
| `python F:\tmp\opencode\verify_results.py` | 0 | artifacts sha256-match repo-root copies; joblib loads; metrics match leaderboard; all 435 prior trial ids preserved; 30 new trials; no secrets. |
