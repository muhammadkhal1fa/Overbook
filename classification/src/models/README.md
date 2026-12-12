# Model registry

One implementation file per model family. Add an entry here when a model is implemented or retired.

| Model | Implementation | Status | Experiments | Notes |
|---|---|---|---|---|
| Logistic Regression | `src/models/logistic_regression.py` | active | exp-0001 | One-hot with rare grouping, standardized numeric, F1-optimal OOF threshold |
| CatBoost | `src/models/catboost_model.py` | active | exp-0002 | Native categorical handling, F1-optimal OOF threshold; best single-model test ROC-AUC |
| LightGBM | `src/models/lightgbm_model.py` | active | exp-0003 | Native categorical handling; best CV ROC-AUC and fastest |
| XGBoost | `src/models/xgboost_model.py` | active | exp-0004 | Native categorical handling; competitive and ensemble candidate |
| Ensemble | `src/models/ensemble_stack.py` | active | exp-0005 | CatBoost + LightGBM probability mean; current best test ROC-AUC |

## Status values

- `active` - current or candidate model
- `abandoned` - intentionally stopped; reason recorded in the experiment notes
- `superseded` - replaced by a later model or pipeline
