# Model registry

One implementation file per model family. Add an entry here when a model is implemented or retired.

| Model | Implementation | Status | Experiments | Notes |
|---|---|---|---|---|
| Logistic Regression | `src/models/logistic_regression.py` | active | exp-0001 | One-hot with rare grouping, standardized numeric, F1-optimal OOF threshold |
| CatBoost | `src/models/catboost_model.py` | active | exp-0002 | Native categorical handling, F1-optimal OOF threshold; current best |

## Status values

- `active` - current or candidate model
- `abandoned` - intentionally stopped; reason recorded in the experiment notes
- `superseded` - replaced by a later model or pipeline
