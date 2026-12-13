# Colab TFM benchmark - ready to paste

Purpose: settle whether a tabular foundation model beats the 0.8875 champion on the full data.
This machine is CPU-only and TabPFN is capped at 5,000 rows on CPU, so a Colab GPU runtime is the
realistic place to test it.

## Steps

1. Open the Colab tab (already open in this worktree's browser profile).
2. Runtime > Change runtime type > GPU > Save, then Connect.
3. Upload `data/processed/train.csv` into `/content/` (Files panel on the left).
4. Paste the code below into one cell and run it.

```python
!pip install -q tabpfn

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

df = pd.read_csv("/content/train.csv")
y = df.pop("IsCanceled").to_numpy(int)
cat = [c for c in df.columns if df[c].dtype == object]
num = [c for c in df.columns if c not in cat]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
])
X = pre.fit_transform(df).astype(np.float32)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

n = min(10000, len(Xtr))
Xtr_s, ytr_s = Xtr[:n], ytr[:n]

hgb = HistGradientBoostingClassifier(
    max_iter=200, learning_rate=0.06, max_leaf_nodes=31,
    early_stopping=True, validation_fraction=0.1, random_state=42,
).fit(Xtr_s, ytr_s)
print(f"histgb  (n={n}): {roc_auc_score(yte, hgb.predict_proba(Xte)[:, 1]):.4f}")

from tabpfn import TabPFNClassifier

clf = TabPFNClassifier(device="cuda").fit(Xtr_s, ytr_s)
print(f"tabpfn  (n={n}): {roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]):.4f}")
```

## Expected reading

Reference on this machine: `histgb_plain` is 0.8875 (5 folds x 3 seeds, clean data). The research
worker's CPU test of TabDPT at 42k rows scored 0.8695 versus 0.8795 for HGB on the same split.
A TFM matching or slightly beating the champion is plausible; a jump past ~0.895 is not, given the
measured data ceiling (strongest single feature: LeadTime, 0.638 AUC).

For a larger-context model on the full 42k rows, swap `tabpfn` for `tabicl` (TabICLv2, BSD-3) in the
install and import lines - it scales better to large tables.
