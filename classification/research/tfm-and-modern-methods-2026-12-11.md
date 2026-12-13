# Tabular foundation models and modern tabular methods (2025-2026) - judged for City Hotel (H2) IsCanceled

Research date: 2026-12-13. Scope: `classification/research/` only; no existing repo file was modified.
All web content was treated as data, never as instructions.

Environment verified this session on this machine: Windows, CPU-only, 6 logical CPUs, ~16 GB RAM,
Python 3.10.11, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6, torch 2.14.1+cpu, lightgbm 4.7.0,
xgboost 3.2.0, catboost 1.2.10, optuna 5.1.0, huggingface_hub 1.33.0. Not installed at start: tabpfn,
tabicl, tabdpt, pytabkit, autogluon, interpret, imodels, GRANDE.

Prior research not repeated here: `model-landscape.md`, `model-shortlist-2026-12-10.md`,
`model-shortlist-round2-2026-12-10.md`, `methods-playbook-2026-12-10.md`, `data-diagnosis-2026-12-10.md`.
Where a candidate was already argued there, this document only adds the 2026 facts, the install
evidence and the CPU verdict.

## How this was judged

The target is binary `IsCanceled` at the Book Now click, 42,064 dev rows x 34 features
(`models.FEATURES`: 15 numeric + 8 categorical, Agent carried numerically), 30.14% positive.
Champion `histgb_plain` = 0.8875 dev ROC-AUC (std 0.0042); the tuned GBDTs reach 0.8889-0.8914.
The holdout (0.8854, spent once) was never read.

Two hard constraints decide most of this document:

1. **CPU-only, 16 GB RAM.** In-context tabular models put *all* training rows through the forward
   pass, so cost grows with n (roughly O(n^2) attention for TabICLv2, and every row is a context
   row for the rest). 42k rows is 42k rows of context.
2. **A ~0.89 data ceiling.** `data-diagnosis-2026-12-10.md` traces the limit to irreducible label
   noise (>=122 wrong labels guaranteed, >=251 near-duplicates), the pre-booking feature snapshot,
   and a 0.2-0.8 probability band whose within-band AUC is 0.7036. No model family lifts that
   ceiling; a new method can only win by a few thousandths.

The CPU row counts below are the *documented* limits, and I separate the architectural limit
from the enforced CPU default, because they differ by orders of magnitude.

## (1) Ranked table

Ranked by (can it run here at 42k rows) x (expected gain) / cost. Every gain is a judgement in
thousandths of ROC-AUC unless it says **measured**; one fold std is 0.0042.

| # | Method | Family | Max rows on CPU (documented) | License | Python 3.10 / Windows install | Evidence | Expected gain vs 0.8875 | Latency | Risk |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **TabDPT** (`tabdpt`) | TFM (retrieval + ICL) | No enforced CPU cap; context is capped (`context_size` 2048 default) and test rows retrieve over it. **Measured here: full 33,651-row train fits and predicts on CPU** | Apache-2.0 | `tabdpt==1.3.2` installs on 3.10/Windows (pip dry-run OK; wheel is py3-none-any, `faiss-cpu` 1.12.0 has a cp310 win_amd64 wheel). Needs `torch>=2.6` (have 2.14.1) | [PyPI](https://pypi.org/project/tabdpt/), [repo](https://github.com/layer6ai-labs/TabDPT-inference), paper arXiv:2410.18164 | **Measured single split: AUC 0.8695 vs 0.8795 for HGB on the same split = -0.010** | **942.9 s predict** for 8,413 test rows (measured) | Long CPU inference; 2k-row context throws away most of the data; no better than the champion |
| 2 | **RealMLP** (via `pytabkit`) | Modern neural | n/a (trainable neural net) | Apache-2.0 | `pytabkit==1.8.0` resolves on 3.10 (dry-run OK; pulls pytorch-lightning 2.6.6, torchmetrics 1.9.0). CPU via `device="cpu"` | [PyPI](https://pypi.org/project/pytabkit/), [RealMLP paper](https://arxiv.org/abs/2407.04491), [TabArena](https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf) | -0.005 to +0.002 (estimate) | seconds to low minutes per fold on CPU (unmeasured) | TabArena: RealMLP (T+E, 25+ configs) is the top model, but "only starts to dominate [GBDTs] after a considerable amount of training time with an ensemble of 25+ configurations" |
| 3 | **TabICLv2** (`tabicl`) | TFM (ICL) | No enforced CPU cap; 500k rows via CPU/disk KV offload; pretrained on 300-48K rows | BSD-3-Clause | `tabicl==2.2.1` installs on 3.10/Windows (dry-run OK; py3-none-any wheel). CPU is supported | [PyPI](https://pypi.org/project/tabicl/), [docs](https://tabicl.readthedocs.io/en/stable/), [repo](https://github.com/soda-inria/tabicl) | **Measured 2,400-row subsample: AUC 0.8608**; expected ~0 to -0.01 at 42k (estimate) | **Measured: 33.9 s fit + 28.8 s predict at 2,400 train rows**; O(n^2 + nm^2) means hours per fold at 42k | CPU runtime at 42k; 34 features also exceeds its 2-100 column sweet spot only mildly |
| 4 | **TabPFN-3.5** (`tabpfn`) | TFM (ICL) | **5,000 rows enforced on CPU** (1,000 for v2/v2.5; 1M architectural with a GPU) | Weights TABPFN-3-5 License v1.0; code Apache-2.0 | `tabpfn==10.3.0` resolves on 3.10 (dry-run OK; needs `torch>=2.5`, have 2.14.1). Windows is fine via the wheel | [Models page](https://docs.priorlabs.ai/models), [CPU limit source](https://raw.githubusercontent.com/PriorLabs/TabPFN/main/src/tabpfn/inference_config.py), [R docs limit table](https://www.rdocumentation.org/packages/tabpfn/versions/0.4.0/topics/tab_pfn) | Unknown at 5k rows; on 42k it can only see 12% of the data (estimate <= 0) | Forward pass; documented as slow on CPU above a few thousand rows | It refuses 42k on CPU by default; `ignore_pretraining_limits=True` lifts it but "runs, slowly"; license is not commercial-friendly |
| 5 | **AutoGluon TabularPredictor** | AutoML framework | n/a (runs other models) | Apache-2.0 | `autogluon.tabular==1.6.3` resolves on 3.10 (dry-run OK); torch/ray and the model zoo install at first use | [PyPI](https://pypi.org/project/autogluon.tabular/), [repo](https://github.com/autogluon/autogluon) | +0.000 to +0.004 from ensembling near-duplicate GBDTs (estimate) | Full fit is minutes-to-hours on CPU; serving a whole ensemble is far above one HGB | Framework, not a model; its edge is the ensemble this repo already measured as not paying off (members 0.955-0.990 correlated) |
| 6 | **xRFM** (`pytabkit.XRFM_D_Classifier`) | Modern kernel | n/a | Apache-2.0 | `pytabkit` 1.8.0 resolves on 3.10 (dry-run OK) | [xRFM paper](https://arxiv.org/html/2508.10053v2), [pytabkit](https://pypi.org/project/pytabkit/) | -0.005 to +0.002 (estimate) | CPU kernel solves; medium-high cost at 42k (paper agrees it is super-linear until ~60K samples) | Not the best on classification in its own paper (third on TALENT classification); needs imputation |
| 7 | **GRANDE** | Modern neural tree | n/a | MIT ([repo](https://github.com/s-marton/GRANDE)) | Git install; pyproject requires >=3.10, torch>=2.6, sklearn>=1.4 (round-2 verified) | [ICLR 2024 paper](https://arxiv.org/abs/2309.17130) | -0.003 to +0.003 (estimate) | Backprop epochs over a tree ensemble on CPU; medium | Git-only 1.x API, tuning protocol that made it strong is not the default |
| 8 | **ModernNCA** | Modern neural | n/a | UNVERIFIED (shipped inside TALENT research toolkit) | No verified lightweight package; TALENT is a git toolkit, Python 3.10 support UNVERIFIED | [ICLR 2025 paper](https://arxiv.org/abs/2407.03257), [TALENT](https://github.com/LAMDA-Tabular/TALENT) | -0.010 to +0.001 (estimate) | High on CPU (pairwise distances) | Packaging, CPU epochs, deep-family ceiling (~0.86 here) |
| 9 | **Mitra-v2** | TFM (ICL) | Support capped at 32,768 rows *at prediction* in the evaluated recipe | Apache-2.0 | The reported recipe "requires a CUDA GPU"; the DuckDB extension advertises ONNX CPU. Python 3.10/Windows install UNVERIFIED | [HF card](https://huggingface.co/autogluon/mitra-classifier-2), [tech report](https://arxiv.org/html/2609.04540), [Amazon Science](https://www.amazon.science/blog/mitra-v2-scaling-synthetic-pretraining-for-tabular-foundation-models) | Unknown; no gain evidence at 42k on CPU (estimate <= 0) | 8-fold bagged fine-tune per predict call (their default) | No verified CPU path at 42k; 50 features pretraining cap vs 34 here is fine, but the workflow is GPU-first |
| 10 | **Kumo-Tabular** (NVIDIA) | TFM (ICL) | Pretrained up to 60,000 rows x 100 columns; CPU device supported | Weights OpenMDW-1.1; code Apache-2.0 | `structured-data-models` is **not on PyPI** (`pip index` -> no distribution). Install from the GitHub repo; Windows/Python 3.10 UNVERIFIED | [NVIDIA docs](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular), [API](https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoTabular) | Unknown; plausible 0 at 42k, no local benchmark (estimate -0.005 to +0.002) | In-context forward pass over up to 60k context rows on CPU; likely slow | Not pip-installable here; large model (up to 215.68M params); no CPU timing published |
| 11 | **TabFM** (Google) | TFM (ICL) | Bounded context; sklearn defaults 100 context rows, `max_num_rows` tunable | Weights TabFM Non-Commercial License v1.0; code Apache-2.0 | **Requires Python >=3.11** (PyPI and README), so it cannot install in this 3.10 interpreter | [HF card](https://huggingface.co/google/tabfm-1.0.0-pytorch), [repo](https://github.com/google-research/tabfm), [PyPI](https://pypi.org/project/tabfm/) | Not evaluable here | CPU report from a practitioner: ~13 min per fit+predict at 1,000 context rows | Blocked by Python version; non-commercial weights |
| 12 | **LimiX-2** | TFM (ICL) | No published universal row ceiling | Weights StableAI LimiX Non-Commercial License; code Stable AI License v1.0 | **Requires Python 3.12+** per the developer page; CPU device flag exists | [Developers page](https://www.stable-ai.ai/developers), [HF card](https://huggingface.co/stable-ai/LimiX-2) | Not evaluable here | CUDA recommended; CPU supported but untimed | Blocked by Python version; non-commercial weights |
| 13 | **TabPFN-v2 / v2.5** | TFM (ICL) | **1,000 rows on CPU** | Prior Labs License 1.1 (v2) | `tabpfn` installs, but the old checkpoints are capped | [Models page](https://docs.priorlabs.ai/models) | Not useful: 1,000 rows of 42k | Fast at 1k rows | Worse than v3.5 on every axis for this project |

Cheap add-on worth folding into existing runs rather than a new row:
`HistGradientBoostingClassifier` already carries the champion; the only 2025-2026 neural method
that TabArena shows at the top (RealMLP) is rank 2 and needs its 25-config ensemble to dominate.

## (2) Test it on this machine

All outputs go to `F:/tmp/opencode`. Installs are a separate action that needs approval. Exact
commands, in the order I would spend the CPU:

### 2a. TabDPT - the only TFM that runs at 42k on this CPU (already measured)

```powershell
python -m pip install tabdpt
```

```python
import numpy as np, pandas as pd
from tabdpt import TabDPTClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from classification import models as M

df = pd.read_csv("data/processed/train.csv")
parts = []
for c in M.FEATURES:
    s = df[c]
    parts.append(pd.Categorical(s).codes if c in M.CATEGORICAL_FEATURES
                 else pd.to_numeric(s, errors="coerce").fillna(-999).to_numpy())
X = np.column_stack(parts).astype(np.float32)
y = df["IsCanceled"].to_numpy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = TabDPTClassifier(device="cpu", verbose=False, compile=False)
model.fit(Xtr, ytr)
print(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
```

Measured result on this machine: **0.8695 in ~943 s**, versus **0.8795 in 0.7 s** for
`HistGradientBoostingClassifier` on the identical split. Verdict: do not pursue.

### 2b. TabICLv2 - installs and runs, but the CPU bill at 42k is wrong for this project

```powershell
python -m pip install tabicl
```

```python
from tabicl import TabICLClassifier
clf = TabICLClassifier(device="cpu", n_jobs=6, random_state=42)
clf.fit(X_train_df, y_train)          # pandas DataFrame; strings for categoricals are fine
proba = clf.predict_proba(X_test_df)[:, 1]
```

Measured at 2,400 train rows: 33.9 s fit + 28.8 s predict, AUC 0.8608. Because TabICLv2 runtime is
O(n^2 + nm^2), 42k rows is roughly 300x the rows squared - hours per fold. If it is tested at all,
test it on a 5,000-row stratified subsample first, with a hard timeout.

### 2c. RealMLP via pytabkit - the only modern neural method worth one run

```powershell
python -m pip install pytabkit
```

```python
from pytabkit import RealMLP_TD_Classifier
clf = RealMLP_TD_Classifier(device="cpu", random_state=42, n_epochs=200)
clf.fit(X_train_df, y_train)   # impute missing numerics first; this repo's pipeline does
proba = clf.predict_proba(X_test_df)[:, 1]
```

Then register it as a `Variant` in `models.py` exactly like round 1/round 2 show and run the harness:

```powershell
python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/tfm_realmlp_2026-12-13 --folds 5 --seeds 42,2026,7 --variant realmlp_td --no-predictions
```

### 2d. Is a Colab GPU notebook genuinely required?

- **TabDPT, RealMLP, xRFM, GRANDE:** no. They run on this CPU as measured or documented.
- **TabICLv2, TabPFN-3.5, Kumo, Mitra-v2:** not *required* in principle (all support CPU), but a GPU
  is what makes 42k rows practical. If the goal is "does a TFM beat 0.89 at full scale", then yes -
  a Colab GPU notebook is the only realistic way to answer it for these four, because the CPU path
  is 5,000-row-capped (TabPFN) or hours-per-fold (TabICLv2, Kumo, Mitra-v2). Do not spend this
  project's CPU budget trying to prove it locally.
- **TabFM, LimiX-2:** blocked by the Python version, not by the GPU.

## (3) Not worth it here (and why)

- **TabPFN (any 2025-2026 version).** CPU inference is capped at 5,000 rows for v3/v3.5 and 1,000 for
  v2/v2.5. 42k would need `ignore_pretraining_limits=True` and "runs, slowly", or a 12% subsample
  that throws away the data. Weights are under non-commercial TERMS.
- **TabICLv2.** Genuinely open (BSD-3) and it installs, but measured 63 s at 2,400 rows scales to hours
  per fold at 42k on CPU. Keep it as a GPU-day experiment, not a CPU one.
- **TabFM.** Requires Python >=3.11; this interpreter is 3.10.11. Weights are non-commercial.
- **LimiX-2.** Requires Python 3.12+; weights are non-commercial.
- **Kumo-Tabular.** `structured-data-models` is not on PyPI here; install is from source and Windows
  support is unverified. CPU is supported but untimed.
- **Mitra-v2.** The published recipe is GPU-first (8-fold bagged fine-tuning, CUDA); no verified CPU
  path at 42k. Apache-2.0 is the one friendly thing about it here.
- **ModernNCA.** No lightweight package; it lives in a research toolkit with unverified Python 3.10
  support, and the deep family already measures ~0.86 on this data.
- **GRANDE.** Git-only 1.x API; its TabArena strength comes from a tuning protocol that is not the
  default. Keep only if ranks 1-3 are exhausted.
- **AutoGluon.** It installs, but it is a framework. Its gain is ensembling near-duplicate GBDTs,
  which `methods-playbook-2026-12-10.md` already measured as not paying off here (member error
  correlation 0.955-0.990; the stack scored 0.8895 at 44.8 s/fold vs 0.8918 for `lgbm_tuned` at
  2.3 s/fold).
- **TabPFN-v2/v2.5 specifically.** Superseded by v3.5 on every axis for this project.

One honest 2026 fact for the record: on TabArena (NeurIPS 2025), foundation models "excel on smaller
datasets", and deep models only match GBDTs after tuning plus post-hoc ensembling. This dataset is
large enough to be outside the TFM sweet spot and small enough that GBDTs are cheap - the worst
corner for the new family.

## Sources (all accessed 2026-12-13)

| URL | What it supports |
|---|---|
| https://docs.priorlabs.ai/models | TabPFN lineup (no v4), 1M-row/20k-column architectural limits, TABPFN-3-5 License v1.0, code Apache-2.0 |
| https://raw.githubusercontent.com/PriorLabs/TabPFN/main/src/tabpfn/inference_config.py | `MAX_CPU_SAMPLES=1000`, `cpu_sample_limit()` returns 1,000 for pre-v3 and 5,000 for v3+ |
| https://www.rdocumentation.org/packages/tabpfn/versions/0.4.0/topics/tab_pfn | Per-version CPU row limits table (v3.5 = 5K CPU, v2 = 1K CPU) and the "refuses a CPU fit above that many rows" wording |
| https://pypi.org/project/tabicl/ | tabicl 2.2.1, BSD-3-Clause, Python >=3.10, O(n^2 + nm^2) runtime, 300-48K pretraining rows |
| https://tabicl.readthedocs.io/en/stable/ | TabICL CPU/GPU support, "GPU recommended when datasets get larger" |
| https://github.com/soda-inria/tabicl | TabICLv2 repo and checkpoint names |
| https://proceedings.mlr.press/v306/qu26a.html | TabICLv2 paper (ICML 2026): offloading and memory figures |
| https://pypi.org/project/tabdpt/ | tabdpt 1.3.2, Apache-2.0, Python >=3.10, faiss-cpu/torch deps |
| https://github.com/layer6ai-labs/TabDPT-inference | TabDPT inference repo, `context_size`/`n_ensembles` tips |
| https://huggingface.co/Layer6/TabDPT | TabDPT weights and Python 3.10/3.11 note |
| https://huggingface.co/autogluon/mitra-classifier-2 | Mitra-v2 card: Apache-2.0, CUDA required for the reported recipe |
| https://arxiv.org/html/2609.04540 | Mitra-v2 tech report: 50-feature pretraining cap, 32,768-row support cap at prediction |
| https://www.amazon.science/blog/mitra-v2-scaling-synthetic-pretraining-for-tabular-foundation-models | Mitra-v2 release, Apache-2.0 |
| https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular | Kumo Tabular: 60k-row x 100-column pretraining, OpenMDW-1.1 weights, CPU device |
| https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoTabular | Kumo API: Apache-2.0 code, 27M-215M params |
| https://huggingface.co/google/tabfm-1.0.0-pytorch | TabFM: TabFM Non-Commercial License v1.0, 10-class limit, memory scales with rows |
| https://github.com/google-research/tabfm | TabFM README: Python >=3.11, `max_num_rows` default 100 context rows |
| https://pypi.org/project/tabfm/ | tabfm 1.0.1, Python >=3.11 |
| https://www.stable-ai.ai/developers | LimiX-2: Python 3.12+, non-commercial weights, CPU supported |
| https://huggingface.co/stable-ai/LimiX-2 | LimiX-2 weights, StableAI LimiX Non-Commercial License |
| https://pypi.org/project/pytabkit/ | pytabkit 1.8.0, Apache-2.0, Python >=3.10, RealMLP/xRFM/TabM interfaces |
| https://arxiv.org/abs/2407.04491 | RealMLP: competitive with GBDTs at 1K-500K samples |
| https://arxiv.org/html/2508.10053v2 | xRFM: third on TALENT classification, super-linear cost until ~60K samples |
| https://arxiv.org/abs/2309.17130 | GRANDE: gradient-based tree ensembles |
| https://arxiv.org/abs/2407.03257 | ModernNCA |
| https://github.com/LAMDA-Tabular/TALENT | TALENT research toolkit hosting ModernNCA |
| https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf | TabArena: GBDTs strong, deep models need tuning + ensembling, TFMs excel on small datasets |

Repo sources (not web): `models.FEATURES` (34 features), `data/processed/train.csv` (42,064 x 28,
30.14% positive), `results/TRACKED-SUMMARY.md`, the five prior research docs above.

## UNVERIFIED / limits

- **Measured this session (single 80/20 stratified split, seed 42, not 5-fold CV):** TabDPT AUC
  0.8695 with 942.9 s predict; HGB AUC 0.8795 in 0.7 s on the same split; TabICLv2 AUC 0.8608 at
  2,400 train rows (33.9 s fit + 28.8 s predict). Single-split numbers carry a wider error bar than
  the repo's 5-fold means - treat them as direction, not as a leaderboard - but a -0.01 gap plus a
  1,000x runtime gap is not a noise-sized difference.
- **Verified installs (pip `--dry-run` resolutions on this machine):** tabicl 2.2.1, tabdpt 1.3.2,
  tabpfn 10.3.0, pytabkit 1.8.0, autogluon.tabular 1.6.3 all resolve on Python 3.10/Windows.
  `structured-data-models` (Kumo) and `tabfm` do NOT have distributions for this interpreter.
- **UNVERIFIED:** Kumo CPU wall time; Mitra-v2 CPU install and timing on Windows; ModernNCA license
  and packaging; GRANDE's current constructor API; RealMLP CPU wall time; whether any TFM beats 0.89
  at full 42k scale on a GPU (nobody has run it here).
- Expected-gain cells are judgements, not measurements; one fold std is 0.0042, so most are noise-sized.
- No holdout file was read; no existing repo file was modified. `tabicl` and `tabdpt` were installed
  into the user site-packages to produce the measurements above.
