# CSE382 project check

Checked the supplied PDF against the working tree and locally available Git snapshots on 17 December 2026. The snapshots were origin/main (c703e26), origin/app-classification (d3b5880) and origin/feature/clustering (483d372). Team results below are file checks. The team's combined app and submitted ZIP were unavailable for a live check. A branch can contain work absent from the submitted version.

## Our clustering work

| PDF sections | Evidence | Status |
|---|---|---|
| 1 to 6, 21 and 22 | H2 only, source definitions, EDA, repeats, missing values, unusual values, encoding, scaling and feature derivations in notebooks 01 to 04. Original H2 names are preserved in cleaning.py. | Covered for our two models. |
| 5, 6 and 12 | Identical cleaned patterns stay together. Training has 55,111 rows, validation 11,421 and test 12,140. Fit learned transformations on training only. | Covered. This split does not test future seasons or guarantee separate guests. |
| 10 to 12 | [K-Means](05_kmeans_decisions.md) and [GMM](06_gmm_decisions.md) record baselines, search spaces, group counts, settings and comparisons. See notebooks 05 to 15 for scores and timings. | Two algorithms covered. Include a third in the team comparison. |
| 9 and 10 | [Notebook 17](../../notebooks/17_pca_comparison.ipynb) has both original models on the same two PCA axes and variance retained. [Notebook 16](../../notebooks/16_cluster_profiles.ipynb) explains group profiles. | Covered for these models. The supervised comparisons belong to section 9. |
| 5 and 13 to 15 | run_kmeans.py and run_gmm.py train once and load saved pipelines for predictions. compare_pca.py generates comparison outputs. | Local commands work. The combined interface is still open. Sections 14 and 15 give examples. |

## Leakage audit for the clustering report

We group bookings at creation. H2 can contain later amendments. Recorded attributes approximate what was known then. See [the feature log](02_feature_selection_decisions.md) for individual decisions.

| Inputs | Reason and risk |
|---|---|
| LeadTime, ArrivalDateMonth, both night counts | Describe planning, season and stay length. Dates and stays can change. Convert month to sine and cosine and nights to total and weekend share. |
| Adults, Children, Babies | Describe the booked party. Derive HasKids. Party size may change later. |
| MarketSegment, CustomerType, Meal, ReservedRoomType | Describe booking source, arrangement and requested products. The reserved room is distinct from the final assignment. |
| IsRepeatedGuest, PreviousCancellations | Describe earlier history assuming the records refer to information already known. Use a flag for past cancellations. |
| TotalOfSpecialRequests | Describes requested service. Requests may have been added later. Its strong influence in notebook 16 makes this limitation important. |

Exclude final status, cancellation outcome, status date and ADR from fitting and parameter selection. Use outcomes only after assignment for historical interpretation. Set the split before fitting preprocessing and PCA. Use validation for settings. Earlier K-Means sensitivity work revisited test data, so describe those checks as exploratory. Do not present another run on those same rows as a fresh independent test.

## Team requirements to verify before claiming completion

| PDF sections | Evidence located | Remaining check |
|---|---|---|
| 7, 11 and 12 | Main has a regression report for linear regression and random forest, plus executed decision tree and XGBoost notebooks. Ensemble work is present. | Consolidate at least three ADR families with baseline and tuned settings, search criteria, common validation or CV and test MAE, MSE or RMSE, R-squared, timings and deployment rationale. Verify comparable splits. |
| 8, 11 and 12 | The classification branch has a leaderboard and model code. Its CLASSIFICATION-REPORT.md still marks four comparison rows as pending and says the final holdout audit has not run. | Reconcile existing results with that report. Verify three or more families, baseline and tuned CV, final test accuracy, precision, recall, F1, confusion matrix and ROC or PR AUC. Check selection, timings and threshold. Avoid repeating a completed holdout audit. |
| 9 | On the classification branch, results/dimreduce/dimreduce_comparison.csv includes original, PCA and LDA for histogram boosting, random forest and logistic regression. The study reports 50 components at 95%. Main also contains a regression forest PCA study. | Comparison tables exist. Verify the exact submitted version. The classifier names in classification/run.py differ from the saved study. Confirm fold-level fitting, retained variance and reproduction commands. |
| 10 to 12 | The clustering branch has DBSCAN and agglomerative baselines and searches in src/Clustering/models.py. Its preprocessing includes ADR and BookingChanges and its PCA is fitted on the whole input. Hierarchical clustering uses 8,000 sampled rows. | Align the booking-time inputs and evaluation rows or clearly separate the experiments. Document sampling, DBSCAN noise coverage, baseline and best metrics, times and profiles. No dendrogram was found there. Include one for hierarchical clustering where practical. |
| 13 to 15 | The app branch includes regression and classification assets. application/models/clustering/registry.json is empty. | Demonstrate dataset analysis, saved model loading, tuning and comparisons, both supervised predictions, clustering results, selected models and metrics in one interface. |
| 16 | Clustering risks are discussed above. Regression and classification reports have audit sections. | Combine the three into a dedicated report section covering feature timing, indirect leakage, preprocessing, PCA and LDA, tuning and evaluation. |
| 17 to 21 and team rules on page 4 | requirements.txt and Git history exist. The current branch README is brief and several clustering files are untracked. | Check team registration and 4 to 5 contributors, meaningful individual commits, milestone reports, final report and figures, setup and exact commands, repository URL and submitted commit SHA. Verify ZIP contents against the submitted version. Keep fitted artifacts locally for the demo and exclude them from the ZIP. Verify the live demo and each member's understanding. |

The PDF lists 11 December 2026 for the final submission and 18 to 24 December for discussions. Files created after submission cannot establish what was in that ZIP.
