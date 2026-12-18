# H2 clustering plan and decision logs

We are preparing City Hotel bookings for four clustering models. Each row represents a booking. Our part covers K-Means and Gaussian mixture models (GMM). A teammate handles the other two models.

**Shared preprocessing.** All four models start with the same cleaning rules, features and transformations. Choose scales by discussing what differences in booking behaviour should matter. Test the effect on each model separately. A change in one model's objective cannot decide the shared preprocessing. The earlier K-Means and GMM trials are evidence for those two models only.

## Where to start

| Stage | Notebook | Decisions and evidence |
| --- | --- | --- |
| 1. Raw data | [Inspect H2](../../notebooks/01_clustering_raw_data.ipynb) | See the source check below. |
| 2. Feature selection | [Choose inputs](../../notebooks/02_clustering_feature_selection.ipynb) | [Feature selection decisions](02_feature_selection_decisions.md) |
| 3. Data cleaning | [Review bookings](../../notebooks/03_clustering_data_cleaning.ipynb) | [Data cleaning decisions](03_data_cleaning_decisions.md) |
| 4. Prepare inputs | [Encoding and scaling](../../notebooks/04_clustering_preprocessing.ipynb) | [Preprocessing decisions](04_preprocessing_decisions.md) |
| 5. K-Means | [Baseline and validation](../../notebooks/05_kmeans.ipynb) | [K-Means decisions](05_kmeans_decisions.md) |
| 5. Compare K values | [K-Means tuning](../../notebooks/06_kmeans_tuning.ipynb) | [Search protocol and results](05_kmeans_decisions.md#first-k-search-protocol) |
| 5. Check the inputs at K = 3 | [K-Means preprocessing checks](../../notebooks/kmeans_checks/07_kmeans_preprocessing_checks.ipynb) | [Comparison results](05_kmeans_decisions.md#preprocessing-checks-at-three-groups) |
| 5. Compare smaller input sets | [Feature removal, PCA and six features](../../notebooks/kmeans_checks/08_kmeans_feature_experiments.ipynb) | [Interpretation](05_kmeans_decisions.md#what-the-smaller-inputs-changed) |
| 5. Retune K-Means | [Adaptive trials](../../notebooks/kmeans_checks/09_kmeans_adaptive.ipynb) | [Frozen settings](05_kmeans_decisions.md#frozen-k-means-settings) |
| 5. Test K-Means | [Held-out results](../../notebooks/10_kmeans_test.ipynb) | [Test interpretation](05_kmeans_decisions.md#held-out-k-means-results) |
| 5. Investigate repeats and weights | [Validation and repeated test comparison](../../notebooks/kmeans_checks/11_kmeans_repeats_weights.ipynb) | [What changed](05_kmeans_decisions.md#repeats-and-weights-results) |
| 5. Explain overlapping groups | [Structure, profiles and close calls](../../notebooks/kmeans_checks/12_kmeans_structure.ipynb) | [Findings and optional warning](05_kmeans_decisions.md#structure-and-overlap-results) |
| 6. GMM baseline | [Three-component comparison](../../notebooks/13_gmm_baseline.ipynb) | [GMM decisions](06_gmm_decisions.md) |
| 6. Tune GMM | [Staged search and profiles](../../notebooks/14_gmm_tuning.ipynb) | [Validation choice](06_gmm_decisions.md#validation-choice) |
| 6. Test and save GMM | [Test comparison and reload check](../../notebooks/15_gmm_test.ipynb) | [GMM test and export](06_gmm_decisions.md#test-and-export) |
| 7. Interpret both models | [Profiles, sensitivity and repeats](../../notebooks/16_cluster_profiles.ipynb) | [Group descriptions](#interpretation) |
| 8. PCA | [Validation scores and two-dimensional plots](../../notebooks/17_pca_comparison.ipynb) | [PCA decision](#pca-decision) |
| 9. Compact alternatives | [Validation comparison and profiles](../../notebooks/18_compact_features.ipynb) | [Decision and report](#compact-alternatives) |
| 10. Optuna | [Validation search and repeatability](../../notebooks/19_optuna_validation.ipynb) | [Optuna decision](#optuna-follow-up) |

**Current stage.** Both original pipelines use three groups and 32 transformed columns. [K-Means](run_kmeans.py) and [GMM](run_gmm.py) were tested, saved locally and reloaded. The two models have been compared and profiled. Team application integration remains open.

**Four-feature alternative.** [LeadTime, TotalNights, Adults and Children](02_feature_selection_decisions.md#alternative-with-four-features) describe timing and party size. See the [median cleaning rule](03_data_cleaning_decisions.md#four-feature-alternative) and [transformations](04_preprocessing_decisions.md#four-feature-alternative). This option keeps the adult and overnight requirements. The separate zero-adult experiment remains in [Stage 4 checks](04_preprocessing_decisions.md).

## CSE382 project brief

| Brief sections | What we need to show | Progress |
| --- | --- | --- |
| 5, 6 and 13 | Reproducible preprocessing, encoding and scaling. The final program must run outside a notebook and show clustering results. | Both standalone commands can train, save and load the pipelines and show group profiles. The team application is pending. |
| 10, 11 and 12 | At least three clustering algorithms across the team. Compare baseline and systematically tuned runs for each, justify cluster counts and record settings, scores and training times. Use unsupervised criteria for selection. | K-Means results are in notebooks 05 to 10 and GMM in 13 to 15. See the [team checklist](project_checklist.md) for outstanding comparisons. |
| 10 and 16 | Justify each input for the chosen analysis time and include a dedicated leakage audit in the report. | Booking creation is our chosen scenario. H2 records can include later amendments. Recorded month, lead time, nights and guest counts are estimates of the original details. Document that limitation and review eligibility before fitting. |

The cleaning function returns only the selected inputs. The original H2 fields remain available for inspection. Reserve IsCanceled, ReservationStatus, ReservationStatusDate and ADR for describing clusters afterward. Keep supervised targets out of clustering parameter selection.

## Preprocessing stages

| Stage | Work to do | Done when |
| --- | --- | --- |
| 1. Inspect the raw data | In a fresh notebook, load H2 and count rows and columns. Make a column summary with types, missing values, distinct values, and examples. Check for spaces and missing-value markers such as `NULL` and `NA`. Count repeated rows. | We can rerun the summary from the raw CSV and point to the issues worth checking. Keep all rows at this stage. |
| 2. Choose candidate inputs | For each column, ask what it means and when the hotel knew its value. Mark it as a possible input, for describing groups later, excluded, or unclear. Look up unclear fields in the paper. | Each field has a role or a specific open question. Only supported booking-time inputs go into the first model. |
| 3. Clean the data | Inspect missing values, repeated records, inconsistent labels and unusual numbers. Use counts, example rows or a plot to check each proposed rule. | Each applied rule has a reason, a before-and-after count, and a check that it worked. Record open cases here. |
| 4. Prepare model inputs | Pick a first set of features. Choose how to fill missing inputs, encode categories, and scale numbers. Put the agreed steps in one reusable Python pipeline for all four models. Fit transformations on the data used for fitting the models. | The pipeline runs from source data to a numeric table, preserves the link to each booking, and handles missing values and new categories as intended. |
| 5. Test choices that could change the groups | Fit each model with the first set of features. Change one choice at a time. For feature comparisons, use the same bookings, other inputs, model settings, and seed. | We have recorded what changed, cluster sizes, scores, and a plain-English description of the groups. Record which version we will use and why. |

## How we make a decision

Use the evidence that answers the question. Use the dataset paper for field meanings and timing. Use H2 counts, examples, or plots to see what actually occurs. Decide early when the evidence is clear. Schedule a comparison only when we can name the open question and explain how the result could change our choice. A high score alone cannot establish that a field was available at booking.

Save every calculation and its output in the relevant notebook. For each decision, record the reason, the notebook and exact heading for the evidence, and whether we applied it or still need to test it. Use the paper for field meanings and timing. When a cleaning rule changes the data, record the before and after counts.

## Source check and raw inspection

The shared H2.csv and the project's ../data/H2.csv have the same SHA-256 hash. After converting Windows line endings to LF, the project file matches H2.csv in the authors' mmc2.zip byte for byte (SHA-256 `5107090ffdc5585a9e18299801e9d85c3b459c235542882183a502a73ef63c4d`). All fields, values and row order match. [Authors' supplementary files via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6297060/supplementaryFiles)

Stage 1 is complete. The [raw data notebook](../../notebooks/01_clustering_raw_data.ipynb) ran on all 79,330 bookings and 31 columns. It found 25,902 rows that exactly match an earlier row. Four columns contain missing-value markers: Children (4), Country (24), Agent (8,131), and Company (75,641). Agent and Company have spaces before `NULL`. Check what each marker means before filling it. All rows were kept.

## Stage 5 comparison plan

Use Experiment E for guest history. Use Adults and HasKids for party composition. These are working choices, subject to the booking-time and cleaning checks. For each model, start with one baseline. The planned comparisons are below. See the [feature selection log](02_feature_selection_decisions.md) for Experiment E and the [cleaning log](03_data_cleaning_decisions.md) for the repeat check. Keep all other choices fixed for each comparison.

| Question | Change from the baseline | What we want to learn | Notebook and heading |
| --- | --- | --- | --- |
| Stay length | Test square root instead of log(1 + nights) before standardizing. Keep weekend share and all other settings fixed. | Which option produces stable, useful short- and long-stay profiles for each of the four models? | Notebook 04, **Build the shared inputs for all four models** |
| Weekend share | Omit WeekendNightFraction while keeping log nights. | Check how much weekend patterns add within stays of the same length. For GMM, also compare probabilities and stability across starts. | Notebook 04, **How sensitive is GMM to including weekend share?** |
| Lead time | Compare using recorded lead time with leaving it out. | Do the groups depend heavily on a value that may have changed? Check **Booking timeline** before interpreting this as a booking-time result. | Notebook 02, **Lead time distribution** |
| Bookings with kids and zero adults | Include the 223 excluded from the baseline. Keep all other cleaning rules fixed. | How does including them affect stability, fit on the same evaluation bookings and the room B groups? | Notebook 03, **Exclude the 223 bookings from the first runs** and **Which version fits the hidden bookings better?** |


Record other ideas in the relevant stage log. Revisit one when a check reveals a specific problem, such as one small cluster driven almost entirely by an unusual value. Model tuning and the later historical study have their own goals.

## How we will compare results

1. For each model, compare each planned change directly with the baseline. Record the exact rows, inputs, preprocessing, model settings and random seeds for every run.
2. Fit preprocessing and models on the training rows for each run. Use the same evaluation bookings where supported. If a model cannot assign unseen bookings, document how it is evaluated and any limits on comparisons. Compare scores on the same reference features and scale. Record any scores from different feature spaces separately.
3. Where applicable, compare silhouette (higher is better), Davies–Bouldin (lower is better), group sizes, stability across seeds and what each group means for the hotel. Check how well each version covers group bookings and bookings with past cancellations.
4. Report each model separately. Check stability and whether the groups describe useful booking patterns. Document any model-specific adjustments separately from the shared baseline. Choose the overall booking-time result from runs that use information available when the guest books. Report the historical study separately.

## Interpretation

See [notebook 16](../../notebooks/16_cluster_profiles.ipynb) for the tables and charts referenced below. Group names describe tendencies and apply to these saved fits only.

The group numbers differ. Section 1 matches 10,553 of 12,140 bookings (86.9%, ARI 0.629). GMM puts 703 bookings from K-Means 1 and 808 from K-Means 3 into its broader early-booking group. Agreement does not establish that either assignment is correct.

| Suggested description | K-Means | GMM | Evidence from section 2 and possible hotel use |
|---|---|---|---|
| Short stays booked closer to arrival | 1 | 2 | Median two nights and 18 or 11 days ahead. A hotel could check short-stay availability closer to arrival. |
| Booked well in advance | 2 | 1 | Median 193 or 157 days ahead. Monitor changes in expected occupancy over time. |
| Online travel agency bookings with frequent special requests | 3 | 3 | About 86% or 88% online TA. About 84% or 96% have requests. Plan staff time for reviewing requests. |

Section 3 shows that both models are most sensitive to the same four inputs overall. Lead time ranks first for K-Means and special requests for GMM. Total nights and adults follow. Keep the shared inputs unchanged. These checks describe fitted models and cannot tell us how a retrained model or another algorithm would behave.

Section 4 shows why we report both counts. In the early-booking group the cancellation rate falls from 63.44% to 42.82% for K-Means and from 59.50% to 42.64% for GMM when exact rows count once. The group still ranks highest. Keep all eligible rows for the main result because identical rows may be separate bookings. These are historical profiles of recorded bookings. Details may have changed after booking creation.

## PCA decision

Keep both original pipelines. [Notebook 17](../../notebooks/17_pca_comparison.ipynb) section 1 compares fixed settings and seeds using training-only preprocessing and PCA. After keeping 10 components (90.28% variance), validation Silhouette on the same 32 columns stayed at 0.14699 for K-Means and went from 0.15320 to 0.14986 for GMM. With 14 components (95.70%) it was 0.14687 and 0.15205. A higher score inside the smaller space alone cannot demonstrate better grouping on the original inputs.

Use the two-dimensional chart in section 2 for display. It shows only 38.98% of training variance. Scores use all validation rows. The original predictions and saved models are unchanged. Run `python -m src.kmeans_gmm.compare_pca` for the comparison CSV, PNG and fitted preprocessing and PCA objects under `artifacts/clustering/`. This is an additional validation analysis after earlier test reporting.

## Compact alternatives

[Notebook 18](../../notebooks/18_compact_features.ipynb) shows the scores and bar chart followed by the group profiles. Requests uses LeadTime, TotalNights, Adults and TotalOfSpecialRequests. Children substitutes Children for requests and uses the separate robust scaling plan. Both preserve the original training and validation populations here. The four unknown child counts stay excluded to compare exactly the same bookings.

With K-Means the two sets scored 0.26771 and 0.31589 on their own columns, but 0.14583 and 0.11239 on the original 32 columns. GMM scored 0.26246 and 0.28699 on the smaller sets, but 0.14194 and 0.10854 on the original columns. GMM seed agreement dropped to 0.506 and 0.592. Keep the original models for broad booking profiles. Prefer GMM for reviewing uncertain assignments and retain K-Means as a simpler comparison. Neither model was replaced.

See the [final report](../../reports/Clustering_Task.pdf) for both models and the commands to reproduce the results.

## Optuna follow-up

[Notebook 19](../../notebooks/19_optuna_validation.ipynb) shows the two search curves in section 2, the controlled GMM comparison in section 3, the three-seed checks in section 4 and the full trial tables in section 5. The [final report](../../reports/Clustering_Task.pdf) includes the Optuna results. The fitted models are unchanged.

We used 30 Optuna trials per family, including the earlier settings at trial zero. GMM trials 1 to 4 were planned probes. The remaining suggestions came from the seeded TPE sampler. Both searches used full validation Silhouette at seed 42. GMM trial 21 left two components without validation assignments and was excluded. These searches sampled the space and cannot establish a global optimum.

- K-Means trial 1 used six groups, k-means++, 20 starts and tolerance 0.0000205134. Its initial Silhouette rose from 0.14699 to 0.14866. On seeds 517, 829 and 1237 the average rose from 0.14696 to 0.14725. DB and stability improved, but the gain was below the existing 0.001 rule. Retain three groups for a simpler interpretation.
- GMM trial zero won on seed 42. Trial 1 changed only reg_covar from 0.1 to 0.15. The three extra seeds averaged 0.15305 and 0.15308 respectively. Within the earlier 0.002 tie range, 0.15 leads on seed ARI (0.99564 vs 0.98698) and DB (1.9958 vs 2.0054). Prefer 0.15 for a future fit under that rule. Keep the reported test results tied to the saved 0.1 model. No test rows entered these searches or comparisons.

### PCA plot check

[Notebook 17, section 4](../../notebooks/17_pca_comparison.ipynb) keeps validation labels fixed. K-Means and GMM score 0.38584 and 0.38888 on the two display axes versus 0.14699 and 0.15320 in 32 dimensions. Keep the original evaluation scores. Figure 5 uses data-dependent limits to include all points and a fixed shuffled drawing order to avoid favoring one color.
