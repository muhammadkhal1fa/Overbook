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

**Current stage.** Stage 5 has started with the untuned K-Means baseline. Finish K-Means before studying and implementing GMM. The [cleaning function](cleaning.py) and [preprocessor](preprocessing.py) produce 32 numeric inputs for each of 78,672 baseline bookings. The alternate population includes 223 extra bookings with kids and zero recorded adults. All four models start with standardized log(1 + nights), standardized square root of LeadTime, standardized adult and request counts, unchanged month coordinates, weekend share from 0 to 1, and unscaled binary columns. See [Stage 4 checks](04_preprocessing_decisions.md). Stage 5 compares these choices across the four models.

## CSE382 project brief

| Brief sections | What we need to show | Progress |
| --- | --- | --- |
| 5, 6 and 13 | Reproducible preprocessing, encoding and scaling. The final program must run outside a notebook and show clustering results. | Cleaning, encoding and scaling run outside the notebook. The final application is pending. |
| 10, 11 and 12 | At least three clustering algorithms across the team. Compare baseline and systematically tuned runs for each, justify cluster counts and record settings, scores and training times. Use unsupervised criteria for selection. | The first K-Means search favors K = 3 by mean validation Silhouette. K = 4 is a useful comparison for stability and booking profiles. Preprocessing checks, final tests and other models remain open. Use the same eligible bookings across the four models where practical. |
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

The shared H2.csv and the project's data/H2.csv have the same SHA-256 hash. After converting Windows line endings to LF, the project file matches H2.csv in the authors' mmc2.zip byte for byte (SHA-256 `5107090ffdc5585a9e18299801e9d85c3b459c235542882183a502a73ef63c4d`). All fields, values and row order match. [Authors' supplementary files via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6297060/supplementaryFiles)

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
