# Stage 6 | Gaussian mixture models

## Baseline plan

Use [notebook 13](../../notebooks/13_gmm_baseline.ipynb) and the [GMM pipeline](gmm.py). Compare three GMM components with the selected three K-Means groups. One component is the library default, but a single group cannot be evaluated with Silhouette or Davies–Bouldin. Three gives us a starting point. The final number is still open.

Use seed 42 and the remaining GMM defaults. Reuse the original cleaned rows, grouped split and 32 transformed columns. Fit both pipelines on training rows only. The four-feature setup remains a separate alternative. Keep test rows out of this comparison.

Check convergence, fit time, group sizes, validation Silhouette and Davies–Bouldin. For GMM also inspect membership probabilities and validation log likelihood. A Gaussian component assumes continuous values. Binary flags and indicators can produce very small variances and extreme probabilities. Inspect the groups before interpreting those probabilities.

## First results

[Notebook 13](../../notebooks/13_gmm_baseline.ipynb) fits 55,111 training bookings and scores all 11,421 validation bookings. The baseline uses full covariance, one initialization and a variance adjustment of 0.000001. It converged in six iterations. **Fit the baseline** records the settings and **Compare on the same validation bookings** records the timings and scores.

| Three groups, seed 42 | Silhouette | Davies–Bouldin | Negative scores |
|---|---:|---:|---:|
| GMM baseline | 0.04620 | 4.04610 | 28.30% |
| GMM with variance adjustment 0.01 | 0.06870 | 3.78161 | 26.00% |
| Previously selected K-Means | 0.14699 | 2.00664 | 6.70% |

**Read the groups in hotel units** shows the largest GMM group contains 77.80% of validation bookings. The chart also shows that nearly every booking has one very high probability. In **Why can probabilities be so high?**, 13 features in component 1 had variance close to the minimum, including HasKids. Only one booking had a highest probability below 80% in the baseline. Increasing the adjustment raised this count to 31 and improved both separation scores. Mean validation log likelihood fell from 82.1846 to 11.8169. The likelihood can be sensitive to tiny variances for these discrete inputs.

**Decision.** Retain the original run as the baseline. Keep the second run as a diagnostic. One seed cannot establish stability. Next compare covariance types and variance adjustments across seeds before selecting a GMM. Do not use cancellation or price to choose settings.

## Tuning plan

Use [notebook 14](../../notebooks/14_gmm_tuning.ipynb). Keep the same original training and validation rows. Fit preprocessing once on the training rows. Compare the most likely component for each booking using all validation rows and Euclidean distance. Do not open the test split.

1. At three components, compare full, diagonal, tied and spherical covariance with a variance adjustment of 0.01. Keep the default baseline for reference.
2. For the leading shape, compare 0.001, 0.01, 0.05 and 0.1. Keep that shape and the selected adjustment while checking two through six components. If six leads, also check seven and eight.
3. Try three starts at the leading setting. Compare the two best candidates again with seeds 101, 202 and 303. Use seeds 42, 43 and 44 for the first comparisons.
4. Require convergence and a nonempty group for every component on validation. Rank by mean validation Silhouette. For differences up to 0.002, prefer higher mean agreement across seeds (ARI), then lower Davies–Bouldin. This is a practical tie rule. Review sizes, probabilities, fit time and log likelihood separately. Select for interpretable groups. Density estimation is a different goal.

This staged search limits runtime but can miss interactions between settings. New seeds check sensitivity to initialization on the same validation bookings.

## Validation choice

Use three spherical components, `reg_covar=0.1`, `n_init=3` and seed 42 for the next evaluation on the original inputs. The [tuning notebook](../../notebooks/14_gmm_tuning.ipynb) contains 45 fits. **Trace each decision** shows the chart and individual run times. No test score entered selection.

| Decision | Evidence in notebook 14 |
|---|---|
| Allow each component its own spread, equal in every direction. | **1. Compare covariance types** at 0.01 gave mean Silhouette 0.06870 for full, 0.09278 for diagonal, 0.10570 for tied and 0.14624 for spherical. |
| Use 0.1 as the variance adjustment. | **2. Adjust the minimum spread** shows 0.15313 at 0.1 versus 0.15108 at 0.05. This was the upper end of the tested range. The difference is small. |
| Keep three groups. | **3. Compare group counts** gave mean scores of 0.13417, 0.15313, 0.14449, 0.14298 and 0.13215 for two through six groups, respectively. |
| Keep three starts using the stability tie rule. | **4. Check more starting points** shows ARI 0.99968 versus 0.98798 for one start. In **5. Check the finalists with fresh seeds**, both scored 0.15305 to five decimals. Three starts had slightly higher ARI (0.98773 versus 0.98716) but took about 1.09 seconds per fit versus 0.37. |

On the first three seeds, Silhouette improved from 0.04618 to 0.15320 and Davies–Bouldin fell from 4.04790 to 2.00247. The selected model's mean validation log likelihood fell from 82.18517 to -19.25641. The simpler shape separates bookings more clearly by Euclidean distance but fits their density less closely. The original inputs contain many binary indicators. Avoid interpreting assignment probabilities as measured certainty.

**Rebuild the pipeline and read the groups** checks the selected pipeline against the tuning results. With seed 42, one group booked a median 155 days ahead with few requests. Another booked eight days ahead and typically stayed one night. The third booked 50 days ahead and averaged 1.48 requests. There is still substantial overlap. The four-feature alternative remains separate.

## Test and export

[Notebook 15](../../notebooks/15_gmm_test.ipynb) keeps the settings chosen in notebook 14. **1. Keep identical bookings together** checks that each pattern of 14 cleaned inputs appears in one split only. **2. Train the fixed models** uses 55,111 training rows for each model. **3. Test on held-out bookings** scores all 12,140 test rows using the same 32 transformed columns.

| Model | Silhouette | Davies–Bouldin | Negative scores | Fit seconds |
|---|---:|---:|---:|---:|
| GMM baseline | 0.04853 | 3.93793 | 28.72% | 0.91 |
| GMM tuned | 0.15155 | 2.01420 | 1.64% | 1.44 |
| K-Means tuned | 0.14533 | 1.99959 | 7.20% | 0.82 |

The tuned GMM improved on its baseline. GMM had slightly higher Silhouette and fewer negative scores than K-Means. K-Means had slightly lower Davies–Bouldin. Both show overlap. The test split was already used for K-Means, including the sensitivity analysis in notebook 11. Keep these scores for reporting and avoid choosing new settings from them.

**4. Read the GMM groups** contains the plot and profiles. The three groups had median lead times of 157, 11 and 54 days. **5. Verify the saved pipeline** confirms that reloading the model reproduced every test label and all membership probabilities within numerical tolerance.

Run the [GMM command](run_gmm.py) from the general clustering folder in the project environment. Train once before running notebook 15 on a new machine.

```powershell
python -m src.kmeans_gmm.run_gmm train
python -m src.kmeans_gmm.run_gmm predict
```

The second command loads the local file `artifacts/clustering/gmm.joblib` and shows validation examples. Add `--csv path/to/bookings.csv` to predict on eligible rows in another H2-format file. Keep the fitted file locally for the discussion and out of the submission ZIP.
