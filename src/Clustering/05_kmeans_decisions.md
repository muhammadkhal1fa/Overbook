# Stage 5 | K-Means decisions

[Project plan](decisions.md) | [K-Means notebook](../../notebooks/05_kmeans.ipynb) | [Reusable pipeline and split](kmeans.py)

**Status** — The first validation search favors K = 3. K = 4 is a useful alternative. The final test remains untouched. Complete K-Means before returning to GMM.

## First run

| Working choice | Reason | Evidence in notebook 05 |
|---|---|---|
| Keep the shared preprocessing and all eligible rows. | Start every model from the same agreed booking details. Exclude supervised outcomes and later status information. | **Rebuild the shared inputs** |
| Split distinct cleaned input patterns about 70/15/15 with seeds 42 and 43. | Retain repeated reservations while preventing an identical 14-column pattern from appearing in multiple splits. This tests new input combinations within the recorded period. It cannot identify individual guests or measure performance in a future season. | **Keep identical inputs together** reports 55,111 training, 11,421 validation and 12,140 test bookings. It checks pattern overlap and unseen validation categories. |
| Start with scikit-learn 1.9.1 defaults and seed 42. | Establish a reproducible reference before looking for a suitable K. Eight groups are the software default. | **Fit the untuned baseline** prints settings, time, iterations and inertia. |
| Use every validation row for both internal scores. | Compare separation in the full 32-column space. Inspect individual groups because the average can hide weak ones. | **Check the validation groups** includes the per-group table and bar charts. |
| Use original values for profiles and fit PCA on training rows for display only. | Nights and days are easier to explain than transformed centers. The first two PCA directions show 38.98% of training variance, so the chart cannot show every difference. | **Describe the groups in hotel terms** and **Show the groups in two dimensions** |

## Interpretation

The baseline had a validation Silhouette of 0.1413 and a Davies-Bouldin index of 2.0392. Group 2 had the lowest mean Silhouette (0.0430). Of its 1,774 bookings, 26.89% had negative scores versus 8.28% overall. A negative score flags overlap. It does not establish a data error. Keep these bookings.

## Feature checks

**Keep the baseline unchanged for now.** These are exploratory results for a single K. We have not eliminated features or adopted a replacement for HasKids. The original [feature decision](02_feature_selection_decisions.md) still applies.

| Question | Evidence | Where in notebook 05 |
|---|---|---|
| What makes a group different from an average booking? | Measure each feature's share of the squared distance from the fitted center to the training average. Treat each set of one-hot indicators and both month coordinates as a unit. Group 1 stands out for lead time (63.3% of the gap), group 5 for requests (92.6%) and group 8 for adult count (81.6%). | **Which features distinguish each cluster?** First table and left heatmap |
| How many assignments rely on a feature in this fit? | Ignore each feature in the distance calculation while holding the centers fixed. Adults changed 3,741 of 11,421 assignments. HasKids changed 16, including 10 of the 795 validation bookings with kids. IsRepeatedGuest changed two. Refit before considering removal because centers may change and a small group may rely on a feature. | **Which features distinguish each cluster?** Second table and right heatmap |
| How much detail does the flag hide? | Among the 3,609 training bookings with kids, 1,330 had two or more (36.85%). The flag treats one and two alike. The raw count makes the squared gap from zero four times larger for two than one. One row records ten babies. | **What does HasKids hide?** Count table, original row and bar chart |
| Should TotalKids replace HasKids? | Across five paired starts at K = 8, four changed under 0.30% of validation assignments and one changed 20.84%. No consistent advantage appeared on the other 31 inputs. Check whether counts separate useful family profiles before revisiting this option. | **Replace HasKids with TotalKids in a controlled trial** Table and paired charts |
| Did one large count cause the jump? | With seed 46, substituting the flag value for only the largest training count changed 0.00876% of validation assignments versus the raw count run. It does not explain the large change. We have no evidence to delete this booking. | **Does one unusual booking explain the difference?** |

Use the same row assignments, common evaluation features, multiple seeds and relevant subgroup checks before dropping a feature. Revisit sensitivity at the selected K. Record comparisons separately for each model. No test scores were used.

## Explaining the baseline with a decision tree

**Use for explanation only.** A decision tree can turn a fitted grouping into readable rules. The tree learns K-Means IDs from the 32 training inputs. No supervised hotel outcome enters either model. This tree does not count as another clustering algorithm.

| Check | Result and interpretation | Evidence in notebook 05 |
|---|---|---|
| Can the tree reproduce validation labels? | Depth 6, minimum 50 bookings per leaf and seed 42 limited complexity. It matched 9,776 of 11,421 bookings (85.60%). Agreement ranged from 75.04% for group 1 to 96.68% for group 5. This measures imitation only. | **Can a decision tree explain K-Means?** |
| What does a branch mean? | Among 1,322 validation bookings with at least two adults and two or more special requests, 1,110 belonged to group 5 (83.96%). Only 10.56% of all validation bookings belonged to that group. | **Read one branch in the original units** |
| Which features does the tree rely on? | Shuffle each original feature ten times, grouping its encoded columns together. Adult count gave the largest overall drop in agreement (29.73 percentage points). Special requests led for group 5. The tree skipped HasKids even though ignoring it in K-Means affected 16 assignments. Keep the preprocessing unchanged. | **Which features help the tree copy each group?** Table and paired charts |

Repeat this explanation after selecting K. The simplified rules can miss small effects or substitute related inputs for one another.

## Feature weighting

**Working recommendation** — Keep the shared baseline for tuning and retain the features. Doubling binary contributions changes the meaning of similarity. This single K-Means experiment cannot determine weights for the other models.

| Question | Result and reason | Evidence in notebook 05 |
|---|---|---|
| How much comes from numeric features? | Adults, LeadTime, TotalNights and TotalOfSpecialRequests contribute 57.27% of average squared distance on training rows. They account for 85.30% of the group-size-weighted separation of training centers in the original seed 42 fit. The first figure describes inputs before fitting. The second also reflects the partition K-Means found. | **How much weight does each feature have?** Tables of individual and combined contributions |
| Does weighting change the groups? | Multiply three flags and 22 one-hot columns by the square root of two. Keep the other seven columns unchanged. The four standardized inputs now contribute 44.87% of average squared distance. Use K = 8, one start for each of seeds 42 to 46, and the same starting bookings for the two versions. ARI between versions ranges from 0.2356 to 0.4197. | **What if binary differences counted twice?** Contribution chart and fit tables, then **Does doubling the weights help?** |
| Is it better? | On the baseline scale the original fit wins on mean validation Silhouette (0.1345 vs 0.1139). On the alternative scale the weighted fit wins (0.1390 vs 0.1126). Mean ARI across the ten pairs of starts is 0.5748 for baseline and 0.5469 for the alternative. There is no reliable gain across criteria. | **Does doubling the weights help?** Paired charts and validation tables for both scales |
| Which patterns become clearer? | Across starts the groups explain 53.01 percentage points more variation in Meal and 3.62 points more in HasKids. They explain 34.42 points less in Adults and 18.11 points less in TotalNights. Each feature uses its own variation as the denominator. These changes describe the validation profiles, not an accuracy score. | **Which booking patterns became clearer?** Feature table and chart |

Use the baseline to compare K values. Revisit specific weights only if the intended use and the tuned profiles give a reason. The final test rows remain reserved.

## First K search protocol

Before running the search, fix the original preprocessing, the existing split and the following comparison plan. See [notebook 06](../../notebooks/06_kmeans_tuning.ipynb).

- Search K = 2 through 12. Two is the smallest K with a meaningful Silhouette. Twelve extends beyond the default eight while keeping the first set of profiles manageable. If the best value is at the upper edge, check larger K before concluding.
- Use K-Means++ with ten starts per fit. Repeat the grid for seeds 42, 43 and 44. A seed is a repeat, not a tuning choice. Hold the other algorithm settings fixed.
- Rank by highest mean Silhouette on the full validation split. Use lower mean Davies-Bouldin and then smaller K for exact ties. Check the inertia curve, group sizes, stability across seeds and booking profiles. Report conflicting evidence. The first winner is provisional while preprocessing comparisons remain open.
- Use the same validation rows for each ARI comparison. Score the original 32 features. Keep test bookings out of the search, including preprocessing fits. Use seed 42 for the profile example regardless of scores.

## First K search results

**Provisional choice** — K = 3 with K-Means++, ten starts per fit, Lloyd's algorithm, 300 maximum iterations and tolerance 0.0001. The three-seed averages below use the same validation bookings. The previous default K = 8 run used one start under the installed defaults. The K = 8 row below uses ten starts for a direct comparison.

| K | Mean Silhouette | Mean Davies-Bouldin | Mean ARI across seeds | Why inspect this K? |
|---|---:|---:|---:|---|
| 3 | 0.14703 | 2.00702 | 0.98499 | Highest mean Silhouette. Stable across the three seeds. |
| 4 | 0.14182 | 2.09694 | 0.99899 | Highest stability. Separates a group with one adult on average. |
| 8 | 0.14335 | 1.99050 | 0.76524 | Default number of groups with the updated start count. |
| 11 | 0.13302 | 1.92018 | 0.78622 | Lowest Davies-Bouldin. Less stable and lower Silhouette than K = 3. |

See [notebook 06](../../notebooks/06_kmeans_tuning.ipynb) under **Compare K from 2 to 12** for all 33 fits and times. **Read the four curves together** shows the score ranges. Inertia flattens gradually. The modest Silhouette values suggest overlap even for the leading K.

**Inspect the leading setting in booking units** profiles seed 42. The three groups have median lead times of 13, 186 and 59 days and median stays of 2, 3 and 4 nights. **Check Davies-Bouldin by hand on the validation groups** reproduces the score of 2.00664 for this fit. **What does a fourth group add?** shows the overlap counts, ARI and the four-group profiles. The selected K is a validation result, not a claim about a true number of customer types.

## Next comparisons

Compare the four [planned preprocessing changes](decisions.md#stage-5-comparison-plan) separately with the leading configuration. Keep existing row assignments fixed and recheck overlap after dropping any features. Reserve the test set until the choices are fixed. Record the baseline and selected model on the same test bookings, save reusable artifacts and verify prediction outside the notebook.
