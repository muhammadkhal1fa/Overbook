# Stage 5 | K-Means decisions

[Project plan](decisions.md) | [K-Means notebook](../../notebooks/05_kmeans.ipynb) | [Reusable pipeline and split](kmeans.py)

**Status** — K-Means testing and local export are complete for the fixed settings. K = 3 on the original 32 columns earned 0.14533 on held-out bookings. See [test results](#held-out-k-means-results). Earlier notes about reserving rows describe the validation stages.

## Alternative and saved model

Keep [LeadTime, TotalNights, Adults and Children](02_feature_selection_decisions.md#alternative-with-four-features) as a separate candidate for profiling party size and stay timing. Compare the profiles and stability across algorithms before changing the shared inputs. A higher Silhouette on fewer features alone cannot justify a switch.

The [command-line script](run_kmeans.py) reproduces the original three groups. From the general clustering folder, activate the project environment and run the first command once. Run the second command to load the saved model and see the validation profiles.

```powershell
python -m src.kmeans_gmm.run_kmeans train
python -m src.kmeans_gmm.run_kmeans predict
```

Training saves the fitted transformations and K-Means together in `artifacts/clustering/kmeans.joblib`. Keep this local file available for the discussion and exclude it from the submission ZIP. Use `predict --csv path/to/bookings.csv` for an H2-format file. Cleaning runs before the saved pipeline. Only eligible rows receive a group. The command prints a preview and a summary.

**Verification.** The reloaded model gave 3,182, 4,319 and 3,920 validation bookings in groups 1, 2 and 3. See **Where are the weak assignments?** in [notebook 12](../../notebooks/kmeans_checks/12_kmeans_structure.ipynb) for the same counts.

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

## Preprocessing checks at three groups

[Notebook 07](../../notebooks/kmeans_checks/07_kmeans_preprocessing_checks.ipynb) compares the [four planned changes](decisions.md#stage-5-comparison-plan) one at a time. We held K = 3, ten starts and seeds 42 to 44 fixed. The validation scores in **Change one choice per run** use the same 11,421 bookings and original 32-column distance scale. ARI measures agreement across seeds. Higher Silhouette and ARI are better. Lower DB is better.

| Fit | Mean Silhouette | Mean DB | Mean ARI | Interpretation |
|---|---:|---:|---:|---|
| Original | 0.14703 | 2.00702 | 0.98499 | Reproduces the first search. |
| Square root of nights | 0.14575 | 2.01722 | 0.98295 | Keep log nights for now. The change improved none of these averages. |
| Omit weekend share | 0.14699 | 2.00655 | 0.99016 | Very similar groups. Keep the shared input for now. It is a candidate for simplification. |
| Omit lead time | 0.15034 | 2.14817 | 0.93646 | Highest mean Silhouette here. Group profiles change, with weaker DB and seed agreement. Keep this choice open. |
| Add zero-adult bookings with kids | 0.14790 | 2.00041 | 0.97911 | Small differences. Keep the agreed population for now. This does not establish whether those bookings are valid. |

**How weak is the separation?** See the histogram and tables under **Why is 0.147 low even when the groups are stable?** For seed 42, 765 scores were negative. Among them, 731 stayed in the same group across all three seeds after matching group IDs. Group 2 had the clearest separation. Describe the result as three broad, overlapping profiles. A low individual score is not a cleaning rule.

**Sensitivity to repeated inputs.** See **Check whether dropping a field creates matches**. After omitting LeadTime, 8,566 validation bookings had matches in training on the remaining inputs. Without weekend share, 538 did. On the 2,835 validation bookings distinct in both checks, removing LeadTime still raised mean Silhouette from 0.12091 to 0.12809 and worsened DB from 2.13096 to 2.29227. This subset has a different booking mix. The same reference scale still includes lead time. The comparison measures separation on those characteristics and cannot resolve timing uncertainty.

**Reading the profiles.** See **Which booking patterns changed?** For seed 42 without lead time, 25.55% of bookings changed groups after label matching, compared with 0.16% without weekend share. The highest group median lead time fell from 186 to 96 days. For the alternate population we split the 223 extra rows separately by pattern. We added 157 to training, reviewed 32 separately for validation, and reserved 34. Of those 32, 30 had room B and one changed groups between the two models. No room B booking in the main validation set switched under that population change.

**Next decision.** Retain the current inputs as the working model for profiling early and late bookings. Review the booking-time limitation with the team. If we choose to remove lead time, repeat the K search in that representation before final testing. Keep the test set closed until the choices are fixed. Compare the baseline and selected model on the same test rows and verify saved artifacts outside the notebook.

## Comparing smaller inputs at K = 3

**Plan before running.** [Notebook 08](../../notebooks/kmeans_checks/08_kmeans_feature_experiments.ipynb) keeps the original split, seeds 42 to 44, ten starts and K = 3 fixed. These checks test the inputs at the selected K. No final test rows enter training or evaluation.

- Remove each of the seven features the depth-six tree skipped in notebook 05. Also remove them together. The tree was for K = 8, so these are candidates, not proven omissions.
- Fit PCA on training rows only. Keep enough components to explain at least 90% and 95% of the training variance. These two thresholds test moderate compression and lighter compression.
- Use lead time, stay length, weekend share, adult count, presence of kids and special requests. This focuses on timing, stay pattern, party and requests. It leaves out booking source, season, product choices and history.

Use mean validation Silhouette on the original 32 columns as the primary comparison. Check Davies-Bouldin, seed stability, repeated inputs and original-unit profiles. Also report Silhouette within each alternative's own inputs to show how the scale changes the score. Do not treat that as a fair ranking across different feature spaces.

### What the smaller inputs changed

**Recommendation.** Keep the 32-column version as the working reference for broad booking profiles. Retain the six-feature fit as an option if the goal is specifically to group by stay timing, party and requests. The shared code and the final test set are unchanged. The separate question about the timing of LeadTime still applies to both versions.

| Version | Silhouette on the same 32 inputs | Own inputs | DB on the same 32 inputs | Mean seed ARI |
|---|---:|---:|---:|---:|
| Original | 0.14703 | 0.14703 | 2.00702 | 0.98499 |
| Omit ReservedRoomType | 0.14775 | 0.15447 | 1.99945 | 0.98061 |
| Omit all seven | 0.14610 | 0.17994 | 2.01258 | 0.98980 |
| PCA retaining 90.28% of variance, 10 components | 0.14692 | 0.16354 | 2.00796 | 0.98050 |
| PCA retaining 95.70% of variance, 14 components | 0.14689 | 0.15382 | 2.00919 | 0.98607 |
| Six features | 0.14579 | 0.25276 | 2.04332 | 0.99410 |

In [notebook 08](../../notebooks/kmeans_checks/08_kmeans_feature_experiments.ipynb), **Compare separation with stability** includes the full table, graph and differences for each seed. **What changed for the hotel?** gives the group profiles and changes among repeat guests, bookings with kids, group bookings and those with past cancellations.

- **Single omission.** Removing ReservedRoomType gave the largest common score, a gain of just 0.00072. After matching labels, 8.25% of validation bookings changed groups on average. On the 3,730 bookings with no training match under any version, the score fell from 0.18149 to 0.17555. This does not justify dropping the room field.
- **PCA.** Ten components largely reproduced the original profiles. Only 0.33% of labels changed on average. We saw no gain in common separation to justify adding a PCA step to the current fit. PCA remains useful for display.
- **Six features.** The seed ARI of 0.99410 shows very similar runs within this approach. ARI against the original grouping was 0.55886. The groups are repeatable but different. The median stay in the third matched group changed from four to three nights in the example with seed 42.
- **Fair comparison.** In **Does the six-feature version really improve separation?**, measuring the same original labels on only those six columns raised Silhouette from 0.14703 to 0.21739. Refitting with those six gave 0.25276. Among the 3,730 distinct bookings the same six-column comparison was 0.24944 versus 0.26481. The smaller model separates those selected aspects better. It loses a little separation on the original 32-column scale. The subset is selective because 7,353 validation bookings matched training patterns under the six inputs alone.

## Adaptive tuning protocol

Record the plan before running [notebook 09](../../notebooks/kmeans_checks/09_kmeans_adaptive.ipynb). Keep our existing eligibility, split, training-only preprocessing and Euclidean distances. Keep the 32-column question primary and the six-feature question separate. Avoid selecting a seed from its score.

1. Reproduce K = 3 with the original settings. In the first 32-column search, K = 6 had the largest variation in Silhouette across starts. Recheck that location with more restarts. For six inputs, begin at 3 and test neighboring values, continuing in the improving direction until the mean stops increasing or K reaches 12.
2. At the leading K per representation, check more starts, then challenge the stronger setting with random initialization. Apply a tighter tolerance to the winner. Raising the iteration ceiling only helps a run that needed more iterations. Use the same three seeds for a paired comparison.
3. Rank within each representation by mean validation Silhouette. Keep the simpler incumbent for gains below 0.001, a practical threshold for this experiment. Check Davies-Bouldin, sizes and agreement across seeds. Recheck finalists using fresh seeds and keep the incumbent if a gain fails to repeat. Score both groupings on both scales.
4. Freeze settings before a single held-out K-Means evaluation. Include the original untuned baseline, previous tuned setting and selected versions. Use seed 42 and the same fitting rows for a comparable evaluation. Do not use those results to select another configuration.

## Frozen K-Means settings

[Notebook 09](../../notebooks/kmeans_checks/09_kmeans_adaptive.ipynb) records the 51 fits. See **Trace the decisions** for the plot and **Round 3** for the individual runs. The fresh seeds change the starting centers on the same rows. This checks repeatability across starts only.

| Decision before looking at test results | Evidence and reason |
|---|---|
| Retain K = 3 on all 32 columns. | In **Round 1**, K = 6 with 20 starts rose from the K = 3 reference of 0.14703 to 0.14817. In **Round 3**, K = 6 fell to 0.13646 with new seeds, while K = 3 scored 0.14694. Agreement across the new seeds was 0.783 versus 0.974 by ARI. |
| Keep the six-feature experiment at K = 3. | In **Round 1** the scores for K = 2, 3 and 4 were 0.22499, 0.25276 and 0.25034. Neither neighbor improved the score. This local search can miss another peak. |
| Use k-means++, 10 starts, tolerance 0.0001, 300 iteration limit and Lloyd for both. | **Rounds 2 and 3** show no repeatable gain that meets the 0.001 rule. At K = 3 on all inputs, more starts gave 0.14702, random starts 0.14693 and tighter stopping 0.14697. This matches the earlier tuned model, so score it once. |
| Keep recorded LeadTime for this comparison. | **Which booking patterns changed?** in notebook 07 shows that removing it loses much of the early booking profile. Treat the booking details as approximations. H2 cannot guarantee original values at booking creation. Keep the common preprocessing unchanged. |

Use seed 42, 55,111 training bookings and 12,140 held-out bookings. Compare the default eight-group baseline and both fixed fits on identical rows. Measure the same labels on both scales. Also check rows with no training match on either scale because reducing the inputs can create matches. These are descriptive checks. No further selection uses this test.

## Held-out K-Means results

[Notebook 10](../../notebooks/10_kmeans_test.ipynb) records training times in **Fit the fixed settings**, scores in **Compare on the same scale** and the score distributions in **Where do the groups overlap?** Times include preprocessing and vary by machine. Compare down a single score column.

| Fit | Silhouette on 32 | DB on 32 | Negative on 32 | Silhouette on 6 | Fit seconds |
|---|---:|---:|---:|---:|---:|
| Default K = 8 | 0.13696 | 2.03540 | 7.70% | 0.19333 | 0.194 |
| Full K = 3 | 0.14533 | 1.99959 | 7.20% | 0.22272 | 0.906 |
| Six inputs K = 3 | 0.14553 | 2.06555 | 4.93% | 0.25083 | 0.251 |

- **What tuning achieved.** The full model improved by 0.00837 over the default. The extra tuning round retained the earlier settings. The groups still overlap. In **Read the full model in hotel terms**, group 2 has the clearest separation and a median lead time of 193 days. Groups 1 and 3 have mean Silhouettes near 0.11.
- **Why scores differ.** Keeping all assignments fixed and measuring just six columns raised the full model's score by 0.07739. Refitting on six columns then added 0.02810 on that narrower scale. These two changes answer different questions. There is no direct evidence about the settings or evaluation rows used in another person's run.
- **Repeated patterns.** In **Check the held-out bookings**, no full transformed test pattern matched training. On six columns, 7,615 did. The 4,525 remaining bookings are a selective subset. On those rows the full and six-input models scored 0.17576 and 0.16744 on the 32-column scale. Keep the original selection and avoid using these test scores to tune again.

## Repeats and weights protocol

The requested follow-up in [notebook 11](../../notebooks/kmeans_checks/11_kmeans_repeats_weights.ipynb) is a sensitivity check. Notebook 10 already opened the test set. The original result stands. Use validation for the investigation and label any second test comparison as a reuse of those rows.

- Keep the same split, K = 3 and ten starts. Fit preprocessing on each training population only. Count an exact match once across all 31 raw columns, as proposed in the cleaning log. This uses later fields to identify matches, so it is a retrospective check only. Keep the raw data and shared pipeline intact.
- Score all validation bookings on the original 32-column scale first. Also score one row per exact pattern, then measure in each fit's own scale. A change in evaluation rows or distance units can move the score by itself.
- Compare half and double the squared weight of the flags and one-hot groups. The training audit also motivates halving the two largest contributors to center separation together and halving the month pair, which adds considerable distance but little center separation. Test one change at a time.
- Follow the strongest weight on the original validation scale with a combined check using one row per pattern. Confirm with three new seeds. Treat a gain below 0.001 or a gain that disappears with new seeds as weak evidence. Check agreement, group sizes, Davies-Bouldin and booking profiles. Repeat the test comparison only for the original, one-per-pattern, selected weight and combination. No selection uses that comparison.

**Follow-up after validation.** Half the month weight improved mean common Silhouette by 0.00177 and 0.00195 across the two seed sets. Fix half weight for the four-way test comparison. On validation alone, check whether reducing it further to a quarter or zero continues to help. Keep both month coordinates together. These last two checks are exploratory and stay out of the test comparison.

## Repeats and weights results

[Notebook 11](../../notebooks/kmeans_checks/11_kmeans_repeats_weights.ipynb) uses the same 11,421 validation bookings and the original distance scale in the first score column. The second column recalculates Silhouette on 7,968 distinct raw patterns. The last column scores all bookings with each fit's own scaling. **Change one thing at a time** gives the detailed tables for seeds 42 to 44.

| Training change | All rows, common | One per pattern, common | All rows, own |
|---|---:|---:|---:|
| Original | 0.14703 | 0.10507 | 0.14703 |
| One row per raw pattern | 0.14541 | 0.12545 | 0.14670 |
| Half binary weight | 0.14514 | 0.11675 | 0.16398 |
| Double binary weight | 0.14162 | 0.11026 | 0.14559 |
| Half lead time and requests | 0.12655 | 0.11828 | 0.13325 |
| Half month weight | 0.14880 | 0.10494 | 0.15989 |

**Keep repeated bookings for the main analysis.** In **What disappears if we count each exact pattern once?**, 78,672 eligible rows become 52,820. The share marked Non Refund falls from 16.36% to 1.60%. Since H2 has no booking ID, we cannot tell how many separate bookings match exactly. The once-per-pattern fit does better when each pattern gets one vote. On every booking it scores slightly lower, although its negative share falls from 6.70% to 5.20%. It answers a different question about the variety of patterns.

**Keep the weighting checks separate from shared preprocessing.** In **Which features drive distances and center separation?**, lead time and requests together account for 28.64% of average squared distance and 54.97% of separation between centers. Reducing their weight moved 30.56% of assignments and hurt the common score. Halving the binary weight looks better on its own scale but loses ground on the common scale.

**Track half month weight as an alternative.** On the fresh seeds in **Does the result repeat with new starting points?**, its common score rose from 0.14694 to 0.14889, with slightly lower stability (ARI 0.965 versus 0.974). The combination with one row per pattern scored 0.14553. In **Which booking groups changed?**, the chart contrasts the two ways of counting and the table shows the profiles. A small change at K = 3 alone is insufficient reason to alter preprocessing for four models.

**Stop reducing month weight.** The plot in **Which features drive distances and center separation?** shows that month contributes 13.88% of squared distance and 2.31% of center separation. In **Does reducing the month weight further help?**, decreasing from half to a quarter to zero raised the model's own score from 0.15989 to 0.16670 to 0.17499. Scores on the common scale were 0.14880, 0.14875 and 0.14868. Changing the measurement explains why the first series looks more promising.

**Repeat the comparison on the previously used test rows** in notebook 11 reports these seed 42 scores. The same 12,140 rows were already used in notebook 10. This is a sensitivity check on those bookings.

| Training change | All 12,140 on common scale | 7,924 patterns on common scale | Largest group on all rows | Changed group on all rows |
|---|---:|---:|---:|---:|
| Original | 0.14533 | 0.10401 | 39.38% | 0% |
| Once | 0.14588 | 0.12616 | 51.75% | 15.67% |
| Half month | 0.14484 | 0.10135 | 40.07% | 4.47% |
| Both | 0.14524 | 0.12630 | 52.28% | 16.10% |

The tiny change for Once on all test rows (+0.00055) goes in the opposite direction from validation. Nearly equal scores can hide different groups. The early booking group's median lead time fell from 193 to 161 days. Group changes use the best match between old and new labels.

## Structure and overlap protocol

[Notebook 12](../../notebooks/kmeans_checks/12_kmeans_structure.ipynb) investigates the fixed K = 3 fit. Reuse training and validation only. Keep the previous test results unchanged.

1. Compare the original fit to 19 shuffled datasets. Keep related fields together, including stay length and weekend share. Shuffle whole blocks independently within training and validation. Refit K-Means each time. This asks whether relationships between blocks add separation beyond what K-Means finds from their individual distributions. It cannot determine a true K.
2. Calculate each booking's average distance to its own group and each alternative. Check which pairs overlap. Use original booking units to explain the differences.
3. Check whether a small gap between the two nearest centers can warn us of ambiguous assignments at prediction time. Use the closest quarter of training margins as an illustrative review threshold. Test on all validation rows. Refit on ten random 80% subsets of training patterns and track how often assignments change. Keep all rows and the original score. This is a practical warning, not a new cluster or a probability.

**Follow-up from the pair counts.** Most negative scores point to group 2. Check whether the difference between the K-Means and Silhouette rules is enough to explain the overlap. Use the nearest group by average distance to its training members as an experiment. Keep the original training clusters fixed for each of seeds 42 to 44. Compare all validation rows on the original scale. This alternative rule is outside standard K-Means and stays separate from the model.

## Structure and overlap results

**Keep standard K-Means as a description of broad profiles.** Keep all eligible bookings and the original shared features. Use the optional warning when explaining assignments. [Notebook 12](../../notebooks/kmeans_checks/12_kmeans_structure.ipynb) uses 55,111 training and 11,421 validation rows. The results below describe seed 42 unless a comparison says otherwise. We did not use test rows for this investigation.

| Question | Finding | Evidence in notebook 12 |
|---|---|---|
| Do relationships between blocks help? | The original score of 0.14699 exceeded the 19 shuffled results, which ranged from 0.12474 to 0.12806 and averaged 0.12616. Differences between group means explained 24.53% of the original variation versus 19.97% on average after shuffling. | **Does the original data beat a shuffled comparison?** Tables and the plot under **Where are the weak assignments?** |
| How much overlap is there? | 37.27% scored below 0.10, including 6.70% below zero. Of 765 negative scores, 723 had group 2 as the closer alternative on average. Group 2 has a median lead time of 186 days. Its members are closer to one another on average than members of the other two groups are to each other. | **Where are the weak assignments?** Group and pair tables, then the cumulative curves |
| Why is separation weak? | On average, a booking is 3.156 units from its own group members and 3.730 from members of the nearest alternative. Timing and stay contribute 0.07181 to the score. Meal and requests contribute 0.05098. Party and room contribute 0.01744. Segment and customer type contribute 0.00836. Past booking flags contribute -0.00160. These are parts of the current score. They cannot tell us the effect of dropping a field and refitting. | **Which details make the groups look similar?** The calculation sums back to scikit-learn's Silhouette for every validation row. |
| Would another assignment rule fix it? | Average distance to training members raised mean validation Silhouette from 0.14703 to 0.15063 across three seeds. Negative scores fell from 6.70% to 3.39%, but the largest group grew from 37.75% to 43.98%. This modest gain would require keeping the training examples and changing the K-Means prediction rule. Keep the standard rule. | **Would assigning by average distance help?** Paired results for the three seeds |

Shuffling retains relationships inside each block and changes how often exact combinations repeat. This is a reference for the size of the score. It does not establish a true number of clusters or the maximum achievable score. The choice of K and the follow-up checks use the same validation split.

### How to use the warning

The optional [assignment_details function](kmeans.py) reports the two closest centers, one-based group IDs and the relative distance gap. Compute a threshold on the fitted model's training rows. We used the lowest quarter of gaps as an example review budget, which gave a cutoff of 0.10455. This choice can change with the hotel's review capacity. A small gap means the two distances are similar. Do not interpret the gap as a probability or discard flagged rows.

- **Flag close calls without dropping bookings** shows 2,858 flags (25.02%). Their mean individual score was 0.0311 versus 0.1857 for the other 8,563. We computed each score using all neighbors. The flags covered 96.08% of negative scores, but only 25.72% of flags had negative scores.
- **Does the warning predict which bookings switch groups?** shows ten refits on different subsets of training patterns. Mean ARI against the original fit was 0.9549. On average 1.53% of validation bookings moved per refit. Every observed switch was in the flagged subset. Only 23.90% of flagged bookings switched at least once. The plot and **Two examples from group 1** show how to read the gap. The overlapping training subsets share one historical validation set. Future bookings may behave differently.
