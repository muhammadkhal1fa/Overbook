# Stage 4 | Preprocessing decisions

## Four-feature alternative

Fit the following transformations on training rows and reuse them unchanged for validation, test and new bookings.

| Input | Transformation | Reason |
|---|---|---|
| LeadTime | Square root, then RobustScaler | Reduce the influence of unusually long booking windows. |
| TotalNights | log1p, then RobustScaler | Keep long stays while reducing the effect of extreme lengths. |
| Adults | StandardScaler | The middle half of the training counts has no spread, so the usual robust scaling divisor is zero. |
| Children | Fill with the training median, then log1p without scaling | Keep the count while limiting the influence of uncommon larger families. |

RobustScaler uses the median and the width of the middle half of the data. The function log1p computes the natural logarithm of one plus the count, so zero stays zero. This is a candidate for comparison across all four algorithms. The shared [preprocessor](preprocessing.py) and saved K-Means model still use the original inputs.

[Project plan](decisions.md) | [Preprocessing notebook](../../notebooks/04_clustering_preprocessing.ipynb) | [Cleaning decisions](03_data_cleaning_decisions.md)

## Shared preprocessing for four models

Start all four clustering models with the same inputs. Decide what an input difference should mean for bookings before looking at any model score. Use the same eligible rows for comparisons where possible. Evaluate group stability, coverage and usefulness separately for each algorithm. Document any model-specific adjustments. Neither a smaller K-Means cost example nor a more symmetric distribution establishes that a transformation is better across all four models.

## Binary inputs

**Applied.** Keep HasKids, IsRepeatedGuest and HasPreviousCancellation as yes/no flags. Use a separate zero or one column for each label in MarketSegment, CustomerType, Meal and ReservedRoomType. Keep all labels and leave these columns unscaled. The [binary encoder](preprocessing.py) passes all three flags through unchanged. Use it for the binary part of all four models. The example uses baseline frequencies to demonstrate distances. Fit the actual encoder and any scalers on the training rows of each experiment.

| Check | Evidence | Notebook 04 heading |
| --- | --- | --- |
| Rebuild the inputs | The two versions have 78,672 and 78,895 bookings. Shared rows are identical. | **Start with the cleaned bookings** |
| Represent unordered labels | The four text fields produce 22 binary columns. Together with the other ten inputs, this gives 32 columns. Each field has exactly one active label per booking. The original labels can be recovered. | **How does one-hot encoding represent a room?** |
| Check the effect of scaling | A change from room A to D or A to C gives a distance of 1.41 with one-hot encoding. Standardizing the binary columns gives 3.73 and 77.84 respectively. The rare FB meal shows a similar effect. H2 gives us no reason to assign more weight to a label simply because it is rare. | **What happens if we standardize the binary columns?** shows the table and chart. |
| Check the three flags separately | On the baseline, a single change from no to yes has distance 1 for each flag. Standardizing would increase this to 4.04 for HasKids, 6.63 for IsRepeatedGuest and 3.96 for HasPreviousCancellation. Avoid giving a rare yes extra influence solely because of its frequency. | **Should we scale the three yes/no flags?** shows the chart and table. |
| Verify the implementation | The 3 original flags and 22 one-hot columns contain only zeros and ones on both sets of bookings. Shared bookings match. The standardized copies are used only for the demonstration. | **Verify the unscaled binary inputs** |

These tests describe the input values and Euclidean distances. They do not establish model quality. GMM treats the binary columns as continuous, so check fit and stability separately. No final model was fitted here.

## Lead time and stay length

**LeadTime applied.** Take the square root of the recorded days, then fit StandardScaler on the training rows. The [reusable transformer](preprocessing.py) is verified against the original experiment for both populations.

**TotalNights applied.** Start with log(1 + nights) followed by StandardScaler. Test the square root followed by StandardScaler separately on each of the four models. Keep the original counts for WeekendNightPct and for interpreting stays.

| Check | Evidence and reason | Notebook 04 heading |
| --- | --- | --- |
| Compare how the values spread out | The 2,875 same-day bookings represent 3.65% of the baseline. With log scaling, they account for 25.43% of the sum of squared deviations from the lead-time mean. With square root scaling, their share is 10.41%. Long waits above 375.5 days fall from 31.37% with standardization alone to 16.90% with the square root. | **Which end of the distribution has more influence?** and **What changes in the distributions?** show the table and charts. |
| Preserve differences between early bookings | With the square root, 0 to 7 days gives a gap of 0.494 and 180 to 365 days gives 1.063. With the log, the gaps are 1.379 and 0.467. Use a square root to balance the two comparisons. | **How far apart are two otherwise identical bookings?** shows the distances and chart. |
| Compare the meaning of different scales | For LeadTime, square root places 7 days nearer to 0 than to 42. Log places 7 nearer to 42. The shared starting choice treats a week ahead as closer to short notice. For TotalNights, square root puts 4 nights nearer to 1 and log puts 4 nearer to 10. This illustrates how the choice changes spacing before fitting. | **Which bookings look closer before any model runs?** shows the chart and numerical gaps. |
| Verify LeadTime | The transformed values match the square root experiment in both populations. The original days and row indices remain available. | **Apply the agreed LeadTime transformation** |
| Limit the effect of unusually long stays | After standardization, three versus 48 nights gives a distance of 24.72 with the original counts, 11.15 with the square root and 6.40 with the log. The log increases the gap between one and two nights from 0.55 to 1.04. Review short stays when interpreting clusters. | **How far apart are two otherwise identical bookings?** and **Which scales should we try first?** |
| Explain the trade-off for TotalNights | With a log, one to two nights gives a gap of 1.04 and seven to eight gives 0.30. Standardization alone gives 0.55 for both. For a hypothetical three-night center, a 48-night booking contributes 611.03, 124.29 or 40.90 to the squared distance from stay length alone, using standardization only, square root then standardization, or log then standardization respectively. Smaller distances alone cannot establish a better model. | **Why consider a log for TotalNights?** |
| Check the alternative population | The pattern holds with the 223 bookings included. Using the square root for LeadTime and the baseline log for TotalNights the high values account for 16.85% of the squared deviations for LeadTime and 13.97% for TotalNights. | **Does adding the 223 bookings change the pattern?** |

These are feature-level checks. The K-Means illustration applies only to its own objective. Model quality and stability still need testing on all four models. Learn the scales on the training rows of each run.

## Counts, weekend share and arrival month

**Applied to both counts for all four models.** The [count transformer](preprocessing.py) fits a separate mean and standard deviation for Adults and TotalOfSpecialRequests. Fit it on training rows only. The shared pipeline also keeps the month coordinates unchanged and converts weekend percentage to a fraction. The results below describe how much each input changes before any model is fitted. The same change can affect different algorithms differently.

| Choice and status | Evidence, reason and trade-off | Notebook 04 heading |
| --- | --- | --- |
| Applied. Standardize Adults and TotalOfSpecialRequests separately. | Both counts then have a standard deviation of one. On the baseline, one more adult changes the standardized value by 2.03 and one more request by 1.28. Equal spread does not guarantee equal influence on a model. Review whether the groups depend too heavily on party size. | **How much does one extra adult or request change the input?** shows the table and chart. |
| Applied for the first runs. Divide WeekendNightPct by 100. | The gap from weekday-only to weekend-only becomes 1. Standardizing it would give 3.44. All 4,622 weekend-only bookings have one or two nights, including 2,825 with just one. TotalNights already captures short stays. Keeping the fraction limits extra emphasis on this pattern. Its standard deviation of 0.291 is smaller than that of the standardized counts. Check whether weekend patterns remain visible. | **Does weekend percentage overlap with stay length?** and **How much does one extra adult or request change the input?** |
| Applied. Keep ArrivalMonthCos and ArrivalMonthSin on their original circle. | Adjacent months are always 0.5176 apart, including December and January. Separate standardization changes the baseline gaps to between 0.7208 and 0.7695. We want one month to mean the same step throughout the year. | **Should we scale the two month columns separately?** shows all 12 gaps and the chart. |
| Verify both count scalers. | Both counts have mean zero and standard deviation one in each training population. Inverse scaling recovered the original values for all 78,672 baseline and 78,895 comparison rows. | **Agreed count scaling and checks** |

### Revisit WeekendNightPct when interpreting clusters

**Approved for the baseline and scheduled for review.** Compute the original percentage from the recorded night counts before any transformation of TotalNights. The model input WeekendNightFraction ranges from 0 to 1. A large weight could emphasize short stays twice. A small weight could hide differences in weekend use.

For each of the four models, check weekend use among stays of the same length. The baseline has 14,264 two-night bookings with no weekend nights, 5,322 with one and 1,797 with two. This variation shows why the percentage may still add information. Inspect one-night bookings separately. Compare the fraction with omitting it, especially for GMM. Hold the rows, other inputs, settings and random seed fixed where applicable. Check whether the added feature produces useful, stable differences within each stay length. Record each model's result before changing the shared choice.

See **Does weekend percentage overlap with stay length?** for the table and chart, and **When should we revisit WeekendNightPct?** for the comparison plan in notebook 04.

## Verified shared pipeline

Use [clean_booking_inputs](cleaning.py) on the raw H2 table. Then create a fresh [make_preprocessor](preprocessing.py) for each run. Fit it on training inputs only and reuse it for evaluation. Original days, nights and percentages remain available in the cleaned table for interpretation.

| Check | Evidence | Notebook 04 heading |
| --- | --- | --- |
| Assemble and verify the inputs | The baseline has 78,672 rows and 32 numeric columns. The comparison with the extra 223 has 78,895 rows and 32 columns. No cells are missing. Only TotalNights changes between the log and square root versions. Each omission removes only its own column. | **Build the shared inputs for all four models** |
| Transform new rows | The held-out inputs use the training means and standard deviations. An unseen label leaves its own one-hot block at zero. This preserves the column order, but an unknown category cannot be interpreted as a known label. | **Can we transform new bookings without refitting?** |
| Check weekend share in GMM | In a five-component diagonal GMM with variance adjustment 0.01, three paired starts changed 172, 1 and 1 assignments when weekend share was removed. Changing the start alone with weekend share kept changed 29.64% to 42.26%. This is an early sensitivity check on the fitted rows. It cannot determine usefulness or rule out changes in the probabilities. | **How sensitive is GMM to including weekend share?** shows the settings, tables and chart. See **What did the weekend check tell us?** |

## Stage 5 comparisons

**K-Means follow-up.** [Notebook 05](../../notebooks/05_kmeans.ipynb) under **How much weight does each feature have?** measures the effect of the shared scales. Doubling the binary columns' squared contributions improved separation by meal and customer type at the expense of adult count and stay length. [The weighting check](05_kmeans_decisions.md#feature-weighting) gives the validation results. Keep the four-model baseline unchanged.

- **TotalNights.** Compare `make_preprocessor()` with `make_preprocessor(nights_transform="sqrt")` for each model. Keep weekend share in both. Compare stable, meaningful profiles for common short stays and longer stays. Use the same evaluation bookings and a common reference scale for distance-based scores.
- **Weekend share.** Separately compare the baseline with `make_preprocessor(include_weekend=False)`. Use log nights in both. For GMM, use multiple starts and check the weekend mix and assignment probabilities within stays of the same length. Do not compare raw likelihoods across different input dimensions.
- Keep the earlier [LeadTime and guest-count comparisons](decisions.md#stage-5-comparison-plan) separate. Report the effect on each of the four models before revising the shared choices.
