# Stage 3 | Data cleaning decisions

## Four-feature alternative

Keep repeated records, require at least one adult and one overnight stay, and use Children alone. Fill missing child counts with the median calculated from the training rows. This was zero in H2. The median is an estimate. We do not know the actual counts.

For the exploratory comparison, we kept the original split and restored the four missing-count bookings to training after checking for matching cleaned patterns in the other splits. Undefined segment or channel values were treated as unknown. Neither field enters the four-feature model. This gives 55,115 training rows for this option. The original [cleaning function](cleaning.py) still excludes those rows and produces 55,111 training rows after splitting.

[Project plan](decisions.md) · [Data cleaning notebook](../../notebooks/03_clustering_data_cleaning.ipynb) · [Feature selection decisions](02_feature_selection_decisions.md)

## Current status

**Stage 3 complete.** These cleaning rules apply to all four models. The earlier pilot compared K-Means and GMM only. The [cleaning function](cleaning.py) rebuilds both versions from raw H2. The [next notebook](../../notebooks/04_clustering_preprocessing.ipynb) uses only the selected inputs.

| Check | Status | Rows retained |
| --- | --- | ---: |
| Exact repeats | Keep all bookings for the first runs. | 79,330 |
| Four unknown HasKids values | Applied. Excluded four bookings from training. | 79,326 |
| No guests recorded | Applied. Excluded 167 bookings with all three guest counts equal to zero. | 79,159 |
| Kids and zero adults | Applied. Exclude 223 bookings from the shared four-model baseline. Keep them in the comparison. | 78,936 |
| Zero nights | Applied. Exclude the same 264 zero-night bookings from both versions. The comparison has 78,895 rows. | 78,672 |

Use **Ctrl+F** in [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb) to find each evidence heading. The original H2 file remains unchanged.

## Exact repeats

**Decision for the first runs.** Keep all 79,330 bookings at this step. We removed zero rows. The [paper](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=1) describes each observation as a booking and says identifying details were removed. H2 has no unique booking ID. An exact match can represent separate reservations with the same recorded details. We cannot prove which matches are errors. Counting each pattern once would strongly change the mix of bookings.

The evidence below is in [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb). The [pattern list](../../notebooks/h2_repeated_patterns.csv) records each repeated pattern's frequency and first data row in H2. FirstDataRow counts from 1 after the header.

| Check | Finding | Notebook 03 heading |
| --- | --- | --- |
| Compare all 31 raw fields before selecting inputs | H2 has 5,846 repeated patterns with 25,902 extra copies. Within Non Refund, 645 repeated patterns account for 12,668 rows including their first occurrences. Dropping extras would remove 12,023. | **What counts as an exact repeat?** |
| Profile the 12,023 Non Refund extras | Groups and Offline TA/TO account for 97.66% together. Transient accounts for 87.99%. The two fields describe different aspects of a booking. | **Which bookings would disappear?** |
| Confirm matches | All 645 patterns match internally on date, agent field, reserved room and assigned room. This follows from matching every column. The patterns span 338 arrival dates and 58 recorded agents. In 53 patterns the agent field is NULL. | **Do arrival dates, agents and room types match?** |
| Check how often each pattern occurs | The median Non Refund pattern appears 17 times. The maximum is 180. Patterns occurring 10 to 49 times account for 67.90% of Non Refund extras. | **How often does each pattern appear?** |
| Check concentration | The ten largest patterns account for 9.16% of Non Refund extras. It takes 132 patterns to reach half. Across H2 the ten largest account for 4.25% of extras. | **Are a few large patterns responsible?** shows the chart. |
| Estimate the effect of dropping repeats | Across all deposit categories, removing extra copies would discard 81.14% of Groups, 56.58% of Offline TA/TO and 9.69% of Online TA. Keeping repeats gives frequent patterns more influence. If a cluster appears driven by these patterns, use the saved comparison below. | **What would removing repeats change across H2?** and **Decision on exact repeats for K-Means and GMM** |

## Missing child counts

**Applied.** We excluded the four rows with unknown HasKids from training. The raw data and original indices are preserved. Filling HasKids with False would assume there were no children. H2 does not establish that. This filter affects 0.0050% of bookings. The records all fall in August 2015, so the missing values may follow a pattern. The guest-count review starts with 79,326 rows in `after_child_review`.

| Check | Finding | Heading in [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb) |
| --- | --- | --- |
| Inspect the rows | Data rows 541, 608, 620 and 1101 have an unknown child count and zero babies. Each has adults and a positive stay. The first booking after the header is row 1. | **Which bookings have an unknown HasKids value?** |
| Check overlapping issues | All four have an undefined distribution channel. Two also account for all undefined MarketSegment values. The channel is already excluded and does not determine this rule. | **Which other issues occur on these rows?** shows the chart and counts. |
| Check similar bookings | Among 291 other room B, Transient-Party bookings with two or three adults, zero babies and known child counts, 19 included kids and 272 did not. | **Can similar bookings tell us whether there were kids?** |
| Verify the filter | Training rows fell from 79,330 to 79,326. Unknown HasKids values and undefined market segments both fell to zero. All 331 zero-night rows remain at this step. | **Remove bookings with unknown HasKids** and **Decision on missing child counts** |

## Zero adults and zero nights

**Applied rule.** Exclude bookings with zero adults, zero children and zero babies. There is no recorded guest party to describe. Keep the original source data. A second rule excludes bookings with kids and zero recorded adults from the baseline. The overnight rule follows both guest checks.

| Check | Finding and proposed rule | Notebook 03 heading |
| --- | --- | --- |
| Separate zero adults from zero guests | Of 390 bookings with zero adults, 223 have kids and at least one night. We keep these 223 only in the comparison. The other 167 listed no guests and were excluded. | **Zero adults and zero nights** and **Remove bookings with no recorded guests** |
| Check the rooms | 208 of the 223 bookings with kids and zero adults (93.27%) have room B. We cannot establish whether these were linked to other rooms. All 10 room P bookings list zero guests and nine also have zero nights. No rule based on room code is needed. | **Which room codes appear when adults are zero?** |
| Check the overlap | Of the original 331 zero-night bookings, 67 listed no guests and were already removed. The overnight rule below removes the remaining 264. A zero-night record has an undefined weekend percentage. | **Where do the checks overlap?** shows the chart. |
| Check zero nights | After the guest checks, 264 zero-night bookings remain in both tables. We exclude them from both versions below. | **How many zero-night bookings remain?** and **Apply the overnight rule to both versions** |

### Zero adults reviewed separately

**Applied to the baseline.** Start all four models with bookings that list at least one adult. The 223 bookings with kids and zero adults could represent separate rooms or incomplete guest counts. We cannot reliably describe the travelling party from these rows. Excluding them narrows the first analysis to bookings with recorded adults. H2 does not establish that these 223 records are wrong.

Use `training_rows` for the baseline and `training_with_zero_adults` for the comparison. Apply subsequent cleaning rules to both.

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Look for a possible separate room | Of 223 bookings, 206 have an agent ID. We skipped the other 17 for matching only. All 206 have at least one adult booking with the same arrival date, nights and agent. Agent 9 alone accounts for 179 of these 206 bookings, so those matches can be common. | **Could the kids be in a separate room?** |
| Tighten the match | Requiring the same lead time gives 95 matches. Also requiring the same segment and meal gives 93 of 206 (45.15%). Of these, 69 have one matching adult row and 24 have several. The examples include H2 data rows 989 and 994. | **Could the kids be in a separate room?** |
| Compare nearby dates | The same six fields give 93 matches on the recorded date, 5 a week earlier and 6 a week later. Related bookings are plausible, but the data cannot establish who travelled together. We never merge records or filter on match status. | **How common are matches on nearby dates?** shows the chart. |
| Verify the guest rule | Training rows fell from 79,326 to 79,159. We removed 100 positive stays and 67 zero-night stays. All 223 bookings with kids and zero adults remain at this intermediate step. | **Remove bookings with no recorded guests** |
| Verify the baseline filter | The baseline goes from 79,159 to 78,936 bookings. The only difference is the 223 rows with kids and zero adults. All 223 have positive nights. | **Exclude the 223 bookings from the first runs** shows the before and after table. |
| Check the impact of the 223 | They account for 0.28% of bookings before this filter but 208 of the 341 room B bookings with kids (61.00%). Excluding these rows reduces the share with kids from 6.83% to 6.56% overall and from 30.78% to 14.78% for room B. The trial below checks the effect on clustering. | **How much do the 223 bookings change the data?** shows the chart. See **What the counts mean for clustering**. |

### Further checks on the 223 bookings

**Reason for testing the alternative.** Excluding these rows removes most of the room B bookings with kids. Some could be real reservations. The matching test cannot tell us who travelled together, so we do not use matches to remove, combine or edit bookings.

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Match on eight fields | Adding country and customer type gave 82 matches among 206 bookings, including 63 with one match each way. Shifting arrival by a week in either direction gave zero matches. A link is possible but unverified. We found no match for 124 and could not check 17 without an agent. | **Do the possible room matches hold up?** includes the example of data rows 989 and 994. |
| Set up a trial | Temporarily set aside 264 zero-night bookings because the weekend percentage is undefined. Use 78,895 rows with the 223 and 78,672 without. Test 3, 5 and 8 clusters with three starts each, using identical starting centers within each pair. | **Do the 223 bookings change the clusters?** and **Compare the same bookings with and without the 223** |
| Check cluster sizes and room B | The 223 accounted for at most 2.82% of any K-Means cluster and 8.59% of any GMM cluster. Among 895 other room B bookings, the share changing groups in GMM ranged from 0% to 85.59% with a median of 4.92%. | **Compare the same bookings with and without the 223** |
| Compare with removing 223 random adult bookings | On the same 78,449 rows within each comparison, the median share changing clusters was 0.082% for K-Means and 11.526% for GMM when removing the 223. For random removal it was 0.014% and 0.017%. The 223 had more effect than random removal in eight of nine GMM runs. | **How much do other small changes matter?** and **How often do bookings switch groups?** show tables and a chart. |
| Check the starting points | Keeping all overnight rows and changing only the starting points changed a median of 21.27% of K-Means assignments and 31.82% of GMM assignments on the 78,672 shared rows. | **How much do other small changes matter?** and **What this means for the 223 bookings** |

This trial used temporary scaling, one start per fit and diagonal GMM with a variance adjustment of 0.01. The results show sensitivity, which cannot establish that the 223 are errors or that dropping them improves the clusters. Repeat the comparison with the final preprocessing and multiple starts per fit. Review room B and the share of zero-adult bookings in each cluster before interpreting groups. These early trials used both versions and did not decide the final model.

### Does keeping the 223 help on unseen bookings?

**Evidence for the choice.** In the trial, GMM fitted bookings with adults better on average when we excluded the 223. Keeping the rows helped both models represent other zero-adult bookings. Overall scores were mixed. The baseline reflects our chosen scope. We will check both versions again with the final preprocessing before deciding which to report.

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Compare on the same hidden data | Split 78,895 overnight bookings by arrival date into three parts. Test on each part once and use the other two to train. Compare keeping and excluding zero-adult rows in training only. Select among three starts on training scores. | **Does keeping these rows help on unseen bookings?** and **How do we judge the two versions?** |
| Compare all bookings | K-Means errors were close. On average both models favored keeping slightly at 3 and 8 groups. At 5 groups both favored excluding, largely due to one split. The gain shown is an error reduction for K-Means and an increase in average log density for GMM. | **Which version fits the hidden bookings better?** shows the chart and scores. |
| Check who benefits | In every split and group count, both models fitted unseen bookings with zero adults better when similar examples were kept. For bookings with adults, average GMM fit favored exclusion at all three group counts. For room B with adults, GMM favored keeping in every split at 3 groups and excluding in every split at 8 groups. | **Which version fits the hidden bookings better?** and **What did we learn from hiding bookings?** |
| Check repeatability | Neither version gave better agreement across starts for every group count. The temporary encoding and diagonal GMM assumptions may affect the comparison. Repeat with the final preprocessing. | **How do we judge the two versions?** and **Which version fits the hidden bookings better?** |

## Zero-night bookings

**Applied.** We now describe bookings with at least one recorded night. WeekendNightPct needs a positive total. We use only the two recorded night counts for this rule, regardless of booking outcome. The 264 records may include same-day use or later changes. We cannot claim that they were errors or that the stay length was always known at booking. The results will cover fewer bookings by returning guests.

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Check whether zero nights are inconsistent with the dates | Of 264 bookings, 251 have Check-Out recorded on the arrival date, six are canceled and seven are no-shows. Same-day room use is possible. The dates cannot prove this. Final status and date are used only for inspection. | **What do the 264 zero-night records show?** |
| Check the booking mix | 264 of 78,936 baseline rows (0.334%) have zero nights. Of these, 150 have zero lead time and 145 are marked as returning guests. | **Which bookings would an overnight rule remove?** |
| Check the effect on returning guests | The rule would remove 145 of 1,976 bookings marked as returning (7.34%) and 119 of the other 76,960 (0.15%). Of the 145, 139 also have zero lead time. They span 94 arrival dates and 115 distinct raw patterns. | **How many returning guest bookings would we lose?** shows both charts and the counts. |
| Check the weekend percentage | The 264 ratios are undefined. A value of 0% already describes 37,363 overnight bookings with no weekend nights. | **Why is the weekend percentage undefined?** |
| Verify the overnight filter | Baseline 78,936 to 78,672. Comparison 79,159 to 78,895. Both lost the same 264 rows. All percentages are defined and between 0 and 100. The comparison still includes exactly the 223 extra bookings. | **Apply the overnight rule to both versions** shows the counts and checks. |

## Unusual values after the overnight rule

**Decision.** Keep LeadTime, TotalNights, Adults and TotalOfSpecialRequests as recorded in both tables. No rows were removed or capped by the outlier checks. Consider scaling in Stage 4.

| Check | Evidence and recommendation | Notebook 03 heading |
| --- | --- | --- |
| Check the numeric ranges | The boxplot rule flags 2,554 lead times, 1,215 stays longer than seven nights, 4,799 bookings with more than two adults and 1,790 bookings with at least three special requests. These groups overlap. Three adults can be a perfectly reasonable count. | **Which numeric values need a closer look?** |
| Inspect long lead times | On the cleaned baseline, 2,554 bookings (3.25%) have a lead time of at least 376 days. Groups account for 1,638 and Offline TA/TO for 910. Together they make up 99.77% of the flagged rows. Exclusion would remove 11.74% of Groups. | **Which bookings have long lead times after cleaning?** shows the chart and segment table. |
| Consider repeated rows | The flagged rows span 102 arrival dates and 359 distinct raw patterns. All 17 bookings at the maximum of 629 days are in Groups. Keep long lead times for the first runs. Revisit their influence with the planned LeadTime comparison. | **Should we remove long lead times?** and **Which bookings have long lead times after cleaning?** |

### Stays longer than seven nights

**Decision.** Keep the original night counts. The evidence supports treating seven nights as a point for review. A fixed limit could erase meaningful differences between longer bookings. No rows were dropped, no counts were capped and no transformation was applied to the training tables. The baseline still has 78,672 bookings.

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Check the range and market segments | Of 1,215 flagged bookings, 1,063 (87.49%) have 8 to 14 nights and 22 have 29 or more. Removing them all would cost Aviation 25 of 231 bookings (10.82%). The 1,215 span 488 arrival dates and 1,151 raw patterns. | **Which bookings last more than seven nights?** shows both charts and the counts. |
| Inspect the longest booking | All 1,215 have possible weekday and weekend counts under the two-weekend-nights-per-week check. H2 row 14645 lists 34 weekday and 14 weekend nights. The 48 days between arrival and the recorded check-out date agree. | **Do the recorded nights make sense?** |
| Inspect discrepancies | Of 543 long bookings marked Check-Out, 542 have matching date gaps. H2 row 6122 lists nine nights with a one-day gap. Five shorter bookings also have mismatches. The original plan is unknown. Leave the recorded lengths unchanged and keep final status dates out of fitting and filtering. | **Do the recorded nights make sense?** shows the six records. |
| Check the effect of scale | The 1.54% of bookings over seven nights account for 39.67% of the sum of squared differences from the mean of TotalNights. Their share falls to 13.97% on a log(1 + nights) scale. Consider this in Stage 4. This measures the spread of one input before fitting. It cannot establish model quality. | **How much do long stays affect the spread of TotalNights?** shows the scale comparison. See **Should we remove or cap long stays?** |

### Adult counts and special requests

**Decision.** Keep both counts as recorded. Boxplot flags alone cannot establish that a reservation is incorrect. Applying both cutoffs would exclude some room types and bookings with children more often than others. The outlier checks left both tables unchanged.

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Understand the cutoffs | The adult quartiles are both two, so the upper cutoff is two. Of 4,799 flagged bookings, 4,768 list three adults and 31 list four. The request cutoff is 2.5. Of 1,790 flags, 1,568 have three requests, 196 have four and 26 have five. | **Why do three adults or three requests get flagged?** |
| Inspect maximum counts | The four-adult bookings cover 28 dates and 30 distinct raw patterns. Of these, 23 reserved room G. We cannot verify room capacity. The five-request bookings cover 17 dates and 22 distinct patterns. Request times remain unknown. | **Why do three adults or three requests get flagged?** and **Do the largest counts come from a single repeated booking pattern?** |
| Check the effect of deleting rows | The adult rule would remove 31.59% of room G bookings and 28.21% of room D bookings. The request rule would remove 6.74% of bookings with children or babies versus 1.96% of bookings without them. Both rules flag 240 of the same rows, so the combined loss would be 6,349 bookings (8.07%). | **Which bookings would the two cutoffs remove?** shows charts and counts. |
| Check the effect of the maxima | The maximum values alone account for 0.74% of the squared deviations for Adults and 1.08% for TotalOfSpecialRequests. These are measures of individual features before clustering. Check unusual cluster profiles after fitting. | **How much do the maximum counts affect each feature?** and **Should we change the adult and request counts?** |

## Labels and final validation

**Applied.** Trim spaces at both ends of the selected text fields. Keep every remaining category, including rare ones. No category had to be filled or merged. Use `clean_inputs` and `comparison_inputs` in notebook 03 to inspect the results. The reusable function is [clean_booking_inputs](cleaning.py).

| Check | Evidence | Notebook 03 heading |
| --- | --- | --- |
| Check text labels | All retained Meal and ReservedRoomType values had extra spaces at the edges. Trimming preserved four meal labels and seven room labels. MarketSegment had seven labels and CustomerType had four. There were no missing markers or additional variants differing only by case or spacing. | **Do any category labels need cleaning?** |
| Review rare labels | The baseline includes 13 room C bookings and 44 FB meals. Frequency alone does not establish an error. | **How common are the cleaned labels?** shows the chart. |
| Verify the two input tables | The 78,672 baseline rows and 78,895 comparison rows have 13 features in 14 columns before category encoding. All values are present, the numeric inputs are finite and the shared rows match. The same baseline can be built without ADR, IsCanceled, ReservationStatus or ReservationStatusDate. | **Do both cleaned tables match our decisions?** and **Stage 3 result** |

## Cleaning questions from feature selection

The headings in the last column refer to [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) unless a different notebook is linked.

| Question | Evidence so far | Current view and next check | Notebook heading |
| --- | --- | --- | --- |
| Should we remove exact repeats? | H2 has 25,902 repeated rows across all 31 columns and no unique booking ID. | Keep all rows at this step. We cannot identify duplicate reservations from the available fields. | [Notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **What would removing repeats change across H2?** |
| What should we do with long lead times? | The raw review point was 373 days. After cleaning it is 375.5 days, using the same boxplot rule. | Keep the values. Check the effect of LeadTime on clusters. | Notebook 02, **Lead time distribution** and [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **Which bookings have long lead times after cleaning?** |
| Which bookings include kids? | HasKids is True for 5,403 bookings, False for 73,923 and unknown for 4. | The four unknowns were excluded from training. | **HasKids** and [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **Which bookings have an unknown HasKids value?** |
| How should we treat zero nights? | A zero total makes the weekend percentage undefined. | Applied. Excluded 264 bookings from each version after the guest checks. | [Notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **How many returning guest bookings would we lose?** and **Apply the overnight rule to both versions** |
| What does room code P represent? | All 10 bookings with this reserved room code have zero adults. | All ten were removed by the zero-guest rule. We cannot infer what the code means. | [Notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **Which room codes appear when adults are zero?** |

## Saved alternatives

| Choice | Alternative | Reason to revisit | Notebook 03 heading |
| --- | --- | --- | --- |
| Kids and zero adults | Include the 223 in a separate run of each model. Leave the other cleaning rules and model settings unchanged. | Compare fit on the same evaluation bookings, stability, cluster profiles and room B coverage. Check whether the groups reflect how rooms were recorded. | **Exclude the 223 bookings from the first runs**, **How much do the 223 bookings change the data?** and **Which version fits the hidden bookings better?** |
| Repeated rows | Compare against one row per exact raw pattern if repeats drive a cluster. | Keep all bookings in the first runs. Check sensitivity to giving common patterns less weight. Match on all raw fields before feature selection. | [Notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **Are a few large patterns responsible?** |
