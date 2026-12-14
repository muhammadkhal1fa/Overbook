# H2 clustering plan and decision log

We are preparing City Hotel bookings for K-Means and Gaussian mixture models (GMM). Each row represents a booking. A teammate is handling the other algorithms.

**Current stage.** Stage 3 is under way. We kept exact repeats and reviewed the four unknown HasKids values. The proposed filter is pending. All 79,330 bookings remain. Zero adults and zero nights are next.

## Booking-time assumption for the leakage audit

Our goal is to group bookings using the reservation details available when each booking is made. H2 may include later changes to the arrival date, length of stay or number of guests. We therefore treat these recorded values as estimates of what the hotel knew at booking creation.

For example, moving a planned arrival from June to July can change both the recorded month and lead time. H2 gives us one row per booking, so we cannot verify the original values for each amended reservation. See **Booking timeline** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) and the [H2 extraction method](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=5).

## CSE382 project brief

| Brief sections | What we need to show | Progress |
| --- | --- | --- |
| 5, 6 and 13 | Reproducible preprocessing, encoding and scaling. The final program must run outside a notebook and show clustering results. | We use notebooks for exploration. The reusable pipeline and application are pending. |
| 10, 11 and 12 | At least three clustering algorithms across the team. Compare baseline and systematically tuned runs for each, justify cluster counts and record settings, scores and training times. Use unsupervised criteria for selection. | Our two algorithms are K-Means and GMM. Fitting, internal scores, a 2D plot and interpretation are pending. Use all H2 bookings for K-Means where practical. |
| 10 and 16 | Justify each input for the chosen analysis time and include a dedicated leakage audit in the report. | Booking creation is our chosen scenario. H2 records can include later amendments. Recorded month, lead time, nights and guest counts are estimates of the original details. Document that limitation and review eligibility before fitting. |

The working table still includes fields used for exploration. Select an explicit list for fitting. Reserve IsCanceled, ReservationStatus, ReservationStatusDate and ADR for describing clusters afterward. Keep supervised targets out of clustering parameter selection.

## Preprocessing stages

| Stage | Work to do | Done when |
| --- | --- | --- |
| 1. Inspect the raw data | In a fresh notebook, load H2 and count rows and columns. Make a column summary with types, missing values, distinct values, and examples. Check for spaces and missing-value markers such as `NULL` and `NA`. Count repeated rows. | We can rerun the summary from the raw CSV and point to the issues worth checking. Keep all rows at this stage. |
| 2. Choose candidate inputs | For each column, ask what it means and when the hotel knew its value. Mark it as a possible input, for describing groups later, excluded, or unclear. Look up unclear fields in the paper. | Each field has a role or a specific open question. Only supported booking-time inputs go into the first model. |
| 3. Clean the data | Inspect missing values, repeated records, inconsistent labels and unusual numbers. Use counts, example rows or a plot to check each proposed rule. | Each applied rule has a reason, a before-and-after count, and a check that it worked. Record open cases here. |
| 4. Prepare model inputs | Pick a first set of features. Choose how to fill missing inputs, encode categories, and scale numbers. Put the agreed steps in one reusable Python pipeline for both models. Fit transformations on the data used for fitting the models. | The pipeline runs from source data to a numeric table, preserves the link to each booking, and handles missing values and new categories as intended. |
| 5. Test choices that could change the groups | Fit each model with the first set of features. Change one choice at a time. For feature comparisons, use the same bookings, other inputs, model settings, and seed. | We have recorded what changed, cluster sizes, scores, and a plain-English description of the groups. Record which version we will use and why. |

## How we make a decision

Use the evidence that answers the question. Use the dataset paper for field meanings and timing. Use H2 counts, examples, or plots to see what actually occurs. Decide early when the evidence is clear. Schedule a comparison only when we can name the open question and explain how the result could change our choice. A high score alone cannot establish that a field was available at booking.

Save every calculation and its output in the relevant notebook. For each decision, record the reason, the notebook and exact heading for the evidence, and whether we applied it or still need to test it. Use the paper for field meanings and timing. When a cleaning rule changes the data, record the before and after counts.

## Decisions we have made

Use **Ctrl+F** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) to find the heading in the last column. [Notebook 01](../../notebooks/01_clustering_raw_data.ipynb) holds the original inspection.

| Decision | Why | Where to see the evidence in notebook 02 |
| --- | --- | --- |
| Group bookings at creation first. Study historical bookings later. | A hotel needs to know each input when it assigns a group. H2 combines details from different times. | **Booking timeline** has an example and the [paper's extraction method](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=5). |
| Include arrival month in the first model using ArrivalMonthCos and ArrivalMonthSin. | We want season to help define the groups. The two coordinates put neighboring months equally far apart, including December and January. Use the same scale for both. | **How far ahead do guests book by arrival month?** and **Arrival month as a model input** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). |
| Use Experiment E for guest history in the first K-Means and GMM runs. Keep IsRepeatedGuest and turn PreviousCancellations into HasPreviousCancellation. | A yes/no flag keeps the difference between zero and any recorded cancellations while limiting the influence of very high counts. The other history count overlaps with the repeat flag. | **Experiment E**, **How common are higher counts?** and **Guest history and repeated rows** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). |
| Keep bookings where the repeat flag and earlier booking counts disagree for the main analysis. | The flag uses profile creation time. H2 lacks the dates needed to show a row is wrong. Dropping these 5,102 rows would remove 19.55% of Groups, 1.36% of Online TA and 86.23% of bookings with a previous cancellation. | **Who would the guest history filter remove?** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) compares the effect before and after counting exact rows once. [Definitions on page 44](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=4) |
| Option A. Exclude DepositType from booking-time K-Means and GMM. Keep it for describing clusters. | The label depends on recorded payments and may include money paid after booking. H2 lacks payment timestamps. | **Deposits and waiting lists**, **Does DepositType add detail?**, **DepositType decision** and **Applied exclusions**. |
| Exclude DaysInWaitingList from both booking-time models. Keep all bookings. | A hotel may know that a booking is on the waiting list. It only learns the full wait when the booking is confirmed. | **Booking timeline**, **Deposits and waiting lists**, **How common are deposits and waiting lists?** and **Applied exclusions**. |
| Leave BookingChanges out of both booking-time models. Keep the rows. | The final count includes later edits. Filtering on it would also remove a larger share of direct bookings than group bookings. | **Booking timeline** for the timing, **Booking changes by segment** for the effect of filtering. [Field definition](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3) |
| Test both models with and without LeadTime. | The original wait describes advance planning. A later date change can alter the wait recorded in H2. | **Booking timeline** and **Lead time distribution**. The histogram shows the range of waits. Original arrival dates for changed bookings remain unknown. |
| Keep Adults and replace Children and Babies with one boolean, HasKids. | We want to know whether any children or babies are included. The flag covers 297 bookings with babies and zero children. The number of young guests gives no extra weight to the flag. | **HasKids** table and **Bookings with kids** chart in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). |
| Replace StaysInWeekNights and StaysInWeekendNights with TotalNights and WeekendNightPct in the working table. | The sum describes length. The percentage describes how much of the stay falls on weekends. Both original counts can be recovered for all 78,999 positive stays. Check the scale of the percentage before fitting. | **Stay length breakdown** and **Weekend percentage** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). |
| Leave Country out of the first K-Means and GMM runs. Keep all rows and use the original codes for describing clusters. | We cannot verify the country recorded at booking creation. This is a precaution because of uncertain timing. The paper does not establish leakage. | **Country and the top eight** for the paper and counts, **What would we lose by grouping all other countries together?** for the chart, **Country decision** and **Applied exclusions**. |
| Keep TotalOfSpecialRequests as a count. Set aside RequiredCarParkingSpaces for describing groups. | The count varies within market segments. Parking is rare and a single space could have a large effect on K-Means distances after standard scaling. Request times are unknown. | **Parking and special requests**, **What would scaling do to parking and requests?**, **Do special requests vary within a market segment?** and **Applied exclusions**. |
| Keep Meal and ReservedRoomType as categories. Set aside AssignedRoomType. | The same room can come with different meal plans. The assigned room may reflect a later hotel decision. Keep every booking, including those with different room codes. | **Room and meal choices**, **Meal mix within each reserved room type** and **Applied exclusions**. |
| Keep MarketSegment and drop DistributionChannel. | Segment keeps online and offline agencies distinct. Including both fields could give booking source extra influence. | **What do bookings in the same market segment have in common?** compares the channels and customer types. **How much does one category tell us about another?** gives the overlap scores. |
| Set aside the original Agent and Company IDs. Keep bookings marked NULL. Save HasAgent and HasCompany for separate tests. | ID numbers identify organizations. A larger number carries no extra weight. NULL means the field does not apply. A company ID appears on 3,689 of 79,330 bookings (4.65%). Within Corporate bookings the share is 86.9%. | **Agent and company coverage** shows overall counts and rates by segment. **Does market segment already tell us who was involved?** gives the counts for each segment. [Meaning of NULL](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=5) |

**Applied exclusions** in notebook 02 checks all 79,330 rows. The working table has 18 columns. It keeps TotalOfSpecialRequests as a number and sets aside DepositType, DaysInWaitingList, Country, RequiredCarParkingSpaces, Agent, AssignedRoomType, BookingChanges, Company, DistributionChannel, Children, Babies, both original history counts, both original night counts and the four raw arrival date fields. It adds HasKids, HasPreviousCancellation, TotalNights, WeekendNightPct, ArrivalMonthCos and ArrivalMonthSin. The raw table keeps all source fields. HasAgent and HasCompany remain optional.

**Input preview.** See **Which columns could go into the model?** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). The preview keeps 13 candidate features in 14 columns because month uses two coordinates. DaysInWaitingList and DepositType remain in the raw table only. ADR, IsCanceled, ReservationStatus and ReservationStatusDate are reserved for describing clusters. CustomerType remains a candidate and the LeadTime comparison stays in the plan. No rows were filtered.

## Checks so far and open decisions

**Source check.** The shared H2.csv and the project's data/H2.csv have the same SHA-256 hash. After converting Windows line endings to LF, the project file matches H2.csv in the authors' mmc2.zip byte for byte (SHA-256 `5107090ffdc5585a9e18299801e9d85c3b459c235542882183a502a73ef63c4d`). All fields, values and row order match. [Authors' supplementary files via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6297060/supplementaryFiles)

**Date meanings.** H2 has no separate booking creation date or list of edit dates. LeadTime counts days from the original entry to the recorded arrival date. The arrival fields describe the scheduled arrival. ReservationStatusDate dates the last reservation status. A later change to arrival can affect the recorded lead time, so its value at booking is uncertain for rescheduled stays. [Dataset paper, Table 1](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=4)

Stage 1 is complete. The [raw data notebook](../../notebooks/01_clustering_raw_data.ipynb) ran on all 79,330 bookings and 31 columns. It found 25,902 rows that exactly match an earlier row. Four columns contain missing-value markers: Children (4), Country (24), Agent (8,131), and Company (75,641). Agent and Company have spaces before `NULL`. Check what each marker means before filling it. All rows were kept.

### Stage 2 · Which fields can we use when a guest books?

The authors used hotel change logs to recover values close to arrival. A field can exist on the original reservation and still change later. The table includes decisions and ideas for the first model. [Dataset paper, Table 1 and extraction methods](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content)

| Fields | Current role | Reason or question | Notebook 02 heading or source |
| --- | --- | --- | --- |
| `IsRepeatedGuest` | Keep in Experiment E alongside HasPreviousCancellation | The authors check whether the guest profile existed before this booking. In 4,806 rows the flag is 0 but at least one history count is positive. In 296 rows the flag is 1 and both counts are zero. Keep these rows. | **Guest history** chart and counts in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). [Paper, Table 1, p. 44](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=4) |
| `PreviousCancellations` | Use the yes/no flag in E. Try the original count in F. | Correlation with the repeat flag is 0.195. Of 5,389 bookings with prior cancellations, 5,155 (95.66%) have exactly one. The other 234 range from 2 to 21. Keep these rows. The authors describe earlier cancellations and assign zero when no profile is linked. We rely on that definition because H2 lacks individual cancellation dates for earlier bookings. | **Previous cancellations** and **How common are higher counts?** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). [Table 1, p. 44](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=4) |
| `PreviousBookingsNotCanceled` | Candidate for a separate trial | Its correlation with the repeat flag is 0.784. Check whether the count adds useful detail beyond that flag. | **Guest history and repeated rows** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) |
| `MarketSegment`, `DistributionChannel` | Keep segment only. Channel remains available in the raw data. | In raw H2, 99.4% of Online TA, 98.5% of Offline TA/TO, and 97.0% of Groups use the TA/TO channel. | What do bookings in the same market segment have in common? |
| `CustomerType` | Candidate input | Among the 16,747 Offline TA/TO bookings, 9,339 (55.8%) are Transient and 7,178 (42.9%) are Transient-Party. Customer type adds detail within this segment. See “Does customer type vary within a market segment?” in the Stage 2 notebook. | Does customer type vary within a market segment? |
| `Agent`, `Company` | IDs set aside. Test each flag separately | These numbers identify agencies and companies. NULL means the field does not apply. In the [Stage 2 notebook](../../notebooks/02_clustering_feature_selection.ipynb), 3,657 of 6,093 Direct bookings (60.0%) list an agent ID. Check why this happens before interpreting the flag. | Agent and company coverage |
| `LeadTime` | Test both ways | The effect of a revised arrival date is uncertain. A positive `BookingChanges` count alone cannot tell us whether the guest changed the date or something else, such as a meal. | Booking timeline and Lead time distribution |
| `ArrivalDateMonth` | Use its two circular coordinates | Median recorded lead time for January and July arrivals was 18 and 117 days in 2016, then 38 and 155 days in 2017. A change across months can affect this feature. | **Arrival month as a model input** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) |
| `ArrivalDateYear`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` | Set aside for the first run | Only 2016 covers all twelve months. Week number is another way to describe time of year. We have no specific reason to group bookings by day number within a month. | **Arrival dates and seasonality**, **Booking timeline** and the [paper on date changes](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3) |
| `Adults`, `Children`, `Babies` | Use `Adults` and `HasKids` | Either count above zero gives True. Both zero gives False. Four bookings have an unknown child count and zero babies. Their flag stays unknown until cleaning. Guests can amend party details. | HasKids and Bookings with kids |
| `StaysInWeekNights`, `StaysInWeekendNights` | Use `TotalNights` and `WeekendNightPct` | The recorded nights estimate the original stay length and weekend share. A guest can change their dates. | **Stay length breakdown**, **Weekend percentage** and **Booking timeline** |
| `Meal`, `ReservedRoomType` | Keep as categories in the first model | Both describe what the guest requested, though later edits are possible. Knowing the room code reduces uncertainty about the meal plan by only 4.4%. For room A, 74.65% chose bed and breakfast and 16.59% had no meal plan. For D, those shares were 93.98% and 0.68%. Treat room letters as labels with no ranking. | **Room and meal choices** for counts and **Meal mix within each reserved room type** for the chart in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). |
| `Country` | Excluded from the first runs. Available for describing clusters after fitting. | The paper flags uncertainty about nationality at check-in. It does not establish leakage for Country. Our concern is whether the recorded code was available at booking creation. See the [extraction timing](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=2). Both groupings remain separate from the working table. | **Country and the top eight** and **Country decision** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). [Paper, section 2](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=5) |
| `TotalOfSpecialRequests` | Keep as a count in the first model | 31,373 bookings (39.55%) have at least one request and 9,953 have two or more. A count preserves that difference. H2 lacks request times, so the total may include later additions. | **Parking and special requests** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) and [Table 1 and section 2](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=5). |
| `RequiredCarParkingSpaces` | Use for describing groups after fitting | 1,926 bookings (2.43%) request parking. With StandardScaler, going from zero to one space gives about five times the distance of going from zero to one special request. This could give parking too much influence in K-Means. H2 also lacks the request time. The scaling preview leaves both counts unchanged. | **Parking and special requests** and **What would scaling do to parking and requests?** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). [Paper, Table 1](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=4) |
| `BookingChanges` | Describe groups after fitting | The total counts amendments up to check-in or cancellation. | Booking timeline and Booking changes by segment |
| `AssignedRoomType` | Exclude from fitting. Use to describe groups later. | The hotel may assign a room after booking. The assigned and reserved codes differ in 7,192 of 79,330 bookings (9.07%). A difference alone tells us neither when the assignment happened nor whether the record is wrong. Keep the rows. | **Room and meal choices** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) and [Paper, Table 1, p. 43](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3). |
| `DaysInWaitingList` | Removed from the working table. Use the raw values to describe groups. | The full waiting time becomes known at confirmation. Of 79,330 bookings, 3,443 (4.34%) waited at least one day. Among those, the median was 50 days. Keep all bookings. | **Deposits and waiting lists**, **How common are deposits and waiting lists?** and [Paper, Table 1, p. 43](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3) |
| `DepositType` | Option A applied. Removed from the working table. Use the raw values to describe groups. | The label uses payments before arrival or cancellation. The hotel may know its policy at booking, but later payments can affect this value. H2 has 66,442 No Deposit, 12,868 Non Refund and 20 Refundable bookings. The counts cannot tell us when guests paid. | **Deposits and waiting lists**, **How common are deposits and waiting lists?** and [Paper, Table 1, p. 43](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3) |
| `ADR`, `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` | Describe groups after fitting | These cover the recorded price and final outcome. They can help us interpret the groups. | Booking timeline and How many bookings have a recorded rate of zero? |

The paper resolves the Agent and Company question from stage 1. Keep these rows. If we use the fields, preserve the meaning of NULL. See the Stage 3 review of the four `NA` entries in Children below.

### Evidence for the DepositType decision

The [payment definition in Table 1](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3) uses the amount paid before arrival or cancellation. The hotel may know the deposit policy at booking. H2 does not give payment timestamps to check what the guest had already paid. We will use the recorded label to describe clusters after fitting.

- **Does DepositType add detail?** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) shows 7,660 Non Refund and 6,314 No Deposit among 13,975 Groups bookings. The chart shows that Non Refund falls from 12,868 of 79,330 bookings (16.22%) to 845 of 53,428 (1.58%) when counting each exact row once. The second table shows that this would remove 12,023 of the 12,868 Non Refund rows (93.43%), compared with 20.88% of No Deposit rows. This changes how much each category influences the groups. H2 lacks unique booking IDs, so exact matches alone cannot prove duplicate reservations. See the Stage 3 review below. No rows were removed.
- **Can identical candidate inputs have different payment labels?** checks DepositType against all 13 candidates. Among complete bookings, 8,358 distinct input combinations occurred more than once. Of those combinations, 24 had different deposit labels. This check covers only repeated combinations and cannot tell us whether the feature improves clustering or when a payment was made.

### Evidence for the Country decision

The [earlier notebook](../../notebooks/eda_clustering.ipynb) chose the eight most common countries after removing exact repeats. We reproduced its grouping and compared two ways of describing the clusters. No new training runs are planned for this choice. The headings below refer to [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb).

| Summary | What we learned | Evidence |
| --- | --- | --- |
| Top eight, Other and Unknown | The same eight codes cover 62,769 of 79,330 bookings (79.12%) and 73.62% when exact rows count once. The old rule merged missing origins into Other. In our review, Other covers 16,537 known origins outside the top eight and Unknown covers 24 missing entries. Eight is a convenient reporting choice. | **Country and the top eight** |
| Portugal, other countries and Unknown | This gives a short summary for a hotel in Lisbon. It hides differences between other countries. For example, the median lead time was 108 days for Germany and 38 for Spain. A country code does not tell us travel distance. | **What would we lose by grouping all other countries together?** |
| Compare both summaries with the 13 candidates | The top eight grouping accounts for 8.70% of the variation in request counts and the Portugal split accounts for 8.37%. The difference is larger for lead time (6.23% and 3.73%). These comparisons use known origins and available values for each candidate. They do not establish which would give better clusters. | **How do the country groups relate to our candidates?** |

### Other checks

**Coverage of the checks.** See **Which pairs have we checked?** in [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb). The early charts cover 78 pairs of numbers and 136 pairs of category labels. We also checked all 78 pairs among 13 current candidates, counting arrival month once. These checks include LeadTime and CustomerType for review. Country and the optional agency and company flags are outside this list. Repeat this check if the list changes. Each comparison uses rows where both values are known.

- **Numbers together and categories together** covers 10 numeric pairs (Spearman) and 28 category pairs (Theil's U in both directions).
- **Numbers compared with categories** covers 40 mixed pairs. Differences between market segment averages account for 19.34% of the variation in special request counts. **Do special requests vary within a market segment?** shows the counts and percentages within each segment. Within Online TA, 38.47% have zero requests, 39.95% have one and 17.85% have two. The two fields still describe different aspects of bookings. Keep both. Pairwise checks alone cannot show how much a field will affect the clusters.

**Column overlap.** In the [notebook's Stage 2 charts](../../notebooks/02_clustering_feature_selection.ipynb), knowing MarketSegment reduces uncertainty about DistributionChannel by 81.3% and CustomerType by 17.4% (Theil's U on all raw bookings). This supports keeping CustomerType as a candidate. Among the numeric pairs shown, the strongest Spearman correlation is 0.250 for ADR and Children. These checks describe pairs of fields. The effect on the clusters still needs testing.

The shared charts show 67% Online TA, 99% No Deposit, and 29% canceled. The [notebook comparison](../../notebooks/02_clustering_feature_selection.ipynb) gives 48.8%, 83.8%, and 41.7% across all H2 bookings. Counting each exact row once gives 65.5%, 98.4%, and 30.0%. The chart's filters and denominator are unknown, so use raw counts for the first study.

The headings in the last column refer to [notebook 02](../../notebooks/02_clustering_feature_selection.ipynb) unless marked 01.

| Question | Evidence so far | Current view and next check | Notebook heading |
| --- | --- | --- | --- |
| Can we use average daily rate (`ADR`) when a guest books? | Table 1 of the paper describes ADR as a calculation using lodging transactions and stay length. Availability at booking is unverified. | Proposed for describing groups after fitting. Revisit if we find evidence that the recorded value was known at booking. | Booking timeline and How many bookings have a recorded rate of zero? |
| Should we remove exact repeats? | H2 has 25,902 repeated rows across all 31 columns and no unique booking ID. | Keep all rows at this step. We cannot identify duplicate reservations from the available fields. | [Notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **What would removing repeats change across H2?** |
| What should we do with long lead times? | Of 2,576 raw bookings above the boxplot cutoff of 373 days, 1,659 are in Groups and 910 in Offline TA/TO. | Proposed to keep them for the first run. Check whether very long waits dominate any group. | Lead time distribution and Which segments have unusually long lead times? |
| Which bookings include kids? | HasKids is True for 5,403 bookings, False for 73,923 and unknown for 4. | Proposed to omit the four unknowns from training. No filter applied. | **HasKids** and [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **Which bookings have an unknown HasKids value?** |
| How should we treat zero nights? | 331 rows have zero total nights. Dividing by zero gives no meaningful percentage. | Keep the rows for cleaning and mark WeekendNightPct as missing. A value of 0% means a positive stay with no weekend nights. | Weekend percentage |
| What does room code P represent? | All 10 bookings with this reserved room code have zero adults. | Review guest counts and stay lengths during cleaning. Keep the rows for now. | Room and meal choices |
| Do recorded stay lengths match the original request? | The paper confirms that stays can be amended. Both derived fields use recorded nights. | Document the timing limitation for the booking-time study. | Booking timeline and Stay length breakdown |

## Stage 3 | Exact repeats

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

## Stage 3 | Missing child counts

**Proposal pending.** Exclude the four rows with unknown HasKids from training. Keep their original data. Filling HasKids with False would assume there were no children. H2 does not establish that. This proposal affects 0.0050% of bookings. The records all fall in August 2015, so the missing values may follow a pattern. No filter has been applied.

| Check | Finding | Heading in [notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb) |
| --- | --- | --- |
| Inspect the rows | Data rows 541, 608, 620 and 1101 have an unknown child count and zero babies. Each has adults and a positive stay. The first booking after the header is row 1. | **Which bookings have an unknown HasKids value?** |
| Check overlapping issues | All four have an undefined distribution channel. Two also account for all undefined MarketSegment values. The channel is already excluded and does not determine this rule. | **Which other issues occur on these rows?** shows the chart and counts. |
| Check similar bookings | Among 291 other room B, Transient-Party bookings with two or three adults, zero babies and known child counts, 19 included kids and 272 did not. | **Can similar bookings tell us whether there were kids?** |
| Preview the effect | Training rows would go from 79,330 to 79,326. Unknown HasKids values and undefined market segments would both fall to zero. All 331 zero-night stays still need review. | **What if we leave these rows out of training?** and **Proposed rule for unknown HasKids** |

## Stage 5 comparison plan

Use Experiment E for guest history. Use Adults and HasKids for party composition. These are working choices, subject to the booking-time and cleaning checks. For each model, start with one baseline. The remaining planned feature comparison is below. Keep all other choices fixed for each comparison.

| Question | Change from the baseline | What we want to learn | Notebook 02 heading |
| --- | --- | --- | --- |
| Lead time | Compare using recorded lead time with leaving it out. | Do the groups depend heavily on a value that may have changed? Check **Booking timeline** before interpreting this as a booking-time result. | Lead time distribution |


Record other ideas below for reference. Revisit one when a check reveals a specific problem, such as one small cluster driven almost entirely by an unusual value. Model tuning and the later historical study have their own goals.

## Saved alternatives for reference

### Guest history alternatives

The main study keeps all bookings. The optional test uses the filter in **Who would the guest history filter remove?** It flags rows where `IsRepeatedGuest` differs from whether either previous booking count is positive. With all raw rows, that removes 5,102 bookings and keeps 74,228. The filter assumes the two measures should agree, even though they use different definitions. See **Guest history** for the chart and **Guest history and repeated rows** for the correlations.

| Run | Training rows | Guest history inputs | Why try it? |
| --- | --- | --- | --- |
| A | All | None | See what groups form from the booking details alone. |
| B | All | Only `IsRepeatedGuest` | Compare with A to see whether the repeat flag adds useful detail without giving extra weight to related counts. |
| C | Apply the filter | Only `IsRepeatedGuest` | Compare with B to isolate the effect of removing those rows. Check whether important groups become smaller or disappear. |
| D (optional) | Apply the filter | None | Compare with A to see whether changing the mix of bookings affects groups even when the models never see the flag. |
| E (chosen baseline) | Same as B | Repeat flag plus `HasPreviousCancellation` | Compare with B to test whether any recorded prior cancellation helps. Zero means no cancellation was recorded, which can include a missing profile. |
| F | Same as B | Repeat flag plus `PreviousCancellations` | Compare with E to test whether knowing how many helps. Check whether high counts form a tiny cluster. |

Experiment E is applied to the working table. A, B, C, D and F are saved for reference. If E produces a group dominated by cancellation history, compare B with E on the same rows to check the influence of that flag.

### Other saved ideas

| Choice | Alternative | Reason to revisit | Notebook 02 heading |
| --- | --- | --- | --- |
| Country | Add one categorical feature with the top eight known countries, Other and Unknown. Learn the list on the fitting data. | Saved for a later comparison if we want to see how much recorded origin changes the groups. Grouping cannot resolve the timing uncertainty. | **Country decision** and **How do the country groups relate to our candidates?** |
| Stay length | Use the original weekday and weekend counts, or keep only the total. | Revisit if the weekend percentage dominates the groups after scaling. | Stay length breakdown and Weekend percentage |
| Customer type | Keep `MarketSegment` and try adding `CustomerType`. | Candidate. Customer types vary within a segment. Test whether that difference helps explain the groups. | Does customer type vary within a market segment? |
| Agent and company IDs | With `MarketSegment` included, try adding `HasAgent` alone, then `HasCompany` alone. Check which groups change. | Proposed. Market segment explains 49.2% of the uncertainty in `HasAgent` and 68.6% in `HasCompany`. The flags still vary within some segments. | Agent and company coverage |
| Repeated rows | Compare against one row per exact raw pattern if repeats drive a cluster. | Keep all bookings in the first runs. Check sensitivity to giving common patterns less weight. Match on all raw fields before feature selection. | [Notebook 03](../../notebooks/03_clustering_data_cleaning.ipynb), **Are a few large patterns responsible?** |
| Bookings with changes | Keep all bookings for the main study. As a separate check, fit the same setup using bookings with zero recorded changes. | Proposed. A change filter would remove 10,268 of 79,330 raw rows (12.94%), including 25.3% of Direct bookings and 9.4% of Groups bookings. Counting exact rows once gives 8,844 of 53,428 (16.55%). The hotel learns which bookings change only later. | Booking changes by segment |
| Price in historical groups | Compare historical segments with and without ADR on the same bookings. | Later study. Check whether price changes the groups or mainly helps describe them. | Booking timeline and How many bookings have a recorded rate of zero? |

## How we will compare results

1. For each model, compare each planned change directly with the baseline. Record the exact rows, inputs, preprocessing, model settings and random seeds for every run.
2. Fit preprocessing and models on the training rows for each run. For a fair comparison, assign the same evaluation bookings to groups in every run, including bookings that the training filter would remove. Compare scores on the same reference features and scale. Record any scores from different feature spaces separately.
3. Compare silhouette (higher is better), Davies–Bouldin (lower is better), group sizes, stability across seeds and what each group means for the hotel. Check how well each version covers group bookings and bookings with past cancellations.
4. Record the preferred combination for each model and why. Choose the overall booking-time result from runs that use information available when the guest books. Report the historical study separately.
