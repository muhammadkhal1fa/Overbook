# H2 clustering plan and decision log

We are preparing City Hotel bookings for K-Means and Gaussian mixture models (GMM). Each row represents a booking. A teammate is handling the other algorithms.

**Current stage.** Raw inspection is complete. We are deciding which fields the hotel could use when a guest first books. Cleaning and model comparisons are still ahead.

## Preprocessing stages

| Stage | Work to do | Done when |
| --- | --- | --- |
| 1. Inspect the raw data | In a fresh notebook, load H2 and count rows and columns. Make a column summary with types, missing values, distinct values, and examples. Check for spaces and missing-value markers such as `NULL` and `NA`. Count repeated rows. | We can rerun the summary from the raw CSV and point to the issues worth checking. Keep all rows at this stage. |
| 2. Choose candidate inputs | For each column, ask what it means and when the hotel knew its value. Mark it as a possible input, for describing groups later, excluded, or unclear. Look up unclear fields in the paper. | Each field has a role or a specific open question. Only supported booking-time inputs go into the first model. |
| 3. Clean the data | Inspect missing values, repeated records, inconsistent labels and unusual numbers. Use counts, example rows or a plot to check each proposed rule. | Each applied rule has a reason, a before-and-after count, and a check that it worked. Record open cases here. |
| 4. Prepare model inputs | Pick a first set of features. Choose how to fill missing inputs, encode categories, and scale numbers. Put the agreed steps in one reusable Python pipeline for both models. Fit transformations on the data used for fitting the models. | The pipeline runs from source data to a numeric table, preserves the link to each booking, and handles missing values and new categories as intended. |
| 5. Test choices that could change the groups | Fit each model with the first set of features. Change one choice at a time. For feature comparisons, use the same bookings, other inputs, model settings, and seed. | We have recorded what changed, cluster sizes, scores, and a plain-English description of the groups. Record which version we will use and why. |

## How we make a decision

Use the evidence that answers the question. Use the dataset paper for field meanings and timing. Use H2 counts, examples, or plots to see what actually occurs. Use a model comparison when two reasonable choices could give different groups. A high score alone cannot establish that a field was available at booking.

For each check we run, save the code and output in the notebook. Add a short entry here with the question, evidence, result, and decision or next check. When a cleaning rule changes the data, record how many rows or values it affects. [Original H2 dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

## Decisions we have made

| Decision | Why |
| --- | --- |
| Start with groups we could assign when a guest books. Study historical bookings as a later goal. | The intended use tells us when the hotel must know each input. |
| Keep `BookingChanges` in the raw data and leave it out of both booking-time models. | Every new reservation starts with zero changes. H2 counts changes made later. After fitting, we can ask which groups went on to change their bookings more often. |
| Test both models with and without recorded `LeadTime` before deciding whether to use it. | The hotel knows the planned wait when a guest books. If a guest books 5 days ahead and moves the arrival so the recorded wait becomes 60 days, the hotel only knew the 5-day value at booking. Leaving out lead time also costs us information about who plans ahead. |
| Test two ways of counting nights with both models. | Two stays of equal length can fall on different days of the week. We want to see whether that difference helps describe the groups. |
| Keep `MarketSegment` and drop `DistributionChannel` from the K-Means and GMM inputs. Applied in the notebook's `working` table. | The [Stage 2 charts](../../notebooks/02_clustering_feature_selection.ipynb) show that online and offline agency bookings usually share one channel. Segment preserves the online/offline detail. Including both could give booking source extra influence. |

## Checks so far and open decisions

**Source check.** The shared H2.csv and the project's data/H2.csv have the same SHA-256 hash. After converting Windows line endings to LF, the project file matches H2.csv in the authors' mmc2.zip byte for byte (SHA-256 `5107090ffdc5585a9e18299801e9d85c3b459c235542882183a502a73ef63c4d`). All fields, values and row order match. [Authors' supplementary files via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6297060/supplementaryFiles)

**Date meanings.** H2 has no separate booking creation date or list of edit dates. LeadTime counts days from the original entry to the recorded arrival date. The arrival fields describe the scheduled arrival. ReservationStatusDate dates the last reservation status. A later change to arrival can affect the recorded lead time, so its value at booking is uncertain for rescheduled stays. [Dataset paper, Table 1](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=4)

Stage 1 is complete. The [raw data notebook](../../notebooks/01_clustering_raw_data.ipynb) ran on all 79,330 bookings and 31 columns. It found 25,902 rows that exactly match an earlier row. Four columns contain missing-value markers: Children (4), Country (24), Agent (8,131), and Company (75,641). Agent and Company have spaces before `NULL`. Check what each marker means before filling it. All rows were kept.

### Stage 2 · Which fields can we use when a guest books?

The authors used hotel change logs to recover values close to arrival. A field can exist on the original reservation and still change later. The roles below are proposals for our first model. [Dataset paper, Table 1 and extraction methods](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content)

| Fields | Proposed role | Reason or question |
| --- | --- | --- |
| `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | Candidate inputs | These describe a prior guest profile or earlier bookings. For the history counts, check whether the earlier outcomes were already known. |
| `MarketSegment`, `DistributionChannel` | Keep segment only. Channel remains available in the raw data. | In raw H2, 99.4% of Online TA, 98.5% of Offline TA/TO, and 97.0% of Groups use the TA/TO channel. |
| `CustomerType` | Candidate input | Among the 16,747 Offline TA/TO bookings, 9,339 (55.8%) are Transient and 7,178 (42.9%) are Transient-Party. Customer type adds detail within this segment. See “Does customer type vary within a market segment?” in the Stage 2 notebook. |
| `Agent`, `Company` | Candidate indicators | The paper confirms that NULL means the field does not apply. We could test whether an agent or company was involved. Their numeric IDs are category labels. |
| `LeadTime` | Test both ways | The effect of a revised arrival date is uncertain. A positive `BookingChanges` count alone cannot tell us whether the guest changed the date or something else, such as a meal. |
| `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` | Check timing | A revised arrival can change these values. Consider using month to describe season once we settle how to handle date changes. |
| `Adults`, `Children`, `Babies`, `StaysInWeekNights`, `StaysInWeekendNights`, `Meal`, `ReservedRoomType` | Check timing | A guest can amend these details. H2 does not give us both the original and revised values to compare. |
| `Country`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | Hold for now | Country may be learned at check-in. Parking and requests could be added after booking. |
| `BookingChanges` | Describe groups after fitting | The total counts amendments up to check-in or cancellation. |
| `AssignedRoomType`, `DaysInWaitingList`, `DepositType` | Exclude from first model | Room assignment, time until confirmation and payments can all reflect later events. |
| `ADR`, `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` | Describe groups after fitting | These cover the recorded price and final outcome. They can help us interpret the groups. |

The paper resolves the Agent and Company question from stage 1. Keep these rows. If we use the fields, preserve the meaning of NULL. The four `NA` entries in Children still need their own check.

### Other checks

**Column overlap.** In the [notebook's Stage 2 charts](../../notebooks/02_clustering_feature_selection.ipynb), knowing MarketSegment reduces uncertainty about DistributionChannel by 81.3% and CustomerType by 17.4% (Theil's U on all raw bookings). This supports keeping CustomerType as a candidate. Among the numeric pairs shown, the strongest Spearman correlation is 0.250 for ADR and Children. These checks describe pairs of fields. The effect on the clusters still needs testing.

The shared charts show 67% Online TA, 99% No Deposit, and 29% canceled. The [notebook comparison](../../notebooks/02_clustering_feature_selection.ipynb) gives 48.8%, 83.8%, and 41.7% across all H2 bookings. Counting each exact row once gives 65.5%, 98.4%, and 30.0%. The chart's filters and denominator are unknown, so use raw counts for the first study.

The [Stage 2 notebook](../../notebooks/02_clustering_feature_selection.ipynb) contains the code and saved results for the H2 statistics below. Use the question headings to find each calculation.

| Question | Evidence so far | Current view and next check |
| --- | --- | --- |
| Can we use average daily rate (`ADR`) when a guest books? | Table 1 of the paper describes ADR as a calculation using lodging transactions and stay length. Availability at booking is unverified. | Proposed for describing groups after fitting. Revisit if we find evidence that the recorded value was known at booking. |
| Should we remove exact repeats? | H2 has 25,902 repeated rows across all 31 columns and no unique booking ID. | Open. Inspect common repeated patterns before choosing a rule. |
| What should we do with long lead times? | Of 2,576 raw bookings above the boxplot cutoff of 373 days, 1,659 are in Groups and 910 in Offline TA/TO. | Proposed to keep them for the first run. Check whether very long waits dominate any group. |
| Should we combine children and babies? | 369 bookings include a baby. Of these, 297 list zero children and 72 list at least one child. Four bookings have a missing child count. | Open. Compare lead time and stay length for bookings with babies and bookings with children but no babies. |
| Do recorded stay lengths match the original request? | The paper confirms that stays can be amended. H2 has one recorded value for each night count. | Keep the separate-versus-total comparison planned. Decide whether to try recorded nights in a clearly labeled experiment using them as an estimate of the original request. |

## Possible combinations and experiments

| Choice | Versions to compare | Status |
| --- | --- | --- |
| Lead time | For each model, fit once without `LeadTime` and once with its recorded value. Keep the same bookings, other inputs, settings, and seed. Compare group sizes and typical booking details. | Planned. This shows how much the groups depend on recorded lead time. The original arrival date for a rescheduled stay remains unknown. |
| Stay length | Use weekday and weekend nights separately. Then replace both with their sum, `TotalNights`. Inspect the weekend mix of each group. | Agreed to test for K-Means and GMM. |
| Guest counts | Keep adults, children and babies separate. Alternatively, keep adults and combine children with babies. | Candidate, pending exploration. |
| Repeated rows | Compare groups with and without exact repeats if their meaning remains unclear. | Candidate. |
| Bookings with changes | Keep all bookings for the main study. As a separate check, fit the same setup using bookings with zero recorded changes. | Proposed. A change filter would remove 10,268 of 79,330 raw rows (12.94%), including 25.3% of Direct bookings and 9.4% of Groups bookings. Counting exact rows once gives 8,844 of 53,428 (16.55%). The hotel learns which bookings change only later. |
| Price in historical groups | Compare historical segments with and without ADR on the same bookings. | Later study. |
