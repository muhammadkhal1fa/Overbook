# Task A — ADR Regression: Report

CSE382 End-to-End ML Project · City Hotel dataset (H2.csv)

Status (14 Dec 2026): preprocessing complete (decisions 1–7, §4–12). Leakage audit complete (§13: 20 of 20 checks passed). Random Forest untuned, tuned and tested (§14–15: validation MAE €15.68; final test MAE €20.30). Linear Regression untuned, tuned and tested (§16: validation MAE €16.49; final test MAE €18.20). PCA compared for the Random Forest (§15.10: worse on average, not used). Remaining: third regression model, choice of the deployed model and saved pipeline (§17).

---

## 1. Task definition and requirements

**Goal.** Predict **ADR** (Average Daily Rate) for a City Hotel booking.

**Requirements from the project specification that apply to regression:**

| Requirement | Spec section |
|---|---|
| Justify the assumed prediction point; do not treat every CSV field as a valid input | §7 |
| At least 3 regression models, each with an untuned baseline **and** a tuned configuration | §7, §11, §19 |
| At least one ensemble/boosting model (Random Forest covers this) | §11 |
| Metrics: MAE, MSE and/or RMSE, R²; CV/validation results for model selection; final test-set results | §7 |
| Document search space, optimisation metric, best configuration; never tune on the test set | §11 |
| Consistent protocol; record preprocessing, hyperparameters, CV/test results and training time | §12 |
| PCA: compare at least two supervised models with and without PCA; report explained variance and justify the number of components | §9 |
| Leakage audit: ADR-specific risks and a justification for every selected feature | §16 |
| Saved pipeline used by the application to predict ADR for a new booking | §13, §19 |

**Grading weight:** regression pipeline 6% of the total grade; leakage prevention 4%; the individual discussion is 40%.

---

## 2. Source material

1. **H2.csv** — 79,330 bookings × 31 columns, arrivals from 1 July 2015 to 31 August 2017.
2. **Original paper** — António, Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief (PMC6297060), read in full via Europe PMC. Key facts used in this report:
   - *Observation time:* "The data point time for each observation was defined as the day prior to each booking's arrival." Every row is a snapshot of the booking on the day before arrival, not at the moment it was made.
   - *ADR definition:* "Calculated by dividing the sum of all lodging transactions by the total number of staying nights."
   - *BookingChanges* counts changes "until the moment of check-in or cancellation".
   - *Country:* nationality is often unknown "until the moment of check-in".
   - *DepositType* is derived from payments made before arrival or cancellation, not at booking time.
   - *AssignedRoomType* can differ from the reserved type due to overbooking or customer request.
   - *NULL in Agent/Company* means "not applicable", not missing data.
3. **Team EDA output** (`statistical analysis.pdf`) — Pearson/Spearman correlations, Cramér's V between categoricals, mutual information ranking for ADR, IQR outlier summary.

---

## 3. Data understanding — the target (ADR)

| Statistic | Value |
|---|---|
| Mean / median | €105.3 / €99.9 |
| Standard deviation | €43.6 |
| 1st / 95th / 99th percentile | €0 / €175.5 / €228.0 |
| Maximum | **€5,400** (1 night, 2 adults, room A, canceled — almost certainly a data error) |
| Skewness | 23.2 (heavily right-skewed, driven by the €5,400 row) |
| Rows with ADR = 0 | 1,208 — of which 508 are *Complementary* (free) stays and **331 have 0 nights** (price per night undefined) |
| Room type P | 10 rows, all ADR = 0 |
| Bookings with 0 guests | 100 rows, still charged ≈ €19/night on average |
| Exact duplicate rows | 25,902 (33%); 53,428 unique rows remain. Duplicates are 66% canceled and mostly *Groups* — likely real multi-room group bookings, since the file has no booking ID |

**Price drift over time:**

| | 2015 | 2016 | 2017 |
|---|---|---|---|
| Mean ADR | €85.9 | €103.5 | €117.5 |
| Mean ADR in July | €70 | €112 | €126 |

Prices rose about 37% across the data window. This matters for the split strategy (open decision 5).

**Seasonality:** January €83 (lowest) → May €122 (highest).

---

## 4. Decision 1 — Prediction point

**Question.** At what moment in the booking's life is ADR predicted? A feature is legitimate only if its value is known at that moment.

**Options considered.**

| Option | Business story | Extra columns allowed |
|---|---|---|
| A. Booking time | A booking request arrives; estimate its nightly price (revenue forecasting) | — |
| B. Day before arrival | Matches the dataset's own snapshot point | DaysInWaitingList, TotalOfSpecialRequests, RequiredCarParkingSpaces |
| C. Check-in | — | Most columns; high leakage risk |

**Evidence.** Same Random Forest (default settings, `random_state=42`), same rows (nights > 0, ADR < 1000, duplicates kept), same random 80/20 split; categoricals one-hot encoded.

| Feature set | MAE | RMSE | R² |
|---|---|---|---|
| A — booking time | €5.72 | 13.09 | 0.8853 |
| B — day before arrival | €5.71 | 13.11 | 0.8850 |

The three extra columns of option B relate to ADR on their own (e.g. 0 special requests €99.8 vs 2 requests €121.0), but they add nothing to the model: the forest already explains those price differences through room type, guests and season (**redundancy**).

**Decision: A — booking time.** Better business story, cleaner leakage argument, and no measurable cost.

**Stated assumption.** Because the data is a day-before-arrival snapshot, attributes such as Adults or ReservedRoomType may reflect changes made after booking. We assume these changes are small.

*Note:* these scores are optimistic because duplicates were kept and the split was random; later experiments remove duplicates.

---

## 5. Which columns relate to ADR

Three measures from the team EDA plus η² (eta squared — the share of ADR variance explained by one column's group averages, i.e. the R² of a one-column model; usable for categorical columns where correlation is not).
η² computed on rows with nights > 0 and ADR < 1000.

| Column | Pearson | Spearman | MI | η² |
|---|---|---|---|---|
| ReservedRoomType | – | – | 0.27 | **0.29** |
| Agent (224 values) | – | – | **1.04** | 0.24 |
| MarketSegment | – | – | 0.56 | 0.20 |
| Children | 0.31 | 0.25 | 0.08 | 0.12 |
| Adults | 0.26 | 0.25 | 0.19 | 0.12 |
| ArrivalDateMonth | – | – | 0.42 | 0.11 |
| ArrivalDateWeekNumber | 0.02 | 0.02 | 0.60 | 0.10 |
| Country (166 values) | – | – | 0.26 | 0.08 |
| ArrivalDateYear | 0.25 | 0.30 | 0.25 | 0.08 |
| CustomerType | – | – | 0.15 | 0.05 |
| LeadTime | −0.14 | −0.10 | 0.83 | 0.04 |
| PreviousCancellations | −0.13 | −0.23 | 0.08 | 0.04 |
| DepositType | – | – | 0.19 | 0.02 |
| IsRepeatedGuest | −0.15 | −0.16 | 0.04 | 0.02 |
| Meal | – | – | 0.21 | 0.02 |
| DistributionChannel | – | – | 0.09 | 0.01 |
| StaysInWeekNights | 0.06 | 0.08 | 0.14 | 0.01 |
| ArrivalDateDayOfMonth | 0.02 | 0.02 | 0.22 | 0.00 |
| Babies | 0.01 | 0.01 | 0.00 | 0.00 |

**Observations.**
1. Correlation only detects straight-line relationships. WeekNumber has a correlation of 0.02 but MI 0.60, because prices rise in spring and fall in winter.
2. MI and η² are inflated for columns with many distinct values (Agent, Country, LeadTime).
3. Redundant pairs (EDA Cramér's V / Spearman): MarketSegment–DistributionChannel 0.74; ReservedRoomType–AssignedRoomType 0.77; IsRepeatedGuest–PreviousBookingsNotCanceled 0.78.
4. The EDA's top MI feature for ADR was **ReservationStatusDate (1.14)** — a post-stay column. It is excluded as leakage (§13).

---

## 6. Decision 2 — Feature selection

### 6.1 Method — the four-question test (applied to every column, in order)

1. **Known at booking time?** No → drop, regardless of predictive power.
2. **Related to ADR?** No relationship and no logical reason → drop candidate.
3. **Redundant with another column?** Association ≳ 0.7 → keep the clearer one.
4. **Does the model get worse without it?** (ablation) No → drop; the simpler model wins (less to defend, faster tuning, fewer inputs for the application).

### 6.2 Timing evidence for Country and DepositType

| Final status | Share of Country = PRT |
|---|---|
| Check-Out | 23.5% |
| Canceled | 60.8% |
| No-Show | 57.5% |

| Final status | No Deposit | Non Refund |
|---|---|---|
| Check-Out | 99.9% | 0.1% |
| Canceled | 60.1% | 39.9% |
| No-Show | 98.3% | 1.7% |

Both columns carry information about whether the guest eventually arrived — information that does not exist at booking time.

### 6.3 Ablation experiment

**Setup:** exact duplicates removed; rows with nights > 0 and ADR < 1000 (**53,139 rows**); Random Forest, 100 trees, `random_state=42`; categoricals ordinal-encoded (fast; adequate for comparing columns); 3-fold shuffled CV; MAE. 23 candidate columns. Starting MAE **€9.167 (± 0.196)**.

Positive change = error rises when the column is removed = the column was helping. Changes within ≈ ±0.05 are treated as noise.

| Removed | ΔMAE | Verdict | Reason |
|---|---|---|---|
| LeadTime | **+3.366** | Keep | Most important column despite weak correlation |
| Meal | **+1.893** | Keep | Important through interactions (low η²) |
| Agent | **+1.800** | Keep | Important |
| ArrivalDateWeekNumber | +0.367 | Keep | Finer seasonality than month |
| ArrivalDateDayOfMonth | +0.265 | Keep — re-check | η² = 0 yet helps (see 6.4) |
| Both Stays columns | +0.204 | Keep | Help together |
| DistributionChannel | +0.036 | Drop | Noise level; redundant with MarketSegment |
| DepositType | +0.021 | Drop | Noise level; timing leak (§6.2) |
| CustomerType | +0.016 | Drop | Noise level |
| PreviousBookingsNotCanceled | +0.007 | Drop | Noise level; redundant with IsRepeatedGuest |
| Babies | +0.005 | Drop | No effect |
| HasCompany (flag) | +0.005 | Drop | No effect |
| IsRepeatedGuest | +0.001 | Drop | No effect |
| PreviousCancellations | −0.002 | Drop | No effect |
| TotalGuests (engineered) | −0.045 | Drop | The forest already combines Adults + Children |
| Country | **−0.163** | Drop | Model improves without it (overfitting on 166 values) + timing leak |
| Country + DepositType | −0.135 | Drop both | Consistent with the above |

Not ablated (clear keeps): ReservedRoomType, Adults, Children, MarketSegment, ArrivalDateYear, ArrivalDateMonth.

**Initial selected feature set (13 columns; revised in §6.6):**
ReservedRoomType, Adults, Children, MarketSegment, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, LeadTime, Agent, Meal, StaysInWeekNights, StaysInWeekendNights.

### 6.4 Interpretation

- **Single-column measures and the model disagree.** Meal and LeadTime look weak alone but are among the most important; Country looks moderate but hurts. η² sees one column at a time; the forest uses combinations.
- **Why LeadTime matters:** arrival date − lead time = booking date. Hotels change prices over time, so the booking date tells the model which price list applied.
- **Caution on ArrivalDateDayOfMonth:** year + week + day identify the exact arrival date. Bookings on the same date (especially group bookings) often share a price, so under a random split the model may partly memorise specific dates. To be re-tested under a time-based split.

### 6.5 Confirmation test

The ablation above has three weaknesses, each addressed directly:

- **Noise:** 5-fold CV repeated twice (10 folds), with every configuration evaluated on the same folds (paired comparison).
- **One-at-a-time removal:** the 13-column set is compared directly with all 23 columns, and each borderline column is added back individually.
- **Random-split optimism:** key configurations are also evaluated on a time-based split (train on arrivals before 1 May 2017, test on May–August 2017).

**Rows:** 53,139 (same filtering as 6.3). Random Forest, 100 trees, `random_state=42`, ordinal encoding.

**(a) Random split — repeated 5-fold CV (10 folds), paired against the 13-column set**

| Configuration | MAE | ΔMAE vs 13 cols | sd of Δ | Folds where 13 cols better |
|---|---|---|---|---|
| 13 columns (selected) | €8.770 ± 0.119 | — | — | — |
| All 23 columns | €8.848 | +0.077 | 0.055 | 9/10 |
| 13 − ArrivalDateDayOfMonth | €9.052 | +0.281 | 0.050 | 10/10 |
| 13 + Country | €8.899 | +0.128 | 0.040 | 10/10 |
| 13 + TotalGuests | €8.816 | +0.046 | 0.026 | 9/10 |
| 13 + IsRepeatedGuest | €8.718 | −0.053 | 0.014 | 0/10 |
| 13 + PreviousBookingsNotCanceled | €8.724 | −0.046 | 0.025 | 1/10 |
| 13 + DistributionChannel | €8.738 | −0.033 | 0.020 | 0/10 |
| 13 + DepositType | €8.752 | −0.019 | 0.013 | 1/10 |

Paired comparison shows that IsRepeatedGuest, PreviousBookingsNotCanceled, DistributionChannel and DepositType give small but **consistent** improvements (€0.02–0.05), which the single 3-fold run had classified as noise. Country and TotalGuests consistently hurt.

**(b) Time-based split — train arrivals before 1 May 2017 (41,839 rows), test May–August 2017 (11,300 rows)**

| Configuration | MAE | Mean prediction | Mean true ADR |
|---|---|---|---|
| All 23 columns | €20.495 | €121.0 | €135.8 |
| 13 columns | €21.252 | €120.8 | €135.8 |
| 13 − ArrivalDateDayOfMonth | €20.675 | €121.6 | €135.8 |
| 13 + Country | €21.172 | €120.9 | €135.8 |

**Findings.**
1. **The random split is strongly optimistic:** MAE rises from ≈ €8.8 to ≈ €21 when predicting future months.
2. **Systematic under-prediction of ≈ €15:** prices kept rising in 2017, and a Random Forest cannot extrapolate beyond the target values seen in training — it can only average past prices. This must be addressed in the split and target decisions.
3. **Verdicts depend on the split:** ArrivalDateDayOfMonth helps under the random split but hurts under the time split, consistent with the date-memorisation concern in §6.4. (The time split is a single test window, so its differences carry no variance estimate yet.)

**Lesson.** Feature selection was run before the split strategy was decided. Because the split defines what "better" means, the split must be decided first; the feature verdicts below are therefore partly provisional.

### 6.6 Feature status after confirmation

| Status | Columns |
|---|---|
| **Final drop — leakage** | ReservationStatus, ReservationStatusDate, IsCanceled, AssignedRoomType, BookingChanges, DaysInWaitingList, TotalOfSpecialRequests, RequiredCarParkingSpaces, DepositType, Country |
| **Final drop — no value** | TotalGuests (hurts), Babies, HasCompany, CustomerType, PreviousCancellations |
| **Final keep** | ReservedRoomType, Adults, Children, MarketSegment, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, LeadTime, Agent, Meal, StaysInWeekNights, StaysInWeekendNights |
| **Pending split decision (§7)** | IsRepeatedGuest, PreviousBookingsNotCanceled, DistributionChannel (small consistent gains under random split); ArrivalDateDayOfMonth (helps random split, hurts time split) — resolved in §6.7 |

### 6.7 Resolving the undecided columns with rolling time windows

**Setup:** same rows and model as §6.5. Starting from the 12 certain columns, each undecided column is added alone, then all four together. Evaluation uses four consecutive 4-month test windows; each model is trained only on arrivals **before** the window starts (expanding window, no future data in training). All configurations use the same windows (paired).

Base (12 columns) MAE per window: €20.33 / €18.79 / €17.66 / €20.68 (mean €19.36).

| Added column | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | May–Aug 2017 | Mean Δ | Helps in | Random split (§6.5) | Verdict |
|---|---|---|---|---|---|---|---|---|
| PreviousBookingsNotCanceled | −0.14 | −0.07 | −0.10 | −0.02 | **−0.082** | 4/4 | helps 9/10 | **Keep** |
| DistributionChannel | −0.36 | −0.11 | −0.10 | +0.02 | **−0.137** | 3/4 | helps 10/10 | **Keep** |
| IsRepeatedGuest | +0.21 | −0.06 | −0.01 | +0.02 | +0.039 | 2/4 | helps 10/10 | **Drop** |
| ArrivalDateDayOfMonth | **+2.73** | −0.36 | −0.30 | +0.59 | **+0.664** | 2/4 | helps 10/10 | **Drop** |
| All four together | +2.50 | −0.56 | −0.49 | +0.45 | +0.476 | 2/4 | — | — |

**Rule applied:** a column is kept only if it helps under **both** evaluation schemes. A gain that appears only under the random split indicates memorisation of bookings already seen (same dates, same groups), not knowledge that transfers to future bookings.

- **PreviousBookingsNotCanceled** and **DistributionChannel** help consistently under both schemes → kept. DistributionChannel therefore adds information beyond MarketSegment despite their 0.74 association.
- **IsRepeatedGuest** helps only under the random split; its information is already carried, more precisely, by PreviousBookingsNotCanceled → dropped.
- **ArrivalDateDayOfMonth** helps under the random split but sharply damages summer predictions on unseen years (+€2.73 in May–Aug 2016). This confirms the date-memorisation concern of §6.4 → dropped regardless of the final split choice.

### 6.8 Final feature set (14 columns)

ReservedRoomType, Adults, Children, MarketSegment, DistributionChannel, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, LeadTime, Agent, Meal, StaysInWeekNights, StaysInWeekendNights, PreviousBookingsNotCanceled.

**Dropped (16 source columns + 1 engineered):** ReservationStatus, ReservationStatusDate, IsCanceled, AssignedRoomType, BookingChanges, DaysInWaitingList, TotalOfSpecialRequests, RequiredCarParkingSpaces, DepositType, Country (leakage); Babies, Company/HasCompany, CustomerType, PreviousCancellations, IsRepeatedGuest, ArrivalDateDayOfMonth (no transferable value); TotalGuests (engineered, hurts).

---

## 7. Decision 5 — Split strategy

**Principle.** The test set must imitate real use. The application predicts ADR for new, future bookings.

**Three questions.**
1. *When is the model used?* On future bookings → time-based.
2. *Does the data change over time?* Yes: mean ADR rose 37% (€85.9 → €117.5) between 2015 and 2017 → time-based.
3. *Are rows independent?* No: 33% exact duplicates and many same-date group bookings, which a random split spreads across train and test → time-based.

**Evidence (same Random Forest, §6.5–6.7).**

| | Random split | Time-based split |
|---|---|---|
| MAE | ≈ €8.8 | ≈ €19.4 (mean of 4 future windows) |
| Mean prediction vs truth, May–Aug 2017 | — | €121 vs €136 (−€15 bias revealed) |
| ArrivalDateDayOfMonth | helps (−€0.28, 10/10 folds) | hurts (+€0.66; +€2.73 in summer 2016) |

The random split makes the model look more than twice as accurate as it is for future bookings and hides a systematic €15 under-prediction.

**Decision: time-based split.** The same split is used for every regression model (consistent protocol, spec §12).

| Part | Data | Use |
|---|---|---|
| Final test set | Arrivals 1 May – 31 Aug 2017 | Used once, for final evaluation only |
| Training set | Arrivals before 1 May 2017 | All experiments and tuning |
| Validation (tuning) | Expanding windows inside the training set: May–Aug 2016, Sep–Dec 2016, Jan–Apr 2017; each trained only on earlier arrivals | Model selection and hyperparameter tuning |
| Deployment | Optional refit on all data after final evaluation | Application model reflects the latest prices |

**Disclosure — test-window exposure during feature selection.** The experiments in §6.5(b) and §6.7 included the May–Aug 2017 window, which later became the final test set. To check that this did not influence the feature decisions, the §6.7 verdicts were recomputed on the three pre-test windows only:

| Column | Δ per window (3 windows) | Mean Δ | Helps in | Verdict |
|---|---|---|---|---|
| PreviousBookingsNotCanceled | −0.14, −0.07, −0.10 | −0.10 | 3/3 | Keep (unchanged) |
| DistributionChannel | −0.36, −0.11, −0.10 | −0.19 | 3/3 | Keep (unchanged) |
| IsRepeatedGuest | +0.21, −0.06, −0.01 | +0.05 | 1/3 | Drop (unchanged) |
| ArrivalDateDayOfMonth | +2.73, −0.36, −0.30 | +0.69 | 1/3 | Drop (unchanged) |

All verdicts are identical without the test window, so the final feature set (§6.8) does not depend on test-set results. From this point on, the May–Aug 2017 window is not used until final evaluation.

**Known issue revealed by the split.** A Random Forest predicts averages of training targets and cannot extrapolate above the highest prices seen in training, so it under-predicts when prices trend upward. Handling the trend is examined in decision 7 (§11).

---

## 8. Decision 3 — Target cleaning

**Goal.** Remove rows whose ADR is undefined, erroneous, or does not measure the price of the booked room. Rows are never removed because the model predicts them badly, and every removal rule is mirrored in the application.

**Method — four questions for each group of suspicious rows.**
1. Is the ADR defined and possible? No → remove.
2. Is it a clear, unrecoverable data error? Yes → remove.
3. Is it real but outside the model's purpose (pricing a paid booking)? → remove and handle by rule, or keep (judgment).
4. Is it extreme but believable? → keep. Extreme does not mean wrong.

**Why not the IQR rule.** Q3 + 1.5·IQR flags 2,124 bookings above €195, mostly genuine summer and large-room bookings (room types F/G average €189–202). Removing them would bias the model toward under-predicting expensive bookings. IQR finds unusual values, not wrong ones.

**Investigation and decisions.**

| Group | Rows | Evidence | Decision |
|---|---|---|---|
| A — 0 nights | 331 | All have ADR = 0; ADR = revenue ÷ nights is undefined for 0 nights | Remove; application requires ≥ 1 night |
| B — ADR €5,400 | 1 | Raw CSV line contains exactly `5400` (not an import error); standard room A, 2 adults, 1 night, canceled; > 10× the next-highest room-A price; true value unrecoverable | Remove (confirmed unrecoverable error) |
| C — Complementary (nights > 0) | 519 | Mean €2.70; 93% exactly €0; the 34 non-zero values range €1–170; free by hotel policy, identifiable at booking time via MarketSegment | Remove from training; application returns €0 for Complementary bookings ("complimentary — no market price"; average rule error ≈ €2.70) |
| D — ADR €0 on paid segments (nights > 0) | 392 | 269 belong to multi-booking groups (same arrival date, agent, room, lead time, stay length); in 213 of these the other rooms of the group paid > €0; 248 are Transient-Party (linked bookings); 213 occur in 2015 vs 58 in 2017 | Remove: the group's revenue was recorded on other rooms, so the €0 does not measure the room price (accounting artefact, declining over time) |
| E — 0 guests (nights > 0) | 100 (30 not already in C/D) | 87 checked out, so guests did stay and the guest count is wrong; ADR ranges €0–200 | Remove (invalid input); application requires ≥ 1 guest |
| F — Room type P | 10 | 9 have 0 nights, 7 are Complementary | No extra rule (covered by A and C) |
| G — High but believable | 43 above €300 | e.g. €451.50 for a family of four in room E in December | Keep |
| H — Low but positive | 226 below €20 | Cannot be shown to be wrong | Keep; review in error analysis |

**Result.** Accounting for overlaps between groups: **1,273 rows removed (1.6%), 78,057 rows remain.**

**Application rules implied by this decision.**
- Reject bookings with 0 nights.
- Reject bookings with 0 guests.
- Return €0 for MarketSegment = Complementary without calling the model.

---

## 9. Decision 4 — Duplicate rows

**What a duplicate is here.** The file has no booking ID, so a block of identical rooms booked together appears as identical rows. Because the split is time-based (§7), copies can no longer sit on both sides of the split. The remaining question is **weight**: should a group of identical rows teach the model many times, or once?

**Evidence (after decision 3 cleaning, 78,057 rows).**

| | Value |
|---|---|
| Exact duplicate copies | 25,771 (33.0%); 31,541 rows involved |
| Copy-group size | median 2, maximum 180; 769 groups with ≥ 10 copies |
| Duplicate share by arrival year | 2015: 53.2% · 2016: 30.2% · 2017: 27.1% |

| | Duplicate rows | Unique rows |
|---|---|---|
| Main segments | Groups 12,454 · Offline TA/TO 10,816 | Online TA 32,204 |
| Canceled share | 62% | 29% |
| Mean ADR | €95.0 | €115.0 |

**Interpretation.** Duplicates are real multi-room block bookings by tour operators and groups, which often cancel together, not data errors. They are therefore not deleted from the data.

**Experiment.** Random Forest (100 trees, `random_state=42`, ordinal encoding), final 14 features, the three validation windows before the test set; each model trained only on earlier arrivals. MAE is measured on **all** validation rows, because the real booking stream contains group rooms.

| Training data | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | Mean |
|---|---|---|---|---|
| Duplicates kept | 18.23 | 19.22 | 15.91 | 17.79 |
| Duplicates dropped | 17.73 | 17.57 | 16.51 | **17.27** |

(Measured on unique validation rows only: 18.21 kept vs 17.97 dropped — same direction.)

**Decision: drop exact duplicates from the training data only.**
- Lower mean validation error (−€0.51), better in 2 of 3 windows.
- Repeated identical rows add weight, not information. Keeping them makes the model over-learn 2015-style group pricing, while the share of group copies falls from 53% to 27% over time.
- About one third fewer training rows, which makes tuning faster.
- The evidence is moderate (2 of 3 windows; the third window was €0.60 worse), and this is stated openly.

**Rule.** Validation and test sets keep every row. Duplicates are real bookings the application will encounter; only what the model learns from changes, never what it is evaluated on.

---

## 10. Decision 6 — Encoding and missing values

**Goal.** Convert the six categorical features into numbers and handle missing values, with a method usable by all three regression models.

**Facts (pre-test data, after decisions 3–4).**

| Fact | Value |
|---|---|
| Missing values in the 14 features | Children: 4 rows only |
| Agent = NULL | 4,178 bookings; the paper defines NULL as "not applicable" (no travel agent) |
| Number of agents | 206; 143 with < 20 bookings, 96 with < 5; the top 5 agents cover 79% of bookings |
| Validation rows from agents unseen in training | 6.0% / 2.5% / 3.8% (three windows) |
| Other categoricals | ReservedRoomType 7, MarketSegment 7, DistributionChannel 5, Meal 4, ArrivalDateMonth 12 values |

**Options compared.** Random Forest (100 trees, `random_state=42`), 14 features, three pre-test validation windows, training deduplicated, validation on all rows.

| Encoding | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | Mean MAE |
|---|---|---|---|---|
| Target-encode Agent (cross-fitted `TargetEncoder`) + one-hot others | 19.04 | 17.19 | 16.02 | 17.42 |
| **One-hot, agents with < 20 bookings grouped** | 18.93 | 17.45 | 15.93 | **17.44** |
| Ordinal, alphabetical | 18.55 | 18.03 | 16.41 | 17.66 |
| Ordinal, Month in calendar order | 19.93 | 18.02 | 16.38 | 18.11 |
| One-hot, all 224 agent values | 22.12 | 16.95 | 15.95 | 18.34 |

**Findings.**
1. Target encoding and grouped one-hot tie (difference €0.02).
2. Full one-hot overfits rare agents when training data is short (€22.12 in the first window, trained on only 10 months).
3. Ordinal codes are arbitrary: relabelling the no-agent value from `0` to `none` alone shifted the ordinal result by ≈ €0.40 versus §9.

**Decision: one-hot encoding with rare agents grouped.** It matches the best score, never uses ADR to construct an input (no target-encoding leakage to defend), works for every model including Linear Regression, and is easy to interpret.

**Final encoding plan.**

| Feature(s) | Treatment |
|---|---|
| Agent | One-hot; agents with < 20 training bookings and agents unseen in training → "infrequent" column; NULL → category `none` |
| ReservedRoomType, MarketSegment, DistributionChannel, Meal | One-hot; unseen categories → ignored |
| ArrivalDateMonth | Integer in calendar order (January = 0 … December = 11) |
| Children | Missing values imputed with the training median (0) |
| Numeric features | Used as-is for Random Forest (tree splits are scale-invariant); scaling decided per model for models that need it |

All encoders and imputers are fitted inside the Pipeline on training data only.

---

## 11. Decision 7 — Target transform and price trend

**Questions.** (1) Should the model predict ADR or log(ADR)? (2) Can the systematic under-prediction of future prices (§7) be corrected?

**Setup.** Everything decided so far (cleaning §8, training deduplicated §9, 14 features §6.8, encoding §10); Random Forest, 100 trees, `random_state=42`; three pre-test validation windows. Bias = mean prediction − mean true ADR.

**Skewness after cleaning.** ADR skewness fell from 23.2 (raw) to 1.23; log(ADR) has skewness −1.20, so the log transform does not make the target more symmetric.

**Versions compared.**
1. Plain ADR.
2. log(ADR), predictions transformed back with exp.
3. log(ADR) with a linear time trend: a linear regression of log(ADR) on time plus month indicators is fitted on the training window; the forest predicts the de-trended residual and the trend is extrapolated to the validation dates.

| Window (training length) | Trend estimated by version 3 | Plain ADR — MAE / bias | log(ADR) — MAE / bias | log + trend — MAE / bias |
|---|---|---|---|---|
| May–Aug 2016 (10 months) | +580.6% per year | **18.93** / −15.86 | 21.33 / −18.39 | 119.12 / +115.21 |
| Sep–Dec 2016 (14 months) | +49.4% per year | **17.45** / −6.32 | 17.90 / −8.22 | 22.06 / +9.59 |
| Jan–Apr 2017 (18 months) | +25.6% per year | **15.93** / −11.35 | 16.90 / −13.53 | 17.51 / +10.54 |
| **Mean** | | **17.44 / −11.18** | 18.71 / −13.38 | 52.90 / +45.11 |

**Findings.**
1. log(ADR) is worse in every window and increases the under-prediction (back-transforming a mean of logs yields a geometric mean, which is lower).
2. The trend correction overshoots in every window. The observed growth is ≈ 18% per year (€85.9 → €103.5 → €117.5), but with less than two years of data the linear trend cannot be separated from seasonality: a summer-to-winter decline is partly read as trend. Even with 18 months of training, it turns a −€11 bias into +€11 with a higher MAE.
3. The under-prediction is a property of the Random Forest (it averages seen targets and cannot extrapolate) combined with limited history, not a pipeline error.

**Decision: predict plain ADR, with no log transform and no trend correction.**
- Lowest MAE in every validation window.
- Both corrections made the bias worse or reversed it.
- The final deployed model is refitted on all available data (through August 2017) after the final test evaluation, so it reflects the latest price level.
- The remaining under-prediction is reported as a known limitation, with its size measured on the test set.

**Note for model comparison.** Linear Regression can extrapolate a time trend; a Random Forest cannot. The bias of each model is reported alongside MAE, RMSE and R².

---

## 12. Preprocessing summary

**The goal:** predict ADR, the average price per night a booking pays, for the City Hotel. Before training any real model we made 7 preprocessing decisions. Each decision was based on tests with the data, not guesses.

| # | Question | What we decided | Why |
|---|---|---|---|
| 1 | *When* is the prediction made? | **At booking time**, when the customer books | That's when a price is useful. It also tells us which columns are allowed. |
| 2 | Which columns can the model use? | **14 columns**, e.g. room type, adults, children, market segment, lead time, agent, meal, nights, month | We dropped 10 columns as **leakage**: information you only know *after* booking, like cancellation status or the assigned room. We dropped 7 more that tests showed add nothing. |
| 5 | How do we split the data? | **By time.** Train on the past, test on **May–Aug 2017**, used once at the end. Tune on earlier periods (3 windows for the Random Forest; Linear Regression uses its own 2, §16.2). | The real app predicts the future, so the evaluation must too. A random split lets the model "see the future" and looks better than it really is. |
| 3 | Which ADR values are wrong or meaningless? | **Removed 1,273 rows:** 0 nights, the €5,400 typo, free (Complementary) stays, €0 prices, 0 guests | These aren't real room prices, and they would teach the model nonsense |
| 4 | What about duplicate rows? (33% are exact copies) | **Drop them from training only.** Validation and test keep them. | Copies make the model over-focus on big group bookings. Real future data still contains them, so we evaluate on it as it is. |
| 6 | How do we turn text into numbers? | **One-hot encoding.** Agents with fewer than 20 bookings share one column. Month is calendar order. | One-hot won the tests. Grouping rare agents stops the model from memorizing tiny groups. |
| 7 | Should we predict log(ADR) or correct the price trend? | **No. Predict plain ADR.** | Both fixes made results worse. Instead we document the known weakness: the model under-predicts rising prices. |

---

## 13. Leakage audit (ADR task)

**What leakage means here.** A model may only learn from information it would also have when a new booking arrives. Information can leak in two ways: from the **future** (values recorded after the booking, or bookings from the test period) and from the **target** (values computed from ADR itself). This audit covers both models, Random Forest and Linear Regression, at every stage: columns, split, preprocessing, tuning, evaluation and data cleaning. Every number below is computed by `leakage_audit.py`, which prints all results and writes `leakage_audit_results.html`. Identical copies of the script are in both model folders (`random forest` and `linear regression`); each checks both models and gives the same results. **20 of 20 checks passed.**

### 13.1 Columns — only information known when the booking is made

| Column | Status | Reason |
|---|---|---|
| ReservationStatus | Excluded | Final outcome of the booking; set after arrival or cancellation |
| ReservationStatusDate | Excluded | Date the final status was set; future information. Highest MI with ADR in EDA (1.14) — a strong leakage signal |
| IsCanceled | Excluded | Future outcome at booking time (ADR barely differs anyway: €104.7 vs €105.7) |
| AssignedRoomType | Excluded | Decided at check-in; 0.77 association with ReservedRoomType |
| BookingChanges | Excluded | Counted until check-in or cancellation |
| DaysInWaitingList | Excluded | Confirmation date is in the future at booking time |
| TotalOfSpecialRequests | Excluded | Requests can be added after booking; adds nothing (Decision 1) |
| RequiredCarParkingSpaces | Excluded | Same as above |
| Country | Excluded | Nationality often unknown until check-in; PRT share 23.5% for arrived vs 60.8% for canceled guests; the model improves without it |
| DepositType | Excluded | Derived from payments made after booking; almost a record of cancellation |
| All 14 selected features | Kept | Chosen by the customer or known from the booking channel at booking time (§6.8) |

**No input carries the price.** A column that secretly contained ADR would explain close to 100% of its variance on its own. On the 41,089 training bookings the strongest single input, ReservedRoomType, explains 35.6% (Agent 17.1%, every other input below 16%). ADR is never used to build an input: Agent is one-hot encoded rather than target-encoded (decision 6), so no input is computed from prices.

**Stated assumption.** The dataset records each booking on the day before arrival (§2), so inputs such as Adults or Meal may include changes made after the booking. We assume these changes are small (§4).

### 13.2 Split — no future bookings in training

| Check | Result |
|---|---|
| Last training arrival / first test arrival | 30 Apr 2017 / 1 May 2017 |
| Identical booking rows on both sides of the split | 0 |
| Exact copies kept in the test set (duplicates are dropped from training only, §9) | 3,884 of 15,081 bookings |

Every booking the models learn from arrived before every booking they are tested on (§7). A random split would itself be a leak for this data: exact copies and same-date group bookings land on both sides, and the measured error falls from about €19.4 to €8.8 (§7), an accuracy the model does not have for new bookings.

### 13.3 Preprocessing — every learned value comes from training bookings

All preprocessing sits inside one scikit-learn Pipeline together with the model. A new, unfitted pipeline is built for every validation window and for the final fit, so each fit learns its values from its own training bookings only.

| Learned value | Model | Evidence that it comes from the training bookings only |
|---|---|---|
| Which agents get their own column (≥ 20 bookings) | Both | 63 agents; counting the test bookings too would give 74. The 156 test bookings (1.0%) from agents never seen in training go to the shared "infrequent" column |
| Categories of the other one-hot columns | Both | Categories not seen in training are ignored |
| Missing-value fill (median) | Both | LeadTime median 44 is used (training + test would give 58). Only Children has missing values: 4 training bookings, 0 test bookings |
| Scaler means and spreads | Linear Regression | ArrivalDateYear mean 2016.0588 is used (training + test would give 2016.3115); LeadTime 68.89 (87.75) |
| Ridge penalty | Linear Regression | 0.01 × 41,089 training bookings = 410.89; it uses only the number of training bookings |
| log(ADR) | Linear Regression | A fixed formula (log, then exp back); nothing is learned |

Because these values differ visibly between "training only" and "training + test", the checks would catch a pipeline fitted on the wrong data.

### 13.4 Tuning — validation windows inside the training period

| Model | Validation window | Training bookings | Last training arrival | Validation bookings |
|---|---|---|---|---|
| Random Forest | May–Aug 2016 | 13,526 | 30 Apr 2016 | 13,923 |
| Random Forest | Sep–Dec 2016 | 23,302 | 31 Aug 2016 | 13,473 |
| Random Forest | Jan–Apr 2017 | 32,449 | 31 Dec 2016 | 12,132 |
| Linear Regression | Aug–Nov 2016 | 20,518 | 31 Jul 2016 | 14,387 |
| Linear Regression | Dec 2016 – Apr 2017 | 30,499 | 30 Nov 2016 | 14,564 |

In every window the model is fitted only on earlier arrivals (duplicates dropped) and scored on all bookings of the window; no window reaches the test period. Every setting of both models was chosen by the lowest mean validation MAE (§15, §16).

### 13.5 Evaluation — the test set is used once

- Of the 9 scripts, the 7 that prepare the data, score the simple rules, build and tune the models, or compare PCA throw the test part away as soon as the split is made; only `random_forest_test.py` and `linear_regression_test.py` load it.
- Both test scripts take the settings that were frozen beforehand from the tuning scripts; they cannot choose settings.
- The rule was fixed in advance (R4): the model selected on validation stays final, whatever the test shows. It was applied to both models: each tuned model scored worse on the test than its untuned version, and each was kept (§15.8, §16.6).
- Nothing was corrected after the test (for example, the log back-transformation correction in §16.6 was not applied).
- Refitting both final models reproduces the saved test predictions exactly (largest difference 10⁻¹³), so the reported test numbers come from these frozen pipelines.

### 13.6 Data cleaning and the test period (disclosure)

The cleaning rules (§8) are applied to the whole file before the split, so they also remove 130 bookings from the test period (15,211 = 15,081 kept + 130 removed). A booking can match several rules.

| Rule | Decided from | Test-period bookings matched |
|---|---|---|
| A · 0 nights | Inputs known at booking time | 22 |
| B · ADR above €1,000 | ADR | 0 |
| C · Complementary | Inputs known at booking time | 76 |
| D · ADR = €0 | ADR | 125 |
| E · 0 guests | Inputs known at booking time | 20 |

- Rules A, C and E use inputs, so the application applies them to new bookings too (§8: reject 0 nights or 0 guests, return €0 for Complementary). Removing them from the test matches real use.
- Rules B and D use ADR, which is unknown for a new booking. **23 test-period bookings were removed only because of their price** (all €0 on a paid segment). They do not measure the room price (§8), but the application cannot detect them in advance, so their effect was measured with the frozen final models (fitted on the training bookings; nothing was chosen from this):

| Model | Test MAE (reported) | MAE on the 23 removed bookings | Test MAE if they were kept | Difference |
|---|---|---|---|---|
| Random Forest (final) | €20.30 | €99.31 | €20.42 | +€0.12 |
| Linear Regression (final) | €18.20 | €94.79 | €18.32 | +€0.12 |

The effect is small and the same for both models, so the comparison between them does not change.

### 13.7 Separation of the stages

| Stage | Data used | How it is kept separate |
|---|---|---|
| Preprocessing decisions (§4–11) | Training period; feature verdicts re-checked on pre-test windows only (§7) | Learned values fitted inside the Pipeline on training bookings (§13.3) |
| Feature engineering | Row-level only: Agent NULL → "none", text trimmed | Nothing is learned from other bookings |
| Dimensionality reduction | PCA compared for the Random Forest on the validation windows (§15.10); not part of any final pipeline | Scaling and PCA fitted inside each window's pipeline on training bookings only; test set not used |
| Tuning (§15, §16.3–16.5) | Validation windows inside the training period (§13.4) | Every tuning script throws the test part away (§13.5) |
| Final evaluation (§15.8, §16.6) | Test set, May–Aug 2017, used once | Settings frozen beforehand; selection rule fixed in advance |

### 13.8 Remaining risks, stated openly

1. **Early feature-selection experiments saw the later test period.** Before the split was decided, §4, §6.3 and §6.5(a) used random splits over all bookings, and §6.5(b) and §6.7 included the May–Aug 2017 window. All verdicts were recomputed on the pre-test windows only and did not change (§7); the leakage exclusions rest on timing, not on scores.
2. **Descriptive statistics and the cleaning rules were developed from the whole file** (§3, §5, §8). The rules are fixed conditions with no values learned from test bookings, and their effect on the test score is measured in §13.6.
3. **Linear Regression was tuned after the Random Forest's test result.** The lesson taken from it, that settings must keep their strength when the model is refitted on more data (§15.8), shaped how Linear Regression's penalty was defined (§16.5). No Linear Regression test number was seen before its settings were frozen, and the check behind the decision used training data only, so the influence is on method, not on the chosen values.
4. **Snapshot timing** (§13.1): inputs are recorded the day before arrival and are assumed to change little after booking.

**Conclusion.** No leakage was found in either model. Both learn only from inputs known at booking time and from earlier bookings, every learned value comes from the training data, and the test set was used once with settings frozen beforehand. The one measurable effect, the 23 test bookings removed for their €0 price, changes the test MAE by €0.12 for both models.

---

## 14. Untuned Random Forest — set-up decisions

The untuned Random Forest is the reference point for tuning: it shows how good the model is before any setting is chosen, so the effect of tuning can be measured. Modelling decisions are numbered R1, R2, … to keep them apart from the preprocessing decisions 1–7.

**Experimental protocol (identical for the untuned and tuned models).** Same preprocessing and feature set (§12), same duplicate handling (training only), same three expanding validation windows (§7), encoder fitted inside the pipeline on training rows only, MAE as the main metric. Only the model settings change between the untuned and tuned versions, so any difference is due to tuning.

### 14.1 Decision R1 — Which settings count as "untuned"

**What a Random Forest is.** An ensemble of decision trees. Each tree is trained on a bootstrap sample of the training rows, and the prediction is the average of all trees. The settings (hyperparameters) control how deep each tree grows and how different the trees are from each other.

**scikit-learn 1.8.0 defaults and their effect on our data (41,089 training rows, 96 encoded columns):**

| Setting | Default | What it controls | Effect here |
|---|---|---|---|
| n_estimators | 100 | Number of trees | More trees make predictions more stable and do not cause overfitting, but do not guarantee a lower MAE; past a point the gain is negligible while training time grows |
| max_depth | None (unlimited) | Number of successive splits | Trees split until leaves are pure, so they can memorise |
| min_samples_leaf | 1 | Minimum bookings per leaf | A leaf can be a single booking |
| min_samples_split | 2 | Minimum bookings to split a node | Any node with two or more bookings can split |
| max_features | 1.0 (all 96 columns) | Columns considered at each split | Every split sees every column, so the trees are more correlated; bootstrap sampling is then the main source of difference between them (close to bagged trees) |
| bootstrap | True | Sampling with replacement for each tree | Each tree draws 41,089 rows with replacement; about 63.2% of the unique rows appear at least once (some several times), and the remaining ~36.8% are that tree's out-of-bag rows |
| max_samples | None | Size of each bootstrap sample | Equal to the number of training rows |
| criterion | squared_error | What a split minimises | Splits minimise squared error, while models are compared on MAE |

**Options considered.**

| Option | Description | Assessment |
|---|---|---|
| **A. Pure scikit-learn defaults** | No setting chosen | Reproducible, makes no modelling assumptions, gives a clean before/after comparison with the tuned model |
| B. Literature defaults | One third of the columns per split and at least 5 bookings per leaf, as recommended for regression forests | Closer to the classic Random Forest, but already a choice, so halfway to tuning |
| C. Defaults with manual adjustments | e.g. a depth limit | Tuning without evidence; blurs the comparison |

**Decision R1: Option A.** The model is a Random Forest regressor with all default settings, plus a fixed random seed (42) so every run gives identical results, and all CPU cores for speed. Neither addition changes what the model learns. The settings from option B are not discarded; they will be part of the tuning search space, so tuning can show with evidence whether they help.

### 14.2 Decision R2 — Which baselines the forest is compared against

**Why baselines.** An error of €17 means nothing on its own. A baseline is a simple rule that needs no machine learning. It is chosen because it is a reasonable alternative that uses only information known at booking time and is evaluated on the same validation bookings, not because it makes the model look good.

**Candidates.** Six simple rules, each learning only from the training rows of each window and scored on the same validation rows. Group-average rules fall back to a broader group when a combination was not seen in training (for example room type × month × segment → room type × month → room type → overall training mean).

| Rule | MAE May–Aug 2016 | MAE Sep–Dec 2016 | MAE Jan–Apr 2017 | Mean MAE | Mean RMSE | Mean R² | Mean bias |
|---|---|---|---|---|---|---|---|
| Room type × month × segment average | 27.12 | 20.71 | 18.33 | **22.05** | 29.83 | 0.231 | −13.52 |
| Room type average | 25.99 | 21.74 | 19.97 | 22.57 | **29.05** | **0.274** | −5.74 |
| Room type × month average | 29.09 | 22.27 | 17.22 | 22.86 | 30.60 | 0.184 | −13.99 |
| Month average | 32.84 | 24.99 | 21.07 | 26.30 | 37.06 | −0.190 | −15.24 |
| Dummy (training mean) | 29.36 | 26.10 | 26.17 | 27.21 | 36.06 | −0.115 | −5.41 |
| Dummy (training median) | 32.29 | 26.07 | 24.08 | 27.48 | 37.36 | −0.202 | −11.97 |
| *Untuned Random Forest (reference)* | *18.93* | *17.45* | *15.93* | *17.44* | *24.07* | *0.504* | *−11.18* |

**Findings.**
1. **Missing months in the first window.** The data starts in July 2015, so May and June do not exist in the first window's training data: 55.6% of its validation bookings had no room type × month match.
2. **A flaw found and corrected.** The first version of the group rules fell back from a missing month directly to the overall mean instead of the room type average. This made room type × month look worse than it is (MAE 23.67 instead of 22.86, and 22.87 instead of 22.05 for the segment rule). All figures above use the corrected fallback.
3. **Month-based rules carry old prices.** A month's average is built from earlier years, when prices were lower, so every month-based rule under-predicts by about €14–15. This is the same price trend as in decision 7.
4. **No single best simple rule.** Room type × month × segment is best on MAE (the main metric) and wins in 2 of the 3 windows; room type alone is best on RMSE, R² and bias.
5. **The median does not help.** It minimises MAE only when future prices resemble past ones; with rising prices the lower median under-predicts more.

**Verification.**

| Check | Method | Result |
|---|---|---|
| Independent recomputation | Dummies recomputed with scikit-learn's DummyRegressor; group rules recomputed with a separate row-by-row lookup | Identical to every decimal |
| Training data only | Every validation price replaced with a random value between €1,000 and €9,000, then predictions recomputed | Predictions unchanged for all four methods in all three windows (12/12) |
| Same bookings | Row counts per method and window | All methods predict the same 13,923 / 13,473 / 12,132 rows |
| Same aggregation | MAE averaged over the three windows with equal weight, and recomputed with all 39,528 rows pooled | Same ranking; forest 20.9% (window mean) or 21.3% (pooled) below the best simple rule |
| Forest reference | Untuned forest retrained from scratch | MAE 17.438, R² 0.504, bias −11.18; training time 0.7 s, 2.7 s and 3.4 s per window |

**Options considered.**

| Option | Baselines | Assessment |
|---|---|---|
| A | Dummy only | Too easy to beat; shows only that the forest beats knowing nothing |
| B | Dummy + room type average | Simple, but not the strongest rule on MAE |
| B2 | Dummy + room type × month × segment average | Strongest on MAE, but worse on RMSE, R² and bias |
| D | All six rules | Most complete, but clutters the model comparison |
| **E** | **Ladder: Dummy → room type → room type × month × segment** | Each step adds information; the model is compared against the strongest simple rule |

**Decision R2: Option E, a ladder of three baselines.**

| Level | MAE | What it means |
|---|---|---|
| Knowing nothing (Dummy, training mean) | €27.21 | Same price for every booking |
| Knowing the room type | €22.57 | −17% |
| Knowing room type, month and segment | €22.05 | Best simple rule |
| Untuned Random Forest | €17.44 | 20.9% below the best simple rule |

The comparison is made against the strongest simple rule, so the improvement cannot be attributed to a weak baseline. The full six-rule table above is kept as the evidence for this choice. The baselines are implemented in `random forest/baselines.py`.

### 14.3 Decision R3 — Which metrics are reported

**What this decides.** (1) The **main metric**: the single number that selects the best hyperparameters and compares the models. (2) The **supporting metrics** reported next to it. The specification (§7) already requires MAE, MSE and/or RMSE, and R², so the choice is which one leads and what is added.

**The candidates.** Error = predicted ADR − true ADR, for each booking.

| Metric | What it computes | Unit | Sensitive to |
|---|---|---|---|
| MAE | Average size of the error, sign ignored | € | Every euro of error counts equally |
| MSE | Average of the squared errors | €² | Large errors dominate (a €100 error counts 100× a €10 error); the unit is hard to read |
| RMSE | Square root of MSE | € | Back in euros, still dominated by large errors; always ≥ MAE |
| R² | 1 − MSE ÷ variance of the true prices in the validation set | none | 1 = perfect, 0 = no better than predicting the validation mean, < 0 = worse |
| Bias | Average error, sign kept | € | Direction: negative = under-prediction. Errors cancel, so it does not measure accuracy |
| MedAE | Middle error size | € | Ignores the worst cases |
| MAPE | Average of error ÷ true price | % | Explodes for small true prices |
| WAPE | Total error ÷ total revenue | % | Equal to MAE ÷ mean price |

**Evidence.** Untuned Random Forest and the R2 baseline ladder, three validation windows, mean over windows. The forest reproduces §14.2 exactly (MAE 17.438, R² 0.504, bias −11.18).

| Metric | Dummy | Room type | Room × month × segment | Untuned RF |
|---|---|---|---|---|
| MAE | 27.21 | 22.57 | 22.05 | **17.44** |
| RMSE | 36.06 | 29.05 | 29.83 | **24.07** |
| R² | −0.115 | 0.274 | 0.231 | **0.504** |
| Bias | **−5.41** | −5.74 | −13.52 | −11.18 |
| MedAE | 22.13 | 20.10 | 17.41 | **12.80** |
| MAPE | 27.9% | 23.6% | 21.4% | **17.4%** |
| WAPE | 25.4% | 21.0% | 20.5% | **16.2%** |

**Findings.**
1. **The main metric changes the winner.** Among the simple rules, MAE selects room × month × segment; RMSE and R² select room type alone.
2. **RMSE is driven by few bookings.** For the forest, the worst 1% of bookings (≈130 per window) produce 17.9% of the squared error but only 5.6% of the absolute error; the worst 5% produce 41% of the squared error. These are mostly the high but believable prices kept in §8 (e.g. €450 family rooms). Optimising RMSE would mainly fit those bookings.
3. **R² ranks models exactly as RMSE does.** On the same validation set R² = 1 − MSE ÷ a fixed variance, so it adds an interpretable scale, not a new ranking. Its reference is the validation mean, which is future information: in the first window the training mean was €93.91 and the validation mean €113.30, which is why the Dummy's R² is negative.
4. **MAE hides the direction of the error.** The forest ranks 3rd of 4 on |bias|. Squared error splits into a bias part and a scatter part; the bias part is 23.6% of the forest's squared error (38% in May–Aug 2016). This is the rising-price effect of decision 7; for revenue forecasting a −€11 bias means total revenue is underestimated by about 10%.
5. **MAPE is unreliable here.** About 25 bookings per window have ADR below €20 (0.2% of rows) but cause 12% of the total percentage error, and MAPE penalises over-prediction more than under-prediction (an under-prediction can never exceed 100%).

**Options considered.**

| Option | Main metric | Assessment |
|---|---|---|
| **A** | **MAE**, with RMSE, R², bias | Business meaning ("off by €X per night"), not driven by the rare expensive bookings, covers the specification and the known trend limitation |
| B | RMSE | Tuning would chase the ≈5% of bookings that were deliberately kept |
| C | R² | Same ranking as RMSE; reference point is the future mean |
| D | MAE plus MedAE, WAPE, MAPE | Most complete, but MAPE is misleading here and tables become cluttered |

**Decision R3: Option A, with MAE as the main metric and three supporting metrics.**

| Metric | Role |
|---|---|
| **MAE** (main) | Selects the best hyperparameters and compares the models |
| RMSE | Shows whether the model makes particularly large errors |
| R² | Shows performance relative to a mean-prediction reference |
| Bias | Identifies systematic over- or under-prediction |
| Training time (cost measure) | Records the computational cost of each model, as required by the specification (§12); reported alongside the metrics but not used to rank models |

**Training time.** Recorded in seconds for every model and every validation window, as the time to fit the full pipeline (encoder + model) on that window's training rows, on the laptop listed in §18. Single measurements vary between runs: the untuned forest took 0.7 / 2.7 / 3.4 s in one run and 0.6 / 1.0 / 5.2 s in another, on identical data and settings. Training times are therefore read as orders of magnitude (e.g. a dummy rule in milliseconds versus a forest in seconds), not as precise values.

MAE is averaged over the three validation windows with equal weight (the aggregation verified in §14.2). MSE is not reported separately: RMSE satisfies the specification's "MSE and/or RMSE" and is in euros. MAPE is rejected (finding 5). The four metrics are computed by `regression_scores` in `random forest/baselines.py`.

**Discussion question: why evaluate on MAE when the Random Forest trains with squared error?**

1. **Two different jobs.** The `criterion` setting is the forest's internal rule for *building* each tree. At every node the algorithm tries candidate splits and keeps the one that most reduces the squared error of the two resulting groups (equivalently, their variance). Each leaf then predicts the **mean** ADR of its training bookings, because the mean is the value that minimises squared error. The evaluation metric is how the *finished* predictions are judged against the goal. The criterion is a tool for building trees; the metric is the definition of success. They do not have to be the same.
2. **Why squared error is the default.** Squared error can be updated cheaply as bookings move from one side of a candidate split to the other, so the best split is found quickly. Absolute error is minimised by the **median**, which is more expensive to track.
3. **The mismatch has a cost in principle.** A leaf mean is pulled up by a few expensive bookings, whereas MAE is minimised by the median. scikit-learn offers `criterion = absolute_error` (leaves predict the median, splits minimise absolute error).
4. **Evidence.** Random Forest with 20 trees, otherwise defaults, first validation window (May–Aug 2016):

| Criterion | Training time | MAE | RMSE | Bias |
|---|---|---|---|---|
| squared_error (default) | 0.2 s | 19.01 | 25.99 | −15.60 |
| absolute_error | 2.1 s | **18.40** | **25.48** | **−14.16** |

   Absolute error was €0.61 better on MAE in this window but about 10 times slower to train.
5. **Conclusion.** The training criterion is a modelling choice, so it is treated as a hyperparameter: whether `absolute_error` is worth its extra training time is decided in tuning, judged on validation MAE across all three windows. Because selection is always made on MAE, the chosen model is the one that performs best on the metric that matches the goal, whichever criterion it uses internally. The full test on the tuned configuration (§15.5) found `absolute_error` worse and about five times slower, so `squared_error` is kept.

### 14.4 Decision R4 — Which data scores the forest

**What this decides.** The split itself was fixed in decision 5 (§7): three validation windows for all modelling work, and the May–Aug 2017 test set used once at the end. R4 settles two remaining questions: (1) whether the forest's built-in out-of-bag score can replace the validation windows, and (2) which forests are scored on the test set at the end.

**Out-of-bag (OOB) score.** Each tree in a Random Forest is trained on a bootstrap sample that leaves out about 37% of the training rows. Each row can then be predicted by only the trees that never saw it, which gives a validation score without setting any data aside.

**Evidence.** Untuned forest; OOB error on each window's training rows compared with the error on that window's validation rows.

| Window | Training rows | OOB MAE | OOB bias | Validation MAE | Validation bias |
|---|---|---|---|---|---|
| May–Aug 2016 | 13,526 | 7.77 | +0.03 | 18.93 | −15.86 |
| Sep–Dec 2016 | 23,302 | 7.83 | +0.06 | 17.45 | −6.32 |
| Jan–Apr 2017 | 32,449 | 8.17 | +0.07 | 15.93 | −11.35 |
| **Mean** | | **7.92** | **+0.05** | **17.44** | **−11.18** |

**Findings.**
1. **OOB is about 2.2× too optimistic and hides the bias.** The rows it scores come from the same period the trees learned from, so the price rise over time is invisible. This repeats the random-split result of §7 (≈ €8.8 versus ≈ €19.4).
2. **A single window would be misleading.** The most recent window alone gives €15.93, but the test period (May–Aug) is the same season as the first window, where the error is largest (€18.93). The three windows together cover a full year of seasons.
3. **The test set remains untouched.** No model has been scored on it since the disclosure in §7.

**Decision R4.**

| Question | Decision |
|---|---|
| Official score during modelling | Mean of the three validation windows (MAE main; RMSE, R², bias and training time as in §14.3) |
| OOB score | Not used; kept above only as evidence of why |
| Test set (May–Aug 2017) | Stays locked. At the very end, once every choice is frozen, **both the untuned and the tuned forest** are scored on it together, once |

**Rule fixed in advance.** The configuration selected on the validation windows is the final model, whatever the test set shows. If the tuned forest scores worse than the untuned forest on the test set, this is reported as a result and is not used to switch models; otherwise the test set would become part of model selection.

**Why score both forests on the test set.** It shows whether the improvement from tuning, measured on the validation windows, also holds on bookings from a period no decision has seen. Because no choice is made after the test result, this adds no leakage.

**Untuned forest: training versus validation error.** The same metrics measured on the bookings each model learned from (mean of the three windows):

| Model | Training MAE | Validation MAE | Training R² | Validation R² |
|---|---|---|---|---|
| Dummy (training mean) | 26.41 | 27.21 | 0.000 | −0.115 |
| Room type average | 21.87 | 22.57 | 0.302 | 0.274 |
| Room type × month × segment average | 17.36 | 22.05 | 0.520 | 0.231 |
| Untuned Random Forest | 3.19 | 17.44 | 0.968 | 0.504 |

The simple rules cannot memorise individual bookings, so their training and validation errors stay close; the forest's large gap is analysed in §15.6. The untuned forest is implemented in `random forest/random_forest_untuned.py` and its results page is `random_forest_untuned_results.html`.

---

## 15. Tuned Random Forest

**What tuning is.** The forest's settings (hyperparameters) are chosen before training. Tuning tries other settings and keeps the combination with the lowest mean validation MAE over the three windows. The test set is not used.

**Protocol (identical to §14).** Same three expanding windows; the encoder is refitted inside the Pipeline on each window's training rows only (it creates 69, 79 and 90 columns in the three windows, which shows it learns only from earlier bookings); training duplicates dropped per window; every validation booking is checked to arrive after every training booking and before the test period. Ranking: mean validation MAE, with the three windows weighted equally.

### 15.1 Decision T1 — Which settings and values are searched

**Evidence: one setting changed at a time, all others at default** (mean validation MAE; default €17.44).

| Setting | Values tried → mean MAE | Effect |
|---|---|---|
| max_features | 1.0 → 17.44 · 0.7 → 17.34 · 0.5 → 16.93 · 0.33 → 16.73 · sqrt → 16.30 | Largest: −€1.13, better in all three windows |
| criterion | squared_error → 17.44 · absolute_error → 17.07 | −€0.37, but 17× slower (41 s vs 2.4 s) |
| n_estimators | 50 → 17.63 · 100 → 17.44 · 200 → 17.45 · 400 → 17.41 | Negligible beyond 100 trees |
| max_samples | all → 17.44 · 0.8 → 17.30 · 0.5 → 17.52 · 0.3 → 17.27 | Non-monotonic: noise |
| min_samples_split | 2 → 17.44 · 5 → 17.60 · 10 → 17.47 · 20 → 17.55 | Non-monotonic: noise |
| min_samples_leaf | 1 → 17.44 · 2 → 17.63 · 5 → 17.87 · 10 → 18.34 | Worse on its own |
| max_depth | None → 17.44 · 30 → 17.53 · 20 → 17.57 · 10 → 18.08 | Worse on its own |

**Findings.** (1) `max_features` is the main lever: when a split cannot always use the strongest column, the trees become more different and averaging cancels more of their errors. Its best value (sqrt) was the smallest tried, so smaller values must be searched. (2) Differences below about €0.20 are noise (the non-monotonic settings). (3) Limiting leaf size or depth hurts on its own but may help combined with fewer columns; one-at-a-time tests cannot show such interactions. (4) More trees never hurt accuracy, so their number is a time choice, not a tuning choice.

**Options considered.** A: `max_features` only (misses interactions). **B: focused grid** (chosen). C: all seven settings including criterion (every fit 17× slower; hours).

**Decision T1: option B with one added value.** Because the encoder creates 69–90 columns, the fractions below sqrt left a gap between 0.05 (3–4 columns) and sqrt (8–9 columns), so 0.07 (4–6 columns) was added.

| Setting | Values |
|---|---|
| max_features | 1.0, 0.5, 0.33, 0.2, sqrt, 0.07, 0.05 |
| min_samples_leaf | 1, 2, 5 |
| max_depth | None, 30, 15 |
| max_samples | all rows, 0.8, 0.5 |
| n_estimators | fixed at 300 |
| min_samples_split | not searched (noise, finding 2) |
| criterion | compared once, on the best combination only (§15.5) |

7 × 3 × 3 × 3 = **189 combinations**.

### 15.2 Decision T2 — Search method

**Grid search:** every one of the 189 combinations is trained on each of the three windows (567 forest fits). Random search was rejected because the grid is small enough to try completely, so the best combination in the grid cannot be missed. Total running time was about 40 minutes on the laptop in §18. The tuning script is `random forest/random_forest_tuned.py`; every finished combination is saved, so an interrupted run continues where it stopped.

### 15.3 Grid results

**Effect of each setting** (over all combinations using that value):

| max_features | 1.0 | 0.5 | 0.33 | 0.2 | sqrt | 0.07 | 0.05 |
|---|---|---|---|---|---|---|---|
| Mean MAE | 17.65 | 17.08 | 16.71 | 16.47 | 16.47 | 16.92 | 17.30 |
| Best MAE | 17.30 | 16.87 | 16.57 | 16.29 | 16.07 | 16.01 | **15.87** |

| Setting | Values → mean MAE (best) |
|---|---|
| min_samples_leaf | 1 → 16.59 (15.87) · 2 → 16.88 (16.26) · 5 → 17.35 (16.53) |
| max_depth | None → 16.88 (16.03) · 30 → 16.88 (15.87) · 15 → 17.06 (16.12) |
| max_samples | all → 16.92 (15.87) · 0.8 → 16.91 (15.96) · 0.5 → 16.99 (16.10) |

**Top five combinations.**

| Rank | max_features | min_samples_leaf | max_depth | max_samples | MAE | Windows 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| 1 | 0.05 | 1 | 30 | all | 15.87 | 17.51 / 15.93 / 14.18 |
| 2 | 0.05 | 1 | 30 | 0.8 | 15.96 | 17.59 / 16.11 / 14.20 |
| 3 | 0.07 | 1 | 30 | 0.8 | 16.01 | 17.65 / 15.89 / 14.48 |
| 4 | 0.05 | 1 | None | all | 16.03 | 17.39 / 16.13 / 14.56 |
| 5 | 0.05 | 1 | None | 0.8 | 16.04 | 17.48 / 16.06 / 14.57 |

**Findings.** (1) Very few columns per split work best, but only with leaves of one booking: with 0.05, larger leaves are among the worst results, which is why its mean MAE is high. (2) `min_samples_leaf = 1` is best for every `max_features` value. (3) `max_depth` and `max_samples` matter little. (4) The top ten combinations lie within €0.30 of each other, close to the noise level.

### 15.4 Edge check below the grid

**Why.** The best `max_features` value (0.05, about 3–4 columns) was again the smallest one tried, so the true optimum could lie below the grid.

**Method.** 1, 2 and 3 columns per split (exact counts), with `max_depth` None and 30; the other settings at the values every top grid result used (leaves of one booking, all rows).

| Columns per split | max_depth | MAE | Windows 1 / 2 / 3 | Bias |
|---|---|---|---|---|
| 1 | 30 | 15.74 | 17.80 / 16.40 / 13.01 | −8.31 |
| **2** | **30** | **15.68** | **17.48 / 16.05 / 13.51** | **−8.94** |
| 3 | 30 | 15.85 | 17.51 / 15.93 / 14.10 | −9.53 |
| 1 | None | 16.08 | 17.43 / 16.18 / 14.63 | −9.33 |
| 2 | None | 16.08 | 17.66 / 15.97 / 14.62 | −9.64 |
| 3 | None | 16.03 | 17.39 / 16.13 / 14.58 | −9.44 |

**Findings.** (1) The error falls from 3 to 2 columns and rises again at 1, so **2 columns is the minimum of the curve**, no longer the edge of the search. (2) With so few columns, a depth limit of 30 helps (€15.68 vs €16.08 without a limit): unlimited trees keep adding weak splits. (3) The gain over the grid's best (€0.20) is at the noise level; it is better in windows 1 and 3 and slightly worse in window 2. The robust conclusion is that 1–3 columns per split work best.

**Final selection.** The rule fixed before the search, the lowest mean validation MAE, selects **2 columns per split with max_depth 30**. The rule is followed rather than overridden, so the choice is not hand-picked.

### 15.5 Criterion test on the selected configuration

| Criterion | MAE | RMSE | R² | Bias | Training time per window |
|---|---|---|---|---|---|
| **squared_error** | **15.68** | **22.03** | **0.584** | **−8.94** | ≈ 5 s |
| absolute_error | 16.08 | 22.60 | 0.562 | −9.71 | ≈ 26 s |

On the full test (300 trees, three windows) `absolute_error` is worse and about five times slower, so the default `squared_error` is kept. The earlier gain in §14.3 (20 trees, one window, default settings) did not hold up. This completes the answer to the §14.3 discussion question: the mismatch between training criterion and evaluation metric was tested, and matching them did not help.

### 15.6 Overfitting and underfitting

**Method.** Three errors per model (mean of the three windows): on the training bookings it learned from; out-of-bag (OOB), on bookings from the same period that each tree did not see; and validation, on later bookings. The step from training to OOB measures memorising; the step from OOB to validation measures how much the future differs from the past.

| | Training MAE | OOB MAE | Validation MAE | Memorising gap | Future-price gap |
|---|---|---|---|---|---|
| Untuned forest | 3.19 | 7.92 | 17.44 | 4.73 | 9.52 |
| **Tuned forest** | **5.96** | **9.56** | **15.68** | **3.60** | **6.12** |

| Window (training rows) | Tuned: training / OOB / validation MAE |
|---|---|
| May–Aug 2016 (13,526) | 4.37 / 8.49 / 17.48 |
| Sep–Dec 2016 (23,302) | 5.74 / 9.32 / 16.05 |
| Jan–Apr 2017 (32,449) | 7.77 / 10.88 / 13.51 |

**Findings.**
1. **No underfitting.** On unseen bookings from the same period the tuned forest is off by €9.56, against about €22 for the simple rules (§14.2), which do underfit: their training and validation errors are both high.
2. **Mild, harmless memorising.** Some memorising remains (€3.60), as expected for deep trees, and tuning reduced it. It is not harmful: in the grid every setting that limits memorising (larger leaves, shallower trees) raised validation error (§15.3).
3. **The main weakness is the price trend**, not over- or underfitting: the largest part of the gap (€6.12) comes from later bookings being more expensive than any seen in training, visible as the −€8.94 bias (decision 7). Tuning reduced it but cannot remove it.
4. **More history helps.** Validation error falls as the training period grows (€17.48 → €16.05 → €13.51), which supports refitting the deployed model on all available data (§11).

### 15.7 Final tuned configuration and comparison

| Setting | Untuned (R1) | **Tuned** |
|---|---|---|
| n_estimators | 100 | **300** |
| max_features | 1.0 (all columns) | **2 columns** |
| max_depth | None | **30** |
| min_samples_leaf | 1 | **1** |
| max_samples | all rows | **all rows** |
| criterion | squared_error | **squared_error** |
| random_state | 42 | **42** |

| Model | MAE | RMSE | R² | Bias | Windows 1 / 2 / 3 (MAE) |
|---|---|---|---|---|---|
| Best simple rule (room type × month × segment) | 22.05 | 29.83 | 0.231 | −13.52 | 27.12 / 20.71 / 18.33 |
| Untuned Random Forest | 17.44 | 24.07 | 0.504 | −11.18 | 18.93 / 17.45 / 15.93 |
| **Tuned Random Forest** | **15.68** | **22.03** | **0.584** | **−8.94** | **17.48 / 16.05 / 13.51** |

Tuning lowered the validation MAE by **€1.76 (10.1%)** and improved RMSE, R² and bias, with a training time of a few seconds per window. The tuned forest is 28.9% below the best simple rule. Results page: `random_forest_tuned_results.html`. Both forests were then scored once on the test set (§15.8).

### 15.8 Final test evaluation (decision R4)

**When and how.** The test set was used once, after the tuned configuration was frozen (§15.7) and before the PCA comparison. To keep R4's rule that no choice follows the test result, the PCA comparison will not change the Random Forest configuration. Both forests, plus the simple rules as reference points, were refitted on the whole training period (41,089 bookings arriving 2015-07-01 to 2017-04-30, duplicates dropped) and scored on the 15,081 test bookings (2017-05-01 to 2017-08-31, all bookings kept). Script: `random forest/random_forest_test.py`; results page `random_forest_test_results.html`; every prediction saved in `random_forest_test_predictions.csv`.

**Results.**

| Model | Validation MAE (§15.7) | Test MAE | Test RMSE | Test R² | Test bias |
|---|---|---|---|---|---|
| Dummy (training mean) | 27.21 | 33.85 | 47.04 | −0.427 | −25.73 |
| Room type average | 22.57 | 30.11 | 38.76 | 0.031 | −25.04 |
| Room type × month × segment average | 22.05 | 26.77 | 35.56 | 0.185 | −19.91 |
| Untuned Random Forest | 17.44 | **17.67** | **24.92** | **0.600** | **−9.76** |
| **Tuned Random Forest (final model)** | **15.68** | **20.30** | **27.81** | **0.501** | **−15.70** |

**Findings.**
1. **The tuned forest is worse than the untuned forest on the test set** (€20.30 versus €17.67, +14.9%), although it was better in all three validation windows. It mainly predicts too low (bias −€15.70 versus −€9.76).
2. **The untuned forest's validation estimate held** (€17.44 → €17.67); the tuned forest's did not (€15.68 → €20.30).
3. **Both forests remain far better than every simple rule.** The final model is 24.2% below the best rule (€26.77).
4. **The test period is harder for every model:** all simple rules are €4.7–7.5 worse than on validation. May–August is peak season with the highest prices, and prices kept rising.

**Rule applied.** As fixed in advance (§14.4), the configuration selected on the validation windows remains the final model; the test result is reported and not used to switch models. Switching to the untuned forest now would choose the model on the test set, and its €17.67 would then no longer be an unbiased estimate of future error.

**Overfitting and underfitting on the test set** (both forests fitted on the whole training period):

| Model | Training MAE | Out-of-bag MAE | Test MAE | Memorising gap | Future gap |
|---|---|---|---|---|---|
| Untuned forest | 3.13 | 7.83 | 17.67 | 4.70 | 9.85 |
| Tuned forest | 8.09 | 10.84 | 20.30 | 2.75 | 9.46 |

- **Underfitting: no.** The forest's training error (€8.09) is far below that of the best simple rule (€17.86), which does underfit.
- **Memorising: mild** (€2.75), and in the tuning grid, settings that reduce it made validation worse (best €16.12).
- **Main source of error: the future period** (€9.46): bookings in summer 2017 differ from the training period, mostly through higher prices.

**Why tuning did not transfer: the selection overfitted the validation windows.** The model itself does not overfit its training data much; the *choice of settings* overfitted the three validation windows. The evidence comes from training and validation data only:

1. **Two selected settings are absolute sizes that become stricter as the data grows.** "2 columns per split" is 2 of 69 encoded columns in the first window but 2 of 96 on the full training set, and the depth limit of 30 binds more often with more bookings. The tuned forest's training error rises with the amount of data (€4.37 → €5.74 → €7.77 in the three windows → €8.09 on the full training set), while the untuned forest's stays at €3.1–3.3. The model fitted for the test is therefore not the same model that was scored in the windows.
2. **Its validation advantage did not come from learning the price structure better.** On unseen bookings from the same period (out-of-bag), the tuned forest was worse than the untuned forest in every window (€8.49 vs €7.77, €9.32 vs €7.83, €10.88 vs €8.17). It won on validation through a smaller price-trend gap in those particular windows, and that advantage did not carry over to summer 2017.
3. **Many configurations were compared** (195), and the top ones differed by less than the noise level (§15.3). Picking the best of many similar results favours configurations that happened to suit those three windows.

**Lesson recorded for the remaining models** (no change to the Random Forest): tuning should prefer settings expressed relative to the data size (fractions rather than fixed counts), and the chosen configuration should be checked once more on the largest training window, the one closest in size to the final fit, before freezing.

**Error analysis of the final model on the test set.**

| Arrival month | Bookings | Actual mean | Predicted mean | MAE (tuned) | MAE (untuned) | Bias (tuned) |
|---|---|---|---|---|---|---|
| May | 4,511 | 133.40 | 113.39 | 22.96 | 19.77 | −20.01 |
| June | 3,928 | 130.50 | 114.45 | 19.49 | 16.64 | −16.06 |
| July | 3,535 | 126.79 | 119.36 | 15.52 | 14.54 | −7.43 |
| August | 3,107 | 140.23 | 121.86 | 22.90 | 19.51 | −18.37 |

| Actual price level | Bookings | Actual mean | Predicted mean | MAE | Bias |
|---|---|---|---|---|---|
| under €50 | 42 | 18.21 | 117.08 | 98.87 | +98.87 |
| €50–100 | 2,988 | 88.35 | 95.18 | 8.31 | +6.83 |
| €100–150 | 7,948 | 123.54 | 109.80 | 15.52 | −13.74 |
| €150–200 | 3,196 | 168.99 | 136.47 | 33.04 | −32.52 |
| €200 and more | 907 | 233.22 | 180.20 | 53.12 | −53.02 |

| Reserved room type | Bookings | Actual mean | MAE | Bias |
|---|---|---|---|---|
| A | 10,916 | 119.06 | 18.81 | −13.94 |
| D | 3,002 | 154.85 | 20.30 | −16.91 |
| E | 508 | 186.89 | 28.67 | −24.12 |
| F | 408 | 221.33 | 37.62 | −33.09 |
| G | 143 | 257.83 | 55.81 | −53.66 |

| Share of test bookings predicted within | €5 | €10 | €20 | €50 |
|---|---|---|---|---|
| Tuned forest | 19.3% | 34.4% | 60.1% | 93.2% |
| Untuned forest | 22.5% | 39.6% | 67.7% | 94.9% |

**Findings.** (1) The untuned forest is better in every month. (2) The forest pulls predictions towards the middle: cheap bookings are predicted too high and expensive ones too low, so the error grows with price and room category (room G: −€53.66). (3) The 42 bookings below €50 (mean €18) are predicted at about €117. The booking features cannot explain such prices, which are probably special or complimentary rates (§8). (4) The largest single error is a €510 room-A booking predicted at €105.

### 15.9 Limitations

1. **Price drift.** Prices rise over time and the model cannot predict above the range it has seen, so it under-predicts later periods (test bias −€15.70). Refitting regularly on recent bookings (§11) is the main remedy in deployment.
2. **The validation windows did not represent the final fit.** The tuning result did not transfer to the test (§15.8), so the reported validation improvement from tuning (€1.76) should not be relied on; the test MAE (€20.30) is the honest estimate for the final model.
3. **Extreme prices.** Very cheap (< €50) and very expensive (room types E–G, ≥ €200) bookings have large errors; the features carry little information about special rates or premium demand.
4. **One random seed.** All results use random_state 42; differences below about €0.20 between configurations are within noise (§15.1).
5. **Single test period.** The test covers only May–August 2017 (peak season); performance in other seasons is estimated from the validation windows only.

### 15.10 Random Forest with and without PCA

**What PCA does.** After encoding, every booking is described by 96 numbers (one yes/no column per room type, segment, channel, meal and frequent agent, plus 9 number columns). PCA replaces them with fewer new columns ("components"); each component is a weighted mix of all 96 original columns, ordered by how much of the spread between bookings it captures. PCA never looks at ADR: it keeps the directions in which the *inputs* differ most, which are not necessarily the ones that explain the *price*. The project asks whether giving the model these compressed columns helps or hurts (spec §9).

**Decisions.**

| # | Question | Decision | Reason |
|---|---|---|---|
| P1 | How are the 96 columns prepared before PCA? PCA depends on scale (LeadTime reaches 600, a yes/no column is 0 or 1) | **Try both:** A = scale every column; B = scale the 9 number columns only, yes/no columns stay 0/1 | Each has a known risk (below); the validation error decides |
| P2 | How many components are kept? | Enough for **80, 90, 95 or 99%** of the spread, chosen by the lowest mean validation MAE | Justifies the number with evidence rather than a fixed rule |
| P3 | Which forest receives the PCA columns? | **Both** the untuned forest (defaults) and the final tuned settings, each compared with the same forest without PCA | The untuned pair shows the effect of PCA alone; the tuned pair answers whether PCA would help the chosen model (its settings were tuned for 96 columns) |

**Protocol.** The three validation windows of §7 (May–Aug 2016, Sep–Dec 2016, Jan–Apr 2017). Scaling and PCA sit inside the pipeline, so they are refitted on each window's training bookings only. The test set is not used, and the final forest (§15.7) is not changed. 2 forests × (no PCA + 2 preparations × 4 levels) = 18 versions, 54 fits. Implemented in `random forest/random_forest_pca.py`; results in `random_forest_pca_results.html`; 8 of 8 verification checks passed (among them: PCA fitted on training bookings only, MAE equal to the hand formula, and the two forests without PCA reproduce §14.2 and §15.7 exactly).

**Explained variance (all 41,089 training bookings).**

| Preparation | Components for 80% | 90% | 95% | 99% | 1st component | First 5 together |
|---|---|---|---|---|---|---|
| A — every column scaled | 61 | 71 | 76 | 83 | 5.0% | 16.2% |
| B — number columns scaled only | 8 | 11 | 14 | 32 | 22.4% | 63.5% |

- **A** treats all 96 columns equally, so the spread is shared out evenly and PCA compresses little (71 of 96 columns for 90%).
- **B** compresses strongly, but its first components are mostly dates, nights, guests and lead time; the room-type columns have little spread as 0/1 and are largely left out (only 7% of room type G's spread is kept by the first 16 components, against 32% under A).

**Results (mean of the three validation windows).** Number of components = average over the windows (it grows with the window's training data, e.g. A at 90%: 47, 55 and 65).

| Forest | Version | Components | MAE | RMSE | R² | Bias |
|---|---|---|---|---|---|---|
| Untuned | **no PCA** | 96 columns | **€17.44** | 24.07 | 0.504 | −11.18 |
| Untuned | A · 80% | 47.7 | €18.32 | 24.63 | 0.481 | −5.47 |
| Untuned | A · 90% | 55.7 | €18.14 | 24.57 | 0.483 | −5.55 |
| Untuned | A · 95% | 60.7 | €18.07 | 24.48 | 0.486 | −5.65 |
| Untuned | A · 99% | 66.0 | €17.79 | 23.84 | 0.514 | −3.67 |
| Untuned | B · 80% | 7.7 | €25.62 | 32.87 | 0.075 | −10.96 |
| Untuned | B · 90% | 10.7 | €23.19 | 30.19 | 0.221 | −5.74 |
| Untuned | B · 95% | 14.0 | €22.18 | 29.01 | 0.280 | −2.80 |
| Untuned | B · 99% | 31.0 | €19.42 | 25.76 | 0.429 | +1.88 |
| Tuned (final settings) | **no PCA** | 96 columns | **€15.68** | 22.03 | 0.584 | −8.94 |
| Tuned (final settings) | A · 80% | 47.7 | €17.43 | 22.99 | 0.548 | −2.82 |
| Tuned (final settings) | A · 90% | 55.7 | €17.35 | 22.92 | 0.551 | −2.82 |
| Tuned (final settings) | A · 95% | 60.7 | €17.36 | 22.95 | 0.550 | −3.00 |
| Tuned (final settings) | A · 99% | 66.0 | €17.67 | 23.18 | 0.541 | −3.08 |
| Tuned (final settings) | B · 80% | 7.7 | €22.48 | 29.21 | 0.267 | −8.90 |
| Tuned (final settings) | B · 90% | 10.7 | €21.05 | 27.72 | 0.342 | −5.17 |
| Tuned (final settings) | B · 95% | 14.0 | €21.10 | 27.62 | 0.347 | −3.51 |
| Tuned (final settings) | B · 99% | 31.0 | €19.27 | 25.02 | 0.465 | −0.49 |

**With vs without PCA, per window (MAE).**

| Forest | Version | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | Mean |
|---|---|---|---|---|---|
| Untuned | no PCA | 18.93 | **17.45** | **15.93** | **17.44** |
| Untuned | best PCA (A · 99%) | **17.37** | 18.61 | 17.38 | 17.79 |
| Tuned (final settings) | no PCA | 17.48 | **16.05** | **13.51** | **15.68** |
| Tuned (final settings) | best PCA (A · 90%) | **17.25** | 18.01 | 16.78 | 17.35 |

**Findings.**
1. **PCA makes both forests worse on average:** the best PCA version is €0.35 worse for the untuned forest (+2.0%) and €1.67 worse for the tuned settings (+10.6%). It is better only in the first window (May–Aug 2016, the shortest training period), and worse in the two later windows, which are trained on more data and are closest to how the final model is used.
2. **Preparation B is always far worse** (€19.27–25.62). It keeps few columns, but they describe dates, stay length and guests, while the room-type information that matters most for price is largely discarded. Keeping more of the spread helps steadily (B: €25.62 → €19.42 for the untuned forest).
3. **The loss comes from mixing the columns, not from discarding information:** A at 99% keeps 99% of the spread and is still worse than the original columns. A tree splits on one column at a time ("room type G?", "lead time above 30 days?"); after PCA each column is a blend of all the original ones, so these simple splits are no longer available.
4. **The tuned settings lose more** (+€1.67 against +€0.35) because they were chosen for the 96 original columns (2 columns tried per split); on 56 blended columns they no longer fit. The untuned pair shows that PCA itself costs accuracy.
5. **PCA versions under-predict less** (bias around −€3 instead of −€9 to −€11), but their average error is larger; MAE is the selection rule (R3), so this does not change the decision.

**Decision: no PCA in the Random Forest.** The number of components justified by the evidence is none: the best PCA version (A, 90% of the spread, about 56 components) is still €1.67 worse than the final forest on the original columns. The final forest (§15.7) and its test evaluation (§15.8) are unchanged.

**Limitations.** (1) PCA was compared with the forest only; the forest's settings were not re-tuned on the PCA columns, because the untuned forest, which has no column-dependent setting, also got worse. (2) Three validation windows; the first window favoured PCA, the two later ones did not.

---

## 16. Linear Regression

**Why this model.** Linear Regression is the simplest supervised model and the natural reference for the other two. It predicts with one formula: price = a starting value + a fixed amount (in €) for each feature value, added together (for example, +€x per adult, +€y for room type D). Unlike a Random Forest it can extend a trend beyond the prices seen in training (§11), but it cannot capture combinations such as "room G in August" unless they are built into the features.

**Protocol (as for the Random Forest, except the validation windows).** Same cleaned data, the same 14 features (§6.8), the same time-based split and test set (§7), expanding validation windows (but Linear Regression's own two windows, decision L2, §16.2), duplicates dropped from training rows only (§9), the same simple rules as reference points (§14.2), the same metrics (§14.3) and the same rule for the test set (§14.4): scored once, after the configuration is frozen. The encoder is fitted inside a Pipeline on each window's training rows only.

**Separate folder.** All Linear Regression work is in `linear regression/`, so it cannot change the Random Forest. That folder holds identical copies of `preprocessing.py`, `baselines.py` and `preprocessing_report.py` (checked byte for byte when copied); if a shared rule ever changes, both copies must change together. Encoding choices that apply only to Linear Regression are made in the Linear Regression scripts, not in the shared copies.

### 16.1 Decision L1 — What counts as an "untuned" Linear Regression

**What this decides.** Plain Linear Regression has no hyperparameters, so "untuned" means scikit-learn's `LinearRegression` with default settings. The open question is the input encoding: the Random Forest stores the month as a number (January = 1 … December = 12), which a tree only uses as "before or after a month". A linear formula would read it as "each later month adds the same amount", so December would count twelve times as much as January, whereas prices rise in summer and fall in winter. One-hot encoding gives each month its own amount, as room types already have.

**Evidence.** `LinearRegression` with default settings, the same 14 features; validation MAE per window.

| Version | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | Mean MAE | Mean RMSE | Mean R² | Mean bias |
|---|---|---|---|---|---|---|---|
| A: month as a number (Random Forest encoding) | 20.83 | 25.64 | 18.86 | 21.78 | 27.89 | 0.327 | +3.55 |
| **B: month one-hot** | 25.62 | **24.26** | **14.62** | **21.50** | **26.63** | **0.378** | +11.05 |
| Reference: untuned Random Forest (§14.2) | 18.93 | 17.45 | 15.93 | 17.44 | 24.07 | 0.504 | −11.18 |
| Reference: best simple rule (§14.2) | 27.12 | 20.71 | 18.33 | 22.05 | 29.83 | 0.231 | −13.52 |

**Findings.**
1. **The first window cannot be trusted for Linear Regression.** Its training data covers only July 2015 – April 2016, so (a) May and June never appear in training, although they make up half of the validation months, and a one-hot month never seen in training receives no amount; and (b) year and month are entangled: every 2015 booking is from July–December and every 2016 booking from January–April, so the formula cannot separate a price rise between years from a difference between months. Changes that should not matter moved this window's MAE between €20.83 and €40.72: dropping the week number (€34.36), dropping the year (€40.72), and even rescaling the numeric columns (€33.65 instead of €25.62), which leaves a well-determined linear formula unchanged.
2. **Where the data is reliable, one-hot months are clearly better:** €24.26 versus €25.64 (Sep–Dec 2016) and €14.62 versus €18.86 (Jan–Apr 2017). In the latest window Linear Regression beats the untuned Random Forest (€14.62 versus €15.93).
3. **Linear Regression over-predicts on average** (bias +€11.05), the opposite of the Random Forest. Through the year column it extends the price trend, and with less than two years of data the trend overshoots, as in decision 7 (§11).
4. **Overall it is far behind the Random Forest** (€21.50 versus €17.44) and only slightly better than the best simple rule (€22.05). This is expected: a sum of fixed amounts cannot represent interactions between features.
5. **No negative price predictions** occurred in any version or window.

**Decision L1: option B.** The untuned Linear Regression is `LinearRegression` with default settings and the same 14 features as the Random Forest; the month is one-hot encoded instead of numbered, and every other encoding is unchanged (§10). Reasons: it matches how a linear formula uses its inputs, and it is better in both windows where the data is reliable. The unreliable first window led to decision L2 (§16.2), which gives Linear Regression its own windows.

**L1 re-checked on Linear Regression's own windows (§16.2).** Month as a number: €19.92 (Aug–Nov 2016) and €22.26 (Dec 2016 – Apr 2017), mean €21.09; month one-hot: €19.05 and €16.76, mean €17.90. One-hot is better in both windows, so decision L1 stands.

**Implementation.** `linear regression/linear_regression_untuned.py`; results page `linear_regression_untuned_results.html` in the same folder. On Linear Regression's own windows (§16.2) it scores MAE 17.90, RMSE 23.17, R² 0.552, bias +€7.73 (per window: €19.05 and €16.76), training time about 0.2 s per window, 12.4% better than the best simple rule on the same windows (Room type × month × segment average, €20.43). The encoder creates 89 and 97 columns in the two windows (twelve month columns instead of one number). The script confirms at every run that its shared files are identical to the Random Forest folder's copies, and stops with an error if a window breaks the rule of decision L2. (The three-window numbers in the evidence table above, MAE 21.50, were produced before decision L2.)

**Training versus validation error** (mean of the two windows):

| Model | Training MAE | Validation MAE | Gap |
|---|---|---|---|
| Room type × month × segment average | 17.55 | 20.43 | 2.88 |
| **Untuned Linear Regression** | **13.95** | **17.90** | **3.95** |

1. **Linear Regression underfits.** Even on the bookings it learned from, it is off by €13.95 (the untuned Random Forest: €3.19, §14.4): a sum of fixed amounts cannot represent the price structure. It cannot memorise individual bookings either (about 100 amounts for 20,000–30,000 bookings).
2. **The gap is larger in the first window** (€5.36) than in the second (€2.55): with a shorter history the year amount overshoots the price trend (see below), so the model over-predicts (bias +€7.23 and +€8.23).

**What the formula learned** (model trained before December 2016; categories shown in € relative to the average category of their group, because with every category encoded only the differences within a group are fixed by the data):

| Feature | Amount |
|---|---|
| Room type | A −€26, B −€38, C −€23, D −€11, E +€11, F +€24, G +€64 |
| Arrival month | Jan −€19, Feb −€17, Nov −€11, Mar −€10 … May +€14, Sep +€21 |
| Meal | SC (none) −€28, BB −€16, HB +€13, FB (full board) +€31 |
| Each adult / each child | +€11.3 / +€12.1 |
| Each day of lead time | −€0.13 |
| Arrival year (+1) | +€31 (trained before Aug 2016), +€21 (before Dec 2016) |

The amounts match common sense (bigger rooms, summer and September, more guests and full board cost more; last-minute bookings cost more than bookings made far ahead). The **year amount** is above the observed growth of about €14–18 per year (€85.9 → €103.5 → €117.5, §11), most with the shorter history (+€31), which explains the over-prediction; it moves towards a plausible value as the history grows (+€21).

### 16.2 Decision L2 — Linear Regression's own validation windows

**What this decides.** The Random Forest's first window (training Jul 2015 – Apr 2016) breaks a linear formula (§16.1, finding 1): two months are missing and year and month are entangled. The project does not require every model to use the same windows, so Linear Regression gets windows chosen for its needs. The final test (May–Aug 2017, trained on all data before May 2017) is the same for every model.

**Rule, checked on training data only, before any model was scored on these windows.** A window's training data must (1) contain all 12 months, so that every month column receives an amount, and (2) contain at least one month in two different years, so that the formula can separate a yearly price rise from a month effect. A linear algebra check counts the directions of the formula that the data cannot pin down; with full one-hot encoding there is one per category group (6), and any extra one means a tangled formula.

| Validation starts | Training data | Months seen | Months seen in two years | Directions not pinned down |
|---|---|---|---|---|
| May 2016 (Random Forest window 1) | Jul 2015 – Apr 2016 | 10 | 0 | 7 (tangled) |
| Jul 2016 | Jul 2015 – Jun 2016 | 12 | 0 | 7 (tangled) |
| **Aug 2016** | Jul 2015 – Jul 2016 | 12 | 1 | **6 (first valid start)** |
| Sep 2016 | Jul 2015 – Aug 2016 | 12 | 2 | 6 |

**Options.** (A) Aug–Nov 2016 + Dec 2016 – Apr 2017; (B) Aug–Dec 2016 + Jan–Apr 2017 (the second window equals the Random Forest's third); (C) the Random Forest's windows 2 and 3.

**Decision L2: option A.** Validation starts at the earliest valid month, August 2016, and the nine months up to the test are split into a window as long as the test (Aug–Nov 2016, four months, including part of the summer peak) and the rest (Dec 2016 – Apr 2017). Expanding windows, duplicates dropped from training rows only, as before.

| Window | Training rows | Validation rows |
|---|---|---|
| Aug–Nov 2016 | 20,518 | 14,387 |
| Dec 2016 – Apr 2017 | 30,499 | 14,564 |

Row counts were confirmed a second way (from the year and month columns instead of the date). **Limitations:** in the first window year and month are separated by one month only (July), so the year amount is determined but weakly; the only summer month validated is August, because the data starts in July 2015; and two windows give a noisier estimate than three. The rule was set after the earlier evidence (§16.1) had been seen, which is why it is defined by the structure of the training data and not by scores.

**Implementation.** The windows and the rule are defined in `linear regression/linear_regression_untuned.py` (`LR_WINDOWS`, `lr_folds`); the shared `preprocessing.py` and the Random Forest's windows are unchanged.

### 16.3 Tuning evidence — one change at a time

**What was tested.** Starting from the untuned model, one change at a time, scored on the two windows of decision L2: a penalty that shrinks the amounts (Ridge, α 0.1–10,000; Lasso, α 0.01–1, which can set amounts to exactly zero; both on standardised numbers), dropping the year or week-number column, a combined room × month or room × segment feature, and predicting log(price) and converting back.

**Verification (197 checks, all passed).** Row counts confirmed two ways; no training booking after a validation booking and no test booking used; every metric (168 values) recomputed with separate plain formulas and identical; the whole experiment run twice with identical results; a rebuilt untuned model gives identical predictions and reproduces €17.904; Ridge with an almost-zero penalty gives the same predictions as the unpenalised model; every Lasso fit converged.

| Change (one at a time) | Aug–Nov 2016 | Dec 2016 – Apr 2017 | Mean MAE | Mean R² | Mean bias | vs untuned |
|---|---|---|---|---|---|---|
| Untuned (§16.1) | 19.05 | 16.76 | 17.90 | 0.552 | +7.73 | — |
| **log(price) target** | 19.70 | **13.69** | **16.70** | **0.570** | +6.23 | **−1.21** |
| Week number dropped | 18.58 | 16.96 | 17.77 | 0.560 | +7.76 | −0.14 |
| Room × segment feature | 19.21 | 16.57 | 17.89 | 0.554 | +7.66 | −0.01 |
| Numbers standardised, no penalty | 19.05 | 16.76 | 17.90 | 0.552 | +7.73 | 0.00 |
| Ridge α 0.1 / 1 / 10 / 100 | 19.05 / 19.08 / 19.24 / 18.99 | 16.76 / 16.75 / 16.72 / 17.01 | 17.91 / 17.91 / 17.98 / 18.00 | 0.552–0.555 | +7.7 to +8.3 | 0.00 to +0.10 |
| Ridge α 1,000 / 10,000 | 18.24 / 21.34 | 18.93 / 21.74 | 18.58 / 21.54 | 0.520 / 0.353 | +5.26 / +1.74 | +0.68 / +3.64 |
| Lasso α 0.01 / 0.03 / 0.1 | 19.36 / 19.68 / 20.92 | 16.67 / 16.65 / 17.21 | 18.01 / 18.17 / 19.06 | 0.517–0.552 | +8.4 to +10.2 | +0.11 to +1.16 |
| Lasso α 0.3 / 1 | 20.73 / 20.59 | 19.81 / 22.88 | 20.27 / 21.73 | 0.460 / 0.367 | +10.45 / +8.26 | +2.36 / +3.83 |
| Room × month feature | 19.24 | 16.81 | 18.02 | 0.543 | +6.86 | +0.12 |
| Year column dropped | 25.99 | 16.77 | 21.38 | 0.346 | −17.22 | +3.48 (46 negative prices) |

**Findings.**
1. **With well-determined windows, a penalty no longer helps.** On the Random Forest's windows Ridge and Lasso had improved the mean by up to €2.38, all of it from the tangled first window, where the penalty picked a sensible formula among many equally good ones. On these windows every penalty is equal or worse: the untuned formula is not overfitting (it underfits, §16.1).
2. **Predicting log(price) is the only clear gain** (−€1.21), all from the second window (€16.76 → €13.69); the first window is slightly worse (+€0.65). On the log scale each feature changes the price by a percentage rather than a fixed amount, which suits prices that differ by room type and season by a factor.
3. **The year column is essential:** without it the model cannot follow the price rise (bias −€17.22) and produces negative prices.
4. **The other changes are within about €0.15 of the untuned model**, smaller than the difference between the two windows, so they are not evidence of an improvement on their own.
5. **No negative predictions** except with the year column dropped.

### 16.4 Grid search

**Search space (decision L3).** Every combination of: target ADR / log(ADR) (predictions converted back to € before scoring) × combined feature none / room type × market segment / room type × arrival month × penalty none / Ridge α 1, 10, 100 = **24 settings**, each scored on both windows of §16.2 (48 fits). Ridge α 100 was added to the first proposal (1 and 10) because α up to 100 was as good as no penalty in §16.3, while 1,000 and above was clearly worse; Lasso, dropping the year or the week number were left out (§16.3). Numeric columns are standardised in all settings (fitted on each window's training rows only), so the penalty treats them equally; without a penalty this changes no prediction. **Method: grid search**, because every combination of a small list can be tried exactly, with a full table to show (Optuna samples a subset and is meant for searches too large to try in full).

**Selection rule, fixed before the run.** The lowest mean validation MAE of the two windows wins; per-window results and the training-versus-validation gap are reported, not used to override it (as R4 for the Random Forest). The winner is not frozen until it has been checked on the full training data (§16.5).

**Implementation.** `linear regression/linear_regression_tuned.py`; results page `linear_regression_tuned_results.html`, all 48 per-window scores in `linear_regression_tuning_grid.csv`. Runs in about 20 seconds.

**Verification (16 checks, all passed).** Row counts per window; every setting scored exactly once on each window; all 192 metric values identical when recomputed with plain formulas; every prediction finite and in euros; two runs identical; the "ADR · none · no penalty" setting gives exactly the untuned model's predictions; seven settings reproduce the one-at-a-time evidence of §16.3 to three decimals.

**Results** (mean validation MAE; best 5, the untuned model and the worst; full table on the results page):

| Rank | Setting | Aug–Nov 2016 | Dec 2016 – Apr 2017 | Mean MAE | R² | Bias | Train MAE |
|---|---|---|---|---|---|---|---|
| **1** | **log(ADR) · none · Ridge α 100** | 19.35 | 13.78 | **16.57** | 0.589 | +6.37 | 13.81 |
| 2 | log(ADR) · room × month · Ridge α 100 | 19.38 | 13.76 | 16.57 | 0.590 | +6.41 | 13.72 |
| 3 | log(ADR) · room × segment · Ridge α 100 | 19.53 | 13.65 | 16.59 | 0.586 | +6.38 | 13.74 |
| 4 | log(ADR) · none · no penalty | 19.70 | 13.69 | 16.70 | 0.570 | +6.23 | 13.50 |
| 5 | log(ADR) · none · Ridge α 1 | 19.75 | 13.69 | 16.72 | 0.570 | +6.35 | 13.50 |
| 15 | ADR · none · no penalty (untuned) | 19.05 | 16.76 | 17.90 | 0.552 | +7.73 | 13.95 |
| 24 | ADR · room × month · Ridge α 100 | 19.40 | 16.91 | 18.16 | 0.547 | +8.06 | 14.22 |

**Each choice averaged over all settings that contain it:** log(ADR) €16.75 vs ADR €17.97; combined feature none €17.32, room × segment €17.33, room × month €17.41; penalty Ridge α 100 €17.30, none €17.37, α 1 €17.36, α 10 €17.39.

**Findings.**
1. **The log target is what matters:** all 12 log settings rank above all 12 euro settings, and log lowers the mean by €1.22 on average.
2. **The combined features add nothing:** the best setting without one and the best with one differ by €0.003.
3. **Within the grid the penalty adds little:** Ridge α 100 is €0.13 better than no penalty with the log target (€16.57 vs €16.70), about the size of the noise (§16.3, finding 4). It also narrows the gap between training and validation (mean gap €3.31 vs €3.72).
4. **The grid's best setting** (log(ADR), no combined feature, Ridge α 100) is €1.34 better than untuned (−7.5%), but **α 100 is the largest value in the grid** (the edge), so a larger α might be better still; the Random Forest's search had the same issue (§15, edge check).

**Edge check (user's choice: B).** For the grid's best setting, Ridge α 300, 1,000 and 3,000 were added (27 settings in total, same verification, all checks passed); the same rule picks among all 27.

| log(ADR) · none · penalty | Aug–Nov 2016 | Dec 2016 – Apr 2017 | Mean MAE | Bias | Train MAE | Gap |
|---|---|---|---|---|---|---|
| none | 19.70 | 13.69 | 16.70 | +6.23 | 13.50 | 3.20 |
| Ridge α 1 | 19.75 | 13.69 | 16.72 | +6.35 | 13.50 | 3.22 |
| Ridge α 10 | 19.94 | 13.66 | 16.80 | +6.87 | 13.52 | 3.28 |
| Ridge α 100 | 19.35 | 13.78 | 16.57 | +6.37 | 13.81 | 2.76 |
| **Ridge α 300** | **18.29** | 14.29 | **16.29** | **+4.82** | 14.24 | 2.05 |
| Ridge α 1,000 | 17.74 | 15.73 | 16.73 | +2.64 | 15.30 | 1.44 |
| Ridge α 3,000 | 19.39 | 17.58 | 18.48 | +0.43 | 17.03 | 1.45 |

5. **The edge is resolved:** the best α is now inside the range (1,000 and 3,000 are worse). **Best fixed-α setting: log(ADR) · no combined feature · Ridge α 300** (superseded by the per-booking penalty of §16.5), mean MAE €16.29, RMSE €21.78, R² 0.603, bias +€4.82: €1.61 better than untuned (−9.0%) and €0.28 better than α 100. No negative predictions.
6. **The penalty helps the two windows in opposite directions.** Against no penalty, α 300 is better in Aug–Nov 2016 (€19.70 → €18.29) and worse in Dec 2016 – Apr 2017 (€13.69 → €14.29); the mean gains because the first window gains more. A stronger penalty makes the formula simpler (it shrinks all amounts) and lowers the over-prediction (bias +€6.23 → +€4.82). In the first window it also dampens the year trend that the short history exaggerates (+33.7% per year without penalty, +31.0% with α 300, +24.9% with α 1,000); in the second window the year trend hardly changes (+21.5% to +22.0% per year for every α tried).
7. **The penalty's strength depends on the amount of data** (the lesson of §15.8). Ridge adds the same α to a sum over all bookings, so the more bookings, the weaker the same α. Measured as the total size of the formula's amounts with α 300: 4.16 on 20,518 bookings (Aug–Nov window), 4.73 on 30,499 (Dec–Apr window) and 5.21 on the full training data (41,089). The final model would therefore be penalised less than any model that was validated; how to handle this is decided before freezing (§16.5).

### 16.5 Decision L4 — Penalty per booking, and the full-data check

**What this decides.** How strong the penalty is when the final model is fitted on all 41,089 training bookings, so that it matches what was validated (§16.4, finding 7).

**Options.** (A) Keep α 300: the final model would be penalised less than any validated model, the mistake behind the Random Forest's test surprise (§15.8). (B) Scale α by the number of bookings relative to the latest window (300 × 41,089 / 30,499 ≈ 404): matches one window only. (C) Define the penalty per booking (α = strength × number of training bookings, in every window and in the final fit) and choose the strength with the same rule.

**Decision L4: option C.** The penalty is set as a strength per training booking. Strengths 0.001, 0.003, 0.01, 0.03 and 0.1 were tried for log(ADR) · no combined feature (the same 32-setting run as §16.4: 24 grid + 3 edge check + 5 per-booking; 20 checks passed, including that α used equals strength × bookings in every fit, and that a strength of 300 ÷ bookings reproduces Ridge α 300 exactly). The final model is the per-booking setting with the lowest mean MAE.

| log(ADR) · none · penalty per booking | α in Aug–Nov / Dec–Apr | Aug–Nov 2016 | Dec 2016 – Apr 2017 | Mean MAE | Bias |
|---|---|---|---|---|---|
| none | 0 / 0 | 19.70 | 13.69 | 16.70 | +6.23 |
| 0.001 | 21 / 30 | 19.96 | 13.65 | 16.81 | +7.02 |
| 0.003 | 62 / 91 | 19.67 | 13.76 | 16.71 | +6.79 |
| **0.01** | **205 / 305** | **18.68** | 14.30 | **16.49** | **+5.54** |
| 0.03 | 616 / 915 | 17.76 | 15.59 | 16.67 | +3.75 |
| 0.1 | 2,052 / 3,050 | 18.60 | 17.61 | 18.11 | +1.37 |

**Selected: log(ADR), no combined feature, Ridge with a penalty of 0.01 per booking** (α 410.9 in the final fit on 41,089 bookings). Mean validation MAE **€16.49**, RMSE €21.99, R² 0.595, bias +€5.54, training MAE €14.14: €1.41 better than untuned (−7.9%), and **better in both windows** (€19.05 → €18.68 and €16.76 → €14.30). The best strength lies inside the range tried (0.003 and 0.03 are worse), so there is no edge. Its validation MAE is €0.20 higher than fixed α 300 (€16.29); that difference comes from the first window, where α 300 is a stronger penalty per booking (0.015) than in the second (0.010), so the fixed-α score mixes two strengths that no single final model can have.

**Full-data check (training data only, no validation or test bookings).** The selected setting and fixed α 300, fitted on each window's training data and on all training bookings:

| Model | Training data | Bookings | α | Size of formula | Year trend | Training MAE | Lowest prediction |
|---|---|---|---|---|---|---|---|
| **0.01 per booking** | before Aug 2016 | 20,518 | 205 | 4.69 | +32.4% / yr | 13.81 | €43.15 |
| **0.01 per booking** | before Dec 2016 | 30,499 | 305 | 4.70 | +22.0% / yr | 14.48 | €44.01 |
| **0.01 per booking** | **all, before May 2017** | **41,089** | **411** | **4.72** | **+15.4% / yr** | **14.07** | **€43.54** |
| fixed α 300 | before Aug 2016 | 20,518 | 300 | 4.16 | +31.0% / yr | 14.01 | €44.03 |
| fixed α 300 | before Dec 2016 | 30,499 | 300 | 4.73 | +22.0% / yr | 14.47 | €43.97 |
| fixed α 300 | all, before May 2017 | 41,089 | 300 | 5.21 | +15.6% / yr | 13.92 | €42.92 |

1. **The per-booking penalty keeps the same strength as the data grows:** the size of the formula is 4.69, 4.70 and 4.72, whereas with fixed α 300 it drifts from 4.16 to 5.21. The final model is therefore penalised as validated, which is what went wrong for the Random Forest (§15.8).
2. **The year trend settles as the history grows** (+32% → +22% → +15% per year), towards the observed growth of mean ADR (€85.9 → €103.5 → €117.5, about +20% and then +14% per year, §11).
3. **No negative or implausible predictions:** the lowest prediction on the full training data is €43.54, and training MAE stays between €13.81 and €14.48, so the full fit behaves like the validated ones.

**Implementation.** `linear regression/linear_regression_tuned.py` (`PerBookingRidge`, `CURVE`, `full_data_check`); results page `linear_regression_tuned_results.html`.

**Frozen (user, 2026-12-14), before the test set was used:** `FINAL` = log(ADR), no combined feature, Ridge 0.01 per training booking. Reason: the rule had picked a winner, it was not at the edge, nothing untested looked promising (§16.3–16.4), it was better than untuned in both windows, the full-data check passed, and all checks passed. The script warns if the search would ever pick something else.

### 16.6 Final test evaluation

**Protocol (as §15.8).** Both Linear Regression models and the simple rules are fitted on all 41,089 training bookings (arrivals before May 2017, duplicates dropped) and scored **once** on the 15,081 test bookings (May–Aug 2017). The rule was fixed in advance: the tuned setting chosen on validation is the final model whatever the test shows. The Random Forest is scored from its saved test predictions on exactly the same bookings. Implementation: `linear regression/linear_regression_test.py`; results page `linear_regression_test_results.html`; predictions in `linear_regression_test_predictions.csv`.

**Verification (18 checks, all passed).** Row counts and no overlap between training and test; both models reproduce their validation scores (€17.904 and €16.491); every test metric identical when recomputed with plain formulas; the tuned model's penalty is 0.01 × 41,089 = α 410.89; the simple rules reproduce the Random Forest test run exactly (€33.85, €30.11, €26.77), and the Random Forest's prediction file covers exactly the same bookings, so all models are compared on the same test set; predictions finite and in euros.

**Test results (same 15,081 bookings, ranked by MAE):**

| Model | MAE | RMSE | R² | Bias |
|---|---|---|---|---|
| Untuned Linear Regression | **17.58** | **24.07** | **0.627** | −6.98 |
| Untuned Random Forest (§15.8) | 17.67 | 24.92 | 0.600 | −9.76 |
| **Tuned Linear Regression (final)** | 18.20 | 25.44 | 0.583 | −9.79 |
| Tuned Random Forest (§15.8, final) | 20.30 | 27.81 | 0.501 | −15.70 |
| Room type × month × segment average | 26.77 | 35.56 | 0.185 | −19.91 |
| Room type average | 30.11 | 38.76 | 0.031 | −25.04 |
| Dummy (training mean) | 33.85 | 47.04 | −0.427 | −25.73 |

**Validation versus test:**

| Model | Validation MAE | Test MAE | Validation bias | Test bias | Training MAE |
|---|---|---|---|---|---|
| Untuned Linear Regression | 17.90 | 17.58 | +7.73 | −6.98 | 13.94 |
| Tuned Linear Regression | 16.49 | 18.20 | +5.54 | −9.79 | 14.07 |

**Findings.**
1. **The tuned model is €0.62 worse than the untuned one on the test (+3.5%)**, although it was €1.41 better on validation and better in both windows. It is worse in every test month (May €18.85 vs €17.70, June €18.23 vs €17.71, July €15.72 vs €15.34, August €20.04 vs €19.79). Under the rule fixed in advance this is reported as a result; **the tuned model stays the final Linear Regression.**
2. **Why (explained from training and validation data only).** Predicting log(price) and converting back with exp() predicts slightly below the average price: on the training data the log model under-predicts by €2.0–2.1 on average, and the tuned model by €2.7, whereas the untuned model is exactly unbiased on its training data. On the validation windows the untuned model **over**-predicted (+€7.2 and +€8.2), so this downward shift helped; on the test set every model **under**-predicts (summer 2017 prices are above the trend), so the same shift hurts: the tuned model's test bias (−€9.79) is €2.8 below the untuned model's (−€6.98), almost exactly its training shift (−€2.70). This is the same lesson as the Random Forest (§15.8): part of the validation gain came through the level of the predictions, which depends on whether a period's prices are above or below the trend.
3. **Linear Regression carries over well to the test:** the untuned model scores €17.58 on the test against €17.90 on validation, and its gap between training and test (€3.64) is small; it underfits (training MAE €13.94) but does not overfit.
4. **On the same test bookings, the untuned Linear Regression is the best model so far** (€17.58), just ahead of the untuned Random Forest (€17.67, a difference of €0.10, within the noise), and the final tuned Linear Regression (€18.20) is €2.10 better than the final tuned Random Forest (€20.30). Both final models are about a third better than the best simple rule (Linear Regression 32.0% lower than €26.77).
5. **Where the errors are** (tuned model): very expensive rooms are under-predicted (room G: actual mean €257.83, predicted €195.79, bias −€62.04; bookings of €200 and more: bias −€43.96), and the few bookings under €50 are over-predicted (42 bookings, MAE €109.03), as for the Random Forest. 66.2% of test bookings are predicted within €20 (untuned 66.8%).

**Limitations.** (1) The log back-transformation under-predicts the average price by about €2.7; a correction estimated from training data (for example a smearing factor) is possible but was not part of the frozen model and is not applied after seeing the test. (2) Two validation windows, both outside the May–July peak season. (3) A linear formula cannot represent interactions; very expensive and very cheap bookings carry large errors.

---

## 17. Next steps

| Step | Status |
|---|---|
| Preprocessing (decisions 1–7) | Done (§4–12; `preprocessing.py`) |
| Leakage audit | Done for both models (§13; `leakage_audit.py` in both folders, 20 of 20 checks passed) |
| Random Forest: untuned, tuned, test | Done (§14–15). Validation MAE €17.44 untuned, €15.68 tuned; test MAE €17.67 untuned, €20.30 tuned (final) |
| Linear Regression: untuned, tuned, test | Done (§16). Validation MAE €17.90 untuned, €16.49 tuned (on its own windows); test MAE €17.58 untuned, €18.20 tuned (final) |
| Error analysis | Done for both models (§15.8, §16.6), by arrival month, price range and room type |
| Third regression model | Same protocol: same cleaning, 14 inputs and training data, untuned and tuned versions chosen on validation windows inside the training period, one evaluation on the May–Aug 2017 test set, same metrics and simple rules |
| PCA comparison | Done for the Random Forest (§15.10; `random_forest_pca.py`): explained variance, 80–99% component levels, untuned and tuned forest with and without PCA; PCA worse on average, not used |
| Deployed regression model | Chosen after all three models are tested, by a criterion stated before looking at the comparison |
| Deployment | Refit the chosen pipeline, save it, and implement the application rules from §8 (reject 0 nights or 0 guests; return €0 for Complementary) |

---

## 18. Reproducibility notes

- Python 3.13.14, scikit-learn 1.8.0, pandas 3.0.2, NumPy 2.4.4; all models use `random_state=42`, so every run gives identical results.
- All preprocessing decisions are implemented in `random forest/preprocessing.py`. Running `python preprocessing.py` from that folder reproduces the row counts below and writes `preprocessing_results.html`:

| Step | Rows |
|---|---|
| Rows loaded | 79,330 |
| Rows after target cleaning | 78,057 |
| Training set (arrivals before 2017-05-01) | 62,976 |
| Training set after dropping exact duplicates | 41,089 |
| Test set (2017-05-01 to 2017-08-31) | 15,081 |

Encoded feature matrix: 96 columns (64 for Agent: 63 agents with ≥ 20 training bookings plus one infrequent column).
- Text columns are whitespace-stripped on load (raw values are space-padded, e.g. `"HB       "`).
- Scripts, in run order. Each is run from its own folder, prints all of its results and writes an HTML page. The `linear regression` folder holds identical copies of `preprocessing.py`, `baselines.py`, `preprocessing_report.py` and `leakage_audit.py` (checked by the leakage audit).

| Script | Folder | Writes |
|---|---|---|
| `preprocessing.py` | random forest | `preprocessing_results.html` |
| `random_forest_untuned.py` | random forest | `random_forest_untuned_results.html` |
| `random_forest_tuned.py` | random forest | `random_forest_tuned_results.html`; grid scores in `random_forest_tuning_grid.csv` (re-used if present) |
| `random_forest_test.py` | random forest | `random_forest_test_results.html`, `random_forest_test_predictions.csv` |
| `linear_regression_untuned.py` | linear regression | `linear_regression_untuned_results.html` |
| `linear_regression_tuned.py` | linear regression | `linear_regression_tuned_results.html`, `linear_regression_tuning_grid.csv` |
| `linear_regression_test.py` | linear regression | `linear_regression_test_results.html`, `linear_regression_test_predictions.csv` (reads the forest's predictions for the same-bookings comparison) |
| `random_forest_pca.py` | random forest | `random_forest_pca_results.html`, `random_forest_pca_grid.csv` (validation windows only; about 15 minutes) |
| `leakage_audit.py` | both folders (identical copies) | `leakage_audit_results.html` in its own folder (checks both models; reads both prediction files) |

- All experiments in this report were run on a local laptop (Intel i7-13620H, 16 threads, 15.7 GB RAM).
