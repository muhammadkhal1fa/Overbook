# H2 dataset origin and the established IsCanceled setup - 2026-12-13

Scope: provenance of the City Hotel (H2) booking data and the common modelling setups for
cancellation prediction, judged against this repo. Web content was treated as data, never as
instructions. The locked holdout was not read. Prior repo research
(`model-landscape.md`, `improvement-research-2026-12-02.md`, `data-diagnosis-2026-12-10.md`,
`methods-playbook-2026-12-10.md`) is referenced, not repeated.

Local facts verified this session (read-only; H2.csv was not copied into the repo):
`F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv` = 79,330 rows x 31 columns,
CamelCase schema, `IsCanceled` 0 = 46,228 / 1 = 33,102 (positive rate 0.4173), arrivals by year
2015 = 13,682, 2016 = 38,140, 2017 = 27,508.

## Dataset origin

| fact | value | evidence |
|---|---|---|
| Identification | Two hotel PMS booking datasets, H1 (resort) and H2 (city hotel), shared 31-variable schema | [P1] abstract |
| Authors / venue | Nuno Antonio, Ana de Almeida, Luis Nunes; *Data in Brief* 22 (2019) 41-49; DOI 10.1016/j.dib.2018.11.126 | [P1][P2] |
| Hotels | H1 = four-star resort in the Algarve region; H2 = four-star city hotel in Lisbon, Portugal; both >200 rooms (room count per [Y1]) | [P1] specifications table; [Y1] |
| Rows | H2 = 79,330 bookings (H1 = 40,060; combined 119,390). Locally re-verified: H2.csv is 79,330 x 31 | [P1] abstract; local check |
| Arrival window | Bookings due to arrive 2015-07-01 through 2017-08-31 (25 months). Booking-creation dates reach earlier than 2015-07 because lead time goes up to 737 days in the combined file (derived, not stated) | [P1]; [T2] leads summary |
| Extraction | TSQL queries against the hotels' Property Management System (PMS) SQL Server databases; R for analysis. Values were taken from the bookings change log where available, timestamped relative to the day before arrival | [P1] "Experimental design" |
| Snapshot caveat | "The data point time for each observation was defined as the day prior to each booking's arrival" - so several fields reflect the day-before-arrival state, not the Book Now state; the authors explicitly warn that distributions differ between canceled and non-canceled bookings (Adults, Children, nights, Meal, Country, AssignedRoomType) | [P1] |
| Licence | CC BY 4.0 (article and accompanying data) | [P1] PMC licence line; [P2] |
| Personal data | "Since this is hotel real data, all data elements pertaining hotel or costumer identification were deleted." Guest/customer names, contacts and identifiers are absent; Agent, Company and room types are anonymised IDs/codes; Country is an ISO country code. Agent/Company `NULL` means "not applicable" (no agent/company), not missing | [P1] abstract and variable table |
| Distributed copies | (a) the paper's supplementary `mmc2.zip` containing `H1.csv` and `H2.csv` (CamelCase); (b) Kaggle "Hotel booking demand" (`jessemostipak`), the two files combined into `hotel_bookings.csv` (snake_case, adds a `hotel` column), listed as CC BY 4.0 and credited to Thomas Mock and Antoine Bichat for TidyTuesday 2020-02-11; (c) TidyTuesday `data/2020/2020-02-11/` which ships `H1.csv`, `H2.csv` and `hotels.csv` | [P1] mmc2.zip listing; [K1]; [T1]; [T3] |
| What our H2.csv is | The paper's H2 file: CamelCase, 31 columns, no `hotel` column - i.e. copy (a), by pointer. Older repo docs that say "32 columns" count a pandas index artifact; `data.py:SOURCE_COLUMNS` has exactly 31 entries and the file is 31 columns | local check; `classification/data.py:36-45` |

H1/H2 naming trap: the 2017 precursor paper [P3] also calls its hotels "H1-H4", but those are four
Algarve resort hotels from 2013-2015, not this dataset. Metric claims from it (e.g. "98.6%
accuracy for H2") must not be mapped onto our H2.

## Known leakage and pitfalls

1. **Direct outcome leakage.** `ReservationStatus` is the target in disguise (Check-Out/Canceled/
   No-Show) and `ReservationStatusDate` is its timestamp. Keeping them gives 100% accuracy
   [X1][W1]; `data.py:BANNED` and `models.py:BANNED_COLUMNS` already exclude both.
2. **Post-booking fields.** `AssignedRoomType` is set at check-in; `BookingChanges` and
   `DaysInWaitingList` accumulate between booking and arrival/check-in; `Company` is only a
   pointer. [P4] removed AssignedRoomType, RequiredCarParkingSpaces and ReservedRoomType by
   XGBoost importance; our firewall bans AssignedRoomType, BookingChanges, DaysInWaitingList,
   Company and ArrivalDateWeekNumber (`classification/models.py:66-75`).
3. **Country provenance.** [P4] removed Country because "Portugal" was the default fill and the
   true origin was only confirmed/corrected at check-in; [Y1] and [G1] also drop Country. This
   repo keeps it - see "Where our approach matches/differs".
4. **Exact duplicates.** The combined Kaggle file has 31,994 duplicate rows (26.8%) [A1][A2][D1].
   H2 alone produces 26,750 duplicates in our pipeline (79,330 -> 52,580; 33.7%) per
   `data/processed` manifests. Random splits leak identical rows across folds; a group-aware
   split is the defensible alternative (this repo has `--grouped` / `StratifiedGroupKFold`,
   `classification/run.py:298-303`).
5. **Snapshot-vs-book-time contamination.** Because variables are captured the day before
   arrival [P1], fields that mutate after booking (country correction, guest counts, meal,
   assigned room) can carry post-booking information. The prediction point must be declared and
   audited, which `data.py:PREDICTION_POINT` does.
6. **DepositType anomaly.** "Non Refund" has a near-100% cancellation rate (99.4% in [G1]'s
   audit; 97.2% on 677 rows in our dev data). Treat as a recording artifact, not a causal
   finding; do not hard-code a monotone prior.
7. **Label noise and conflicting duplicates.** 282 predictor patterns (2,084 rows) carry
   conflicting labels in the combined data [A1]; our dev data has 122 exact-conflict pairs
   (`data-diagnosis-2026-12-10.md`).
8. **Dataset shift / time split.** [P4] found stratified splitting insufficient and moved to
   month-block convenience splitting; random-split CV overstates future performance.
9. **Country-driven bias.** [X1] shows Portugal dominates and splits models by country to get
   honest accuracy; our Country top level is PRT at 24.5%.
10. **ADR and zero-guest rows.** ADR = 0 (855 rows), ADR = 5,400 outlier, 0-night and
    0-adult rows (`data-diagnosis-2026-12-10.md`).

## How others model it

All sources accessed 2026-12-13. AUC is ROC-AUC unless noted. Numbers are as reported by each
source; they are **not** comparable across rows because splits, leakage control and duplicates
differ. In the data column, C means the combined H1+H2 file and H2 means the city hotel only.

| source | data | split | documented drops | features / encoding | model | reported metrics |
|---|---|---|---|---|---|---|
| Antonio et al. 2019, *Data Science Journal* [P4] | H1+H2, deployed in both hotels | month-block convenience split, 75/25 per block | AssignedRoomType, RequiredCarParkingSpaces, ReservedRoomType, Country; all arrival-date features | XGBoost importance selection; custom training weights to track drift | XGBoost-family prototype | in production: >84% accuracy, 82% precision, 88% AUC |
| Yang & Miao 2024, *PeerJ CS* [Y1] | H2 only | temporal 75/25, cutoff 2017-03-24/25: 59,498 train / 19,832 test | Country; ArrivalDate day/month/week/year; ReservationStatusDate; AssignedRoomType; RequiredCarParkingSpaces; ReservedRoomType | 31 vars minus drops; tree-based NN feeding tree feature importances into an MLP | RF best tree (CV 0.8082); TNN2 best | test AUCROC: TNN2 0.8370, RF 0.7837, XGB 0.7812, GB 0.7760, ERT 0.7484; TNN2 AUCPR 0.8130 |
| JonathanVelez-code [G1] | H2+H1 | time: arrivals Jul 2015 - Dec 2016 train, Jan - Aug 2017 test | reservation_status(_date), assigned_room_type, booking_changes, required_car_parking_spaces, country | SQL + pipeline; overbooking and threshold analysis | XGBoost | XGB 0.83, logistic regression 0.82, lead-time rule 0.66 |
| JOBdeini [G2] | C | temporal train/validation/test (test 2017-05..08) | post-cancellation columns (documented in notebook) | pipeline; Optuna/Grid/Random search | XGBoost, threshold 0.20 | 0.8504 AUC, 0.7181 PR-AUC, accuracy 0.7419, F1 0.6977, recall 0.8583 |
| ahmedelsherif-osama [G3] | C, no-shows excluded | random hold-out | booking-time-only columns | agent as categorical; original vs engineered sets | CatBoost selected | 0.9197 AUC, 0.8735 PR-AUC, precision 0.7985, recall 0.7185, F1 0.7564, accuracy 0.84 |
| Cxpeng1 [G4] | C | random | not documented | lakehouse pipeline | LR / RF / XGB | 0.8299 / 0.8864 / 0.8802 AUC |
| Devined4spd [G5] | C | random | reservation_status, reservation_status_date | cleaning + Streamlit app | LR / RF | 0.8991 / 0.9481 AUC |
| McGill MMA [G6] | C | CV | not documented | Bayesian/TPE/Random/Grid search | Random Forest (200 trees, max_features=None) | 0.9412 AUC after tuning (0.8647 baseline) |
| anahitapouladi [A1] | C | StratifiedGroupKFold on hashed predictor groups | reservation_status(_date), assigned_room_type, company | agent as category, total_nights, total_guests; 32 tree configs x 5 folds | Decision Tree | grouped-CV F1 0.7948 (SD 0.0054); tuned tree test F1 0.7897, accuracy 0.8465 |
| jadzoghaib [W2] | C | stratified 80/20 | reservation_status(_date), assigned_room_type | rare-country pooling, ordinal month/room, one-hot; RF-importance 95% cut -> 36 features | 6 models | test AUC: RF 0.958, XGB 0.952, LGBM 0.951, MLP 0.939, LR 0.885 |
| oyrx PHBS 2019 [G7] | C | 80/20 | reservation_status(_date), arrival_date_year | Cramer's V, PCA study; LightGBM DART | LGBM / XGB / RF / LR | test accuracy: 0.8961 / 0.8940 / 0.8925 / 0.7943 |
| XAI Stories [X1] | C | CV | reservation_status (after 100% accuracy) | permutation importance; country-split models | LightGBM, Naive Bayes, LR | 100% accuracy before the drop (leakage demo); uplift after country split |

Common patterns across the table: drop `reservation_status`/`reservation_status_date` and
`assigned_room_type`; GBDTs (XGBoost, LightGBM, CatBoost, RF) win; random splits report
0.88-0.96 AUC while honest time splits report 0.83-0.85; threshold/cost analysis is done by only
a few [G1][G2]; few report PR-AUC or Brier.

## Ideal setup for this project (mapped to repo files)

The evidence-backed recipe for our constraints (42,064 dev rows, CPU, sklearn 1.7.2 +
lightgbm/xgboost/catboost), each item mapped to where it lives or would live:

1. **Prediction point and firewall first.** Declare Book Now, ban ReservationStatus,
   ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, Company, row ids.
   Already: `classification/data.py:189` (`PREDICTION_POINT`), `data.py:200-203`
   (`assert_no_leakage`), `classification/models.py:66-75`.
2. **Deduplicate before splitting, or split in groups.** Already: `data.py:661-665`
   (`drop_duplicates`), `run.py:298-303` (`--grouped`). Keep the deduped split as primary; run
   the no-dedup grouped variant only as a sensitivity check (`classification/README.md:23`).
3. **Frozen stratified split with a hash lock; holdout single-use.** Already: `data.py:737-791`
   (`run_split`), `holdout.lock.json`, `run.py:712-826` (`audit --confirm-final`).
4. **Feature contract.** Two exist: `data.py:74-98` (34 engineered features incl. date sin/cos,
   totals, HasAgent/HasCompany) and `models.py:33-64` (23 features used by the experiment
   matrix, Agent numeric). The richer contract better matches the evidence (missingness of
   Agent/Company is predictive, `data-diagnosis-2026-12-10.md`).
5. **Preprocessing.** Ordinal + native categoricals for HGB; median imputation with missing
   indicators; OHE with `min_frequency` for linear/MLP; cross-fitted TargetEncoder only for
   Country/Agent/MarketSegment. Already: `models.py:126-197`.
6. **Model menu.** Primary HGB; challengers LightGBM/XGBoost/CatBoost; linear and MLP as floor;
   no deep tabular model as a serious contender at this scale. Already: `models.py:701-753`.
7. **Imbalance.** Do not resample (30% positives, IR ~2.3); class weights only as diversity.
   Already the repo default; evidence in `improvement-research-2026-12-02.md`.
8. **Calibration.** Keep the champion uncalibrated (Brier 0.1227-0.1245, ECE 0.0108); sigmoid
   only behind a Brier gate; isotonic rejected (0.8778). Already: `calibrated_*` variants exist.
9. **Repeated CV with paired statistics, then nested CV for tuned variants.** Partly:
   `run.py matrix --seeds` exists; nested CV and the Nadeau-Bengio paired test do not
   (`improvement-research-2026-12-02.md` rank 9, `methods-playbook-2026-12-10.md` P3/P6).
10. **Cost-based threshold, never 0.5.** Already: `run.py sweep` (`run.py:573-663`).
11. **Multi-metric reporting.** Already: `run.py:70-85` (ROC-AUC, PR-AUC, F1, Brier, log loss,
    accuracy, precision, recall).
12. **Grouped/time-aware evaluation as a second opinion.** Grouped exists; a temporal split
    does not, and the holdout is random-stratified, which the literature suggests is optimistic
    [P4][Y1][G1].

## Where our approach matches/differs

| aspect | literature | this repo | verdict |
|---|---|---|---|
| Outcome columns | dropped by everyone serious [P4][Y1][A1][G7] | banned in `data.py`/`models.py` | matches |
| Model family | GBDT wins | HGB champion 0.8875 dev / 0.8854 holdout; `lgbm_tuned` 0.8918 (+0.0044 paired, 10/10 folds) | matches; LightGBM is the ranking challenger |
| Imbalance handling | no SMOTE gain [J1][J2] | no resampling; balanced variants only as diversity | matches |
| Calibration | sigmoid over isotonic at this size | champion uncalibrated; isotonic 0.8778 | matches |
| Duplicates | 31,994 in combined file; most notebooks ignore them | 26,750 removed from H2; grouped option | ahead of most public work |
| Country | dropped as check-in-time leakage [P4][Y1][G1] | kept (`models.py:55`); ablation only planned (`methods-playbook-2026-12-10.md` rank 4) | **differs - open risk** |
| Validation scheme | time-block split [P4][Y1][G1][G2] | random stratified 5-fold + random holdout | **differs - our numbers are optimistic vs time splits** |
| Nested CV | rare in the field too | not implemented; tuned variants are selection-biased | differs from best practice |
| Tuned-variant reporting | best-CV max often quoted | documented as optimistic (`classification/README.md:60-63`) | honest but still un-nested |
| Agent encoding | categorical / target-encoded | numeric ordinal in `models.py`; categorical in `data.py` | inconsistent |
| Missing indicators | commonly explicit | `SimpleImputer(add_indicator=True)` numeric only | partial |
| Metrics | mostly accuracy/F1 | ROC-AUC first, PR-AUC/Brier/log loss also | ahead |

## Sources (URL + accessed date)

All accessed 2026-12-13. Data column shorthand: C = combined H1+H2, H2 = city hotel only.

| id | URL | what it supports |
|---|---|---|
| P1 | https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/ | paper full text: abstract, hotels, 31 vars, licence CC BY 4.0, variable table, mmc2.zip |
| P2 | https://doi.org/10.1016/j.dib.2018.11.126 | Data in Brief DOI / publisher copy |
| P3 | https://www.tmstudies.net/index.php/ectms/article/view/1000 | Antonio et al. 2017 precursor (four Algarve resorts, different H1-H4) |
| P4 | https://datascience.codata.org/articles/10.5334/dsj-2019-032 | deployed prototype; Country/room-type/time drops; time-block split; 84% acc / 82% prec / 88% AUC |
| K1 | https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand | Kaggle mirror; CC BY 4.0; TidyTuesday cleaning credit |
| T1 | https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-02-11/readme.md | TidyTuesday readme, data dictionary, cleaning script |
| T2 | https://github.com/rfordatascience/tidytuesday/blob/master/data/2020/2020-02-11/hotels.csv | combined hotels.csv (32 columns, 119,390 rows) |
| T3 | https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2024/2024-07-02/tt_datasets.csv | inventory: 2020 week 7 ships H1 (31 vars), H2 (31 vars), hotels (32 vars) |
| Y1 | https://pmc.ncbi.nlm.nih.gov/articles/PMC11623061/ | H2-only temporal split; drop list; RF/TNN AUCROC and AUCPR tables; four-star >200-room hotels |
| X1 | https://pbiecek.github.io/xai_stories/hotel-booking-cancellation-story-explainable-predictions-for-booking-cancellation.html | reservation_status leak (100% accuracy), country-bias split |
| A1 | https://github.com/anahitapouladi/hotel-booking-cancellation-decision-tree | 31,994 duplicates, group-aware CV, conflict counts, tree F1 table |
| A2 | https://github.com/wareeshanav2020/Wareesha_Naveed_Week1 | independently reports 31,994 duplicates (26.8%) and post-dedup 87,389 rows |
| D1 | https://dacss.github.io/DACSS_601_August2022_v2/posts/challenge6_stevenoneill.html | 119,390 x 32 with Duplicates: 31994 |
| W1 | https://github.com/realliyifei/ML-Project-Hotel-Cancellation-Prediction-Report-Latex/blob/main/egpaper_final.tex | IsCanceled fully correlated with ReservationStatus; model AUC table |
| W2 | https://github.com/jadzoghaib/Hotel_Booking_AI2 | documented three dropped leak columns; six-model AUC table |
| G1 | https://github.com/JonathanVelez-code/hotel-cancellation-analysis | time split, leak-aware drop list incl. Country; XGB/LR AUCs; deposit anomaly 99.4% |
| G2 | https://github.com/JOBdeini/prediccion-cancelaciones-hoteleras | temporal validation; threshold 0.20; AUC/PR-AUC/F1 table |
| G3 | https://github.com/ahmedelsherif-osama/hotel-booking-cancelation | CatBoost final metrics |
| G4 | https://github.com/Cxpeng1/hotel-pricing-lakehouse | LR/RF/XGB AUC table |
| G5 | https://github.com/Devined4spd/Hotel-Booking-Cancellation-Prediction-ML | LR/RF AUC table; drop rationale |
| G6 | https://github.com/McGill-MMA-EnterpriseAnalytics/hotel_cancellation_ML2 | RF tuning 0.8647 -> 0.9412 |
| G7 | https://github.com/oyrx/PHBS_MLF_2019_Project | LGBM/XGB/RF/LR test accuracy table |
| G8 | https://github.com/hamzayevtemur-lab/hotel-booking-ml | leak-column elimination note |
| J1 | https://doi.org/10.1093/jamia/ocac093 | imbalance corrections do not improve AUROC and hurt calibration |
| J2 | https://doi.org/10.1145/1102351.1102430 | boosted trees miscalibrated; Platt vs isotonic learning curves |

Repo-internal sources (not web): `data/processed/clean_report.json`, `split_manifest.json`,
`pipeline_spec.json`, `leakage_audit.json`; `classification/experiments/results/holdout_report.md`,
`leaderboard.md`, `TRACKED-SUMMARY.md`; `classification/research/data-diagnosis-2026-12-10.md`,
`methods-playbook-2026-12-10.md`, `improvement-research-2026-12-02.md`, `model-landscape.md`.

Provenance limits: cross-study metric comparisons are invalid because of different splits,
duplicate handling and leakage control; every number above is attributed to its source and none
was re-estimated. The 737-day maximum lead time comes from the combined Kaggle file's summary,
not from H2 alone. The Kaggle/TidyTuesday mirror licences were read only where the page states
them; the TidyTuesday data licence itself was not verified (UNVERIFIED). Nothing here was
scored on `data/processed/holdout.csv`.
