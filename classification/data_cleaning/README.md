> Historical: the classification pipeline is consolidated into `classification/{data,models,run,report,serve}.py` - see `classification/README.md`.

# Khalifa ML â€” classification data pipeline (Deliverable 1)

Scope: data reading + cleaning pipeline. Model research and the experiment harness are a separate pass.

## Data source (pointer, never copied into this repo)

- **Booking-level dataset:** `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv` â€” 79,330 rows, 32 columns, target `IsCanceled`.
- Hotel app and Django models: `F:/Notes/Knowledge_Library/hotel-ml-classification/`
- CSE382 course pack: `F:/Notes/Projects/LEARN/semester-three/work/CSE382/`

## Dataset facts

- Columns include `IsCanceled`, `LeadTime`, arrival dates, stay nights, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `AssignedRoomType`, `BookingChanges`, `DepositType`, `CustomerType`, `ADR`, `TotalOfSpecialRequests`, `ReservationStatus`, `ReservationStatusDate`.
- The earlier "no labeled dataset" conclusion was wrong: the CSV is gitignored in a different local repo, not under the hotel app folder.
- `ReservationStatus`, `ReservationStatusDate` and `AssignedRoomType` are leakage fields and must be dropped as features.

## Leakage firewall

Prediction point: the instant the guest clicks **Book Now**. `leakage_audit.py` drops direct outcomes (`ReservationStatus`, `ReservationStatusDate`, `IsCanceled` as a feature), post-booking operational fields (`AssignedRoomType`, modification counters, reminder flags), PII and row identifiers, each with a reason.

## Run

From the repo root (`F:/Notes/Projects/GENERAL/Overbook`):

```sh
python classification/data_cleaning/run_cleaning.py --input "F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv" --outdir data/processed
```

Or on Windows: `powershell -File classification/data_cleaning/run_local.ps1`.

Individual stages:

```sh
python classification/data_cleaning/inspect_data.py --input <csv> --output data/processed/profile.json
python classification/data_cleaning/leakage_audit.py --input <csv> --output data/processed/leakage_audit.json --clean-output data/processed/leakage_filtered.csv
python classification/data_cleaning/clean_data.py --input data/processed/leakage_filtered.csv --output data/processed/clean.csv --report data/processed/clean_report.json
python classification/data_cleaning/split_data.py --input data/processed/clean.csv --train-output data/processed/train.csv --holdout-output data/processed/holdout.csv --lock-output data/processed/holdout.lock.json
python classification/data_cleaning/make_pipeline.py --input data/processed/train.csv --output data/processed/pipeline_spec.json
```

Every script supports `--help`; all derived files land in gitignored `data/processed/`. The holdout stays untouched until a final audit.

## Environment

Python 3.10.11; pandas 2.3.3, scikit-learn 1.7.2. Holdout lock = SHA-256 record plus read-only file attribute.

