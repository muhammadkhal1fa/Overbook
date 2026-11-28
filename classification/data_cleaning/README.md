# Khalifa ML — classification data pipeline (Deliverable 1)

Scope for this pass: data reading and the cleaning pipeline only. Model research and the nine-step workflow are not part of this pass.

## Sources (pointers, never copied into this repo)

- Hotel app and Django models: `F:/Notes/Knowledge_Library/hotel-ml-classification/`
- CSE382 course pack: `F:/Notes/Projects/LEARN/semester-three/work/CSE382/`

## What is actually available

- `seed/branches.csv` — dimension table of hotel branches: `id, name, address, zipcode, phone_number, email, website, rating, branch_slug, branch_img`.
- `seed/rooms.csv` — dimension table of rooms: `id, room_number, room_img, room_type, price_per_night, is_available, branch_id`.
- `Booking` records live in the app's PostgreSQL database (`bookings/models.py`); they are not exported to any local CSV or parquet. `seed/SeedData.py` writes 50 Faker bookings to the database only.
- The intended label is `is_cancelled` (binary), defined in `ml_classification/config/feature_schema.json` as derived from `is_deleted` plus cancellation signals. It is not present as a column in any local file.
- `APIs/models.py` is empty and `ml_classification/` is scaffolding (tasks T01–T10 marked pending).

## Leakage firewall

Prediction point: the instant the guest clicks **Book Now**. `leakage_audit.py` drops direct outcomes (`ReservationStatus`, `ReservationStatusDate`, the `is_cancelled` label itself as a feature, `is_deleted`, `cancellation_date`), post-booking operational fields (`AssignedRoomType`, `last_modified`, `check_in_reminder_sent`, modification counters, `is_available`), PII and row identifiers, each with a reason.

## Run

```sh
python scripts/inspect_data.py --input <csv> --output data/processed/profile.json
python scripts/leakage_audit.py --input <csv> --output data/processed/leakage_audit.json --clean-output data/processed/leakage_filtered.csv
python scripts/clean_data.py --input data/processed/leakage_filtered.csv --output data/processed/clean.csv --report data/processed/clean_report.json
python scripts/split_data.py --input data/processed/clean.csv --train-output data/processed/train.csv --holdout-output data/processed/holdout.csv --lock-output data/processed/holdout.lock.json
python scripts/make_pipeline.py --input data/processed/train.csv --output data/processed/pipeline_spec.json
python scripts/run_cleaning.py --input <csv> --outdir data/processed
```

Every script supports `--help`; all derived files land in gitignored `data/processed/`.

## Known blocker

No booking-level dataset with a cancellation label exists locally. Running `run_cleaning.py` against the two dimension CSVs still produces every output and records `split_data:skipped` plus the blocker in `run_manifest.json`. To train, export the Django `Booking` table with a derived `is_cancelled` column to CSV/parquet and pass it as `--input`.

## Environment

Python 3.10.11; pandas 2.3.3, scikit-learn 1.7.2. The holdout lock is a SHA-256 record plus a read-only file attribute; the holdout must not be read until a final audit.
