from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from classification.src import data
from classification.src.schema import (
    BANNED,
    PREBOOKING_COLUMNS,
    TARGET,
    coarse_group_key,
    fine_group_key,
)

ROOT = Path(__file__).resolve().parents[2]


def test_banned_columns_exact():
    assert BANNED == {
        "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
        "BookingChanges", "DaysInWaitingList", "ArrivalDateWeekNumber",
        "Company", "IsCanceled", "SourceRowNumber",
        "RequiredCarParkingSpaces", "DepositType", "TotalOfSpecialRequests",
        "Country", "PreviousCancellations", "IsRepeatedGuest",
        "PreviousBookingsNotCanceled",
    }


def test_normalise_strips_maps_na_and_derives_iscompany(raw_h2):
    raw = data.load_raw(raw_h2)
    frame = data.normalise(raw)
    assert " NA " not in frame["Children"].astype(str).unique()
    assert frame["Children"].isna().any()
    meals = set(frame["Meal"].dropna().astype(str))
    assert all(meal == meal.strip() for meal in meals)
    assert "NULL" not in set(frame["Agent"].dropna().astype(str))
    assert set(frame["IsCompany"].unique()) <= {0, 1}
    present = frame["Company"].notna()
    assert (frame.loc[present, "IsCompany"] == 1).all()
    assert (frame.loc[~present, "IsCompany"] == 0).all()


def test_keeps_all_valid_rows_and_drops_only_glitches(tmp_path):
    from classification.tests.conftest import synthetic_raw

    raw_df = synthetic_raw(n_rows=90, duplicate_rows=20)
    # Inject 3 impossible PMS glitches + 2 valid edge cases (ADR=0, kids-only room)
    glitch_zero_guests = raw_df.iloc[0].copy()
    glitch_zero_guests["Adults"] = "0"
    glitch_zero_guests["Children"] = "0"
    glitch_zero_guests["Babies"] = "0"

    glitch_babies = raw_df.iloc[1].copy()
    glitch_babies["Babies"] = "9"

    glitch_adr = raw_df.iloc[2].copy()
    glitch_adr["ADR"] = "5400"

    valid_zero_adr = raw_df.iloc[3].copy()
    valid_zero_adr["ADR"] = "0"

    valid_kids_room = raw_df.iloc[4].copy()
    valid_kids_room["Adults"] = "0"
    valid_kids_room["Children"] = "2"
    valid_kids_room["Babies"] = "0"

    augmented = pd.concat(
        [raw_df, pd.DataFrame([glitch_zero_guests, glitch_babies, glitch_adr, valid_zero_adr, valid_kids_room])],
        ignore_index=True,
    )
    raw_path = tmp_path / "H2_aug.csv"
    out = tmp_path / "processed_aug"
    augmented.to_csv(raw_path, index=False)
    data.main(["prepare", "--input", str(raw_path), "--outdir", str(out), "--target", "IsCanceled"])

    report = json.loads((out / "clean_report.json").read_text(encoding="utf-8"))
    clean = pd.read_csv(out / "clean.csv")
    assert list(clean.columns) == PREBOOKING_COLUMNS + [TARGET]
    assert "exact_duplicate_rows" not in report
    gf = report["glitch_filter"]
    assert gf["zero_guests_dropped"] == 1
    assert gf["anomalous_babies_dropped"] == 1
    assert gf["extreme_adr_dropped"] == 1
    assert gf["total_glitches_dropped"] == 3
    assert len(clean) == report["rows"] == len(augmented) - 3
    # Valid edge cases preserved
    assert (clean["ADR"] == 0).any()
    assert ((clean["Adults"] == 0) & (clean["Children"] > 0)).any()


def test_train_holdout_columns_and_no_leakage(prepared):
    for name in ("train.csv", "holdout.csv"):
        frame = pd.read_csv(prepared / name)
        assert list(frame.columns) == PREBOOKING_COLUMNS + [TARGET]
        assert not (set(frame.columns) & (BANNED - {TARGET}))

    train = pd.read_csv(prepared / "train.csv")
    assert "ArrivalDateYear" in train.columns
    assert not (set(PREBOOKING_COLUMNS) & BANNED)

    spec = json.loads((prepared / "pipeline_spec.json").read_text(encoding="utf-8"))
    assert set(spec["banned_absent"]) == BANNED - {TARGET}
    assert set(spec["source_columns"]) == set(PREBOOKING_COLUMNS)
    assert len(spec["source_columns"]) == 17


def test_grouped_split_has_no_group_overlap(prepared):
    train = pd.read_csv(prepared / "train.csv")
    holdout = pd.read_csv(prepared / "holdout.csv")
    assert not (set(coarse_group_key(train).tolist()) & set(coarse_group_key(holdout).tolist()))
    assert not (set(fine_group_key(train).tolist()) & set(fine_group_key(holdout).tolist()))

    lock = json.loads((prepared / "holdout.lock.json").read_text(encoding="utf-8"))
    assert lock["status"] == "LOCKED"
    assert lock["rows_train"] == len(train)
    assert lock["rows_holdout"] == len(holdout)
    assert "singletons_holdout" in lock
    assert "coarse_groups_holdout" in lock


def test_fine_groups_nested_in_coarse_groups(prepared):
    train = pd.read_csv(prepared / "train.csv")
    mapping = pd.DataFrame({"fine": fine_group_key(train), "coarse": coarse_group_key(train)})
    per_fine = mapping.groupby("fine")["coarse"].nunique()
    assert (per_fine == 1).all()


def test_apply_leakage_drops_banned_columns(raw_h2):
    frame = data.normalise(data.load_raw(raw_h2))
    clean, report = data.apply_leakage(frame)
    assert set(report["dropped"]) == BANNED - {TARGET, "SourceRowNumber"}
    assert not (set(clean.columns) & (BANNED - {TARGET}))
    assert TARGET in clean.columns


def test_no_h1_references_in_code():
    needle_a = "H" + "1"
    needle_b = "Resort" + " Hotel"
    files = [
        path
        for path in (ROOT / "classification").rglob("*.py")
        if "tests" not in path.parts
    ]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert needle_a not in text, f"{path} references {needle_a}"
        assert needle_b not in text, f"{path} references {needle_b}"
