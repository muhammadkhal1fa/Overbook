from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src.schema import SOURCE_COLUMNS

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def synthetic_raw(n_rows: int = 90, duplicate_rows: int = 20) -> pd.DataFrame:
    rows = []
    for i in range(n_rows):
        rows.append(
            {
                "IsCanceled": str(i % 2),
                "LeadTime": str((i * 7) % 300),
                "ArrivalDateYear": "2015",
                "ArrivalDateMonth": f" {MONTHS[i % 12]} " if i % 3 == 0 else MONTHS[i % 12],
                "ArrivalDateWeekNumber": str(1 + i % 52),
                "ArrivalDateDayOfMonth": str(1 + i % 28),
                "StaysInWeekendNights": str(i % 4),
                "StaysInWeekNights": str(1 + i % 6),
                "Adults": str(1 + i % 3),
                "Children": "NA" if i % 10 == 0 else str(i % 3),
                "Babies": str(i % 2),
                "Meal": "BB       " if i % 4 == 0 else ["BB", "HB", "SC", "FB"][i % 4],
                "Country": ["PRT", "GBR", "FRA", "ESP", "NULL"][i % 5],
                "MarketSegment": ["Online TA", "Offline TA/TO", "Groups", "Direct", "Online TA"][i % 5],
                "DistributionChannel": ["TA/TO", "Direct", "Corporate"][i % 3],
                "IsRepeatedGuest": str(int(i % 5 == 0)),
                "PreviousCancellations": str(i % 3),
                "PreviousBookingsNotCanceled": str(i % 4),
                "ReservedRoomType": ["A", "B", "C", "D"][i % 4],
                "AssignedRoomType": ["A", "B", "C"][i % 3],
                "BookingChanges": str(i % 5),
                "DepositType": ["No Deposit", "Non Refund", "No Deposit"][i % 3],
                "Agent": ["9", "NULL", "240", "9.0"][i % 4],
                "Company": "NULL" if i % 20 else "179",
                "DaysInWaitingList": str(i % 7),
                "CustomerType": ["Transient", "Contract", "Transient-Party", "Group"][i % 4],
                "ADR": f"{50 + i % 100}.5",
                "RequiredCarParkingSpaces": str(i % 2),
                "TotalOfSpecialRequests": str(i % 3),
                "ReservationStatus": "Canceled" if i % 2 else "Check-Out",
                "ReservationStatusDate": f"2015-{1 + i % 12:02d}-15",
            }
        )
    frame = pd.DataFrame(rows)
    if duplicate_rows:
        frame = pd.concat([frame, frame.head(duplicate_rows)], ignore_index=True)
    return frame[SOURCE_COLUMNS]


@pytest.fixture
def raw_h2(tmp_path) -> Path:
    path = tmp_path / "H2.csv"
    synthetic_raw().to_csv(path, index=False)
    return path


@pytest.fixture
def prepared(tmp_path, raw_h2) -> Path:
    from classification.src import data

    out = tmp_path / "processed"
    data.main(["prepare", "--input", str(raw_h2), "--outdir", str(out), "--target", "IsCanceled"])
    return out
