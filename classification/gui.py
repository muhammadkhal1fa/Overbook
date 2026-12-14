"""Self-contained Tkinter single-booking cancellation predictor GUI.

Loads any saved ``classification/artifacts/<variant>.joblib`` produced by
``serve.py train`` without requiring training CSVs at inference time. Works
uniformly across LogReg, RandomForest, LightGBM, CatBoost, XGBoost, and MLP.

    python classification/gui.py
    python classification/gui.py --artifact classification/artifacts/lgbm_tuned.joblib
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification import serve
from classification.schema import (
    MONTHS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
)

COLOR_POSITIVE = "#b3261e"
COLOR_NEGATIVE = "#1b5e20"

DEFAULT_NUMERIC_VALUES: dict[str, str] = {
    "LeadTime": "45",
    "ArrivalDateYear": "2017",
    "ArrivalDateDayOfMonth": "15",
    "StaysInWeekendNights": "1",
    "StaysInWeekNights": "2",
    "Adults": "2",
    "Children": "0",
    "Babies": "0",
    "IsRepeatedGuest": "0",
    "PreviousCancellations": "0",
    "PreviousBookingsNotCanceled": "0",
    "ADR": "100",
    "RequiredCarParkingSpaces": "0",
    "TotalOfSpecialRequests": "0",
    "IsCompany": "0",
}

DEFAULT_CATEGORICAL_CHOICES: dict[str, list[str]] = {
    "ArrivalDateMonth": list(MONTHS),
    "Meal": ["BB", "HB", "SC", "FB"],
    "Country": ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA", "USA", "Missing"],
    "MarketSegment": ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"],
    "DistributionChannel": ["TA/TO", "Direct", "Corporate", "GDS"],
    "ReservedRoomType": ["A", "B", "C", "D", "E", "F", "G"],
    "DepositType": ["No Deposit", "Non Refund", "Refundable"],
    "Agent": ["9", "14", "7", "1", "8", "240", "Missing"],
    "CustomerType": ["Transient", "Transient-Party", "Contract", "Group"],
}


def available_artifacts(artifact_dir: Path = serve.DEFAULT_ARTIFACT_DIR) -> list[Path]:
    if not artifact_dir.exists():
        return []
    return sorted(artifact_dir.glob("*.joblib"))


def build_booking_payload(raw_values: dict[str, str]) -> dict[str, Any]:
    """Validate and coerce raw string form values into the 24-field booking dict."""
    payload: dict[str, Any] = {}
    for column in RAW_NUMERIC_PREBOOKING:
        text = str(raw_values.get(column, "")).strip()
        if text == "":
            payload[column] = None
        else:
            payload[column] = float(text)
    for column in RAW_CATEGORICAL_PREBOOKING:
        text = str(raw_values.get(column, "")).strip()
        payload[column] = None if text in ("", "Missing") else text
    return payload


def launch_gui(artifact_path: Path | None = None, sample_csv: Path | None = None) -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    artifacts = available_artifacts()
    if artifact_path is not None:
        artifact_path = Path(artifact_path)
        if artifact_path not in artifacts and artifact_path.exists():
            artifacts = [artifact_path] + artifacts
    if not artifacts:
        raise FileNotFoundError(
            f"No .joblib artifacts found in {serve.DEFAULT_ARTIFACT_DIR}. "
            "Run `python classification/serve.py train --data data/processed/train.csv` first."
        )

    sample_frame: pd.DataFrame | None = None
    candidate_csv = sample_csv or (ROOT / "data" / "processed" / "train.csv")
    if candidate_csv.exists():
        try:
            sample_frame = pd.read_csv(candidate_csv)
        except Exception:
            sample_frame = None

    root = tk.Tk()
    root.title("Overbook — City Hotel (H2) Cancellation Predictor")
    root.geometry("660x780")

    state: dict[str, Any] = {"artifact": None}
    variables: dict[str, tk.StringVar] = {}

    header = ttk.Frame(root, padding=12)
    header.pack(fill="x")
    ttk.Label(header, text="Model artifact (.joblib)").grid(row=0, column=0, sticky="w")
    artifact_var = tk.StringVar(value=str(artifact_path if artifact_path else artifacts[0]))
    selector = ttk.Combobox(
        header,
        textvariable=artifact_var,
        values=[str(p) for p in artifacts],
        state="readonly",
        width=60,
    )
    selector.grid(row=1, column=0, sticky="we", pady=(2, 0))
    header.columnconfigure(0, weight=1)

    form = ttk.Frame(root, padding=(12, 0))
    form.pack(fill="both", expand=True)

    for idx, column in enumerate(RAW_NUMERIC_PREBOOKING):
        ttk.Label(form, text=column).grid(row=idx, column=0, sticky="w", pady=1)
        var = tk.StringVar(value=DEFAULT_NUMERIC_VALUES.get(column, "0"))
        ttk.Entry(form, textvariable=var, width=28).grid(row=idx, column=1, sticky="we", pady=1)
        variables[column] = var

    offset = len(RAW_NUMERIC_PREBOOKING)
    for idx, column in enumerate(RAW_CATEGORICAL_PREBOOKING):
        ttk.Label(form, text=column).grid(row=offset + idx, column=0, sticky="w", pady=1)
        choices = DEFAULT_CATEGORICAL_CHOICES.get(column, ["Missing"])
        var = tk.StringVar(value=choices[0])
        ttk.Combobox(form, textvariable=var, values=choices, width=26).grid(row=offset + idx, column=1, sticky="we", pady=1)
        variables[column] = var
    form.columnconfigure(1, weight=1)

    result_var = tk.StringVar(value="Select an artifact and press Predict.")
    result_label = ttk.Label(root, textvariable=result_var, padding=12, anchor="w", justify="left", wraplength=620)

    def load_selected(_event=None) -> None:
        try:
            art = serve.load_artifact(Path(artifact_var.get()))
            state["artifact"] = art
            result_var.set(
                f"Loaded {art.get('model_name')} ({art.get('algorithm')}) | "
                f"threshold={float(art.get('threshold', 0.5)):.4f} | 24 pre-booking fields"
            )
            result_label.configure(foreground="black")
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))

    def fill_random() -> None:
        if sample_frame is None or len(sample_frame) == 0:
            messagebox.showinfo("No sample CSV", "data/processed/train.csv not found; enter values manually.")
            return
        row = sample_frame.sample(1, random_state=random.randrange(10**6)).iloc[0]
        for column, var in variables.items():
            if column in row.index:
                val = row[column]
                var.set("Missing" if pd.isna(val) else str(val))
        result_var.set("Filled a random development booking. Press Predict.")
        result_label.configure(foreground="black")

    def run_predict() -> None:
        art = state.get("artifact")
        if art is None:
            load_selected()
            art = state.get("artifact")
            if art is None:
                return
        try:
            payload = build_booking_payload({k: v.get() for k, v in variables.items()})
            pred = serve.predict_cancel(art, payload)[0]
        except Exception as exc:
            messagebox.showerror("Prediction failed", str(exc))
            return
        canceled = pred["is_canceled_pred"] == 1
        verdict = "WILL CANCEL" if canceled else "WILL NOT CANCEL"
        result_var.set(
            f"Cancel probability: {pred['cancel_probability']:.4f}\n"
            f"Decision @ threshold {pred['threshold']:.4f}: {verdict} (model={pred['model_name']})"
        )
        result_label.configure(foreground=COLOR_POSITIVE if canceled else COLOR_NEGATIVE)

    actions = ttk.Frame(root, padding=12)
    actions.pack(fill="x")
    ttk.Button(actions, text="Random dev row", command=fill_random).pack(side="left")
    ttk.Button(actions, text="Predict", command=run_predict).pack(side="right")
    result_label.pack(fill="x")

    selector.bind("<<ComboboxSelected>>", load_selected)
    load_selected()
    root.mainloop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gui.py", description="Tkinter single-booking predictor over serve.py artifacts.")
    parser.add_argument("--artifact", default=None, help="Path to a saved .joblib classifier artifact.")
    parser.add_argument("--sample-csv", default=None, help="Optional prepared CSV for the Random dev row button.")
    args = parser.parse_args(argv)
    launch_gui(
        artifact_path=Path(args.artifact) if args.artifact else None,
        sample_csv=Path(args.sample_csv) if args.sample_csv else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
