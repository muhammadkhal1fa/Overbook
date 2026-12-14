"""Small Tkinter front-end over the saved classification experiments.

Run from the ``classification`` directory:

    python -m src.inference.gui

The form is generated from the selected experiment's config: numeric
features get an entry, categorical features get a combobox populated from the
development set. The prediction uses the same preparation code as the CLI.
"""

from __future__ import annotations

import argparse
import random
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import pandas as pd
import yaml

from src.data.split import REPO_ROOT
from src.inference.predict import EXPERIMENTS, CancellationPredictor

COLOR_POSITIVE = "#b3261e"
COLOR_NEGATIVE = "#1b5e20"


def available_experiments() -> list[str]:
    found: list[str] = []
    for folder in sorted(EXPERIMENTS.glob("exp-*")):
        config_path = folder / "config.yaml"
        if not config_path.exists():
            continue
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        artifacts = (REPO_ROOT / config["paths"]["artifacts_dir"]).resolve()
        if (artifacts / "model.joblib").exists():
            found.append(folder.name)
    return found


class PredictorApp:
    def __init__(self, root: tk.Tk, initial: str | None = None) -> None:
        self.root = root
        self.root.title("Hotel cancellation predictor")
        self.root.geometry("620x720")

        self.predictor: CancellationPredictor | None = None
        self.variables: dict[str, tk.Variable] = {}
        self.experiments = available_experiments()
        if not self.experiments:
            messagebox.showerror(
                "No experiments",
                "No experiment with a saved model.joblib was found. "
                "Run an experiment first.",
            )
            root.destroy()
            return

        header = ttk.Frame(root, padding=12)
        header.pack(fill="x")
        ttk.Label(header, text="Experiment").grid(row=0, column=0, sticky="w")
        self.experiment_var = tk.StringVar(
            value=initial if initial in self.experiments else self.experiments[-1]
        )
        selector = ttk.Combobox(
            header,
            textvariable=self.experiment_var,
            values=self.experiments,
            state="readonly",
            width=42,
        )
        selector.grid(row=1, column=0, sticky="we", pady=(2, 0))
        selector.bind("<<ComboboxSelected>>", lambda _event: self.load())
        header.columnconfigure(0, weight=1)

        self.form = ttk.Frame(root, padding=(12, 0))
        self.form.pack(fill="both", expand=True)

        actions = ttk.Frame(root, padding=12)
        actions.pack(fill="x")
        ttk.Button(
            actions, text="Random development row", command=self.fill_random
        ).pack(side="left")
        ttk.Button(actions, text="Predict", command=self.predict).pack(
            side="right"
        )

        self.result_var = tk.StringVar(value="Load an experiment to begin.")
        self.result_label = ttk.Label(
            root,
            textvariable=self.result_var,
            padding=12,
            anchor="w",
            justify="left",
            wraplength=580,
        )
        self.result_label.pack(fill="x")

        self.load()

    # -- model lifecycle -------------------------------------------------
    def load(self) -> None:
        name = self.experiment_var.get()
        try:
            self.predictor = CancellationPredictor(name)
        except Exception as error:  # pragma: no cover - UI feedback
            messagebox.showerror("Could not load experiment", str(error))
            return
        self.build_form()
        self.result_var.set(
            f"{name}: threshold {self.predictor.threshold:.4f}. "
            "Fill the form or draw a random development row."
        )

    def build_form(self) -> None:
        for child in self.form.winfo_children():
            child.destroy()
        self.variables = {}
        assert self.predictor is not None
        development = self.predictor.development
        config = self.predictor.config

        rows: list[tuple[str, str]] = []
        for column in config["features"]["numeric"]:
            rows.append((column, "numeric"))
        for column in config["features"]["categorical"]:
            rows.append((column, "categorical"))

        for index, (column, kind) in enumerate(rows):
            ttk.Label(self.form, text=column).grid(
                row=index, column=0, sticky="w", pady=2
            )
            if kind == "numeric":
                default = float(pd.to_numeric(development[column]).median())
                variable: tk.Variable = tk.StringVar(value=f"{default:g}")
                widget = ttk.Entry(self.form, textvariable=variable)
            else:
                values = sorted(
                    development[column].astype("string").fillna("Unknown").unique()
                )
                variable = tk.StringVar(value=values[0])
                widget = ttk.Combobox(
                    self.form,
                    textvariable=variable,
                    values=values,
                    state="readonly",
                )
            widget.grid(row=index, column=1, sticky="we", pady=2)
            self.variables[column] = variable
        self.form.columnconfigure(1, weight=1)

    # -- actions ---------------------------------------------------------
    def fill_random(self) -> None:
        assert self.predictor is not None
        development = self.predictor.development
        row = development.sample(1, random_state=random.randrange(10**6)).iloc[0]
        for column, variable in self.variables.items():
            variable.set(str(row[column]))
        self.result_var.set("Loaded a random development row. Press Predict.")

    def predict(self) -> None:
        assert self.predictor is not None
        values: dict[str, Any] = {}
        try:
            for column, variable in self.variables.items():
                raw = variable.get()
                if column in self.predictor.config["features"]["numeric"]:
                    values[column] = float(raw)
                else:
                    values[column] = raw
        except ValueError:
            messagebox.showwarning("Invalid value", "Numeric fields need numbers.")
            return

        frame = pd.DataFrame([values])
        try:
            score = self.predictor.predict_frame(frame).iloc[0]
        except Exception as error:  # pragma: no cover - UI feedback
            messagebox.showerror("Prediction failed", str(error))
            return

        cancelled = int(score["label"]) == 1
        label = "will cancel" if cancelled else "will not cancel"
        self.result_var.set(
            f"Probability of cancellation: {score['probability']:.3f}\n"
            f"Prediction at threshold {self.predictor.threshold:.4f}: "
            f"booking {label}."
        )
        self.result_label.configure(
            foreground=COLOR_POSITIVE if cancelled else COLOR_NEGATIVE
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tkinter prediction demo.")
    parser.add_argument("--experiment", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = tk.Tk()
    PredictorApp(root, initial=args.experiment)
    root.mainloop()


if __name__ == "__main__":
    main()
