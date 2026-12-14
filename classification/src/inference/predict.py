"""Load a saved experiment and score new bookings.

The runner persists two things per experiment: the fitted model
(``model.joblib``) and the full config (``config.yaml``). That is enough to
rebuild the exact inference path, including the category vocabulary the
tree models were trained on.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data.split import REPO_ROOT
from src.preprocessing.build import feature_columns, validate_config
from src.preprocessing.normalize import normalize_categoricals

EXPERIMENTS = REPO_ROOT / "classification" / "experiments"
ARTIFACTS = REPO_ROOT / "classification" / "artifacts" / "experiments"


@dataclass
class InferenceResult:
    row_index: Any
    probability: float
    label: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_index": self.row_index,
            "probability": self.probability,
            "label": self.label,
        }


def _categorical_vocabulary(
    development: pd.DataFrame, config: dict[str, Any]
) -> dict[str, list[str]]:
    """Reproduce the category order training used for native categoricals.

    ``prepare_native_categorical_xy`` learns ``sorted(set(values))`` on the
    development frame, so rebuilding the same set here is deterministic and
    keeps LightGBM/XGBoost category codes aligned with the fitted model.
    """
    fill_value = str(config["preprocessing"]["categorical_fill_value"])
    categorical = list(config["features"]["categorical"])
    cleaned = normalize_categoricals(
        development[categorical], categorical
    )
    vocabulary: dict[str, list[str]] = {}
    for column in categorical:
        series = cleaned[column].astype("string").fillna(fill_value)
        vocabulary[column] = sorted(set(series.tolist()) | {fill_value})
    return vocabulary


class CancellationPredictor:
    """Score raw booking rows with a saved experiment."""

    def __init__(
        self,
        experiment: str,
        *,
        experiment_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        development: pd.DataFrame | None = None,
    ) -> None:
        self.experiment = experiment
        self.experiment_dir = (
            Path(experiment_dir) if experiment_dir else EXPERIMENTS / experiment
        )
        config_path = self.experiment_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing experiment config: {config_path}")
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        validate_config(self.config)

        self.model_name = self.config["model"]["name"]
        if artifacts_dir is None:
            configured = self.config.get("paths", {}).get("artifacts_dir")
            artifacts_dir = (
                (REPO_ROOT / configured).resolve()
                if configured
                else ARTIFACTS / experiment
            )
        self.artifacts_dir = Path(artifacts_dir)
        model_path = self.artifacts_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing fitted model: {model_path}")
        self.model = joblib.load(model_path)

        self.threshold = self._load_threshold()
        self._development = development
        self._vocabulary: dict[str, list[str]] | None = None

    def _load_threshold(self) -> float:
        metrics_path = self.experiment_dir / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if "threshold" in metrics:
                return float(metrics["threshold"])
        return float(self.config["evaluation"]["fixed_threshold"])

    @property
    def development(self) -> pd.DataFrame:
        if self._development is not None:
            return self._development
        path = (
            REPO_ROOT / self.config["data"]["development_path"]
        ).resolve()
        self._development = pd.read_csv(path, low_memory=False)
        return self._development

    @property
    def vocabulary(self) -> dict[str, list[str]]:
        if self._vocabulary is None:
            self._vocabulary = _categorical_vocabulary(
                self.development, self.config
            )
        return self._vocabulary

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Select, clean and type the 26 features the model expects."""
        features = feature_columns(self.config)
        missing = sorted(set(features) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        X = frame[features].copy()
        categorical = list(self.config["features"]["categorical"])
        X = normalize_categoricals(X, categorical)
        fill_value = str(self.config["preprocessing"]["categorical_fill_value"])

        if self.model_name == "logistic_regression":
            # The pipeline owns imputing, scaling and one-hot encoding.
            return X

        if self.model_name == "catboost":
            for column in categorical:
                X[column] = (
                    X[column].astype("string").fillna(fill_value).astype(str)
                )
            return X

        # LightGBM / XGBoost: native categorical dtype with the training
        # vocabulary, so integer category codes match the fitted model.
        vocabulary = self.vocabulary
        for column in categorical:
            series = X[column].astype("string").fillna(fill_value)
            allowed = vocabulary[column]
            series = series.where(series.isin(allowed), fill_value)
            X[column] = pd.Categorical(series, categories=allowed)
        return X

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        X = self.prepare(frame)
        return self.model.predict_proba(X)[:, 1]

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> list[InferenceResult]:
        cutoff = self.threshold if threshold is None else float(threshold)
        probabilities = self.predict_proba(frame)
        if "row_index" in frame.columns:
            keys = frame["row_index"].tolist()
        else:
            keys = list(range(len(frame)))
        return [
            InferenceResult(
                row_index=key,
                probability=float(probability),
                label=int(probability >= cutoff),
            )
            for key, probability in zip(keys, probabilities, strict=True)
        ]

    def predict_frame(
        self,
        frame: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        results = self.predict(frame, threshold=threshold)
        return pd.DataFrame([result.to_dict() for result in results])


def load_input(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = [payload]
        return pd.DataFrame(payload)
    return pd.read_csv(path, low_memory=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score bookings with a saved classification experiment."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="experiment slug, e.g. exp-0013_catboost_tuned",
    )
    parser.add_argument("--input", required=True, help="CSV or JSON rows")
    parser.add_argument("--output", default=None, help="destination CSV")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override the F1-optimal threshold stored in metrics.json",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="score the first N rows"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frame = load_input(Path(args.input))
    if args.limit is not None:
        frame = frame.head(args.limit)
    predictor = CancellationPredictor(args.experiment)
    scores = predictor.predict_frame(frame, threshold=args.threshold)
    output = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "classification" / "artifacts" / "predictions.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, index=False)
    positives = int(scores["label"].sum())
    print(
        f"scored {len(scores)} rows with {args.experiment} "
        f"(threshold {predictor.threshold:.4f}); {positives} predicted "
        f"cancellations ({100 * positives / max(len(scores), 1):.1f}%)"
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
