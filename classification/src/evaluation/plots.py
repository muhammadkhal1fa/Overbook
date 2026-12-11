from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def save_diagnostic_plots(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float,
    output_dir: Path,
    prefix: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_array = np.asarray(y_true, dtype=int)
    y_prob_array = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_array >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_true_array, y_prob_array)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr, label="ROC curve")
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curve")
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_roc_curve.png", dpi=150)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_true_array, y_prob_array)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision, label="PR curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve")
    axis.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_pr_curve.png", dpi=150)
    plt.close(fig)

    matrix = confusion_matrix(y_true_array, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not canceled", "Canceled"],
    )
    display.plot(cmap="Blues", values_format="d")
    display.ax_.set_title("Confusion matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(
        output_dir / f"{prefix}_confusion_matrix.png", dpi=150
    )
    plt.close(display.figure_)

    prob_true, prob_pred = calibration_curve(
        y_true_array,
        y_prob_array,
        n_bins=10,
        strategy="quantile",
    )
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(prob_pred, prob_true, marker="o", label="Model")
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Perfect")
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed positive rate")
    axis.set_title("Calibration curve")
    axis.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_calibration_curve.png", dpi=150)
    plt.close(fig)
