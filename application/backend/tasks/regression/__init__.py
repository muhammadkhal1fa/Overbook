"""Regression (ADR, € per night): explanations and the regression-only pages (comparison, tuning, what-if)."""
from . import explain
from .routes import router  # noqa: F401


def explain_booking(task, model_id, X, tree=0):
    return explain.explain(task, model_id, X, tree)
