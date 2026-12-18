"""Classification (cancellation probability): single-booking explanations for all four model families."""
from . import explain


def explain_booking(task, model_id, X, tree=0):
    return explain.explain(task, model_id, X, tree)
