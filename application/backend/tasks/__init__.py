"""One package per task (regression, classification, clustering).

A task package can define:
  router                                    extra API routes for that task (comparison, tuning, what-if, ...)
  explain_booking(task, model_id, X, tree)  the explanation shown next to a live prediction
Both are optional: a task with only saved models in application/models/<task>/ already gets its model cards,
file predictions and the live form.
"""
from importlib import import_module

TASKS = ("regression", "classification", "clustering")


def load(task):
    try:
        return import_module(f"{__name__}.{task}")
    except ModuleNotFoundError as e:
        if e.name == f"{__name__}.{task}":
            return None
        raise
