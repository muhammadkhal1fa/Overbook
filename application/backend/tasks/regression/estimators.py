"""Custom estimators that are stored inside saved pipelines.

A saved (pickled) model can only be loaded when Python can import every class inside it, from the same module path it
was saved with. The experiment scripts live in folders whose names contain spaces and that are not packages, so the
class is kept here, in one fixed importable place, and the export swaps it into the frozen pipeline before fitting.
"""
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge


class PerBookingRidge(RegressorMixin, BaseEstimator):
    """Ridge whose penalty grows with the training data: α = per_booking × number of training rows (report §16.5).

    Identical to PerBookingRidge in "regression/linear_regression/linear_regression_tuned.py" (repository root); the export checks that the saved
    model reproduces that script's test predictions exactly.
    """

    def __init__(self, per_booking=0.01):
        self.per_booking = per_booking

    def fit(self, X, y):
        self.alpha_ = self.per_booking * len(y)
        self.ridge_ = Ridge(alpha=self.alpha_).fit(X, y)
        self.coef_, self.intercept_ = self.ridge_.coef_, self.ridge_.intercept_
        return self

    def predict(self, X):
        return self.ridge_.predict(X)
