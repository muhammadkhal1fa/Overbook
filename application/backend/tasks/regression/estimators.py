"""Custom estimators that are stored inside saved pipelines.

A saved (pickled) model can only be loaded when Python can import every class inside it, from the same module path it
was saved with. The experiment scripts live in folders whose names contain spaces and that are not packages, so the
class is kept here, in one fixed importable place, and the export swaps it into the frozen pipeline before fitting.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.utils.validation import _check_feature_names_in, check_is_fitted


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


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Encode categorical columns by their training-set relative frequency; unseen categories -> unknown_value.

    Identical to FrequencyEncoder in "regression/decision trees & xgboosting/preprocessing/adr_preprocessing.py"
    (used by the Decision Tree and XGBoost pipelines); regression/export_dt_xgb.py swaps this copy in before fitting.
    """

    def __init__(self, unknown_value=0.0):
        self.unknown_value = unknown_value

    @staticmethod
    def _to_dataframe(X):
        if isinstance(X, pd.DataFrame):
            df = X
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D input, got shape {arr.shape}.")
            df = pd.DataFrame(arr)
        if df.shape[0] == 0:
            raise ValueError("Input must contain at least one sample.")
        return df

    def fit(self, X, y=None):
        df = self._to_dataframe(X)
        self.n_features_in_ = df.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.freq_maps_, self.na_freqs_ = [], []
        n_rows = len(df)
        for j in range(self.n_features_in_):
            s = pd.Series(df.iloc[:, j], dtype=object)
            is_na = pd.isna(s)
            self.na_freqs_.append(float(is_na.sum() / n_rows) if is_na.any() else None)
            counts = s[~is_na].value_counts(normalize=False)
            self.freq_maps_.append({k: float(v / n_rows) for k, v in counts.items()})
        return self

    def transform(self, X):
        check_is_fitted(self, ["freq_maps_", "na_freqs_", "n_features_in_"])
        df = self._to_dataframe(X)
        if df.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {df.shape[1]}.")
        unknown = float(self.unknown_value)
        out = np.empty((len(df), self.n_features_in_), dtype=np.float64)
        for j in range(self.n_features_in_):
            s = pd.Series(df.iloc[:, j], dtype=object)
            is_na = pd.isna(s)
            mapped = s.map(self.freq_maps_[j]).astype("float64")
            if is_na.any():
                na_val = self.na_freqs_[j]
                mapped[is_na] = na_val if na_val is not None else unknown
            out[:, j] = mapped.fillna(unknown).to_numpy(dtype=np.float64)
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, ["freq_maps_", "n_features_in_"])
        names = _check_feature_names_in(self, input_features)
        return np.asarray([f"{name}_freq" for name in names], dtype=object)
