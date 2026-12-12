import numpy as np
import pandas as pd

from src.models.ensemble_stack import (
    _candidate_oof,
    _candidate_test,
    _logit,
    _sigmoid,
)


def _frames() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(42)
    return {
        name: pd.DataFrame(
            {
                "y_prob": np.clip(
                    rng.uniform(0.05, 0.95, 60),
                    0.01,
                    0.99,
                )
            }
        )
        for name in ["catboost", "lightgbm", "xgboost"]
    }


def _config() -> dict:
    return {
        "stacker": {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": None,
            "random_state": 42,
        }
    }


def test_logit_sigmoid_roundtrip():
    probability = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    np.testing.assert_allclose(
        _sigmoid(_logit(probability)),
        probability,
        rtol=1e-10,
        atol=1e-10,
    )


def test_mean_candidates():
    frames = _frames()
    target = np.array([0, 1] * 30)
    folds = np.arange(60) % 3
    probability = _candidate_oof(
        {
            "name": "mean_prob_cat_lgb_xgb",
            "type": "mean_prob",
            "models": ["catboost", "lightgbm", "xgboost"],
        },
        frames,
        target,
        folds,
        _config(),
    )
    expected = np.mean(
        [frames[name]["y_prob"].to_numpy() for name in frames],
        axis=0,
    )
    np.testing.assert_allclose(probability, expected)
    assert np.all((probability >= 0) & (probability <= 1))


def test_logistic_cross_fit_covers_all_rows():
    frames = _frames()
    target = np.array([0, 1] * 30)
    folds = np.arange(60) % 3
    candidate = {
        "name": "logistic_logit_cat_lgb_xgb",
        "type": "logistic_logit",
        "models": ["catboost", "lightgbm", "xgboost"],
    }
    oof_probability = _candidate_oof(
        candidate,
        frames,
        target,
        folds,
        _config(),
    )
    test_probability, model = _candidate_test(
        candidate,
        frames,
        frames,
        target,
        _config(),
    )

    assert oof_probability.shape == (60,)
    assert not np.isnan(oof_probability).any()
    assert np.all((oof_probability >= 0) & (oof_probability <= 1))
    assert test_probability.shape == (60,)
    assert np.all((test_probability >= 0) & (test_probability <= 1))
    assert model is not None
    assert len(model.coef_[0]) == 3
