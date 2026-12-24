"""Metrics and grouped cross-validation."""

from collections.abc import Callable

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold


def predict_finite(model: RegressorMixin, X: np.ndarray) -> np.ndarray:
    pred = model.predict(X)
    if not np.isfinite(pred).all():
        raise ValueError("model produced NaN or inf predictions")
    return pred


def score(model: RegressorMixin, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = predict_finite(model, X)
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def cv_score(
    factory: Callable[[], RegressorMixin],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_folds: int,
) -> dict[str, float]:
    """Mean per-fold MAE and R2 under GroupKFold."""
    folds = [
        score(factory().fit(X[tr], y[tr]), X[va], y[va])
        for tr, va in GroupKFold(n_splits=n_folds).split(X, y, groups)
    ]
    return {k: float(np.mean([f[k] for f in folds])) for k in ("mae", "r2")}
