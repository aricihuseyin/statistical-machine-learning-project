"""
Recalibration with Platt scaling and isotonic regression (RQ2).
Both maps are fitted on the separate calibration set; the base model is frozen.
"""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from src.evaluation.metrics import LOGIT_CLIP


class LogOddsScorer(ClassifierMixin, BaseEstimator):
    """
    Wraps a fitted probabilistic classifier and exposes its log-odds as decision_function.

    Platt scaling fits a sigmoid to the score of the model. scikit-learn takes that score from
    decision_function when it exists and from predict_proba otherwise. The tree ensembles and
    the pipelines used here have no decision_function, so without this wrapper the sigmoid
    would be fitted to probabilities, which cannot reproduce an already calibrated model.
    """

    def __init__(self, model: Any):
        self.model = model

    def fit(self, X, y=None):
        self.classes_ = self.model.classes_
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    @property
    def classes_(self):
        return self.model.classes_

    @classes_.setter
    def classes_(self, value):
        pass

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def decision_function(self, X):
        p = np.clip(self.model.predict_proba(X)[:, 1], LOGIT_CLIP, 1 - LOGIT_CLIP)
        return np.log(p / (1.0 - p))

    def predict(self, X):
        return self.model.predict(X)


def fit_calibrator(
    base_model: Any,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """
    Fits Platt scaling (method="sigmoid", on the log-odds of the model) or isotonic regression
    (method="isotonic") on the calibration set. FrozenEstimator keeps the base model unchanged.
    """
    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(LogOddsScorer(base_model)), method=method)
    calibrated.fit(X_cal, y_cal)
    return calibrated
