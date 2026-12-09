"""
Conformal prediction and selective prediction (RQ4).

Two procedures are compared, both with the score s(x, y) = 1 - p(y | x):
- standard split conformal: one threshold from all calibration scores (marginal coverage);
- class-conditional (Mondrian) conformal: one threshold per class, from the calibration
  scores of that class, which gives coverage within each class.

Selective prediction follows directly from the prediction sets: a patient whose set contains
exactly one class is handled by the model, every other patient is deferred to a clinician.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from mapie.classification import SplitConformalClassifier

from src.utils.logging_utils import logger


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample quantile: the ceil((n + 1)(1 - alpha))-th smallest calibration score."""
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def prediction_sets(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    alpha: float,
    class_conditional: bool,
) -> np.ndarray:
    """
    Prediction sets for a binary model. p_cal and p_test are P(Y = 1).
    Returns a boolean array of shape (n_test, 2): column k says whether class k is in the set.
    """
    proba_cal = np.column_stack([1.0 - p_cal, p_cal])
    proba_test = np.column_stack([1.0 - p_test, p_test])
    cal_scores = 1.0 - proba_cal[np.arange(len(y_cal)), y_cal]

    if class_conditional:
        thresholds = [conformal_quantile(cal_scores[y_cal == k], alpha) for k in (0, 1)]
    else:
        q = conformal_quantile(cal_scores, alpha)
        thresholds = [q, q]
    return np.column_stack([(1.0 - proba_test[:, k]) <= thresholds[k] for k in (0, 1)])


def mapie_prediction_sets(fitted_model: Any, X_cal: pd.DataFrame, y_cal: np.ndarray,
                          X_test: pd.DataFrame, alpha: float) -> np.ndarray:
    """Standard split conformal prediction sets from MAPIE (LAC score) for a fitted model."""
    scc = SplitConformalClassifier(estimator=fitted_model, confidence_level=1.0 - alpha, prefit=True)
    scc.conformalize(X_cal, y_cal)
    _, y_sets = scc.predict_set(X_test)
    if y_sets.ndim == 3:
        y_sets = y_sets[:, :, 0]
    return y_sets.astype(bool)


def summarize_sets(y_sets: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    Coverage, set sizes and the result of deferring every patient without a singleton set.
    All values are fractions between 0 and 1.
    """
    sizes = y_sets.sum(axis=1)
    covered = y_sets[np.arange(len(y_test)), y_test]
    single = sizes == 1
    pred = np.argmax(y_sets, axis=1)                    # the class of a singleton set
    kept_y, kept_pred = y_test[single], pred[single]
    flagged = kept_pred == 1

    def rate(mask_num, mask_den):
        return float(mask_num.sum() / mask_den.sum()) if mask_den.sum() > 0 else np.nan

    return {
        "marginal_coverage": float(covered.mean()),
        "class_0_coverage": float(covered[y_test == 0].mean()),
        "class_1_coverage": float(covered[y_test == 1].mean()),
        "singleton_share": float(single.mean()),
        "both_classes_share": float((sizes == 2).mean()),
        "empty_share": float((sizes == 0).mean()),
        "deferred_share": float((~single).mean()),
        # performance on the patients the model keeps
        "retained_accuracy": float((kept_pred == kept_y).mean()) if single.any() else np.nan,
        "retained_error": float((kept_pred != kept_y).mean()) if single.any() else np.nan,
        "retained_flagged_share": float(flagged.mean()) if single.any() else np.nan,
        "retained_ppv": rate(flagged & (kept_y == 1), flagged),
        "retained_npv": rate(~flagged & (kept_y == 0), ~flagged),
        "retained_sensitivity": rate(flagged & (kept_y == 1), kept_y == 1),
        "retained_prevalence": float(kept_y.mean()) if single.any() else np.nan,
        # share of all readmitted patients that the model keeps and flags
        "readmissions_caught": float((single & (pred == 1) & (y_test == 1)).sum() / max(1, (y_test == 1).sum())),
    }


def check_against_mapie(own_sets: np.ndarray, mapie_sets: np.ndarray) -> float:
    """Share of test patients for which the own implementation and MAPIE give the same set."""
    agreement = float((own_sets == mapie_sets).all(axis=1).mean())
    logger.info(f"  standard split conformal: {agreement:.2%} of the sets agree with MAPIE")
    return agreement
