"""
Evaluation metrics for discrimination and calibration.
"""

from typing import Tuple, Dict
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

# Probabilities are clipped before taking logits. Isotonic regression returns exact zeros;
# with a very small bound those few points get extreme logits and dominate the fitted slope,
# so the bound is set to the resolution of the data (about one event in ten thousand encounters).
LOGIT_CLIP = 1e-4


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """
    Expected Calibration Error: sum_m (|B_m| / N) * |observed rate(B_m) - mean prediction(B_m)|.
    strategy="uniform" uses equal-width bins on [0, 1]; strategy="quantile" uses bins with equal counts,
    which is more informative here because almost all predicted risks lie below 0.3.
    """
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob), 0.0, 1.0)

    if strategy == "quantile":
        bins = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
        if len(bins) < 2:
            return float(abs(y_true.mean() - y_prob.mean()))
        bins[0], bins[-1] = -1e-12, 1.0 + 1e-8
    else:
        bins = np.linspace(0, 1.0 + 1e-8, n_bins + 1)
        bins[0] = -1e-12

    bin_indices = np.digitize(y_prob, bins) - 1
    ece, n = 0.0, len(y_true)
    for i in range(len(bins) - 1):
        mask = bin_indices == i
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def compute_calibration_slope_and_intercept(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[float, float]:
    """
    Logistic recalibration: logit(P(Y=1)) = intercept + slope * logit(p), fitted without regularisation.
    A calibrated model has slope 1 and intercept 0.
    """
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob), LOGIT_CLIP, 1 - LOGIT_CLIP)
    logits = np.log(y_prob / (1.0 - y_prob)).reshape(-1, 1)

    recal = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    recal.fit(logits, y_true)
    return float(recal.coef_[0][0]), float(recal.intercept_[0])


def observed_expected_ratio(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calibration in the large: observed event rate divided by the mean predicted risk (1 is ideal)."""
    expected = float(np.mean(y_prob))
    return float(np.mean(y_true) / expected) if expected > 0 else np.nan


def evaluate_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Discrimination and calibration metrics of one set of predictions."""
    slope, intercept = compute_calibration_slope_and_intercept(y_true, y_prob)
    return {
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "ECE": compute_expected_calibration_error(y_true, y_prob),
        "ECE_quantile": compute_expected_calibration_error(y_true, y_prob, strategy="quantile"),
        "Cal_Slope": slope,
        "Cal_Intercept": intercept,
        "O_E": observed_expected_ratio(y_true, y_prob),
    }


def mean_std(values, digits: int = 4) -> str:
    """Formats a list of numbers as 'mean +/- std' (sample standard deviation)."""
    v = np.asarray(list(values), dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "n/a"
    std = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{digits}f} +/- {std:.{digits}f}"
