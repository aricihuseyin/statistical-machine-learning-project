"""
Patient-level (cluster) bootstrap confidence interval estimation.
"""

from typing import Dict, Any, Callable
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from src.evaluation.metrics import compute_expected_calibration_error
from src.config import PRIMARY_SEED, BOOTSTRAP_ROUNDS


def patient_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = BOOTSTRAP_ROUNDS,
    ci: float = 0.95,
    seed: int = PRIMARY_SEED,
) -> Dict[str, float]:
    """
    Computes point estimate and cluster bootstrap confidence interval
    by resampling whole patients (clusters) with replacement.
    """
    rng = np.random.default_rng(seed)
    unique_patients = np.unique(groups)
    n_patients = len(unique_patients)

    # Row indices of each patient
    idx_by_group = pd.Series(np.arange(len(groups))).groupby(groups).apply(np.array)

    point_est = float(metric_fn(y_true, y_prob))
    boot_stats = []

    for _ in range(n_boot):
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
        sample_indices = np.concatenate(idx_by_group.loc[sampled_patients].values)

        y_boot = y_true[sample_indices]
        p_boot = y_prob[sample_indices]

        # Skip resamples that contain only one class
        if len(np.unique(y_boot)) < 2:
            continue

        try:
            val = metric_fn(y_boot, p_boot)
            boot_stats.append(val)
        except Exception:
            continue

    if len(boot_stats) == 0:
        return {"est": point_est, "ci_lower": np.nan, "ci_upper": np.nan, "std": np.nan}

    alpha = (1.0 - ci) / 2.0
    ci_lower = float(np.percentile(boot_stats, alpha * 100))
    ci_upper = float(np.percentile(boot_stats, (1.0 - alpha) * 100))
    std = float(np.std(boot_stats))

    return {
        "est": point_est,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std": std,
    }


def paired_bootstrap_difference(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = BOOTSTRAP_ROUNDS,
    ci: float = 0.95,
    seed: int = PRIMARY_SEED,
) -> Dict[str, float]:
    """
    Patient-level paired bootstrap of metric(A) - metric(B) on the same test patients.
    Both models are scored on the same resample, so the interval reflects the difference
    between the models and not the sampling noise they share.
    """
    rng = np.random.default_rng(seed)
    unique_patients = np.unique(groups)
    idx_by_group = pd.Series(np.arange(len(groups))).groupby(groups).apply(np.array)

    point = float(metric_fn(y_true, prob_a) - metric_fn(y_true, prob_b))
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate(idx_by_group.loc[sampled].values)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(metric_fn(y_true[idx], prob_a[idx]) - metric_fn(y_true[idx], prob_b[idx]))
    diffs = np.asarray(diffs)
    alpha = (1.0 - ci) / 2.0
    return {
        "diff": point,
        "ci_lower": float(np.percentile(diffs, alpha * 100)),
        "ci_upper": float(np.percentile(diffs, (1.0 - alpha) * 100)),
        "share_positive": float(np.mean(diffs > 0)),
    }


def evaluate_model_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    model_name: str = "Model",
    n_boot: int = BOOTSTRAP_ROUNDS,
    seed: int = PRIMARY_SEED,
) -> pd.DataFrame:
    """
    Evaluates AUROC, AUPRC, Brier Score, and ECE with 95% patient-level bootstrap CI.
    """
    metric_funcs = {
        "AUROC": roc_auc_score,
        "AUPRC": average_precision_score,
        "Brier": brier_score_loss,
        "ECE": compute_expected_calibration_error,
    }

    rows = []
    for metric_name, fn in metric_funcs.items():
        res = patient_bootstrap_ci(
            y_true=y_true,
            y_prob=y_prob,
            groups=groups,
            metric_fn=fn,
            n_boot=n_boot,
            seed=seed,
        )
        rows.append({
            "Model": model_name,
            "Metric": metric_name,
            "Estimate": res["est"],
            "95% CI Lower": res["ci_lower"],
            "95% CI Upper": res["ci_upper"],
            "Std": res["std"],
        })

    return pd.DataFrame(rows)
