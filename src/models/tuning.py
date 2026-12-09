"""
Hyperparameter optimisation with Optuna and patient-level GroupKFold cross-validation.

The search uses only the training set of a split: the calibration and test sets are never seen.
Results are cached in results/tables/tuned_hyperparameters.json so that a second run of the
pipeline reuses them; pass retune=True (CLI flag --retune) to search again.
"""

import json
from typing import Dict, Any, List, Tuple
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score

from src.models.factory import get_model_pipeline
from src.config import TUNING_FOLDS, TUNING_TRIALS, TUNED_PARAMS_PATH
from src.utils.logging_utils import logger

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
    """Search space of each model."""
    if model_name in ("logreg_l2", "logreg_l1"):
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 8, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 10),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        }
    if model_name == "mlp":
        width = trial.suggest_categorical("width", [32, 64, 128])
        return {
            "hidden_layer_sizes": (width, width // 2),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        }
    raise ValueError(f"No search space defined for {model_name}")


def tune_model_with_optuna(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    num_cols: List[str],
    cat_cols: List[str],
    n_trials: int,
    n_splits: int = TUNING_FOLDS,
    seed: int = 42,
) -> Tuple[Dict[str, Any], float]:
    """
    Tunes one model with a seeded TPE sampler. The objective is the mean AUPRC over
    patient-level GroupKFold folds of the training set. Returns (best parameters, best CV AUPRC).
    """
    folds = list(GroupKFold(n_splits=n_splits).split(X_train, y_train, groups=groups_train))
    tried: Dict[int, Dict[str, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        tried[trial.number] = params
        fold_scores = []
        for train_idx, val_idx in folds:
            pipe = get_model_pipeline(model_name, num_cols, cat_cols, seed=seed, params=params)
            pipe.fit(X_train.iloc[train_idx], y_train[train_idx])
            p_val = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            fold_scores.append(average_precision_score(y_train[val_idx], p_val))
        return float(np.mean(fold_scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best_params = tried[study.best_trial.number]
    logger.info(f"  [{model_name}] {n_trials} trials, best CV AUPRC {study.best_value:.4f}, params {best_params}")
    return best_params, float(study.best_value)


def _to_json(params: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}


def _from_json(params: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.items()}


def get_tuned_params(
    model_names: List[str],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    num_cols: List[str],
    cat_cols: List[str],
    seed: int,
    trials: Dict[str, int] = None,
    retune: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    """
    Returns the tuned parameters and the CV AUPRC of every model for the split with this seed.
    Cached entries are reused when they were produced with the same number of trials.
    """
    trials = trials or TUNING_TRIALS
    cache = {}
    if TUNED_PARAMS_PATH.exists():
        cache = json.loads(TUNED_PARAMS_PATH.read_text(encoding="utf-8"))
    entry = cache.setdefault(str(seed), {})

    params, cv_scores = {}, {}
    for name in model_names:
        n_trials = trials[name]
        cached = entry.get(name)
        if cached and cached["n_trials"] == n_trials and not retune:
            params[name], cv_scores[name] = _from_json(cached["params"]), cached["cv_auprc"]
            continue
        best, score = tune_model_with_optuna(name, X_train, y_train, groups_train, num_cols, cat_cols,
                                             n_trials=n_trials, seed=seed)
        params[name], cv_scores[name] = best, score
        entry[name] = {"params": _to_json(best), "cv_auprc": score, "n_trials": n_trials, "folds": TUNING_FOLDS}
        TUNED_PARAMS_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return params, cv_scores
