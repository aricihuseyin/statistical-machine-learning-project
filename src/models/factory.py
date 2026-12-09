"""
Creates the classifiers used in the experiments.
"""

from typing import Dict, Any, List
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.models.pipelines import build_preprocessor
from src.config import PRIMARY_SEED


def get_model_pipeline(
    model_name: str,
    num_cols: List[str],
    cat_cols: List[str],
    seed: int = PRIMARY_SEED,
    params: Dict[str, Any] = None,
) -> Pipeline:
    """
    Pipeline(prep, clf) for one model. Model names:
    - 'logreg_l2': logistic regression, L2 penalty
    - 'logreg_l1': logistic regression, L1 penalty (liblinear)
    - 'random_forest': random forest
    - 'xgboost': XGBoost
    - 'lightgbm': LightGBM
    - 'mlp': multilayer perceptron with two hidden layers
    Class re-weighting (RQ2) is passed to fit() as sample weights.
    """
    params = params.copy() if params is not None else {}

    name_lower = model_name.lower()

    if name_lower in ["logreg_l2"]:
        default_params = {
            "l1_ratio": 0.0,
            "C": 1.0,
            "max_iter": 1000,
            "random_state": seed,
            "solver": "lbfgs",
        }
        default_params.update(params)
        clf = LogisticRegression(**default_params)

    elif name_lower == "logreg_l1":
        default_params = {
            "l1_ratio": 1.0,
            "C": 0.5,
            "solver": "liblinear",   # same L1 solution as saga here, but about 20 times faster
            "tol": 1e-3,
            "max_iter": 1000,
            "random_state": seed,
        }
        default_params.update(params)
        clf = LogisticRegression(**default_params)

    elif name_lower in ["random_forest"]:
        default_params = {
            "n_estimators": 200,
            "max_depth": 14,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "random_state": seed,
            "n_jobs": -1,
        }
        default_params.update(params)
        clf = RandomForestClassifier(**default_params)

    elif name_lower in ["xgboost"]:
        default_params = {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": -1,
        }
        default_params.update(params)
        clf = XGBClassifier(**default_params)

    elif name_lower in ["lightgbm"]:
        default_params = {
            "n_estimators": 200,
            "max_depth": 6,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "subsample_freq": 1,  # without it LightGBM ignores subsample
            "colsample_bytree": 0.8,
            "random_state": seed,
            "verbose": -1,
            "n_jobs": -1,
        }
        default_params.update(params)
        clf = LGBMClassifier(**default_params)

    elif name_lower in ["mlp"]:
        default_params = {
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "max_iter": 200,
            "early_stopping": True,
            "n_iter_no_change": 10,
            "random_state": seed,
        }
        default_params.update(params)
        clf = MLPClassifier(**default_params)

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    prep = build_preprocessor(num_cols, cat_cols)
    return Pipeline([("prep", prep), ("clf", clf)])
