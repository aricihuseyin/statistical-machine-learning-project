"""
Explainability with SHAP and the stability of the feature ranking (RQ5).

SHAP values are computed on the transformed (one-hot) features and then added up over the
levels of each original variable, so that every model is compared on the same 47 clinical
variables and not on dummy columns.
"""

from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau
import shap

from src.config import PRIMARY_SEED, SHAP_BACKGROUND_ROWS, SHAP_TOP_K
from src.evaluation.visualization import display_name
from src.utils.logging_utils import logger


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def feature_to_variable(prep, num_cols: List[str], cat_cols: List[str]) -> Tuple[List[str], List[str]]:
    """
    Returns (transformed feature names, original variable of each transformed feature).
    A one-hot column is named "<variable>_<level>"; the longest matching variable name is taken
    because several variable names contain underscores.
    """
    names = [str(n).replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    by_length = sorted(cat_cols, key=len, reverse=True)
    variables = []
    for name in names:
        if name in num_cols:
            variables.append(name)
        else:
            variables.append(next(c for c in by_length if name.startswith(c + "_")))
    return names, variables


def shap_values(pipeline: Any, X_rows: pd.DataFrame, X_background: Optional[pd.DataFrame] = None,
                seed: int = PRIMARY_SEED) -> np.ndarray:
    """
    SHAP values of the positive class for the rows in X_rows, on the transformed features.
    - XGBoost and LightGBM: exact TreeSHAP built into the libraries (log-odds scale).
    - Random forest: shap.TreeExplainer (probability scale).
    - Logistic regression: shap.LinearExplainer with a background sample (log-odds scale).
    - MLP: model-agnostic permutation explainer with a background sample (probability scale).
    The scale differs between models, which does not matter here because only rankings are compared.
    """
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    X_raw = prep.transform(X_rows)
    X = _dense(X_raw)
    kind = type(clf).__name__

    if kind == "XGBClassifier":
        import xgboost as xgb
        # The matrix must have the same form as in training (sparse): XGBoost reads the empty
        # cells of a sparse matrix as missing values, but the zeros of a dense matrix as zeros.
        return clf.get_booster().predict(xgb.DMatrix(X_raw), pred_contribs=True)[:, :-1]
    if kind == "LGBMClassifier":
        return np.asarray(clf.predict(X, pred_contrib=True))[:, :-1]
    if kind == "RandomForestClassifier":
        vals = shap.TreeExplainer(clf)(X, check_additivity=False).values
        return vals[:, :, 1] if vals.ndim == 3 else vals

    if X_background is None:
        raise ValueError(f"{kind} needs background rows for SHAP")
    background = _dense(prep.transform(X_background))
    if hasattr(clf, "coef_"):
        vals = shap.LinearExplainer(clf, shap.maskers.Independent(background, max_samples=len(background))).shap_values(X)
        return vals[1] if isinstance(vals, list) else (vals[:, :, 1] if vals.ndim == 3 else vals)
    explainer = shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], background, seed=seed)
    return explainer(X, silent=True).values


def variable_importance(vals: np.ndarray, variables: List[str]) -> pd.Series:
    """Mean absolute SHAP value per original variable (levels of a variable are summed per patient first)."""
    per_variable = pd.DataFrame(vals).T.groupby(np.asarray(variables)).sum().T
    return per_variable.abs().mean(axis=0).sort_values(ascending=False)


def explain(pipeline: Any, X_rows: pd.DataFrame, num_cols: List[str], cat_cols: List[str],
            X_background: Optional[pd.DataFrame] = None, seed: int = PRIMARY_SEED) -> Tuple[pd.Series, pd.Series]:
    """Returns (importance per original variable, importance per transformed feature)."""
    names, variables = feature_to_variable(pipeline.named_steps["prep"], num_cols, cat_cols)
    vals = shap_values(pipeline, X_rows, X_background, seed)
    by_feature = pd.Series(np.abs(vals).mean(axis=0), index=names).sort_values(ascending=False)
    return variable_importance(vals, variables), by_feature


def ranking_agreement(a: pd.Series, b: pd.Series, top_k: int = SHAP_TOP_K) -> Tuple[float, float]:
    """
    Agreement of two importance rankings over the same variables.
    Jaccard: overlap of the two top-k sets. Kendall tau: rank correlation of the two full rankings
    restricted to the union of the two top-k sets, so a variable that drops out of one top-k
    counts against the agreement instead of being ignored.
    """
    top_a, top_b = set(a.index[:top_k]), set(b.index[:top_k])
    jaccard = len(top_a & top_b) / len(top_a | top_b)
    union = sorted(top_a | top_b)
    rank_a = a.rank(ascending=False).reindex(union)
    rank_b = b.rank(ascending=False).reindex(union)
    tau = kendalltau(rank_a.values, rank_b.values).statistic
    return float(jaccard), float(tau)


def pairwise_agreement(rankings: List[pd.Series], top_k: int = SHAP_TOP_K) -> Dict[str, float]:
    """Mean and standard deviation of Jaccard and Kendall tau over all pairs of rankings."""
    pairs = [ranking_agreement(a, b, top_k) for a, b in itertools.combinations(rankings, 2)]
    jac, tau = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return {"jaccard_mean": float(jac.mean()), "jaccard_std": float(jac.std(ddof=1)) if len(jac) > 1 else 0.0,
            "jaccard_min": float(jac.min()), "tau_mean": float(np.nanmean(tau)),
            "tau_std": float(np.nanstd(tau, ddof=1)) if len(tau) > 1 else 0.0, "tau_min": float(np.nanmin(tau)),
            "n_rankings": len(rankings), "n_pairs": len(pairs)}


def bootstrap_refit_rankings(
    make_pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_rows: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    n_boot: int,
    seed: int = PRIMARY_SEED,
) -> List[pd.Series]:
    """
    Refits the model on patient-level bootstrap resamples of the training set and explains the
    same test rows every time. The model seed is the same in every refit, so the spread of the
    resulting rankings shows only how much the explanation depends on the training sample.
    """
    rng = np.random.default_rng(seed)
    patients = np.unique(groups_train)
    idx_by_patient = pd.Series(np.arange(len(groups_train))).groupby(groups_train).apply(np.array)
    rankings = []
    for b in range(n_boot):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        idx = np.concatenate(idx_by_patient.loc[sampled].values)
        pipe = make_pipeline(seed)
        pipe.fit(X_train.iloc[idx], y_train[idx])
        background = X_train.iloc[idx].sample(n=SHAP_BACKGROUND_ROWS, random_state=seed)
        importance, _ = explain(pipe, X_rows, num_cols, cat_cols, background, seed)
        rankings.append(importance)
    return rankings


def plot_top_shap_features(
    importance: pd.Series,
    top_k: int = 15,
    title: str = "Most influential variables (mean |SHAP|)",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Horizontal bar chart of the largest mean absolute SHAP values."""
    data = importance.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)
    bars = ax.barh([display_name(v) for v in data.index], data.values, color="#2b5c8f", height=0.65)
    ax.set_xlabel("Mean |SHAP value| (log-odds of 30-day readmission)")
    ax.set_title(title, weight="bold", pad=10)
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.3f}", xy=(w, bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8.5)
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    return fig
