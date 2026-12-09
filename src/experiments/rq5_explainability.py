"""
Experiment runner for RQ5: SHAP importance and the stability of the ranking
across bootstrap refits, across patient-level splits and across models.
"""

from typing import Dict, List, Tuple
import itertools
import numpy as np
import pandas as pd

from src.explainability.shap_analysis import (
    explain, ranking_agreement, pairwise_agreement, bootstrap_refit_rankings, plot_top_shap_features,
)
from src.evaluation.visualization import display_name
from src.models.factory import get_model_pipeline
from src.experiments.fitting import SplitRun, reference_pipeline
from src.config import (
    FIGURES_DIR, TABLES_DIR, SHAP_EVAL_ROWS, SHAP_CROSS_MODEL_ROWS, SHAP_BACKGROUND_ROWS,
    SHAP_REFIT_ROUNDS, SHAP_TOP_K,
)
from src.utils.logging_utils import logger, log_step


def _fmt(stats: Dict[str, float], key: str) -> str:
    return f"{stats[key + '_mean']:.3f} +/- {stats[key + '_std']:.3f} (min {stats[key + '_min']:.3f})"


def run_rq5_experiment(
    runs: List[SplitRun],
    reference: str,
    model_names: List[str],
    num_cols: List[str],
    cat_cols: List[str],
    n_boot: int = SHAP_REFIT_ROUNDS,
    top_k: int = SHAP_TOP_K,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    RQ5 outputs:
    - rq5_top_features.csv: importance of the original variables for the reference model (primary split).
    - rq5_top_feature_levels.csv: the same on the level of one-hot columns.
    - rq5_shap_stability.csv: top-k agreement across bootstrap refits, across splits and across models.
    - rq5_cross_model_stability.csv: every pair of models.
    - rq5_top_features_shap.png
    """
    with log_step("RQ5: SHAP Explainability and Ranking Stability"):
        primary = runs[0]
        split, seed = primary.split, primary.seed
        ref_model = reference_pipeline(primary, reference, num_cols, cat_cols)
        background = split.X_train.sample(n=SHAP_BACKGROUND_ROWS, random_state=seed)

        # 1. Importance for the reference model
        rows = split.X_test.sample(n=min(SHAP_EVAL_ROWS, len(split.X_test)), random_state=seed)
        importance, by_level = explain(ref_model, rows, num_cols, cat_cols, background, seed)
        top = importance.rename("Mean_Abs_SHAP").rename_axis("Variable").reset_index()
        top.insert(0, "Rank", np.arange(1, len(top) + 1))
        top.round(5).to_csv(TABLES_DIR / "rq5_top_features.csv", index=False)
        by_level.head(25).rename("Mean_Abs_SHAP").rename_axis("Feature level").reset_index().round(5).to_csv(
            TABLES_DIR / "rq5_top_feature_levels.csv", index=False)
        plot_top_shap_features(importance, top_k=15,
                               title=f"Most influential variables for {display_name(reference)} (mean |SHAP|)",
                               save_path=FIGURES_DIR / "rq5_top_features_shap.png")

        stability_rows = []

        # 2. Bootstrap refits on the primary split: resample training patients, refit, explain the same rows
        logger.info(f"  {n_boot} bootstrap refits of {reference}...")
        make = lambda s: get_model_pipeline(reference, num_cols, cat_cols, seed=s, params=primary.params[reference])
        boot = bootstrap_refit_rankings(make, split.X_train, split.y_train, split.groups_train, rows,
                                        num_cols, cat_cols, n_boot=n_boot, seed=seed)
        stats = pairwise_agreement(boot, top_k)
        in_top = pd.Series(np.mean([[v in r.index[:top_k] for v in importance.index[:top_k]] for r in boot], axis=0),
                           index=importance.index[:top_k])
        top["Share of bootstrap refits with variable in top-10"] = top["Variable"].map(in_top).round(3)
        top.round(5).to_csv(TABLES_DIR / "rq5_top_features.csv", index=False)
        stability_rows.append({"Scope": f"Bootstrap refits of {reference} (training patients resampled, primary split)",
                               "Rankings": stats["n_rankings"], "Pairs": stats["n_pairs"],
                               f"Top-{top_k} Jaccard": _fmt(stats, "jaccard"), "Kendall tau": _fmt(stats, "tau")})

        # 3. Across the patient-level splits: reference model of each split, its own test rows
        if len(runs) > 1:
            across = []
            for run in runs:
                model = reference_pipeline(run, reference, num_cols, cat_cols)
                r = run.split.X_test.sample(n=min(SHAP_EVAL_ROWS, len(run.split.X_test)), random_state=run.seed)
                bg = run.split.X_train.sample(n=SHAP_BACKGROUND_ROWS, random_state=run.seed)
                across.append(explain(model, r, num_cols, cat_cols, bg, run.seed)[0])
            stats = pairwise_agreement(across, top_k)
            stability_rows.append({"Scope": f"{reference} across the {len(runs)} patient-level splits",
                                   "Rankings": stats["n_rankings"], "Pairs": stats["n_pairs"],
                                   f"Top-{top_k} Jaccard": _fmt(stats, "jaccard"), "Kendall tau": _fmt(stats, "tau")})

        # 4. Across models: every model explains the same test rows of the primary split
        cross = pd.DataFrame()
        available = [m for m in model_names if m in primary.models]
        if len(available) > 1:
            logger.info(f"  SHAP for {len(available)} models on the same {SHAP_CROSS_MODEL_ROWS} test encounters...")
            rows_small = split.X_test.sample(n=min(SHAP_CROSS_MODEL_ROWS, len(split.X_test)), random_state=seed)
            per_model = {m: explain(primary.models[m], rows_small, num_cols, cat_cols, background, seed)[0] for m in available}
            cross_rows = []
            for a, b in itertools.combinations(available, 2):
                jac, tau = ranking_agreement(per_model[a], per_model[b], top_k)
                shared = [v for v in per_model[a].index[:top_k] if v in set(per_model[b].index[:top_k])]
                cross_rows.append({"Model 1": a, "Model 2": b, f"Top-{top_k} Jaccard": round(jac, 3),
                                   "Kendall tau": round(tau, 3), "Shared variables": len(shared),
                                   "Shared variable names": ", ".join(shared)})
            cross = pd.DataFrame(cross_rows)
            cross.to_csv(TABLES_DIR / "rq5_cross_model_stability.csv", index=False)
            stats = pairwise_agreement(list(per_model.values()), top_k)
            stability_rows.append({"Scope": f"Across the {len(available)} models (same test encounters, primary split)",
                                   "Rankings": stats["n_rankings"], "Pairs": stats["n_pairs"],
                                   f"Top-{top_k} Jaccard": _fmt(stats, "jaccard"), "Kendall tau": _fmt(stats, "tau")})
            in_all = [v for v in importance.index[:top_k] if all(v in per_model[m].index[:top_k] for m in available)]
            logger.info(f"  variables in the top-{top_k} of every model: {in_all}")

        stability = pd.DataFrame(stability_rows)
        stability.to_csv(TABLES_DIR / "rq5_shap_stability.csv", index=False)
        logger.info("Saved RQ5 tables and figure.")
        return top, stability, cross
