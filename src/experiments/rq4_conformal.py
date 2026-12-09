"""
Experiment runner for RQ4: conformal prediction sets and selective prediction (deferral).
"""

from typing import List, Tuple
import numpy as np
import pandas as pd

from src.uncertainty.conformal import prediction_sets, mapie_prediction_sets, summarize_sets, check_against_mapie
from src.evaluation.visualization import plot_coverage_rejection_curve
from src.experiments.fitting import SplitRun, reference_pipeline
from src.config import FIGURES_DIR, TABLES_DIR, CONFORMAL_ALPHA, ALPHA_GRID
from src.utils.logging_utils import logger, log_step

METHODS = {"Standard split conformal": False, "Mondrian (class-conditional)": True}


def _pct(values) -> str:
    v = np.asarray(list(values), dtype=float) * 100.0
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.2f} +/- {(v.std(ddof=1) if len(v) > 1 else 0.0):.2f}"


def run_rq4_experiment(
    runs: List[SplitRun],
    reference: str,
    num_cols: List[str],
    cat_cols: List[str],
    alpha: float = CONFORMAL_ALPHA,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    RQ4 outputs (all percentages, mean +/- std over the splits):
    - rq4_conformal_results.csv: coverage and set sizes at the target error rate alpha.
    - rq4_selective_prediction.csv: what happens when patients without a singleton set are deferred.
    - rq4_coverage_rejection.csv and rq4_coverage_rejection.png: the same quantities over a grid of alpha.
    - rq4_by_split.csv: the underlying values.
    """
    with log_step("RQ4: Conformal Prediction and Selective Prediction"):
        records = []
        for run in runs:
            split = run.split
            p_cal, p_test = run.p_cal[reference], run.p_test[reference]
            for a in sorted(set(ALPHA_GRID) | {alpha}):
                for method, conditional in METHODS.items():
                    sets = prediction_sets(p_cal, split.y_cal, p_test, a, class_conditional=conditional)
                    records.append({"Seed": run.seed, "Method": method, "alpha": a, **summarize_sets(sets, split.y_test)})

        # MAPIE on the primary split at the target alpha, as a check of the standard procedure
        primary = runs[0]
        model = reference_pipeline(primary, reference, num_cols, cat_cols)
        mapie_sets = mapie_prediction_sets(model, primary.split.X_cal, primary.split.y_cal, primary.split.X_test, alpha)
        own_sets = prediction_sets(primary.p_cal[reference], primary.split.y_cal, primary.p_test[reference],
                                   alpha, class_conditional=False)
        agreement = check_against_mapie(own_sets, mapie_sets)

        by_split = pd.DataFrame(records)
        by_split.round(6).to_csv(TABLES_DIR / "rq4_by_split.csv", index=False)
        at_alpha = by_split[np.isclose(by_split["alpha"], alpha)]

        coverage = pd.DataFrame([{
            "Method": method,
            "Target coverage (%)": f"{100 * (1 - alpha):.0f}",
            "Marginal coverage (%)": _pct(sub["marginal_coverage"]),
            "Class 0 coverage (%)": _pct(sub["class_0_coverage"]),
            "Class 1 coverage (%)": _pct(sub["class_1_coverage"]),
            "Singleton sets (%)": _pct(sub["singleton_share"]),
            "Sets with both classes (%)": _pct(sub["both_classes_share"]),
            "Empty sets (%)": _pct(sub["empty_share"]),
        } for method, sub in ((m, at_alpha[at_alpha["Method"] == m]) for m in METHODS)])
        coverage["Splits (N)"] = len(runs)
        coverage.loc[coverage["Method"] == "Standard split conformal", "Agreement with MAPIE (primary split, %)"] = f"{100 * agreement:.2f}"
        coverage.to_csv(TABLES_DIR / "rq4_conformal_results.csv", index=False)

        selective = pd.DataFrame([{
            "Method": method,
            "Deferred to clinician (%)": _pct(sub["deferred_share"]),
            "Retained (%)": _pct(sub["singleton_share"]),
            "Accuracy on retained (%)": _pct(sub["retained_accuracy"]),
            "Error on retained (%)": _pct(sub["retained_error"]),
            "Retained flagged as readmission (%)": _pct(sub["retained_flagged_share"]),
            "PPV on retained (%)": _pct(sub["retained_ppv"]),
            "NPV on retained (%)": _pct(sub["retained_npv"]),
            "Sensitivity on retained (%)": _pct(sub["retained_sensitivity"]),
            "Readmission rate among retained (%)": _pct(sub["retained_prevalence"]),
            "All readmissions kept and flagged (%)": _pct(sub["readmissions_caught"]),
        } for method, sub in ((m, at_alpha[at_alpha["Method"] == m]) for m in METHODS)])
        selective.to_csv(TABLES_DIR / "rq4_selective_prediction.csv", index=False)

        curve = (by_split.groupby(["Method", "alpha"], sort=False)
                 [["deferred_share", "retained_accuracy", "retained_ppv", "retained_npv", "retained_sensitivity",
                   "class_1_coverage", "marginal_coverage", "readmissions_caught"]]
                 .agg(["mean", "std"]))
        curve.columns = [f"{a}_{b}" for a, b in curve.columns]
        curve = curve.reset_index().sort_values(["Method", "alpha"])
        curve.round(6).to_csv(TABLES_DIR / "rq4_coverage_rejection.csv", index=False)

        plot_coverage_rejection_curve(curve, target_alpha=alpha, save_path=FIGURES_DIR / "rq4_coverage_rejection.png")
        logger.info("Saved RQ4 tables and coverage-rejection figure.")
        return coverage, selective, curve
