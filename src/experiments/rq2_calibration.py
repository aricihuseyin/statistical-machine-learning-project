"""
Experiment runner for RQ2: calibration of the reference model, recalibration with Platt scaling and
isotonic regression, and the effect of class re-weighting and oversampling on calibration.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.utils.class_weight import compute_sample_weight

from src.calibration.calibrator import fit_calibrator
from src.evaluation.visualization import plot_reliability_diagram, display_name
from src.evaluation.metrics import evaluate_all_metrics, mean_std
from src.models.factory import get_model_pipeline
from src.experiments.fitting import SplitRun, reference_pipeline
from src.config import FIGURES_DIR, TABLES_DIR
from src.utils.logging_utils import logger, log_step

VARIANTS = ["Uncalibrated", "Platt scaling", "Isotonic regression", "class_weight='balanced'", "SMOTE-NC oversampling"]
METRICS = ["Brier", "ECE", "ECE_quantile", "Cal_Slope", "Cal_Intercept", "O_E", "AUROC", "AUPRC"]


def smote_nc_resample(X: pd.DataFrame, y: np.ndarray, num_cols: List[str], cat_cols: List[str],
                      seed: int) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    SMOTE-NC on the original variables, before one-hot encoding, so that every synthetic patient
    has exactly one level of each categorical variable. Missing categories become the level
    "Missing", as in the model pipeline. Numeric columns are standardised only for the neighbour
    search and returned on their original scale.
    """
    num = X[num_cols].astype(float)
    num = num.fillna(num.median())
    mu, sd = num.mean(), num.std(ddof=0).replace(0, 1.0)
    cat = X[cat_cols].astype(object).where(X[cat_cols].notna(), "Missing")
    data = pd.concat([(num - mu) / sd, cat], axis=1).reset_index(drop=True)
    categorical = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    X_res, y_res = SMOTENC(categorical_features=categorical, random_state=seed).fit_resample(data, y)
    X_res[num_cols] = X_res[num_cols] * sd + mu
    return X_res[list(X.columns)], np.asarray(y_res)


def calibration_variants(run: SplitRun, reference: str, num_cols: List[str], cat_cols: List[str]) -> Dict[str, np.ndarray]:
    """Test-set probabilities of the five variants for one split."""
    split = run.split
    base = reference_pipeline(run, reference, num_cols, cat_cols)
    probs = {"Uncalibrated": run.p_test[reference]}

    # Recalibration maps are fitted on the calibration set only; the base model is frozen.
    probs["Platt scaling"] = fit_calibrator(base, split.X_cal, split.y_cal, method="sigmoid").predict_proba(split.X_test)[:, 1]
    probs["Isotonic regression"] = fit_calibrator(base, split.X_cal, split.y_cal, method="isotonic").predict_proba(split.X_test)[:, 1]

    # Same model and parameters, classes re-weighted to be balanced. The weights are those of
    # scikit-learn's class_weight='balanced' (n / (2 * n_class)), passed as sample weights so that
    # every model type, including XGBoost and the MLP, gets the same weighting.
    weights = compute_sample_weight("balanced", split.y_train)
    balanced = get_model_pipeline(reference, num_cols, cat_cols, seed=run.seed, params=run.params[reference])
    balanced.fit(split.X_train, split.y_train, clf__sample_weight=weights)
    probs["class_weight='balanced'"] = balanced.predict_proba(split.X_test)[:, 1]

    # Same model and parameters, minority class oversampled in the training set only.
    X_res, y_res = smote_nc_resample(split.X_train, split.y_train, num_cols, cat_cols, seed=run.seed)
    oversampled = get_model_pipeline(reference, num_cols, cat_cols, seed=run.seed, params=run.params[reference])
    oversampled.fit(X_res, y_res)
    probs["SMOTE-NC oversampling"] = oversampled.predict_proba(split.X_test)[:, 1]
    return probs


def run_rq2_experiment(
    runs: List[SplitRun],
    reference: str,
    num_cols: List[str],
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    RQ2 outputs:
    - rq2_calibration_metrics.csv: mean +/- std of every metric over the splits, per variant.
    - rq2_calibration_by_split.csv: the underlying values.
    - rq2_reliability_diagrams.png and rq2_imbalance_distortion.png (primary split).
    """
    with log_step("RQ2: Probability Calibration and Imbalance Analysis"):
        rows, primary_probs = [], None
        for run in runs:
            logger.info(f"  calibration variants for split seed={run.seed}...")
            probs = calibration_variants(run, reference, num_cols, cat_cols)
            if primary_probs is None:
                primary_probs = probs
            for variant, p in probs.items():
                rows.append({"Seed": run.seed, "Variant": variant, **evaluate_all_metrics(run.split.y_test, p)})
        by_split = pd.DataFrame(rows)
        by_split.round(6).to_csv(TABLES_DIR / "rq2_calibration_by_split.csv", index=False)

        summary = pd.DataFrame([
            {"Variant": f"{reference}: {variant}",
             **{m: mean_std(by_split.loc[by_split["Variant"] == variant, m]) for m in METRICS}}
            for variant in VARIANTS
        ])
        summary.insert(1, "Splits (N)", len(runs))
        summary.to_csv(TABLES_DIR / "rq2_calibration_metrics.csv", index=False)

        y_test = runs[0].split.y_test
        plot_reliability_diagram(
            probs_dict={k: primary_probs[k] for k in VARIANTS[:3]}, y_true=y_test,
            title=f"Reliability before and after recalibration ({display_name(reference)})",
            save_path=FIGURES_DIR / "rq2_reliability_diagrams.png",
        )
        plot_reliability_diagram(
            probs_dict={k: primary_probs[k] for k in (VARIANTS[0], VARIANTS[3], VARIANTS[4])}, y_true=y_test,
            title="Effect of class re-weighting and oversampling on calibration",
            save_path=FIGURES_DIR / "rq2_imbalance_distortion.png",
        )
        logger.info("Saved RQ2 tables and reliability diagrams.")
        return summary, primary_probs
