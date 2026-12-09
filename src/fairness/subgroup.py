"""
Subgroup consistency analysis with Fairlearn (RQ3): age group, sex, race and admission type.
"""

from typing import Dict, List, Tuple, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from fairlearn.metrics import MetricFrame

from src.evaluation.metrics import compute_expected_calibration_error, observed_expected_ratio
from src.config import MIN_SUBGROUP_SIZE
from src.utils.logging_utils import logger

SENSITIVE_COLS = ["age_group", "gender", "race", "admission_type_id"]

# Labels that do not describe a group of patients
PLACEHOLDERS = {"", "nan", "None", "?", "NULL", "Unknown/Invalid", "Missing", "Not Available", "Unknown", "Not Mapped"}

# Fallback admission type labels; replaced by the descriptions in IDS_mapping.csv when available
ADMISSION_TYPE_MAP = {
    "1": "Emergency", "2": "Urgent", "3": "Elective", "4": "Newborn",
    "5": "Not Available", "6": "NULL", "7": "Trauma Center", "8": "Not Mapped",
}


def set_admission_labels(ids_mapping: Optional[Dict[str, pd.DataFrame]]) -> None:
    """Takes the admission type labels from IDS_mapping.csv."""
    if ids_mapping and "admission_type_id" in ids_mapping:
        table = ids_mapping["admission_type_id"]
        ADMISSION_TYPE_MAP.clear()
        ADMISSION_TYPE_MAP.update({str(i): d for i, d in zip(table["id"], table["description"])})


def subgroup_series(df_test: pd.DataFrame, col: str) -> pd.Series:
    """Subgroup label of every test encounter; placeholder and very small groups become NaN."""
    series = df_test[col].astype(str)
    if col == "admission_type_id":
        series = series.map(lambda v: ADMISSION_TYPE_MAP.get(v, v))
    counts = series.value_counts()
    valid = [c for c in counts[counts >= MIN_SUBGROUP_SIZE].index if c.strip() not in PLACEHOLDERS]
    return series.where(series.isin(valid))


METRICS = {
    "Count": lambda y, p: len(y),
    "Prevalence": lambda y, p: float(np.mean(y)),
    "AUROC": lambda y, p: roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
    "AUPRC": lambda y, p: average_precision_score(y, p) if len(np.unique(y)) > 1 else np.nan,
    "Brier": lambda y, p: brier_score_loss(y, p),
    "ECE": lambda y, p: compute_expected_calibration_error(y, p),
    "O_E": lambda y, p: observed_expected_ratio(y, p),
}


def run_subgroup_analysis(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    p_test: np.ndarray,
    sensitive_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Discrimination and calibration per subgroup, computed with fairlearn's MetricFrame.
    O_E is the observed readmission rate divided by the mean predicted risk in the subgroup:
    above 1 the model underestimates the risk of that group, below 1 it overestimates it.
    """
    rows = []
    for col in sensitive_cols or SENSITIVE_COLS:
        series = subgroup_series(df_test, col)
        mask = series.notna().values
        frame = MetricFrame(metrics=METRICS, y_true=y_test[mask], y_pred=p_test[mask],
                            sensitive_features=series[mask])
        for group, row in frame.by_group.iterrows():
            rows.append({"Attribute": col, "Subgroup": group, **{k: row[k] for k in METRICS}})
    return pd.DataFrame(rows)


def plot_subgroup_calibration_grid(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    p_test: np.ndarray,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """2x2 grid of reliability diagrams: age group, race, sex, admission type."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=300)
    panels = [
        ("age_group", "(A) Age group", axes[0, 0]),
        ("race", "(B) Race", axes[0, 1]),
        ("gender", "(C) Sex", axes[1, 0]),
        ("admission_type_id", "(D) Admission type", axes[1, 1]),
    ]
    for col, title, ax in panels:
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
        series = subgroup_series(df_test, col)
        for group in sorted(series.dropna().unique()):
            mask = (series == group).values
            if mask.sum() < 300 or len(np.unique(y_test[mask])) < 2:
                continue
            frac_pos, mean_pred = calibration_curve(y_test[mask], p_test[mask], n_bins=8, strategy="quantile")
            ax.plot(mean_pred, frac_pos, "o-", ms=4.5, lw=1.8, label=f"{group} (n={mask.sum():,})")
        ax.set_xlabel("Mean predicted risk")
        ax.set_ylabel("Observed readmission rate")
        ax.set_title(title, weight="bold", pad=8)
        ax.set_xlim([0.0, 0.45])
        ax.set_ylim([0.0, 0.45])
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    return fig
