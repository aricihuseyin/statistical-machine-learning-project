"""
Plotting functions for the figures.
"""

from pathlib import Path
from typing import Dict, List, Optional
import sys
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

# Plot style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 13,
})


# Names shown in figures. Tables and code keep the original keys.
DISPLAY_NAMES = {
    "logreg_l2": "Logistic regression (L2)",
    "logreg_l1": "Logistic regression (L1)",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "class_weight='balanced'": "Class re-weighting",
    "number_inpatient": "Previous inpatient stays",
    "number_emergency": "Previous emergency visits",
    "number_outpatient": "Previous outpatient visits",
    "number_diagnoses": "Number of diagnoses",
    "num_medications": "Number of medications",
    "num_lab_procedures": "Number of lab procedures",
    "num_procedures": "Number of procedures",
    "discharge_disposition_id": "Discharge disposition",
    "admission_source_id": "Admission source",
    "admission_type_id": "Admission type",
    "payer_code": "Payer code",
    "age_num": "Age",
    "time_in_hospital": "Length of stay",
    "medical_specialty": "Medical specialty",
    "diag_1_grp": "Primary diagnosis group",
    "diag_2_grp": "Second diagnosis group",
    "diag_3_grp": "Third diagnosis group",
    "diabetesMed": "Diabetes medication",
    "A1Cresult": "HbA1c result",
    "max_glu_serum": "Glucose serum test",
    "weight_recorded": "Weight recorded",
    "change": "Change of medication",
}


def display_name(key: str) -> str:
    """Readable name of a model, variant or variable for use in figures."""
    if key in DISPLAY_NAMES:
        return DISPLAY_NAMES[key]
    text = str(key).replace("_", " ")
    return text[:1].upper() + text[1:]


def plot_reliability_diagram(
    probs_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile",
    title: str = "Reliability Diagram (Test Set)",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Reliability diagram of one or more sets of predicted probabilities."""
    fig, ax = plt.subplots(figsize=(6, 4.4), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")

    colors = sns.color_palette("tab10", len(probs_dict))
    for (name, p), color in zip(probs_dict.items(), colors):
        frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=n_bins, strategy=strategy)
        ax.plot(mean_pred, frac_pos, "o-", lw=1.8, ms=5, label=display_name(name), color=color)

    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed readmission rate")
    ax.set_title(title, pad=10, weight="bold")
    ax.set_xlim([0.0, max(0.6, float(np.percentile([p.max() for p in probs_dict.values()], 99)))])
    ax.set_ylim([0.0, 0.6])
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_roc_pr_comparison(
    probs_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plots side-by-side AUROC and AUPRC curves for compared models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    colors = sns.color_palette("tab10", len(probs_dict))

    # AUROC
    for (name, p), color in zip(probs_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, p)
        score = auc(fpr, tpr)
        ax1.plot(fpr, tpr, lw=1.8, label=f"{display_name(name)} (AUC={score:.3f})", color=color)

    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC=0.500)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("(A) ROC Curves", weight="bold")
    ax1.legend(loc="lower right")

    # AUPRC
    pos_rate = float(np.mean(y_true))
    for (name, p), color in zip(probs_dict.items(), colors):
        precision, recall, _ = precision_recall_curve(y_true, p)
        score = average_precision_score(y_true, p)
        ax2.plot(recall, precision, lw=1.8, label=f"{display_name(name)} (AUPRC={score:.3f})", color=color)

    ax2.plot([0, 1], [pos_rate, pos_rate], "k--", lw=1, label=f"Chance ({pos_rate:.3f})")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("(B) Precision-Recall Curves (Primary)", weight="bold")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_coverage_rejection_curve(
    curve,
    target_alpha: float = 0.10,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Coverage-rejection curves from the conformal prediction sets.
    `curve` has one row per (Method, alpha) with the mean and std over the splits.
    Left: accuracy on the retained patients against the share deferred to a clinician.
    Right: share of all readmissions that are retained and flagged, against the same axis.
    Each point is one value of alpha; the target alpha is drawn larger.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    colors = {"Standard split conformal": "#1f77b4", "Mondrian (class-conditional)": "#d62728"}
    panels = [("retained_accuracy", "Accuracy on retained patients (%)", "(A) Accuracy after deferral"),
              ("readmissions_caught", "Readmissions retained and flagged (%)", "(B) Readmissions the model still catches")]

    for ax, (col, ylabel, title) in zip(axes, panels):
        for method, sub in curve.groupby("Method", sort=False):
            sub = sub.sort_values("deferred_share_mean")
            x = 100 * sub["deferred_share_mean"].values
            y = 100 * sub[f"{col}_mean"].values
            err = 100 * sub[f"{col}_std"].fillna(0).values
            ax.errorbar(x, y, yerr=err, fmt="o-", lw=1.8, ms=4.5, capsize=2.5, color=colors.get(method), label=method)
            alphas = sub["alpha"].values
            for i, (xi, yi, a) in enumerate(zip(x, y, alphas)):
                if np.isnan(yi):
                    continue
                # The label is placed on the side of the point that the curve does not pass through.
                # When the next point is close on the x axis, the label moves to the other side.
                j = i if i + 1 < len(x) else i - 1
                step = y[j + 1] - y[j] if len(x) > 1 else 0.0
                crowded = i + 1 < len(x) and x[i + 1] - xi < 5.0
                if abs(step) < 0.5:        # flat curve
                    offset, ha, va = ((0, 11), "center", "bottom") if crowded else ((5, 5), "left", "bottom")
                elif step > 0:             # rising curve
                    offset, ha, va = ((-6, 5), "right", "bottom") if crowded else ((6, -5), "left", "top")
                else:                      # falling curve
                    offset, ha, va = ((-6, -5), "right", "top") if crowded else ((6, 5), "left", "bottom")
                ax.annotate(f"{a:g}", (xi, yi), textcoords="offset points", xytext=offset, ha=ha, va=va,
                            fontsize=7.5, color=colors.get(method))
                if np.isclose(a, target_alpha):
                    ax.plot([xi], [yi], "o", ms=9, mfc="none", mec=colors.get(method), mew=1.6)
        ax.set_xlabel("Patients deferred to a clinician (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, weight="bold")
        ax.set_xlim(-4, 104)
        ax.legend(loc="best", title=r"point labels: $\alpha$")

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    return fig
