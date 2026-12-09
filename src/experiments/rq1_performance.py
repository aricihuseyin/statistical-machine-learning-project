"""
Experiment runner for RQ1: discrimination of the six models.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from src.evaluation.bootstrap import evaluate_model_with_ci, paired_bootstrap_difference
from src.evaluation.metrics import evaluate_all_metrics, mean_std
from src.evaluation.visualization import plot_roc_pr_comparison
from src.experiments.fitting import SplitRun
from src.config import FIGURES_DIR, TABLES_DIR, BOOTSTRAP_ROUNDS
from src.utils.logging_utils import logger, log_step


def run_rq1_experiment(
    runs: List[SplitRun],
    model_names: List[str],
    reference: str,
    n_boot: int = BOOTSTRAP_ROUNDS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    RQ1 outputs:
    - rq1_model_comparison.csv: primary split, AUPRC/AUROC/Brier/ECE with 95% patient-level bootstrap CIs.
    - rq1_multiseed_summary.csv: mean +/- std over all patient-level splits.
    - rq1_paired_differences.csv: paired bootstrap of the reference model minus every other model.
    - rq1_tuned_hyperparameters.csv: parameters chosen by Optuna on the primary split and CV AUPRC.
    - rq1_roc_pr_curves.png
    """
    with log_step("RQ1: Model Performance and Discrimination Comparison"):
        primary = runs[0]
        split = primary.split

        # Primary split with confidence intervals
        rows = []
        for name in model_names:
            ci = evaluate_model_with_ci(split.y_test, primary.p_test[name], split.groups_test,
                                        model_name=name, n_boot=n_boot, seed=split.seed).set_index("Metric")
            fmt = lambda m: f"{ci.loc[m, 'Estimate']:.4f} [{ci.loc[m, '95% CI Lower']:.4f}, {ci.loc[m, '95% CI Upper']:.4f}]"
            rows.append({"Model": name, "AUPRC (Primary)": fmt("AUPRC"), "AUROC": fmt("AUROC"),
                         "Brier Score": fmt("Brier"), "ECE": fmt("ECE")})
        table = pd.DataFrame(rows)
        table.to_csv(TABLES_DIR / "rq1_model_comparison.csv", index=False)

        # All splits: mean +/- std
        per_split = []
        for run in runs:
            for name in model_names:
                m = evaluate_all_metrics(run.split.y_test, run.p_test[name])
                per_split.append({"Seed": run.seed, "Model": name, **m})
        per_split = pd.DataFrame(per_split)
        per_split.round(6).to_csv(TABLES_DIR / "rq1_metrics_by_split.csv", index=False)
        summary = pd.DataFrame([{
            "Model": name,
            "Splits (N)": int((per_split["Model"] == name).sum()),
            "AUPRC (Mean +/- Std)": mean_std(per_split.loc[per_split["Model"] == name, "AUPRC"]),
            "AUROC (Mean +/- Std)": mean_std(per_split.loc[per_split["Model"] == name, "AUROC"]),
            "Brier (Mean +/- Std)": mean_std(per_split.loc[per_split["Model"] == name, "Brier"]),
            "ECE (Mean +/- Std)": mean_std(per_split.loc[per_split["Model"] == name, "ECE"]),
        } for name in model_names])
        summary.to_csv(TABLES_DIR / "rq1_multiseed_summary.csv", index=False)

        # Paired differences against the reference model (primary split)
        diff_rows = []
        for name in model_names:
            if name == reference:
                continue
            row = {"Comparison": f"{reference} - {name}"}
            for label, fn in (("AUPRC", average_precision_score), ("AUROC", roc_auc_score)):
                d = paired_bootstrap_difference(split.y_test, primary.p_test[reference], primary.p_test[name],
                                                split.groups_test, fn, n_boot=n_boot, seed=split.seed)
                row[f"Delta {label}"] = round(d["diff"], 4)
                row[f"Delta {label} 95% CI"] = f"[{d['ci_lower']:.4f}, {d['ci_upper']:.4f}]"
                row[f"Delta {label} > 0 (share of resamples)"] = round(d["share_positive"], 3)
            # how often the reference wins across the independent splits
            wins = sum(evaluate_all_metrics(r.split.y_test, r.p_test[reference])["AUPRC"]
                       > evaluate_all_metrics(r.split.y_test, r.p_test[name])["AUPRC"] for r in runs)
            row["Splits where reference has higher AUPRC"] = f"{wins} of {len(runs)}"
            diff_rows.append(row)
        diffs = pd.DataFrame(diff_rows)
        diffs.to_csv(TABLES_DIR / "rq1_paired_differences.csv", index=False)

        # Hyperparameters chosen on the primary split and CV scores over the splits
        if primary.cv_auprc:
            pd.DataFrame([{
                "Model": name,
                "Tuned parameters (primary split)": str(primary.params[name]),
                "CV AUPRC on training sets (Mean +/- Std)": mean_std([r.cv_auprc[name] for r in runs]),
            } for name in model_names]).to_csv(TABLES_DIR / "rq1_tuned_hyperparameters.csv", index=False)

        plot_roc_pr_comparison(probs_dict={m: primary.p_test[m] for m in model_names}, y_true=split.y_test,
                               save_path=FIGURES_DIR / "rq1_roc_pr_curves.png")
        logger.info(f"Saved RQ1 tables and figure ({len(runs)} splits).")
        return table, summary, diffs
