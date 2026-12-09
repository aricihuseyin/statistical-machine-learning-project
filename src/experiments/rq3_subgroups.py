"""
Experiment runner for RQ3: discrimination and calibration by age group, sex, race and admission type.
"""

from typing import List
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.fairness.subgroup import run_subgroup_analysis, plot_subgroup_calibration_grid, subgroup_series, SENSITIVE_COLS
from src.evaluation.bootstrap import patient_bootstrap_ci
from src.evaluation.metrics import observed_expected_ratio, mean_std
from src.experiments.fitting import SplitRun
from src.config import FIGURES_DIR, TABLES_DIR, SUBGROUP_BOOTSTRAP_ROUNDS
from src.utils.logging_utils import logger, log_step


def run_rq3_experiment(
    runs: List[SplitRun],
    reference: str,
    n_boot: int = SUBGROUP_BOOTSTRAP_ROUNDS,
) -> pd.DataFrame:
    """
    RQ3 outputs:
    - rq3_subgroup_metrics.csv: per subgroup, mean +/- std over the splits and, for the primary split,
      95% patient-level bootstrap CIs of AUROC and of the observed/expected ratio.
    - rq3_subgroup_by_split.csv: the underlying values.
    - rq3_subgroup_calibration_grid.png (primary split).
    The probabilities are those of the reference model without recalibration.
    """
    with log_step("RQ3: Subgroup Consistency"):
        frames = []
        for run in runs:
            df = run_subgroup_analysis(run.split.df_test, run.split.y_test, run.p_test[reference])
            df.insert(0, "Seed", run.seed)
            frames.append(df)
        by_split = pd.concat(frames, ignore_index=True)
        by_split.round(6).to_csv(TABLES_DIR / "rq3_subgroup_by_split.csv", index=False)

        primary = runs[0]
        split, p_test = primary.split, primary.p_test[reference]
        rows = []
        for col in SENSITIVE_COLS:
            series = subgroup_series(split.df_test, col)
            groups_in_all = [g for g, sub in by_split[by_split["Attribute"] == col].groupby("Subgroup")
                             if sub["Seed"].nunique() == len(runs)]
            for group in sorted(groups_in_all):
                sub = by_split[(by_split["Attribute"] == col) & (by_split["Subgroup"] == group)]
                mask = (series == group).values
                row = {
                    "Attribute": col, "Subgroup": group,
                    "Count (primary split)": int(mask.sum()),
                    "Readmitted (primary split)": int(split.y_test[mask].sum()),
                    "Prevalence": mean_std(sub["Prevalence"]),
                    "AUROC": mean_std(sub["AUROC"]),
                    "AUPRC": mean_std(sub["AUPRC"]),
                    "Brier": mean_std(sub["Brier"]),
                    "ECE": mean_std(sub["ECE"]),
                    "O/E": mean_std(sub["O_E"], digits=3),
                }
                # Uncertainty within the primary split: resample the patients of this subgroup
                for label, fn, digits in (("AUROC", roc_auc_score, 4), ("O/E", observed_expected_ratio, 3)):
                    ci = patient_bootstrap_ci(split.y_test[mask], p_test[mask], split.groups_test[mask], fn,
                                              n_boot=n_boot, seed=split.seed)
                    row[f"{label} 95% CI (primary split)"] = f"[{ci['ci_lower']:.{digits}f}, {ci['ci_upper']:.{digits}f}]"
                rows.append(row)
        summary = pd.DataFrame(rows)
        summary.to_csv(TABLES_DIR / "rq3_subgroup_metrics.csv", index=False)

        plot_subgroup_calibration_grid(split.df_test, split.y_test, p_test,
                                       save_path=FIGURES_DIR / "rq3_subgroup_calibration_grid.png")
        logger.info("Saved RQ3 tables and calibration grid.")
        return summary
