"""
Stage shared by all research questions: for every patient-level split, tune and fit the models
and store their predictions on the calibration and test sets.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from src.data.splitter import DatasetSplit, patient_level_split
from src.models.factory import get_model_pipeline
from src.models.tuning import get_tuned_params
from src.config import PRIMARY_SEED, TUNING_TRIALS
from src.utils.logging_utils import logger, log_step


@dataclass
class SplitRun:
    """Everything produced for one patient-level split."""
    split: DatasetSplit
    params: Dict[str, Dict[str, Any]]
    cv_auprc: Dict[str, float]
    p_cal: Dict[str, np.ndarray] = field(default_factory=dict)
    p_test: Dict[str, np.ndarray] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)      # fitted pipelines that are kept in memory

    @property
    def seed(self) -> int:
        return self.split.seed


def fit_all_splits(
    df_clean: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str],
    seeds: List[int],
    model_names: List[str],
    tune: bool = True,
    retune: bool = False,
    trials: Optional[Dict[str, int]] = None,
) -> List[SplitRun]:
    """
    For each seed: split the patients 60/20/20, tune every model on the training set
    (Optuna, GroupKFold), refit it on the whole training set and predict the calibration
    and test sets. Fitted pipelines are kept only for the primary split to limit memory;
    the reference model of the other splits is refitted when it is needed.
    """
    runs: List[SplitRun] = []
    for seed in seeds:
        with log_step(f"Split seed={seed}: tuning and fitting {len(model_names)} models"):
            split = patient_level_split(df_clean, num_cols + cat_cols, seed=seed)
            if tune:
                params, cv_auprc = get_tuned_params(
                    model_names, split.X_train, split.y_train, split.groups_train,
                    num_cols, cat_cols, seed=seed, trials=trials or TUNING_TRIALS, retune=retune,
                )
            else:
                params, cv_auprc = {m: {} for m in model_names}, {}
            run = SplitRun(split=split, params=params, cv_auprc=cv_auprc)
            for name in model_names:
                pipe = get_model_pipeline(name, num_cols, cat_cols, seed=seed, params=params[name])
                pipe.fit(split.X_train, split.y_train)
                run.p_cal[name] = pipe.predict_proba(split.X_cal)[:, 1]
                run.p_test[name] = pipe.predict_proba(split.X_test)[:, 1]
                if seed == PRIMARY_SEED or seed == seeds[0]:
                    run.models[name] = pipe
            runs.append(run)
    return runs


def choose_reference_model(runs: List[SplitRun], model_names: List[str]) -> str:
    """
    The reference model for RQ2 to RQ5 is the one with the highest cross-validated AUPRC on the
    training sets, averaged over the splits. Test data plays no part in this choice.
    """
    if not runs[0].cv_auprc:
        choice = "lightgbm" if "lightgbm" in model_names else model_names[0]
        logger.info(f"No tuning results available; reference model set to {choice}.")
        return choice
    mean_cv = {m: float(np.mean([r.cv_auprc[m] for r in runs])) for m in model_names}
    choice = max(mean_cv, key=mean_cv.get)
    logger.info("Mean cross-validated AUPRC on the training sets: "
                + ", ".join(f"{m} {v:.4f}" for m, v in mean_cv.items()))
    logger.info(f"Reference model for RQ2-RQ5: {choice}")
    return choice


def reference_pipeline(run: SplitRun, name: str, num_cols: List[str], cat_cols: List[str]) -> Any:
    """Returns the fitted pipeline of `name` for this split, fitting it again if it was not kept."""
    if name not in run.models:
        pipe = get_model_pipeline(name, num_cols, cat_cols, seed=run.seed, params=run.params[name])
        pipe.fit(run.split.X_train, run.split.y_train)
        run.models[name] = pipe
    return run.models[name]
