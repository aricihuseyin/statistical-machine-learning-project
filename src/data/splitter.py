"""
Patient-level data splitting (no patient appears in more than one split).
"""

from dataclasses import dataclass
from typing import List
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from src.config import PRIMARY_SEED, TRAIN_RATIO, CALIBRATION_RATIO, TEST_RATIO
from src.utils.logging_utils import logger


@dataclass
class DatasetSplit:
    seed: int
    df_train: pd.DataFrame
    df_cal: pd.DataFrame
    df_test: pd.DataFrame
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_cal: pd.DataFrame
    y_cal: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    groups_train: np.ndarray
    groups_cal: np.ndarray
    groups_test: np.ndarray


def patient_level_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    seed: int = PRIMARY_SEED,
) -> DatasetSplit:
    """
    Patient-level split into training (60%), calibration (20%) and test (20%) sets.
    Stops with an error if a patient ends up in two sets.
    """
    groups = df["patient_nbr"].values

    # Test set: 20% of the patients
    gss_test = GroupShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(df, groups=groups))
    df_trainval = df.iloc[trainval_idx]
    df_test = df.iloc[test_idx]

    # The remaining 80% is split into training and calibration (0.25 of 80% = 20%)
    cal_relative_ratio = CALIBRATION_RATIO / (TRAIN_RATIO + CALIBRATION_RATIO)
    gss_cal = GroupShuffleSplit(
        n_splits=1, test_size=cal_relative_ratio, random_state=seed
    )
    train_idx, cal_idx = next(
        gss_cal.split(df_trainval, groups=df_trainval["patient_nbr"])
    )
    df_train = df_trainval.iloc[train_idx]
    df_cal = df_trainval.iloc[cal_idx]

    # No patient may appear in two sets
    p_tr = set(df_train["patient_nbr"])
    p_ca = set(df_cal["patient_nbr"])
    p_te = set(df_test["patient_nbr"])

    overlap_tr_ca = p_tr & p_ca
    overlap_tr_te = p_tr & p_te
    overlap_ca_te = p_ca & p_te

    if overlap_tr_ca or overlap_tr_te or overlap_ca_te:
        raise ValueError(
            f"Patient overlap between splits: "
            f"train-cal: {len(overlap_tr_ca)}, train-test: {len(overlap_tr_te)}, cal-test: {len(overlap_ca_te)}"
        )

    logger.info(
        f"[Split seed={seed}] Train: {len(df_train):,} encounters ({df_train['patient_nbr'].nunique():,} patients, {df_train['y'].mean():.2%} pos) | "
        f"Cal: {len(df_cal):,} encounters ({df_cal['patient_nbr'].nunique():,} patients, {df_cal['y'].mean():.2%} pos) | "
        f"Test: {len(df_test):,} encounters ({df_test['patient_nbr'].nunique():,} patients, {df_test['y'].mean():.2%} pos)"
    )

    return DatasetSplit(
        seed=seed,
        df_train=df_train,
        df_cal=df_cal,
        df_test=df_test,
        X_train=df_train[feature_cols],
        y_train=df_train["y"].values,
        X_cal=df_cal[feature_cols],
        y_cal=df_cal["y"].values,
        X_test=df_test[feature_cols],
        y_test=df_test["y"].values,
        groups_train=df_train["patient_nbr"].values,
        groups_cal=df_cal["patient_nbr"].values,
        groups_test=df_test["patient_nbr"].values,
    )
