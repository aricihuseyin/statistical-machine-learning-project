"""
Data preprocessing, cleaning, and feature engineering.
"""

from typing import Tuple, List, Dict, Optional
import numpy as np
import pandas as pd
from src.config import (
    EXCLUDE_DISCHARGE_IDS,
    LEAKAGE_KEYWORDS,
    NUM_COLS,
    DROP_COLS,
    ID_CATEGORICAL_COLS,
    LAB_INFORMATIVE_COLS,
    TABLES_DIR,
)
from src.utils.logging_utils import logger

# ICD-9 grouping of diag_1..diag_3, following Table 2 of Strack et al. (2014).
ICD9_GROUPS = [
    ("Circulatory", "390-459, 785"),
    ("Respiratory", "460-519, 786"),
    ("Digestive", "520-579, 787"),
    ("Diabetes", "250.xx"),
    ("Injury", "800-999"),
    ("Musculoskeletal", "710-739"),
    ("Genitourinary", "580-629, 788"),
    ("Neoplasms", "140-239"),
    ("Other", "all remaining codes, including V and E codes"),
    ("Missing", "no code recorded"),
]


def icd9_group(code: object) -> str:
    """Maps a raw ICD-9 code to one of the clinical categories in ICD9_GROUPS."""
    if pd.isna(code):
        return "Missing"
    code_str = str(code).strip()
    if not code_str or code_str == "?":
        return "Missing"
    if code_str.startswith(("V", "E")):
        return "Other"
    try:
        val = float(code_str)
    except ValueError:
        return "Other"

    val_int = int(val)
    if (390 <= val_int <= 459) or val_int == 785:
        return "Circulatory"
    if (460 <= val_int <= 519) or val_int == 786:
        return "Respiratory"
    if (520 <= val_int <= 579) or val_int == 787:
        return "Digestive"
    if val_int == 250:
        return "Diabetes"
    if 800 <= val_int <= 999:
        return "Injury"
    if 710 <= val_int <= 739:
        return "Musculoskeletal"
    if (580 <= val_int <= 629) or val_int == 788:
        return "Genitourinary"
    if 140 <= val_int <= 239:
        return "Neoplasms"
    return "Other"


def leakage_discharge_ids(ids_mapping: Optional[Dict[str, pd.DataFrame]]) -> List[int]:
    """
    Returns the discharge_disposition_id values that make a readmission impossible
    (death or hospice), read from the descriptions in IDS_mapping.csv.
    """
    if not ids_mapping or "discharge_disposition_id" not in ids_mapping:
        logger.warning("IDS mapping unavailable; using the fallback list of discharge ids.")
        return list(EXCLUDE_DISCHARGE_IDS)

    table = ids_mapping["discharge_disposition_id"]
    hit = table["description"].str.lower().apply(lambda d: any(k in d for k in LEAKAGE_KEYWORDS))
    ids = sorted(table.loc[hit, "id"].tolist())
    for _, row in table[hit].iterrows():
        logger.info(f"  excluded discharge disposition {row['id']}: {row['description']}")
    if sorted(EXCLUDE_DISCHARGE_IDS) != ids:
        logger.warning(f"Ids from IDS_mapping.csv {ids} differ from the fallback list {EXCLUDE_DISCHARGE_IDS}.")
    return ids


def clean_and_prepare_data(
    df_raw: pd.DataFrame,
    ids_mapping: Optional[Dict[str, pd.DataFrame]] = None,
    save_tables: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Cleans the raw encounters and returns (df_clean, num_cols, cat_cols).
    Steps: removal of death/hospice discharges, binary target, ICD-9 grouping,
    age parsing, missing-value handling. Cohort counts, the missing-value table and
    the ICD-9 mapping are written to results/tables.
    """
    df = df_raw.copy()
    initial_len = len(df)
    summary = [("Encounters in the raw file", initial_len),
               ("Patients in the raw file", int(df["patient_nbr"].nunique()))]

    # Missing values per column, before any change (reported in the paper)
    missing = df.isna().mean().mul(100).round(2)
    missing = missing[missing > 0].sort_values(ascending=False)
    missing_table = pd.DataFrame({"column": missing.index, "missing (%)": missing.values})

    # 1. Logical leakage: remove encounters that ended in death or discharge to hospice
    exclude_ids = leakage_discharge_ids(ids_mapping)
    disposition = pd.to_numeric(df["discharge_disposition_id"], errors="coerce")
    mask_leakage = disposition.isin(exclude_ids)
    removed_leakage = int(mask_leakage.sum())
    df = df[~mask_leakage].copy()
    logger.info(
        f"Removed {removed_leakage:,} encounters due to logical leakage (death/hospice). "
        f"Remaining: {len(df):,} of {initial_len:,}"
    )
    summary += [("Excluded discharge disposition ids", " ".join(str(i) for i in exclude_ids)),
                ("Encounters removed (death or hospice)", removed_leakage),
                ("Encounters in the cohort", len(df)),
                ("Patients in the cohort", int(df["patient_nbr"].nunique()))]

    # 2. Target variable: readmission within 30 days (<30 = 1, otherwise = 0)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    pos_rate = df["y"].mean()
    logger.info(f"Target positive rate (<30 days readmission): {pos_rate:.3%}")
    summary += [("Readmitted within 30 days (%)", round(100 * pos_rate, 2)),
                ("Encounters per patient (mean)", round(len(df) / df["patient_nbr"].nunique(), 2))]

    # 3. ICD-9 clinical grouping of the three diagnosis columns
    n_codes = int(pd.unique(df[["diag_1", "diag_2", "diag_3"]].values.ravel()).size)
    summary.append(("Distinct ICD-9 codes in diag_1..diag_3", n_codes))
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col + "_grp"] = df[col].map(icd9_group)

    # 4. Age: bracket "[70-80)" -> midpoint 75; the coarse age_group is kept for the subgroup analysis only
    extracted = df["age"].astype(str).str.extract(r"\[(\d+)")
    df["age_num"] = extracted[0].astype(float) + 5.0
    df["age_group"] = pd.cut(
        df["age_num"],
        bins=[0, 40, 60, 80, 120],
        labels=["<40", "40-59", "60-79", "80+"],
        right=False,
    )

    # 5. Missing values
    # weight is missing for almost all encounters, so the value itself is dropped, but whether
    # it was recorded at all is kept as a feature because that pattern may carry information.
    df["weight_recorded"] = np.where(df["weight"].notna(), "Yes", "No")
    # For the two lab results a missing value means that the test was not ordered.
    for col in LAB_INFORMATIVE_COLS:
        df[col] = df[col].fillna("None").replace("", "None").replace("?", "None")
    # All other categorical gaps (race, payer_code, medical_specialty) become an explicit
    # "Missing" level inside the model pipeline, so no encounter is dropped.

    # 6. Id codes are categories, not quantities
    for col in ID_CATEGORICAL_COLS:
        df[col] = df[col].astype(str)

    # 7. Feature lists
    cat_cols = [c for c in df.columns if c not in DROP_COLS + NUM_COLS]
    logger.info(f"Features: {len(NUM_COLS)} numeric, {len(cat_cols)} categorical.")
    summary += [("Numeric features", len(NUM_COLS)), ("Categorical features", len(cat_cols))]

    if save_tables:
        pd.DataFrame(summary, columns=["item", "value"]).to_csv(TABLES_DIR / "data_cohort_summary.csv", index=False)
        missing_table.to_csv(TABLES_DIR / "data_missing_values.csv", index=False)
        icd = pd.DataFrame(ICD9_GROUPS, columns=["category", "ICD-9 codes"])
        for col in ["diag_1", "diag_2", "diag_3"]:
            share = df[col + "_grp"].value_counts(normalize=True).mul(100).round(2)
            icd[f"{col} (%)"] = icd["category"].map(share).fillna(0.0)
        icd.to_csv(TABLES_DIR / "data_icd9_mapping.csv", index=False)

    return df, NUM_COLS, cat_cols
