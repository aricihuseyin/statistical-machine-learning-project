"""
Configuration and constants for the SML Hospital Readmission Project.
"""

from pathlib import Path

# Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# Dataset details
UCI_DATASET_ID = 296
RAW_CSV_NAME = "diabetic_data.csv"
RAW_DATA_PATH = DATA_DIR / RAW_CSV_NAME
IDS_MAPPING_PATH = DATA_DIR / "IDS_mapping.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"

# Seeds for reproducibility: five different patient-level splits
PRIMARY_SEED = 42
SPLIT_SEEDS = [42, 123, 456, 789, 999]

# Logical leakage control.
# Encounters that end in death or hospice cannot be readmitted. The ids are derived at run time
# from the descriptions in IDS_mapping.csv (any discharge disposition whose description contains
# one of the keywords below). The list is only a fallback for when the mapping file is unavailable,
# and the two are compared when the mapping is read.
LEAKAGE_KEYWORDS = ("expired", "hospice")
EXCLUDE_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]

# Column definitions
ID_COLS = ["encounter_id", "patient_nbr"]

NUM_COLS = [
    "age_num",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

DROP_COLS = [
    "weight",
    "readmitted",
    "y",
    "age",
    "diag_1",
    "diag_2",
    "diag_3",
    "age_group",
] + ID_COLS

ID_CATEGORICAL_COLS = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

LAB_INFORMATIVE_COLS = ["max_glu_serum", "A1Cresult"]

# Target split proportions (patient-level)
TRAIN_RATIO = 0.60
CALIBRATION_RATIO = 0.20
TEST_RATIO = 0.20

# Models (RQ1)
MODEL_NAMES = ["logreg_l2", "logreg_l1", "random_forest", "lightgbm", "xgboost", "mlp"]
FAST_MODEL_NAMES = ["logreg_l2", "lightgbm"]

# Hyperparameter search: Optuna (TPE) with patient-level GroupKFold on the training set of each split
TUNING_FOLDS = 3
TUNING_TRIALS = {
    "logreg_l2": 10,
    "logreg_l1": 10,
    "random_forest": 8,
    "lightgbm": 20,
    "xgboost": 20,
    "mlp": 6,
}
TUNED_PARAMS_PATH = TABLES_DIR / "tuned_hyperparameters.json"

# Evaluation settings
BOOTSTRAP_ROUNDS = 500            # patient-level bootstrap for confidence intervals
SUBGROUP_BOOTSTRAP_ROUNDS = 300
CONFORMAL_ALPHA = 0.10
ALPHA_GRID = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
MIN_SUBGROUP_SIZE = 50

# Explainability settings (RQ5)
SHAP_EVAL_ROWS = 1000             # test encounters explained for the reference model
SHAP_CROSS_MODEL_ROWS = 300       # same test encounters explained for every model
SHAP_BACKGROUND_ROWS = 100        # training encounters used as background where one is needed
SHAP_REFIT_ROUNDS = 30            # bootstrap refits of the reference model
SHAP_TOP_K = 10
