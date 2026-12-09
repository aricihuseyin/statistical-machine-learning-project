"""
Main entry point: runs the whole study with a single command.

    python main.py              full run: 6 models, 5 patient-level splits, Optuna tuning
    python main.py --fast       quick check: 2 models, 2 splits, short search and few bootstrap rounds
    python main.py --no-tune    skip the hyperparameter search and use the default parameters
    python main.py --retune     ignore the cached search results and tune again
    python main.py --seeds 3    use only the first 3 of the 5 patient-level splits
    python main.py --rq rq4     run one research question (the models are fitted first)
    python main.py --force-download   fetch the data with ucimlrepo

Statistical Machine Learning, PhD term project.
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.loader import load_raw_data, load_ids_mapping
from src.data.preprocessor import clean_and_prepare_data
from src.fairness.subgroup import set_admission_labels
from src.experiments.fitting import fit_all_splits, choose_reference_model
from src.experiments.rq1_performance import run_rq1_experiment
from src.experiments.rq2_calibration import run_rq2_experiment
from src.experiments.rq3_subgroups import run_rq3_experiment
from src.experiments.rq4_conformal import run_rq4_experiment
from src.experiments.rq5_explainability import run_rq5_experiment
from src.config import (
    SPLIT_SEEDS, MODEL_NAMES, FAST_MODEL_NAMES, TUNING_TRIALS, BOOTSTRAP_ROUNDS,
    SUBGROUP_BOOTSTRAP_ROUNDS, SHAP_REFIT_ROUNDS, FIGURES_DIR, TABLES_DIR,
)
from src.utils.logging_utils import logger, log_step

RQS = ["rq1", "rq2", "rq3", "rq4", "rq5"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="30-day hospital readmission in patients with diabetes: full experimental pipeline"
    )
    parser.add_argument("--rq", default="all", choices=["all"] + RQS,
                        help="Research question to run (default: all). Models are always fitted first.")
    parser.add_argument("--fast", action="store_true",
                        help="Quick check with 2 models, 2 splits, a short search and few bootstrap rounds")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Number of patient-level splits (1 to 5; default 5, or 2 with --fast)")
    parser.add_argument("--no-tune", action="store_true", help="Use default hyperparameters instead of Optuna")
    parser.add_argument("--retune", action="store_true", help="Ignore cached Optuna results and search again")
    parser.add_argument("--force-download", action="store_true",
                        help="Fetch the dataset with ucimlrepo instead of using the local copy")
    return parser.parse_args(argv)


def show(title: str, table: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print(f" {title}")
    print("=" * 100)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(table.to_string(index=False))


def run_pipeline(args) -> dict:
    """Runs the selected parts of the study and returns the result tables."""
    start = time.time()
    n_seeds = args.seeds if args.seeds is not None else (2 if args.fast else 5)
    seeds = SPLIT_SEEDS[:max(1, min(n_seeds, len(SPLIT_SEEDS)))]
    model_names = FAST_MODEL_NAMES if args.fast else MODEL_NAMES
    trials = {m: (3 if args.fast else TUNING_TRIALS[m]) for m in model_names}
    n_boot = 100 if args.fast else BOOTSTRAP_ROUNDS
    n_boot_subgroup = 50 if args.fast else SUBGROUP_BOOTSTRAP_ROUNDS
    n_refit = 5 if args.fast else SHAP_REFIT_ROUNDS
    selected = RQS if args.rq == "all" else [args.rq]

    print("=" * 100)
    print(" Predicting 30-Day Hospital Readmission in Patients with Diabetes")
    print("=" * 100)
    print(f"Research questions: {', '.join(selected)} | models: {', '.join(model_names)}")
    print(f"Patient-level splits (seeds): {seeds} | tuning: {'off' if args.no_tune else trials}")
    print(f"Results directory: {TABLES_DIR.parent}\n")

    with log_step("Data loading"):
        df_raw = load_raw_data(force_download=args.force_download)
        ids_mapping = load_ids_mapping()
        set_admission_labels(ids_mapping)

    with log_step("Preprocessing: leakage removal, target, ICD-9 grouping, missing values"):
        df_clean, num_cols, cat_cols = clean_and_prepare_data(df_raw, ids_mapping)

    runs = fit_all_splits(df_clean, num_cols, cat_cols, seeds, model_names,
                          tune=not args.no_tune, retune=args.retune, trials=trials)
    reference = choose_reference_model(runs, model_names)

    # Sizes of the three sets in every split (reported in the paper)
    pd.DataFrame([{
        "Seed": r.seed,
        **{f"{name} {what}": value
           for name, part in (("Train", r.split.df_train), ("Calibration", r.split.df_cal), ("Test", r.split.df_test))
           for what, value in (("encounters", len(part)), ("patients", part["patient_nbr"].nunique()),
                               ("positive (%)", round(100 * part["y"].mean(), 2)))},
    } for r in runs]).to_csv(TABLES_DIR / "data_split_sizes.csv", index=False)

    out = {"reference": reference}
    if "rq1" in selected:
        table, summary, diffs = run_rq1_experiment(runs, model_names, reference, n_boot=n_boot)
        out.update(rq1_table=table, rq1_summary=summary, rq1_differences=diffs)
        show("RQ1: discrimination on the primary split (95% patient-level bootstrap CI)", table)
        show(f"RQ1: mean +/- std over {len(runs)} patient-level splits", summary)
        show(f"RQ1: paired bootstrap differences, {reference} minus each model (primary split)", diffs)
    if "rq2" in selected:
        summary, _ = run_rq2_experiment(runs, reference, num_cols, cat_cols)
        out.update(rq2_summary=summary)
        show(f"RQ2: calibration of {reference}, mean +/- std over {len(runs)} splits", summary)
    if "rq3" in selected:
        summary = run_rq3_experiment(runs, reference, n_boot=n_boot_subgroup)
        out.update(rq3_summary=summary)
        show(f"RQ3: subgroups, {reference}, mean +/- std over {len(runs)} splits", summary)
    if "rq4" in selected:
        coverage, selective, curve = run_rq4_experiment(runs, reference, num_cols, cat_cols)
        out.update(rq4_coverage=coverage, rq4_selective=selective, rq4_curve=curve)
        show("RQ4: conformal prediction sets at alpha = 0.10", coverage)
        show("RQ4: selective prediction (patients without a singleton set are deferred)", selective)
    if "rq5" in selected:
        top, stability, cross = run_rq5_experiment(runs, reference, model_names, num_cols, cat_cols, n_boot=n_refit)
        out.update(rq5_top=top, rq5_stability=stability, rq5_cross=cross)
        show(f"RQ5: most influential variables for {reference}", top.head(10))
        show("RQ5: stability of the top-10 ranking", stability)

    minutes = (time.time() - start) / 60
    print("\n" + "=" * 100)
    print(f" Pipeline finished in {minutes:.1f} minutes")
    print(f" Figures: {FIGURES_DIR}")
    print(f" Tables : {TABLES_DIR}")
    print("=" * 100)
    return out


if __name__ == "__main__":
    run_pipeline(parse_args())
