# Predicting 30-Day Hospital Readmission in Patients with Diabetes

Statistical Machine Learning, PhD term project. Hüseyin Arıcı (26801303001).

The project asks how far a readmission model can be trusted beyond its AUROC. It answers five research questions on the Diabetes 130-US Hospitals data (UCI id 296):

| | Question | Main outputs |
|---|---|---|
| RQ1 | How well do six models discriminate? | AUPRC (primary) and AUROC with 95% patient-level bootstrap CIs, mean ± std over 5 splits, paired differences |
| RQ2 | Are the probabilities calibrated, and do Platt scaling and isotonic regression help? What do class re-weighting and SMOTE do? | Brier, ECE, calibration slope and intercept, O/E, reliability diagrams |
| RQ3 | Do discrimination and calibration differ by age group, sex, race and admission type? | Subgroup table with intervals, calibration grid |
| RQ4 | What do conformal prediction sets look like at a 10% error rate, and what happens when uncertain patients are deferred? | Standard and Mondrian coverage, selective prediction table, coverage-rejection curve |
| RQ5 | Which variables drive the predictions, and how stable is that ranking? | SHAP importance; Jaccard and Kendall tau across bootstrap refits, splits and models |

The assignment text is in `docs/Project_Guidelines.pdf`.

## How to reproduce

Python 3.12 or newer (the pinned versions of numpy, scipy, xgboost and shap require it). The results in this repository were produced with Python 3.14 and the versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python main.py
```

`python main.py` runs everything: data loading, preprocessing, five patient-level splits, tuning, the six models and RQ1 to RQ5. It writes the tables to `results/tables/` and the figures to `results/figures/`.

| Command | What it does | Time on a 14-core laptop CPU |
|---|---|---|
| `python main.py` | Full study. Reuses the cached Optuna results in `results/tables/tuned_hyperparameters.json` | about 7 to 25 minutes, depending on the load of the machine |
| `python main.py --retune` | Full study, hyperparameter search repeated from scratch | about 70 to 90 minutes |
| `python main.py --fast` | Check that everything runs: 2 models, 2 splits, short search. It overwrites the files in `results/`, including the cached search results in `tuned_hyperparameters.json`, so run it on a copy of the project folder | about 4 minutes |
| `python main.py --seeds 3` | Full study on the first 3 of the 5 patient-level splits (1 to 5) | |
| `python main.py --no-tune` | Default hyperparameters, no search. LightGBM is then used as the reference model | |
| `python main.py --rq rq4` | One research question only (the models are always fitted first) | |
| `python main.py --force-download` | Fetch the data with `ucimlrepo` instead of using `data/diabetic_data.csv` | |

All random seeds are fixed (`src/config.py`), including the Optuna sampler.

The notebook `SML_Project.ipynb` runs the same steps one by one and shows every table and figure. It is stored with its outputs. To run it again, install `notebook` and execute all cells from the project folder.

## Data

- `data/diabetic_data.csv`: the raw encounters as written by `ucimlrepo.fetch_ucirepo(id=296)` (101,766 rows). If the file is missing, the pipeline fetches it.
- `data/IDS_mapping.csv`: the description of the id codes, shipped with the dataset. If the file is missing, it is extracted from the UCI archive.

## Methodological decisions

These are the points the assignment says will be checked. Each one names the place in the code.

| Point | What is done | Where |
|---|---|---|
| Patient-level splitting | Patients, not encounters, are split 60/20/20 into training, calibration and test sets with `GroupShuffleSplit` on `patient_nbr`. The code stops if a patient appears in two sets. | `src/data/splitter.py` |
| Logical leakage | Discharge dispositions whose description in `IDS_mapping.csv` contains "expired" or "hospice" are removed (ids 11, 13, 14, 19, 20, 21; 2,423 encounters). | `src/data/preprocessor.py`, `src/data/loader.py` |
| Missing data | `weight` (97% missing) is dropped but an indicator "weight recorded" is kept. For `max_glu_serum` and `A1Cresult` a missing value means the test was not ordered and is its own level. Other categorical gaps become a "Missing" level. No encounter is dropped. Table: `results/tables/data_missing_values.csv`. | `src/data/preprocessor.py`, `src/models/pipelines.py` |
| Class imbalance | The models are trained on the original class proportions. The effect of class re-weighting (the weights of `class_weight='balanced'`, passed as sample weights) and of SMOTE-NC on calibration is measured in RQ2. SMOTE-NC is run on the original variables before one-hot encoding and touches the training set only. | `src/experiments/rq2_calibration.py` |
| Diagnosis codes | The 912 ICD-9 codes of `diag_1` to `diag_3` (913 distinct values with the missing entry) are grouped into ten clinical categories after Strack et al. (2014). Mapping and shares: `results/tables/data_icd9_mapping.csv`. | `src/data/preprocessor.py` |
| Separate calibration set | Platt scaling, isotonic regression and the conformal thresholds are fitted on the calibration set only; the base model is frozen. | `src/calibration/calibrator.py`, `src/uncertainty/conformal.py` |
| Reproducibility | Fixed seeds; every result is reported as mean ± std over five different patient-level splits (seeds 42, 123, 456, 789, 999). | `src/config.py`, `src/experiments/fitting.py` |
| Preprocessing inside the pipeline | Imputation, scaling and one-hot encoding are steps of each model pipeline and are fitted on the training set of a split. | `src/models/pipelines.py` |
| Tuning | Optuna (seeded TPE) with patient-level `GroupKFold` on the training set of each split; objective AUPRC. | `src/models/tuning.py` |
| Choice of the reference model | Highest cross-validated AUPRC on the training sets, averaged over the splits. The test sets are not used for this. | `src/experiments/fitting.py` |

Libraries named in the assignment and where they are used: `ucimlrepo` (data loading), `optuna` and `GroupKFold` (tuning), `CalibratedClassifierCV` (RQ2), `fairlearn.MetricFrame` (RQ3), `mapie` (RQ4, check of the split conformal sets), `shap` (RQ5), `xgboost`, `lightgbm`.

## Results

All numbers below are in `results/tables/`. Values with ± are mean and standard deviation over the five patient-level splits.

### RQ1: discrimination

| Model | AUPRC, primary split [95% CI] | AUPRC, 5 splits | AUROC, 5 splits |
|---|---|---|---|
| Logistic regression (L2) | 0.2197 [0.2006, 0.2410] | 0.2163 ± 0.0080 | 0.6642 ± 0.0046 |
| Logistic regression (L1) | 0.2191 [0.1999, 0.2406] | 0.2161 ± 0.0084 | 0.6651 ± 0.0058 |
| Random forest | 0.2310 [0.2104, 0.2548] | 0.2298 ± 0.0018 | 0.6754 ± 0.0044 |
| LightGBM (reference) | 0.2437 [0.2217, 0.2702] | 0.2368 ± 0.0070 | 0.6767 ± 0.0055 |
| XGBoost | 0.2382 [0.2180, 0.2643] | 0.2360 ± 0.0048 | 0.6769 ± 0.0053 |
| MLP | 0.2225 [0.2022, 0.2480] | 0.2214 ± 0.0089 | 0.6688 ± 0.0051 |

The prevalence, and therefore the chance level of AUPRC, is 0.114. LightGBM and XGBoost cannot be separated: on the primary split the paired difference is 0.0055 (95% CI [0.0012, 0.0093]), but LightGBM is higher in only two of the five splits and the means differ by 0.0008. LightGBM is better than logistic regression and the MLP in all five splits and than the random forest in four, by about 0.02 AUPRC over logistic regression.

### RQ2: calibration (LightGBM)

| Variant | Brier | ECE | Slope | Intercept | O/E | AUPRC |
|---|---|---|---|---|---|---|
| Uncalibrated | 0.0948 ± 0.0016 | 0.0039 ± 0.0013 | 1.056 ± 0.046 | 0.100 ± 0.079 | 0.994 ± 0.019 | 0.2368 ± 0.0070 |
| Platt scaling | 0.0948 ± 0.0016 | 0.0047 ± 0.0008 | 0.998 ± 0.051 | -0.026 ± 0.071 | 0.982 ± 0.023 | 0.2368 ± 0.0070 |
| Isotonic regression | 0.0950 ± 0.0017 | 0.0045 ± 0.0013 | 0.930 ± 0.045 | -0.157 ± 0.069 | 0.981 ± 0.024 | 0.2268 ± 0.0064 |
| Class re-weighting | 0.2131 ± 0.0055 | 0.3339 ± 0.0097 | 1.059 ± 0.071 | -1.981 ± 0.040 | 0.253 ± 0.007 | 0.2298 ± 0.0066 |
| SMOTE-NC | 0.1093 ± 0.0071 | 0.0843 ± 0.0310 | 0.666 ± 0.060 | -1.110 ± 0.186 | 0.583 ± 0.088 | 0.1855 ± 0.0105 |

The model is calibrated as it is, and recalibration brings no measurable gain. Class re-weighting makes the predicted risks about four times too high. SMOTE-NC harms both calibration and discrimination.

### RQ3: subgroups (LightGBM)

- Discrimination falls with age: AUROC 0.768 ± 0.033 under 40, 0.688 ± 0.015 at 40 to 59, 0.667 ± 0.003 at 60 to 79 and 0.632 ± 0.014 at 80 and above.
- Calibration in the large (observed / expected) is between 0.97 and 1.01 in every subgroup with more than a thousand test encounters.
- Sex and admission type show no difference beyond the variation between splits.
- The Asian (122 test encounters), Hispanic (371) and "Other" (298) groups are too small for a conclusion; the AUROC interval of the Asian group runs from 0.48 to 0.84.

### RQ4: conformal prediction at alpha = 0.10 (LightGBM)

| | Standard split conformal | Mondrian (class-conditional) |
|---|---|---|
| Marginal coverage (%) | 90.23 ± 0.35 | 89.98 ± 0.29 |
| Coverage of readmitted patients (%) | 13.54 ± 1.64 | 89.26 ± 1.09 |
| Coverage of non-readmitted patients (%) | 100.00 ± 0.00 | 90.07 ± 0.39 |
| Patients with a single-class set (%) | 95.75 ± 0.58 | 35.47 ± 1.06 |
| Deferred to a clinician (%) | 4.25 ± 0.58 | 64.53 ± 1.06 |
| Accuracy on retained patients (%) | 89.80 ± 0.31 | 71.74 ± 1.00 |
| PPV of a readmission flag among retained (%) | 100.00 (only 3 of 5 splits have a flag, one patient each) | 26.78 ± 0.53 |
| All readmissions retained and flagged (%) | 0.03 ± 0.02 | 28.54 ± 1.43 |

Standard conformal prediction reaches 90% marginal coverage by predicting "not readmitted" for almost everyone. The Mondrian variant covers both classes, at the price of deferring about two thirds of the patients.

### RQ5: SHAP importance and stability (LightGBM)

Most influential variables (mean |SHAP|, summed over the levels of each variable): `number_inpatient` 0.288, `discharge_disposition_id` 0.217, `age_num` 0.068, `number_diagnoses` 0.055, `payer_code` 0.054.

| Rankings compared | Top-10 Jaccard | Kendall tau |
|---|---|---|
| 30 bootstrap refits of LightGBM (training patients resampled, same seed) | 0.685 ± 0.118 | 0.398 ± 0.154 |
| LightGBM in the five splits | 0.758 ± 0.078 | 0.558 ± 0.101 |
| The six models on the same test encounters | 0.565 ± 0.176 | 0.294 ± 0.204 |

Only `number_inpatient` and `discharge_disposition_id` are in the top 10 of all six models.

## Repository layout

```
main.py                     single command that runs the whole study
SML_Project.ipynb           the same steps as a notebook, stored with outputs
requirements.txt            pinned versions
data/                       diabetic_data.csv, IDS_mapping.csv
results/tables/             CSV tables (data_*, rq1_* ... rq5_*, tuned_hyperparameters.json)
results/figures/            PNG figures (300 dpi)
paper/                      IEEE conference paper (PDF)
presentation/               slides
docs/                       project guidelines (assignment text)
src/
  config.py                 paths, seeds, column lists, settings
  data/                     loader.py, preprocessor.py, splitter.py
  models/                   pipelines.py (preprocessing), factory.py (six models), tuning.py (Optuna)
  calibration/              calibrator.py (Platt scaling, isotonic regression)
  evaluation/               metrics.py, bootstrap.py, visualization.py
  fairness/                 subgroup.py (fairlearn MetricFrame)
  uncertainty/              conformal.py (split and Mondrian conformal prediction)
  explainability/           shap_analysis.py
  experiments/              fitting.py (splits, tuning, fitting), rq1 ... rq5
```

## References

- B. Strack et al., "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," BioMed Research International, 2014.
- Dataset: Diabetes 130-US Hospitals for Years 1999-2008, UCI Machine Learning Repository, id 296 (CC BY 4.0).
