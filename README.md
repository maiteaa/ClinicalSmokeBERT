# ClinicalSmokeBERT: Smoking Status Classification from Clinical Free Text

NLP pipeline developed by Toheeb Sodiq and Maite Arribas (Imperial College London) to identify patients' smoking status from free-text clinical notes in the electronic health record. Each note is classified into one of five NHS categories. The predictions are combined with structured EHR data and used to estimate smoking prevalence across the Trust and to explore factors associated with recorded smoking. 

**This repo does not contain any data; it only shares the code for anyone interested.**

The best-performing model is a fine-tuned ClinicalBERT classifier, referred to below as **ClinicalSmokeBERT**.

---

## Smoking status categories

| Label | Category |
|------:|----------|
| 0 | Unknown |
| 1 | Never smoked |
| 2 | Non-smoker |
| 3 | Ex-smoker |
| 4 | Current smoker |

---

## Repository structure

```
.
├── 1_pre_processing/                            # Data extraction, cleaning, sampling for annotation, train/test split
│   ├── 1_pre_processing.ipynb
│   ├── 2_sampling_evaluation_data.ipynb
│   ├── 3_sampling_training_data.ipynb
│   └── 4_split_training_data.ipynb
│
├── 2_training/                                 # Model development
│   ├── pretrained_models_training/
│   │   └── main.ipynb                          # Fine-tuning of BERT-family models (Optuna + MLflow)
│   └── traditional_ml_training/
│       ├── 1_train.ipynb                       # Baseline ML models (TF-IDF / BERT embeddings)
│       ├── 2_test.ipynb                        # Validation, bootstrap CIs, ROC, confusion matrices
│       ├── mlflow_utils/                       # Helpers for logging datasets, models and metrics to MLflow
│       └── utils/                              # Text preprocessing, BERT vectoriser, param grids, file helpers
│
└── 3_analysis/                                 # End-to-end inference and prevalence analysis
│   ├── main.ipynb                              # Orchestrates the pipeline steps
│   └── src/
│       ├── config_march.py                     # Run configuration (steps to run, queries, tables, model paths)
│       ├── db_connection.py                    # Snowflake / SQL Server connections
│       ├── pipeline_steps.py                   # Preprocess → inference → prevalence → statistical analysis
│       ├── preprocessing.py                    # Text cleaning and keyword windowing
│       ├── smoking_status_predict.py           # BERT and ML model inference
│       ├── smoking_status_dataset.py           # Data loading and saving
│       ├── smoking_status_data_utils.py        # Label mapping, post-processing, structured data formatting
│       ├── smoking_status_prevalence_calc.py   # Prevalence, completeness and trend calculations
│       ├── smoking_status_statistical_analysis.py  # Univariate/multivariate analysis (GEE)
│       ├── prevalence_category_cleaning.py     # Age, ethnicity and TFC recategorisation
│       ├── plotting_functions.py               # Forest plots and figures
│       └── pipeline_helpers.py
│
└── 4_annotation/                               # Streamlit annotation code
    └── Streamlit_app.py                        # App code
```

---

## Pipeline overview

### 1. Preprocessing (`1_pre_processing/`)

1. **Pre-processing.** Extracts free text, searches for smoking-related keywords (e.g. `smok`, `tobac`, `nicoti`, `cig`, `vap`, `juul`, `varenicline`, `bupropion`) and keeps a window of words around each match. Overlapping windows are merged.
2. **Evaluation sample.** Selects one event per patient to keep data points independent. Edge cases such as recent quitters (stopped ≤4 weeks ago) are upsampled. Events are then split into reviewer batches with a 10% overlap between consecutive batches, which is used to measure inter-rater agreement. The sample is checked against the full data by source system, free-text type, ward and diagnosis codes.
3. **Training sample.** Also one event per patient, with vaping-related notes upsampled. Batches are balanced on keyword mix and source system, again with a 10% reviewer overlap.
4. **Train/test split.** The annotated data is split 80/20, stratified by smoking status.

Annotation was carried out in a Streamlit labelling app (see Step 4_annotation), which reads from the Snowflake tables written by these notebooks.

### 2. Model training (`2_training/`)

**Pretrained transformer models** (`pretrained_models_training/main.ipynb`)
- Models compared: BioBERT v1.1, Bio_ClinicalBERT, ClinicalBERT, MedBERT and BioClinical-ModernBERT.
- Hyperparameters (learning rate, epochs, batch size, weight decay) are tuned with Optuna, first over a default search space and then over narrower ranges around the best result.
- Layer-freezing experiments: fully unfrozen, 1–3 encoder layers frozen, and with or without frozen embeddings.
- Confidence scores are calibrated with temperature scaling.
- The final model is evaluated on the held-out test set and on an independent ICHT evaluation dataset.
- All runs are tracked in MLflow on Azure ML.

**Traditional ML baselines** (`traditional_ml_training/`)
- Features: TF-IDF, or embeddings from a fine-tuned BERT model.
- Classifiers: Logistic Regression, SVM, Random Forest, Multinomial Naive Bayes and XGBoost.
- Tuning uses `RandomizedSearchCV` with 10-fold stratified CV and macro-F1 as the refit metric.
- Validation outputs per-class reports, ROC curves, confusion matrices, bootstrap 95% CIs and misclassified-case logs.

### 3. Inference and analysis (`3_analysis/`)

`main.ipynb` runs whichever steps are switched on in `src/config_march.py`:

| Flag | Step |
|------|------|
| `cleaning` | Clean free text and extract keyword windows; write the result to Snowflake in chunks |
| `inference` | Run the BERT or baseline model, then combine the predictions with structured smoking status |
| `prevalence` | Trust-wide smoking prevalence with 95% CIs, recording completeness and trends over time |
| `stratified_prevalence` | Prevalence by sex, ethnicity, IMD decile, age, admission type and treatment function |
| `statistical_analysis` | Summary statistics, missingness audit, univariate analysis and multivariable GEE logistic regression |

### 4. Annotation (`4_annotation/`)

1. **Streamlit_app** (`Streamlit_app.py`) A Streamlit-in-Snowflake app used to manually label clinical notes for smoking
status. It produces the gold-standard labels used for training and evaluation.

- Each annotator sees only the notes assigned to them (via a username–event ID
  mapping table), and progress is tracked across sessions.
- Notes are shown with smoking-related keywords and ICD-10 codes highlighted.
- Labels: Current smoker, Ex-smoker, Non-smoker, Never smoked, Unknown (multi-select).
- Annotators can flag cases for second review and add free-text comments.
- Annotations are written to a Snowflake output table, one row per note.

---

## Requirements

- Python 3.10+
- Main packages: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `torch`, `transformers`, `datasets`, `optuna`, `mlflow`, `azureml-core`, `snowflake-connector-python`, `statsmodels`, `scipy`, `nltk`, `beautifulsoup4`, `lxml`, `contractions`, `matplotlib`, `seaborn`, `tqdm`, `joblib`
- Local copies of the base pretrained models. 

---

## Data and governance

This repository contains **code only**. It includes no patient data, model weights, or outputs. 

---

## Authors

Toheeb Sodiq, Maite Arribas

iCARE (Imperial Clinical Analytics, Research and Evaluation), Imperial College Healthcare NHS Trust.

