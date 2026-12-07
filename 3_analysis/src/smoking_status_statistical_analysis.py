"""
Smoking Prevalence Analysis — Repeated Measures (Patient-Time)
===============================================================
Unit of analysis: all records per patient (patient-time observations).

STATISTICAL APPROACH
--------------------
Univariate:
  - Pearson chi-squared test for association between each independent variable
    and current smoking status at the record level.
  - Relative Risk (RR) + 95% CI per category vs reference.
  - NOTE: chi-squared here is descriptive/screening. Because records are
    clustered within patients, p-values are approximate. Variables significant
    at p<0.10 are typically carried into the multivariate model.

Multivariate:
  - Generalised Estimating Equations (GEE) with:
      * Binomial family + logit link  (binary outcome)
      * Exchangeable working correlation structure
        (assumes any two records from the same patient are equally correlated)
      * Robust (sandwich) standard errors  -- valid even if correlation
        structure is misspecified
  - Output: OR, 95% CI, p-value per term.
  - GEE estimates population-averaged effects (appropriate for prevalence).

WHY GEE NOT STANDARD LOGISTIC REGRESSION?
  Standard logistic regression assumes observations are independent.
  With multiple records per patient that is violated, causing underestimated
  standard errors and inflated type-I error. GEE explicitly models
  within-patient correlation, giving correct SE estimates.

"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable, Independence
import warnings
warnings.filterwarnings("ignore")

import src.smoking_status_dataset as ss_dataset
import src.config_march as config_mod
import src.smoking_status_data_utils as ss_data_utils
import src.prevalence_category_cleaning as prev_category_clean

# ─────────────────────────────────────────────
# 1. PREP ANALYSIS DATA
# ─────────────────────────────────────────────


def prepare_analysis_dataset(config, df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Extracts year from event_dt_tm (datetime column).
    2. Binarises outcome: 1 = current smoker, 0 = all others.
    3. Enforces correct dtypes:
         - NUMERICAL_VARS  → float  (treated as continuous in models)
         - everything else → str/category  (treated as categorical)
    4. Sorts by patient then date (required for GEE).
    """
    df = df.copy()
    
    PATIENT_ID_COL= config['PATIENT_ID_COL']
    DATE_COL= config['DATE_COL']
    STATUS_COL= config['STATUS_COL']
    STATIC_VARS= config['STATIC_VARS']
    DYNAMIC_VARS= config['DYNAMIC_VARS']
    YEAR_VAR= config['YEAR_VAR']
    ALL_INDEPENDENT_VARS = [YEAR_VAR] + STATIC_VARS + DYNAMIC_VARS
    NUMERICAL_VARS = config['NUMERICAL_VARS']
    GEE_CORR_STRUCTURE = config['GEE_CORR_STRUCTURE']
    ALPHA = config['ALPHA']

    # ── 1. Extract year from datetime ────────────────────────────────────────
    if DATE_COL not in df.columns:
        raise ValueError(f"Date column '{DATE_COL}' not found in DataFrame.")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[YEAR_VAR] = df[DATE_COL].dt.year

    n_bad_dates = df[YEAR_VAR].isna().sum()
    if n_bad_dates:
        print(f"  Warning: {n_bad_dates} rows have unparseable dates — "
              f"year will be NaN and excluded from year-level analyses.")

    # ── 2. Binary outcome ─────────────────────────────────────────────────────
    df["current_smoker"] = (df[STATUS_COL] == 4).astype(int)

    # ── 2b. Apply label maps ──────────────────────────────────────────────────
    label_maps = {
        "admission_type": {0: "Emergency", 1: "Unplanned Admission", 2: "Planned admission", 3: "Outpatients"},
    }
    for var, mapping in label_maps.items():
        if var in df.columns:
            df[var] = df[var].replace(mapping)
    
    # ── 2c. Apply reference category ordering ────────────────────────────────
    for var, ref in config.get("REF_CATEGORIES", {}).items():
        if var in df.columns:
            cats = sorted(df[var].dropna().astype(str).unique())
            if ref in cats:
                ordered = [ref] + [c for c in cats if c != ref]
                df[var] = pd.Categorical(df[var], categories=ordered)

    # ── 3. Enforce dtypes ─────────────────────────────────────────────────────
    all_analysis_vars = [v for v in ALL_INDEPENDENT_VARS if v in df.columns]

    for var in all_analysis_vars:
        if var in NUMERICAL_VARS:
            df[var] = pd.to_numeric(df[var], errors="coerce")
        else:
            # Only recast if not already an ordered Categorical (set in 2c)
            if not (hasattr(df[var], 'cat') and df[var].cat.ordered == False 
                    and var in config.get("REF_CATEGORIES", {})):
                df[var] = df[var].astype(str).replace("nan", np.nan)
                df[var] = pd.Categorical(df[var])

    # ── 4. Sort (required for GEE) ────────────────────────────────────────────
    df = df.sort_values([PATIENT_ID_COL, DATE_COL]).reset_index(drop=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_patients = df[PATIENT_ID_COL].nunique()
    n_records  = len(df)
    n_smokers  = df["current_smoker"].sum()
    rpp        = df.groupby(PATIENT_ID_COL).size()
    print(f"  Patients:            {n_patients:,}")
    print(f"  Total records:       {n_records:,}")
    print(f"  Records/patient:     median={rpp.median():.0f}, "
          f"range={rpp.min()}–{rpp.max()}")
    print(f"  Current smokers:     {n_smokers:,} / {n_records:,} "
          f"= {n_smokers/n_records*100:.1f}%")

    print(f"\n  Variable types enforced:")
    for var in all_analysis_vars:
        dtype_label = "numerical (float)" if var in NUMERICAL_VARS else "categorical"
        print(f"    {var:<25} {dtype_label}")

    return df




# ─────────────────────────────────────────────
# 2. SUMMARY STATISTICS (Table 1)
# ─────────────────────────────────────────────


def summary_statistics(config: dict, df: pd.DataFrame, independent_vars: list) -> pd.DataFrame:
    """
    Produces a publication-standard Table 1: summary statistics for all
    independent variables, overall and stratified by current smoking status
    (current smoker vs. all others).

    Opening rows show the full breakdown of smoking status categories to
    maintain transparency about the composition of the reference group.

    - Categorical variables : N (%)
    - Numerical variables   : mean (SD)

    p-values: chi-squared (categorical), Welch's t-test (numerical).
    These reflect group differences on baseline characteristics (Table 1
    convention); formal association testing with RR is in the univariate table.
    """
    NUMERICAL_VARS = config["NUMERICAL_VARS"]
    STATUS_COL     = config["STATUS_COL"]
    PATIENT_ID_COL = config["PATIENT_ID_COL"]
    STATIC_VARS    = config["STATIC_VARS"]
    DATE_COL       = config["DATE_COL"]
    ALPHA          = config["ALPHA"]
    OUTCOME        = "current_smoker"

    # Status code → readable label (adjust codes to match your data)
    STATUS_LABELS = {
        1: "Never smoked",
        2: "Non-smoker",
        3: "Ex-smoker",
        4: "Current smoker",
    }
    MISSING_LABEL = "Missing / unknown"

    # ── Two analysis frames ───────────────────────────────────────────────────
    # Dynamic vars: all records (patient-time, as per the GEE model)
    # Static vars:  one row per patient (first non-null value per patient)
    #               to avoid inflating counts for time-invariant characteristics

    df_records = df.copy()

    df_patients = (
        df.sort_values([PATIENT_ID_COL, config["DATE_COL"]])
          .groupby(PATIENT_ID_COL, as_index=False)
          .first()                        # keeps first non-null per column
    )

    # Outcome in patient-level frame: ever a current smoker? 
    # (used only for stratification of static vars)
    df_patients[OUTCOME] = (
        df.groupby(PATIENT_ID_COL)[OUTCOME]
          .max()                          # 1 if current smoker at any record
          .reset_index(drop=True)
    )

    # Record-level counts (used for totals row and dynamic vars)
    smokers    = df[df[OUTCOME] == 1]
    non_curr   = df[df[OUTCOME] == 0]
    n_overall  = len(df)
    n_smoker   = len(smokers)
    n_non_curr = len(non_curr)

    # ── Patient-level counts (used for static var column headers) ────────
    n_patients         = len(df_patients)
    n_patients_smoker  = int(df_patients[OUTCOME].sum())
    n_patients_non     = n_patients - n_patients_smoker

    rows = []

    # ── 1. Total records row ──────────────────────────────────────────────────
    rows.append({
        "Variable"           : "N (records)",
        "Category"           : "",
        "Overall"            : f"{n_overall:,}",
        "Non-Current Smoker" : f"{n_non_curr:,}",
        "Current Smoker"     : f"{n_smoker:,}",
        "p-value"            : "",
    })

    rows.append({
        "Variable"           : "N (patients)",
        "Category"           : "",
        "Overall"            : f"{n_patients:,}",
        "Non-Current Smoker" : f"{n_patients_non:,}",
        "Current Smoker"     : f"{n_patients_smoker:,}",
        "p-value"            : "",
    })

    # ── 2. Smoking status breakdown (transparency block) ─────────────────────
    # Shows full composition of both columns so the reference group is explicit.
    rows.append({
        "Variable"           : "Smoking status, N (%)",
        "Category"           : "",
        "Overall"            : "",
        "Non-Current Smoker" : "",
        "Current Smoker"     : "",
        "p-value"            : "",
    })

    status_series = df[STATUS_COL].copy()

    for code, label in STATUS_LABELS.items():
        mask          = status_series == code
        n_cat         = int(mask.sum())
        n_cat_non     = int((df.loc[mask, OUTCOME] == 0).sum())
        n_cat_smk     = int((df.loc[mask, OUTCOME] == 1).sum())
        rows.append({
            "Variable"           : "",
            "Category"           : f"  {label}",
            "Overall"            : _fmt_n_pct(n_cat, n_overall),
            "Non-Current Smoker" : _fmt_n_pct(n_cat_non, n_non_curr),
            "Current Smoker"     : _fmt_n_pct(n_cat_smk, n_smoker),
            "p-value"            : "",
        })

    # Missing / unknown smoking status
    miss_mask = ( status_series.isna() | (status_series == 0) )
    n_miss_status     = int(miss_mask.sum())
    n_miss_status_non = int((df.loc[miss_mask, OUTCOME] == 0).sum())
    n_miss_status_smk = int((df.loc[miss_mask, OUTCOME] == 1).sum())
    rows.append({
        "Variable"           : "",
        "Category"           : f"  {MISSING_LABEL}",
        "Overall"            : _fmt_n_pct(n_miss_status, n_overall),
        "Non-Current Smoker" : _fmt_n_pct(n_miss_status_non, n_non_curr),
        "Current Smoker"     : _fmt_n_pct(n_miss_status_smk, n_smoker),
        "p-value"            : "",
    })

    # ── 3. Independent variable rows ─────────────────────────────────────────
    for var in independent_vars:
        if var not in df.columns:
            print(f"  [summary_statistics] Warning: '{var}' not found — skipping.")
            continue
        
        # ── Route to correct frame and set denominators ─────────────────
        is_static      = var in STATIC_VARS
        frame          = df_patients if is_static else df_records
        unit           = "patients" if is_static else "records"
        n_frame        = len(frame)
        n_smk_frame    = int((frame[OUTCOME] == 1).sum())
        n_non_frame    = int((frame[OUTCOME] == 0).sum())

        valid       = frame[[var, OUTCOME]].dropna()
        valid_smk   = valid[valid[OUTCOME] == 1]
        valid_non   = valid[valid[OUTCOME] == 0]
        n_valid     = len(valid)
        n_valid_smk = len(valid_smk)
        n_valid_non = len(valid_non)

        if var in NUMERICAL_VARS:
            # ── Numerical: mean (SD) + Welch's t-test ────────────────────────
            overall_str = _fmt_mean_sd(valid[var])
            non_str     = _fmt_mean_sd(valid_non[var])
            smk_str     = _fmt_mean_sd(valid_smk[var])

            if n_valid_non > 1 and n_valid_smk > 1:
                _, p_val = stats.ttest_ind(
                    valid_non[var].astype(float),
                    valid_smk[var].astype(float),
                    equal_var=False,
                    nan_policy="omit",
                )
                p_str = _fmt_p(p_val, ALPHA)
            else:
                p_str = "N/A"

            rows.append({
                "Variable"           : f"{var}, mean (SD) [{unit}]",
                "Category"           : "",
                "Overall"            : overall_str,
                "Non-Current Smoker" : non_str,
                "Current Smoker"     : smk_str,
                "p-value"            : p_str,
            })

        else:
            # ── Categorical: N (%) + chi-squared ─────────────────────────────
            ct = pd.crosstab(valid[var], valid[OUTCOME])
            for col in [0, 1]:
                if col not in ct.columns:
                    ct[col] = 0
            ct = ct[[0, 1]]

            p_str = "N/A"
            if ct.shape[0] >= 2:
                try:
                    _, p_val, _, _ = chi2_contingency(ct, correction=False)
                    p_str = _fmt_p(p_val, ALPHA)
                except Exception:
                    pass

            # Variable header row
            rows.append({
                "Variable"           : f"{var}, N (% of {unit})",
                "Category"           : "",
                "Overall"            : "",
                "Non-Current Smoker" : "",
                "Current Smoker"     : "",
                "p-value"            : p_str,
            })

            for cat in sorted(valid[var].unique()):
                n_cat     = int((valid[var] == cat).sum())
                n_cat_non = int((valid_non[var] == cat).sum())
                n_cat_smk = int((valid_smk[var] == cat).sum())
                rows.append({
                    "Variable"           : "",
                    "Category"           : f"  {cat}",
                    "Overall"            : _fmt_n_pct(n_cat, n_valid),
                    "Non-Current Smoker" : _fmt_n_pct(n_cat_non, n_valid_non),
                    "Current Smoker"     : _fmt_n_pct(n_cat_smk, n_valid_smk),
                    "p-value"            : "",
                })

        # Missing values row (only if present)
        n_missing = int(frame[var].isna().sum())
        if n_missing > 0:
            n_miss_non = int(frame.loc[frame[var].isna(), OUTCOME].eq(0).sum())
            n_miss_smk = int(frame.loc[frame[var].isna(), OUTCOME].eq(1).sum())
            rows.append({
                "Variable"           : "",
                "Category"           : "  Missing",
                "Overall"            : _fmt_n_pct(n_missing, n_frame),
                "Non-Current Smoker" : _fmt_n_pct(n_miss_non, n_non_frame),
                "Current Smoker"     : _fmt_n_pct(n_miss_smk, n_smk_frame),
                "p-value"            : "",
            })

    summary_df = pd.DataFrame(rows, columns=[
        "Variable", "Category", "Overall",
        "Non-Current Smoker", "Current Smoker", "p-value"
    ])

    # ── Console print ─────────────────────────────────────────────────────────
    col_w = [35, 22, 18, 20, 17, 10]
    print(f"\n{'='*85}")
    print("TABLE 1 — SUMMARY STATISTICS")
    print(f"{'='*85}")
    print(
        f"{'Variable':<{col_w[0]}} {'Category':<{col_w[1]}}"
        f" {'Overall':>{col_w[2]}} {'Non-Current Smoker':>{col_w[3]}}"
        f" {'Current Smoker':>{col_w[4]}} {'p-value':>{col_w[5]}}"
    )
    print(
        f"{'':<{col_w[0]}} {'':<{col_w[1]}}"
        f" {'(n='+str(n_overall)+')':>{col_w[2]}}"
        f" {'(n='+str(n_non_curr)+')':>{col_w[3]}}"
        f" {'(n='+str(n_smoker)+')':>{col_w[4]}}"
        f" {'':{col_w[5]}}"
    )
    print("-" * 85)
    for _, row in summary_df.iterrows():
        print(
            f"{str(row['Variable']):<{col_w[0]}} {str(row['Category']):<{col_w[1]}}"
            f" {str(row['Overall']):>{col_w[2]}} {str(row['Non-Current Smoker']):>{col_w[3]}}"
            f" {str(row['Current Smoker']):>{col_w[4]}} {str(row['p-value']):>{col_w[5]}}"
        )
    print(f"{'='*85}")
    print("  p-values: chi-squared (categorical), Welch's t-test (numerical).")
    print(f"  * p < {ALPHA}   ** p < 0.01   *** p < 0.001")
    print("  'Non-Current Smoker' comprises: never smoked, non-smoker, ex-smoker,")
    print("   and missing/unknown — consistent with the binary outcome definition.")

    return summary_df


# ── Private helpers ───────────────────────────────────────────────────────────

def _fmt_n_pct(n: int, total: int) -> str:
    if total == 0:
        return "—"
    return f"{n:,} ({n / total * 100:.1f}%)"


def _fmt_mean_sd(series: pd.Series) -> str:
    if len(series) < 1:
        return "—"
    return f"{series.mean():.1f} ({series.std():.1f})"


def _fmt_p(p_val: float, alpha: float) -> str:
    if np.isnan(p_val):
        return "N/A"
    stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < alpha else ""
    return f"<0.001{stars}" if p_val < 0.001 else f"{p_val:.3f}{stars}"


def compute_inclusion_pvalues(config: dict, included_df: pd.DataFrame,
                                excluded_df: pd.DataFrame,
                                independent_vars: list) -> pd.DataFrame:
    """
    For each independent variable, tests whether its distribution differs
    between the included and excluded cohorts.

    - Numerical variables   : Welch's t-test
    - Categorical variables : chi-squared

    Returns a DataFrame with one row per variable, keyed on the same
    'Variable' label used in summary_statistics's header rows, so it can
    be merged directly onto cohort_comparison_df.
    """
    NUMERICAL_VARS = config["NUMERICAL_VARS"]
    STATIC_VARS    = config["STATIC_VARS"]
    PATIENT_ID_COL = config["PATIENT_ID_COL"]
    DATE_COL       = config["DATE_COL"]
    ALPHA          = config["ALPHA"]

    def get_frame(df, var):
        if var in STATIC_VARS:
            return (
                df.sort_values([PATIENT_ID_COL, DATE_COL])
                  .groupby(PATIENT_ID_COL, as_index=False)
                  .first()
            )
        return df

    rows = []
    for var in independent_vars:
        if var not in included_df.columns or var not in excluded_df.columns:
            continue

        is_static = var in STATIC_VARS
        unit      = "patients" if is_static else "records"

        inc_frame = get_frame(included_df, var)
        exc_frame = get_frame(excluded_df, var)

        inc_valid = inc_frame[var].dropna()
        exc_valid = exc_frame[var].dropna()

        if var in NUMERICAL_VARS:
            label = f"{var}, mean (SD) [{unit}]"
            if len(inc_valid) > 1 and len(exc_valid) > 1:
                _, p_val = stats.ttest_ind(
                    inc_valid.astype(float), exc_valid.astype(float),
                    equal_var=False, nan_policy="omit",
                )
                p_str = _fmt_p(p_val, ALPHA)
            else:
                p_str = "N/A"
        else:
            label = f"{var}, N (% of {unit})"
            combined = pd.concat([
                pd.DataFrame({var: inc_valid, "group": "included"}),
                pd.DataFrame({var: exc_valid, "group": "excluded"}),
            ])
            ct = pd.crosstab(combined[var], combined["group"])
            p_str = "N/A"
            if ct.shape[0] >= 2 and ct.shape[1] == 2:
                try:
                    _, p_val, _, _ = chi2_contingency(ct, correction=False)
                    p_str = _fmt_p(p_val, ALPHA)
                except Exception:
                    pass

        rows.append({
            "Variable": label,
            "p_value_included_vs_excluded": p_str,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 3. UNIVARIATE ANALYSIS
# ─────────────────────────────────────────────

def relative_risk(table: np.ndarray) -> tuple:
    """
    Calculate Relative Risk and 95% CI from a 2x2 contingency table.
    Table layout:
        [[exposed & outcome, exposed & no outcome],
         [unexposed & outcome, unexposed & no outcome]]
    """
    a, b = table[0]   # exposed:   outcome, no outcome
    c, d = table[1]   # unexposed: outcome, no outcome

    risk_exposed   = a / (a + b) if (a + b) > 0 else np.nan
    risk_unexposed = c / (c + d) if (c + d) > 0 else np.nan

    rr = risk_exposed / risk_unexposed if risk_unexposed > 0 else np.nan

    # Delta-method 95% CI on log(RR)
    if a > 0 and b > 0 and c > 0 and d > 0:
        log_rr_se = np.sqrt(b/(a*(a+b)) + d/(c*(c+d)))
        ci_low  = np.exp(np.log(rr) - 1.96 * log_rr_se)
        ci_high = np.exp(np.log(rr) + 1.96 * log_rr_se)
    else:
        ci_low, ci_high = np.nan, np.nan

    return rr, ci_low, ci_high

# =============================================================================
# STEP 4: Missingness audit
# =============================================================================

def missingness_audit(config, df: pd.DataFrame, independent_vars: list) -> pd.DataFrame:
    """
    For each independent variable, reports:
      - N missing records and % missing
      - N missing patients (patients who have at least one missing record)
      - Whether missingness is associated with current smoking status
        (chi-squared for categoricals; t-test for numerics)
      - A MCAR flag: "Likely MCAR" if not associated, "Not MCAR" if associated
        (i.e. missingness appears to depend on observed smoking status)

    Interpretation guide printed at the end:
      <5%  missing + Likely MCAR  → listwise deletion acceptable
      <5%  missing + Not MCAR     → note in paper; consider imputation
      >=5% missing + any          → consider multiple imputation (MICE)
    """
    
    PATIENT_ID_COL= config['PATIENT_ID_COL']
    ALPHA = config['ALPHA']

    n_records  = len(df)
    n_patients = df[PATIENT_ID_COL].nunique()
    rows = []

    for var in independent_vars:
        if var not in df.columns:
            continue

        is_missing      = df[var].isna()
        n_miss_records  = int(is_missing.sum())
        pct_miss        = round(n_miss_records / n_records * 100, 1)
        n_miss_patients = int(df.loc[is_missing, PATIENT_ID_COL].nunique())
        pct_miss_pat    = round(n_miss_patients / n_patients * 100, 1)

        # Only test association if there is some missingness AND some non-missingness
        if 0 < n_miss_records < n_records:
            miss_indicator = is_missing.astype(int)

            if str(df[var].dtype) in ("object", "category") or df[var].dtype == object:
                # Chi-squared: is missingness independent of smoking status?
                ct = pd.crosstab(miss_indicator, df["current_smoker"])
                for col in [0, 1]:
                    if col not in ct.columns:
                        ct[col] = 0
                try:
                    _, p_assoc, _, _ = chi2_contingency(ct[[0, 1]])
                    test_used = "chi-squared"
                except Exception:
                    p_assoc   = np.nan
                    test_used = "chi-squared (failed)"
            else:
                # t-test: do missing vs non-missing records differ in smoking rate?
                grp0 = df.loc[~is_missing, "current_smoker"]
                grp1 = df.loc[is_missing,  "current_smoker"]
                if len(grp0) > 1 and len(grp1) > 1:
                    _, p_assoc = stats.ttest_ind(grp0, grp1)
                    test_used  = "t-test"
                else:
                    p_assoc   = np.nan
                    test_used = "insufficient data"

            assoc_sig = p_assoc < ALPHA if not np.isnan(p_assoc) else False
            mcar_flag = "Not MCAR ⚠" if assoc_sig else "Likely MCAR"
            p_display = round(p_assoc, 4) if not np.isnan(p_assoc) else "N/A"
        else:
            mcar_flag = "No missing" if n_miss_records == 0 else "All missing"
            p_display  = "N/A"
            test_used  = "N/A"

        # Severity flag for quick scanning
        if n_miss_records == 0:
            severity = "OK"
        elif pct_miss < 5:
            severity = "Low (<5%)"
        elif pct_miss < 20:
            severity = "Moderate (5-20%)"
        else:
            severity = "High (>=20%)"

        rows.append({
            "Variable":              var,
            "N_missing_records":     n_miss_records,
            "Pct_missing_records":   pct_miss,
            "N_missing_patients":    n_miss_patients,
            "Pct_missing_patients":  pct_miss_pat,
            "Missingness_severity":  severity,
            "Association_test":      test_used,
            "p_assoc_with_outcome":  p_display,
            "MCAR_assessment":       mcar_flag,
            "Recommendation":        _missingness_recommendation(pct_miss, mcar_flag),
        })

    audit_df = pd.DataFrame(rows)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n  Missingness Audit:")
    print(f"  {'Variable':<20} {'%Miss':>6}  {'Severity':<20}  {'MCAR':>14}  Recommendation")
    print("  " + "-" * 85)
    for _, row in audit_df.iterrows():
        print(f"  {row['Variable']:<20} {row['Pct_missing_records']:>5}%  "
              f"{row['Missingness_severity']:<20}  {row['MCAR_assessment']:>14}  "
              f"{row['Recommendation']}")

    n_concern = ((audit_df["Missingness_severity"] != "OK") &
                 (audit_df["MCAR_assessment"] == "Not MCAR ⚠")).sum()
    if n_concern:
        print(f"\n  ⚠  {n_concern} variable(s) have missing data associated with "
              f"smoking status — review carefully before proceeding with listwise deletion.")
    else:
        print("\n  No variables with missingness associated with outcome detected.")

    return audit_df


def _missingness_recommendation(pct_miss: float, mcar_flag: str) -> str:
    """Return a plain-English recommendation based on % missing and MCAR status."""
    if pct_miss == 0:
        return "No action needed"
    elif pct_miss < 5 and mcar_flag == "Likely MCAR":
        return "Listwise deletion acceptable; note in paper"
    elif pct_miss < 5 and "Not MCAR" in mcar_flag:
        return "Low % but patterned — note in paper; sensitivity check advised"
    elif pct_miss < 20 and mcar_flag == "Likely MCAR":
        return "Consider multiple imputation (MICE)"
    elif pct_miss < 20 and "Not MCAR" in mcar_flag:
        return "Multiple imputation strongly recommended"
    else:
        return "High missingness — multiple imputation required; review data quality"
        



# =============================================================================
# STEP 5: Univariate analysis — chi-squared + Relative Risk
# =============================================================================

def relative_risk_with_ci( a, b, c, d, alpha):
    """
    RR and 95% CI (log method).
    Exposure group:   a cases, b non-cases
    Reference group:  c cases, d non-cases
    """

    if any(x == 0 for x in [a + b, c + d, c]):
        return np.nan, np.nan, np.nan
    rr = (a / (a + b)) / (c / (c + d))
    if a == 0 or b == 0:
        return rr, np.nan, np.nan
    se = np.sqrt(1/a - 1/(a+b) + 1/c - 1/(c+d))
    z  = stats.norm.ppf(1 - alpha / 2)
    return rr, np.exp(np.log(rr) - z*se), np.exp(np.log(rr) + z*se)


def univariate_analysis(config, df: pd.DataFrame, independent_vars: list) -> pd.DataFrame:
    ALPHA          = config['ALPHA']
    REF_CATEGORIES = config["REF_CATEGORIES"]
    results        = []

    for var in independent_vars:
        if var not in df.columns:
            print(f"  Warning: '{var}' not found — skipping.")
            continue

        valid = df[[var, "current_smoker"]].dropna()

        # ── 1. Crosstab first ─────────────────────────────────────────────────
        ct = pd.crosstab(valid[var], valid["current_smoker"])
        for col in [0, 1]:
            if col not in ct.columns:
                ct[col] = 0
        ct = ct[[0, 1]]

        # ── 2. Categories (filtered to those present in ct) ───────────────────
        categories = [c for c in valid[var].cat.categories if c in ct.index] \
                     if hasattr(valid[var], 'cat') else sorted(valid[var].unique())

        if len(categories) < 2:
            print(f"  Warning: '{var}' has <2 categories — skipping.")
            continue

        # ── 3. Reference category ─────────────────────────────────────────────
        ref_cat = REF_CATEGORIES.get(var, categories[0])
        if ref_cat not in categories:
            print(f"  Warning: ref '{ref_cat}' not found in '{var}' — "
                  f"falling back to '{categories[0]}'.")
            ref_cat = categories[0]

        non_ref_cats = [c for c in categories if c != ref_cat]

        # ── 4. Chi-squared ────────────────────────────────────────────────────
        chi2_stat, p_val, dof, _ = chi2_contingency(ct)

        results.append({
            "Variable":     var,
            "Category":     f"OVERALL  [ref = {ref_cat}]",
            "N_records":    len(valid),
            "N_smokers":    int(valid["current_smoker"].sum()),
            "Prevalence_%": round(valid["current_smoker"].mean() * 100, 1),
            "Chi2":         round(chi2_stat, 3),
            "df":           dof,
            "p_value":      round(p_val, 4),
            "Significant":  "Yes" if p_val < ALPHA else "No",
            "RR": "", "RR_95CI_lower": "", "RR_95CI_upper": "",
        })

        # ── 5. RR per category vs reference ───────────────────────────────────
        ref_row = ct.loc[ref_cat] if ref_cat in ct.index else pd.Series({0: 0, 1: 0})
        c_ref   = int(ref_row.get(1, 0))
        d_ref   = int(ref_row.get(0, 0))

        # ── Reference category row ────────────────────────────────────────────
        ref_sub = valid[valid[var] == ref_cat]
        results.append({
            "Variable":      var,
            "Category":      f"  {ref_cat}  (ref)",
            "N_records":     len(ref_sub),
            "N_smokers":     c_ref,
            "Prevalence_%":  round(ref_sub["current_smoker"].mean() * 100, 1),
            "Chi2": "", "df": "", "p_value": "", "Significant": "",
            "RR": 1.0, "RR_95CI_lower": "", "RR_95CI_upper": "",
        })

        for cat in non_ref_cats:
            if cat not in ct.index:
                continue
            row   = ct.loc[cat]
            a_cat = int(row.get(1, 0))
            b_cat = int(row.get(0, 0))
            rr, ci_lo, ci_hi = relative_risk_with_ci(a_cat, b_cat, c_ref, d_ref, ALPHA)
            sub = valid[valid[var] == cat]

            results.append({
                "Variable":      var,
                "Category":      f"  {cat}  vs  {ref_cat}",
                "N_records":     len(sub),
                "N_smokers":     a_cat,
                "Prevalence_%":  round(sub["current_smoker"].mean() * 100, 1),
                "Chi2": "", "df": "", "p_value": "", "Significant": "",
                "RR":            round(rr, 3)    if not np.isnan(rr)    else "N/A",
                "RR_95CI_lower": round(ci_lo, 3) if not np.isnan(ci_lo) else "N/A",
                "RR_95CI_upper": round(ci_hi, 3) if not np.isnan(ci_hi) else "N/A",
            })

    return pd.DataFrame(results)


# =============================================================================
# STEP 6: Multivariate analysis — GEE (population-averaged logistic model)
# =============================================================================


def build_model_matrix(config, df: pd.DataFrame, independent_vars: list):
    """Dummy-encode categoricals (drop_first=True = reference category omitted)."""
    
    PATIENT_ID_COL= config['PATIENT_ID_COL']
    NUMERICAL_VARS = config['NUMERICAL_VARS']

    cols     = [v for v in independent_vars if v in df.columns]
    model_df = df[["current_smoker", PATIENT_ID_COL] + cols].dropna()

    dropped = len(df) - len(model_df)
    if dropped:
        print(f"  {dropped} records dropped (missing values in model variables).")

    cat_cols = [v for v in cols if v not in NUMERICAL_VARS]
    num_cols = [v for v in cols if v in NUMERICAL_VARS]

    dummies = pd.get_dummies(model_df[cat_cols], drop_first=True)
    X       = pd.concat([model_df[num_cols].astype(float), dummies], axis=1)
    X       = sm.add_constant(X)
    y       = model_df["current_smoker"].astype(float)
    groups  = model_df[PATIENT_ID_COL]

    print(f"  Observations: {len(model_df):,}  |  "
          f"Patients: {groups.nunique():,}  |  "
          f"Predictors: {X.shape[1]-1}")
    return X, y, groups, model_df  


def gee_logistic(config, df: pd.DataFrame, independent_vars: list):
    """
    Fit GEE (Binomial/logit, exchangeable correlation, robust SE).
    Returns results DataFrame and fitted GEE result object.
    """
    ALPHA = config['ALPHA']
    GEE_CORR_STRUCTURE = config['GEE_CORR_STRUCTURE']

    # ------ Compare included vs excluded cohorts -----

    # flag inclusion based on complete cases for outcome + independent vars
    required_cols = [config['STATUS_COL']] + independent_vars
    df["included"] = df[required_cols].notna().all(axis=1)

    included_df = df[df["included"]]
    excluded_df = df[~df["included"]]

    # Table 1 should show YEAR_VAR as categorical (N/%), even though
    # the GEE model itself treats it as numeric for the linear trend term.
    year_var = config.get("YEAR_VAR")
    table_config = config.copy()
    if year_var and year_var in table_config.get("NUMERICAL_VARS", []):
        table_config["NUMERICAL_VARS"] = [
            v for v in table_config["NUMERICAL_VARS"] if v != year_var
        ]

    # reuse your existing table 1 function on each subset
    included_summary = summary_statistics(table_config, included_df, independent_vars)
    excluded_summary = summary_statistics(table_config, excluded_df, independent_vars)

    # merge side by side for a single comparison table
    cohort_comparison_df = included_summary.merge(
        excluded_summary,
        on= ["Variable","Category"],  # adjust to whatever your index/key column is called
        how="outer",
        suffixes=("_included", "_excluded"),
        sort=False
    )

    # add included-vs-excluded p-values (tests whether each variable's
    # distribution differs between the two cohorts, not just within them)
    inclusion_pvals = compute_inclusion_pvalues(
        table_config, included_df, excluded_df, independent_vars
    )

    cohort_comparison_df = cohort_comparison_df.merge(
        inclusion_pvals,
        on="Variable",
        how="left",
        sort=False,
    )


    # ------ RUn model ------

    X, y, groups, model_df = build_model_matrix(config, df, independent_vars)

    cov_struct = Exchangeable() if GEE_CORR_STRUCTURE == "exchangeable" else Independence()

    print(f"\n  Fitting GEE  [family=Binomial, link=logit, "
          f"corr={GEE_CORR_STRUCTURE}, SE=robust] ...")

    model = GEE(endog=y, exog=X, groups=groups,
                family=Binomial(), cov_struct=cov_struct)
    try:
        result = model.fit()
    except Exception as e:
        print(f"  GEE failed: {e}")
        return pd.DataFrame(), None

    params = result.params
    ci     = result.conf_int()
    pvals  = result.pvalues

    rows = []
    for term in params.index:
        if term == "const":
            continue
        coef = params[term]
        lo, hi = ci.loc[term, 0], ci.loc[term, 1]
        p    = pvals[term]
        rows.append({
            "Term":           term,
            "OR":             round(np.exp(coef), 3),
            "OR_95CI_lower":  round(np.exp(lo), 3),
            "OR_95CI_upper":  round(np.exp(hi), 3),
            "p_value":        round(p, 4),
            "Significant":    "Yes" if p < ALPHA else "No",
            "log_OR (coef)":  round(coef, 4),
        })

    results_df = pd.DataFrame(rows)

    print("\n  --- GEE Model Summary ---")
    qic = result.qic()
    print(f"  QIC:  {qic[0]:.3f}   QICu: {qic[1]:.3f}")
    if hasattr(result.cov_struct, "dep_params") and result.cov_struct.dep_params is not None:
        print(f"  Estimated within-patient correlation (alpha): "
              f"{result.cov_struct.dep_params:.4f}")

    return results_df, result, model_df, cohort_comparison_df




# =============================================================================
# STEP 7: Save results
# =============================================================================

def save_results(summary_df, univariate_df, multivariate_df, cohort_comparison_df,
                 output_path="output/results/smoking_analysis_results_Dec.xlsx"):
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Table1", index=False)
        univariate_df.to_excel(writer, sheet_name="Univariate (Chi2+RR)", index=False)
        multivariate_df.to_excel(writer, sheet_name="Multivariate (GEE)", index=False)
        cohort_comparison_df.to_excel(writer, sheet_name="Included_v_Excluded (GEE)", index=False)
    print(f"\n  Results saved -> {output_path}")

