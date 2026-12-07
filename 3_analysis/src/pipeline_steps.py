import src.config_march as config_mod
import src.db_connection as db
import src.preprocessing as ftp
import src.smoking_status_dataset as ss_dataset
import src.smoking_status_data_utils as ss_data_utils
import src.smoking_status_predict as ss_predict
import src.smoking_status_prevalence_calc as ss_prev_calc
import src.prevalence_category_cleaning as prev_category_clean
import src.pipeline_helpers as ph
import src.smoking_status_statistical_analysis as ss_stats

import pandas as pd
import numpy as np
import json, csv
import os, sys
import gc
import logging
from datetime import datetime
from functools import partial

from scipy import stats
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable, Independence
import warnings
warnings.filterwarnings("ignore")



logging.basicConfig(level=logging.INFO)

def _save_chunk_to_snowflake(df_chunk, config, connection, save_mode):
    """
    Save one processed chunk to Snowflake.

    save_mode:
        - 'overwrite' for the first chunk
        - 'append' for subsequent chunks
    """

    ss_dataset.save_predictions(
        df_chunk,
        config,
        save_step="cleaned",
        connection=connection,
        save_mode=save_mode      
    )

 # ========================= CLEANING =========================

def run_preprocess(config, connection, n_chunks = 10, return_final_df = False):

    """
    Process free text in chunks and save directly into Snowflake.

    Parameters
    ----------
    config : dict
        Pipeline config.
    connection :
        Snowflake/database connection.
    n_chunks : int, default=10
        Number of chunks to split each dataframe into.
    return_final_df : bool, default=False
        If True, concatenates processed chunks into one dataframe and returns it.
        If False, avoids building the full dataframe in memory.
    """

    print("...Preprocessing is needed...")

    first_write = True
    processed_chunks_for_return = [] if return_final_df else None

    # =========================
    # Main free_text table
    # =========================

    # Load based on the io mode and loading stage
    print("...Loading Free_text data...")
    df_free_text, connection = ss_dataset.load_data(config, load_step= "free_text", connection= None)

    free_text_chunks = np.array_split(df_free_text, n_chunks)
    del df_free_text
    gc.collect()

    for i, chunk in enumerate(free_text_chunks, start=1):

        print(f"...Processing free_text chunk {i}/{n_chunks}...")

        # Do general cleaning first
        chunk = ftp.generic_data_clean(chunk)
        print("...Generic cleaning completed...")

        chunk = chunk[['subject','event_id','final_blob_text_clean', 'source_system','event_tag_txt', 'event_title_txt', 'freetext_type', 'event_dt_tm', 'encntr_id']]

        # Extract windows
        chunk = ftp.extract_windows(chunk)
        print("...Context window extraction completed...")

        # Apply rule-based cleaning 
        chunk = ftp.filter_windows_in_column(chunk, config['config_windows_exclusions'], column = "windows")
        print("...Cleaning windows with rule-based method...")

        processed_chunk = ftp.clean_preprocess_data(chunk)

        save_mode = "overwrite" if first_write else "append"
        print(f"...Saving free_text chunk {i}/{n_chunks} to Snowflake ({save_mode})...")

        _save_chunk_to_snowflake(
            processed_chunk,
            config=config,
            connection=connection,
            save_mode=save_mode
        )
        first_write = False

        if return_final_df:
            processed_chunks_for_return.append(processed_chunk)

        del chunk, processed_chunk
        gc.collect()

        print("...Cleaned preprocessed data...")

    if config["is_free_text_other_available"] :

        df_free_text_other, connection = ss_dataset.load_data(config, load_step= "free_text_other", connection= connection)

        print("...Free text other table available and needs pre-processing...")

        free_text_other_chunks = np.array_split(df_free_text_other, n_chunks)
        del df_free_text_other
        gc.collect()

        for i, chunk in enumerate(free_text_other_chunks, start=1):

            print(f"...Processing free_text_other chunk {i}/{n_chunks}...")

            # Do general cleaning first
            chunk = ftp.generic_data_clean_other(chunk)
            print("...Generic (other) cleaning completed...")

            chunk = chunk[['subject','event_id','final_blob_text_clean','event_tag_txt', 'event_title_txt', 'source_system', 'freetext_type', 'event_dt_tm', 'encntr_id']]

            # Extract windows
            chunk = ftp.extract_windows(chunk)
            print("...Context (other) window extraction completed...")

            processed_chunk = ftp.clean_preprocess_data(chunk)
            print("...Cleaned (other) preprocessed data...")

            save_mode = "append" 
            print(f"...Saving free_text_other chunk {i}/{n_chunks} to Snowflake ({save_mode})...")
            _save_chunk_to_snowflake(
                processed_chunk,
                config=config,
                connection=connection,
                save_mode=save_mode
            )

            if return_final_df:
                processed_chunks_for_return.append(processed_chunk)

            del chunk, processed_chunk
            gc.collect()
    
    if return_final_df:
        print("...Concatenating processed chunks for return...")
        final_df = pd.concat(processed_chunks_for_return, ignore_index=True)
    else:
        final_df = None 
    

    return final_df, connection


 # ========================= INFERENCE =========================
    
def run_inference(config, connection, n_chunks=20, return_final_df=False):

    start_time = datetime.now()

    first_write = True
    processed_chunks_for_return = [] if return_final_df else None

    df_free_text, connection = ss_dataset.load_data(config, load_step= "cleaned", connection= connection)

    # basic cleaning for baseline model
    if config['io_mode'] == "baseline":
        df_free_text = ss_data_utils.preprocess_for_ml(df_free_text) 

    #Get the label definitions
    label_config = ss_data_utils.label_definition()

    # ── Split into chunks ──────────────────────────────────────
    free_text_chunks = np.array_split(df_free_text, n_chunks)
    del df_free_text
    gc.collect()

    # ── Inference loop ─────────────────────────────────────────
    for i, chunk in enumerate(free_text_chunks, start=1):
        print(f"...Running inference on chunk {i}/{n_chunks}...")

        chunk = ss_predict.run_model(
            df=chunk,
            config=config,
            id2label=label_config['id2label']
        )
        chunk['model_type'] = config['model_type']

        # Select relevant free-text cols
        save_chunk = chunk[["subject", "event_dt_tm", "smoking_score_label", "smoking_score",
                                "pred_confidence", "model_type", "windows",
                                "event_tag_txt", "event_title_txt"]].copy()
        save_chunk["source"] = "free_text"

        # ── Save free-text chunk ───────────────────────────────
        save_mode = "overwrite" if first_write else "append"
        print(f"...Saving inference chunk {i}/{n_chunks} to Snowflake ({save_mode})...")
        ss_dataset.save_predictions(
            save_chunk, 
            config, 
            save_step="combined", 
            connection=connection, 
            save_mode=save_mode)
        first_write = False

        if return_final_df:
            processed_chunks_for_return.append(save_chunk)

        del chunk, save_chunk
        gc.collect()
    
    # ── Append structured data once, after all free-text chunks ─

    #Load Structured smoking status
    if config['is_structured_available']:
        # Load based on the io mode and loading stage
        print("...Loading Structured data...")
        df_structured, connection = ss_dataset.load_data(config, load_step= "structured", connection= connection)

        df_structured= ss_data_utils.format_structured_data(df_structured, label_config['label2id'])

        # Structured
        struct_cols = df_structured[["subject","event_dt_tm", "smoking_score_label", "smoking_score"]].copy()  
        struct_cols["source"] = "structured"

        # Always append — free-text chunks already written above
        ss_dataset.save_predictions(
            struct_cols, 
            config, 
            save_step="combined", 
            connection=connection,
            save_mode=save_mode)

        if return_final_df:
            processed_chunks_for_return.append(struct_cols)

        del df_structured, struct_cols
        gc.collect()

        # ── Optionally return full df ──────────────────────────────
        if return_final_df:
            print("...Concatenating processed chunks for return...")
            final_df = pd.concat(processed_chunks_for_return, ignore_index=True)
        else:
            final_df = None

    # Log inference meta data
    ss_data_utils.log_inference(config, start_time)

    return final_df, connection


 # ========================= PREVALENCE =========================

def run_prevalence(config, connection):

    # Load based on the io mode and loading stage
    print("...Loading combined data...")

    # --- Constants ---
    TOTAL_PATIENTS = config["total_patients"]
    VIEW = config["view"]

    df_combined_demo, connection = ss_dataset.load_data(config, load_step= "combined_demo", connection= None)

    # ── Diagnostic: frequency counts by source, before dedup ──────────────────
    freq_counts = (
        df_combined_demo.groupby("source")
        .agg(
            n_records=("source", "size"),
            N_unique_subjects=("subject", "nunique"),
        )
        .reset_index()
    )

    # Add an "overall/combined" row so it's comparable to your plot's "both" category
    overall_row = pd.DataFrame({
        "source": ["overall"],
        "n_records": [len(df_combined_demo)],
        "N_unique_subjects": [df_combined_demo["subject"].nunique()],
    })

    freq_counts = pd.concat([freq_counts, overall_row], ignore_index=True)
    print(freq_counts)

    # Apply hierarchy for multiple smoking status occuring at the same dt-tm
    df_combined_demo = ss_prev_calc.apply_hierarchy(df_combined_demo)

    # ── Diagnostic: same breakdown, after dedup ────────────────────────────────
    freq_counts_after = (
        df_combined_demo.groupby("source")
        .agg(
            n_records=("source", "size"),
            N_unique_subjects=("subject", "nunique"),
        )
        .reset_index()
    )

    overall_row_after = pd.DataFrame({
        "source": ["overall"],
        "n_records": [len(df_combined_demo)],
        "N_unique_subjects": [df_combined_demo["subject"].nunique()],
    })

    freq_counts_after = pd.concat([freq_counts_after, overall_row_after], ignore_index=True)
    print(freq_counts_after)

    # Plot and save completeness figure 
    ss_prev_calc.completeness_plot_figure(df_combined_demo, total_unique_patients = TOTAL_PATIENTS)

    # Calculate and save prediction confidence intervals 
    ss_prev_calc.get_prediction_confidence_intervals(df_combined_demo)

    # Save prevalence tables and all_cleaned_predictions (national and operational)
    ss_prev_calc.proportions_table(config = config, connection = connection, smoking_status_df = df_combined_demo, total_patients = TOTAL_PATIENTS,  view= VIEW )

    # generate prevalence table to plot figure
    prev_df = ss_prev_calc.proportions_table(config = config, connection = connection, smoking_status_df = df_combined_demo, total_patients = TOTAL_PATIENTS,  view= VIEW, merged_pct= False )

    # Plot prevalence figure
    ss_prev_calc.prevalence_plot_figure(prev_df)

    return df_combined_demo, connection


 # ========================= STRATIFIED PREVALENCE =========================


def run_stratified_prevalence(config, connection):
    
    # --- Constants ---
    TOTAL_PATIENTS = config["total_patients"]
    VIEW = config["view"]

    # Apply viewpoint logic 
    if VIEW == "recent":
        raise ValueError("Update combined demo df to use combined_operational, rather than national combined df")
        prevalence_type = "operational"
    elif VIEW == "any":
        prevalence_type = "national"
        df_combined_demo, connection =  ss_dataset.load_data(config, load_step= "combined_demo", connection= None) # If operational, then the combined_demo needs to be created with with_predictions_operational
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")

    # Apply hierarchy for multiple smoking status occuring at the same dt-tm
    df_combined_demo = ss_prev_calc.apply_hierarchy(df_combined_demo)

    # --- Collect all prevalence tables across the run ---
    all_prevalence_tables = []

    def compute_and_collect(df, grouping, total_patients):
        """Compute prevalence, stash the export df, return the raw grouped df for plotting."""
        _, df_export, df_grouped = ss_prev_calc.compute_smoking_prevalence_by_factor(
            connection, df, view=VIEW, grouping=grouping
        )
        df_export_renamed = df_export.rename(columns={grouping: "category"})

        # TOTAL (events) — sum of get_sample_size denominators, raw known_smoking row count
        total_events_row = {col: None for col in df_export_renamed.columns}
        total_events_row["category"] = "TOTAL (unique events)"
        total_events_row["total_patients"] = df_export_renamed["total_patients"].sum()  # sum of per-category denominators
        total_events_row["known_smoking"] = df.loc[df["smoking_score"] != 0].shape[0]  # raw event count

        # TOTAL (unique patients) — deduplicated from raw df
        total_unique_row = {col: None for col in df_export_renamed.columns}
        total_unique_row["category"] = "TOTAL (unique patients)"
        total_unique_row["total_patients"] = total_patients  # ← from config
        total_unique_row["known_smoking"] = df.loc[df["smoking_score"] != 0, "subject"].nunique()

        df_export_renamed = pd.concat(
            [df_export_renamed, pd.DataFrame([total_events_row, total_unique_row])],
            ignore_index=True
        )
        
        all_prevalence_tables.append(df_export_renamed)
        return df_grouped  # return what the rest of the pipeline expects


    plot_by_factor = partial(
        ss_prev_calc.plot_smoker_by_factor,
        connection,
        view=VIEW,
    )

    # --- Trend ---
    trend_recent_df = ss_prev_calc.current_smoker_trend(connection, df_combined_demo, view=VIEW)
    ss_prev_calc.plot_smoker_trend(trend_recent_df, view=VIEW, plot_type="normal")

    # --- Demographic breakdowns (df_combined_demo) ---
    df_combined_demo = prev_category_clean.clean_age(df_combined_demo)
    df_combined_demo["ethnicity_grouped"] = df_combined_demo["ethnicity_desc"].apply(
        lambda x: prev_category_clean.recategorise_ethnicity(str(x))
    )

    DEMO_BREAKDOWNS = [
        ("gender_desc",      "pie"),
        ("age_band",         "line"),
        ("ethnicity_grouped","pie"),
    ]

    for grouping, plot_type in DEMO_BREAKDOWNS:
        prev = compute_and_collect(df_combined_demo, grouping, TOTAL_PATIENTS)
        plot_by_factor(df_combined_demo, prev, grouping=grouping, type=plot_type)

    # --- Episode-based breakdowns (require separate data loads) ---

    EPI_BREAKDOWNS = [
        # (load_step,                      grouping,                          plot_type, pre_process)
        ("combined_epi",                   "tfc_group",     "bar",     prev_category_clean.clean_tfc_group),
        ("combined_admission_type",         "admission_type",       "pie",     None)]

    for load_step, grouping, plot_type, pre_process in EPI_BREAKDOWNS:
        df_epi, connection = ss_dataset.load_data(config, load_step=load_step, connection=connection)
        if pre_process:
            df_epi = pre_process(df_epi)
        df_epi = ss_prev_calc.apply_hierarchy(df_epi)
        prev = compute_and_collect(df_epi, grouping, TOTAL_PATIENTS)
        plot_by_factor(df_epi, prev, grouping=grouping, type=plot_type)

    # --- IMD (custom plot function) ---
    df_combined_emergency, connection = ss_dataset.load_data(
        config, load_step="combined_emergency", connection=connection
    )
    df_combined_emergency["index_of_multiple_deprivation_decile"] = (
        df_combined_emergency["index_of_multiple_deprivation_decile"].fillna("Unknown")
    )
    df_combined_emergency = ss_prev_calc.apply_hierarchy(df_combined_emergency)
    prev_by_emergency = compute_and_collect(df_combined_emergency, "index_of_multiple_deprivation_decile", TOTAL_PATIENTS)
    ss_prev_calc.plot_smoker_by_imd(connection, recent_summary_plot=prev_by_emergency, view=VIEW)

    # --- Write single combined Excel at the end ---
    combined = pd.concat(all_prevalence_tables, ignore_index=True)
    output_path = f"output/tables/prevalence_{prevalence_type}_all_variables.xlsx"
    combined.to_excel(output_path, index=False)
    print(f"Saved combined table → {output_path}")

    return connection



def run_statistical_analysis(config, connection):

    """
    Full statistical analysis pipeline.
    Returns: (analysis_df, univariate_results, multivariate_results, gee_model)
    """

    print("=" * 65)
    print("  SMOKING PREVALENCE STATISTICAL ANALYSIS  —  Patient-Time Records")
    print("=" * 65)

    print("\n[0] Loading dataset...")
    df, connection = ss_dataset.load_data(config, load_step= "prevalence_statistical_analysis", connection= None)

    # ----CLEANING----

    # Apply hierarchy for multiple smoking status occuring at the same dt-tm
    df = ss_prev_calc.apply_hierarchy(df)

    # Demographic breakdowns (df_combined_demo) 
    # df = prev_category_clean.clean_age(df)
    df["ethnicity_grouped"] = df["ethnicity_desc"].apply(
        lambda x: prev_category_clean.recategorise_ethnicity(str(x))
    )
    df['tfc_group'] = df['tfc_group'].apply(lambda x: np.nan if x is None else x)
    

    print("\n[1] Preparing dataset...")
    analysis_df = ss_stats.prepare_analysis_dataset(config, df)

    STATIC_VARS= config['STATIC_VARS']
    DYNAMIC_VARS= config['DYNAMIC_VARS']
    YEAR_VAR= config['YEAR_VAR']
    ALL_INDEPENDENT_VARS = [YEAR_VAR] + STATIC_VARS + DYNAMIC_VARS
    ALPHA = config['ALPHA']

    available = [v for v in ALL_INDEPENDENT_VARS if v in analysis_df.columns]
    missing   = [v for v in ALL_INDEPENDENT_VARS if v not in analysis_df.columns]
    if missing:
        print(f"  Variables not found (skipped): {missing}")
    
    # GEE config: year treated as continuous for linear trend estimation
    gee_config = {**config, "NUMERICAL_VARS": config["NUMERICAL_VARS"] + [YEAR_VAR]}

    print("\n[2] Running summary statistics ...")
    print(analysis_df.dtypes)
    print(available)

    summary_df = ss_stats.summary_statistics(config, analysis_df, available)

    print("\n[3] Missingness audit...")
    missing_audit = ss_stats.missingness_audit(config, analysis_df, available)

    print("\n[4] Univariate analysis (chi-squared + RR)...")

    # ── Apply sparse category exclusion once, before any analysis ────────────
    MIN_SMOKERS = config.get('MIN_SMOKERS_PER_CATEGORY', 10)
    NUMERICAL_VARS = config['NUMERICAL_VARS']
    analysis_df_clean = analysis_df.copy()

    for var in available:
        if var in NUMERICAL_VARS:
            continue
        smoker_counts = analysis_df_clean.groupby(var)["current_smoker"].sum()
        sparse_cats   = smoker_counts[smoker_counts < MIN_SMOKERS].index.tolist()
        if sparse_cats:
            print(f"  [{var}] Removing sparse categories "
                  f"(<{MIN_SMOKERS} smokers): {sparse_cats}")
            analysis_df_clean[var] = analysis_df_clean[var].where(
                ~analysis_df_clean[var].isin(sparse_cats), other=np.nan
            )

    uni_results = ss_stats.univariate_analysis(config, analysis_df_clean, available)
    sig = uni_results[uni_results["Significant"] == "Yes"]
    print(f"\n  Significant associations (p < {ALPHA}):")
    if len(sig):
        print(sig[["Variable", "Category", "N_records",
                   "Prevalence_%", "Chi2", "p_value"]].to_string(index=False))
    else:
        print("  None found.")

    print("\n[5] Multivariate GEE logistic regression...")
    multi_results, gee_model, model_df, cohort_comparison_df = ss_stats.gee_logistic(gee_config, analysis_df_clean, available)

    if multi_results is not None and len(multi_results):
        sig_mv = multi_results[multi_results["Significant"] == "Yes"]
        print(f"\n  Significant terms (p < {ALPHA}):")
        if len(sig_mv):
            print(sig_mv[["Term", "OR", "OR_95CI_lower",
                          "OR_95CI_upper", "p_value"]].to_string(index=False))
        else:
            print("  None found.")

    print("\n[6] Saving results...")
    ss_stats.save_results(summary_df, uni_results, multi_results, cohort_comparison_df)

    return analysis_df, uni_results, multi_results, gee_model, model_df






