# Import necessary packages
import pandas as pd
import re
import json
import numpy as np
import contractions
import os, sys
from datetime import datetime

# custom modules
import src.config_march as config_mod

# smoking status NHS categories
def label_definition():
    # Get the labels from the config module.
    label2id = config_mod.label2id
    # Invert the map to easily convert scores back to labels.
    id2label = {v: k for k, v in label2id.items()}

    return {"label2id": label2id, "id2label": id2label}



# Update Configuration
def update_config(config):
    """
    Update configuration dictionary based on the selected I/O mode.

    Parameters:
        config (dict): Base configuration containing 'io_mode'.

    Returns:
        config (dict): Enriched configuration including io_mode-specific details.
    """
    # check which I/O mode is selected and update with the appropriate sub-config
    if config["io_mode"] == "database":
        config.update(config_mod.config_db) # append SQL Server-specific config
    elif config["io_mode"] == "snowflake": 
        config.update(config_mod.config_inference) # append inference-specific config 
        config.update(config_mod.config_snowflake) # append Snowflake-specific config
        config.update(config_mod.config_windows_exclusions) # append Window-level exclusions config
        config.update(config_mod.config_prevalence_analysis) # append prevalence analysis config
        config.update(config_mod.config_statistical_analysis) # append statistical analysis config
    else:
        raise ValueError("Invalid io_mode in config: should be 'csv' or 'database'")

    # Add the config_log_file_name to the main config
    config.update(config_mod.config_log_file_name)
    
    return config


def post_processing(df, model_type, id2label, model_name= None):

    print("...Post processing Starting...")
    
    if model_type == "baseline":
        df = df.rename(columns={f"pred_{model_name}": "smoking_score", f"pred_prob_{model_name}": "pred_confidence"})
    elif model_type == "bert":
        df= df.rename(columns={"pred_label": "smoking_score"})
    else:
        print("...Invalid model type in post processing function...")

    #f map smoking_score to the label
    df['smoking_score_label']= df['smoking_score'].map(id2label)

    print("...Completes Post processing...")
    return df


# This is Toheeb's updated function

def standardize_smoking_status(status: str) -> str:
    """
    Standardize structured smoking status values to match free-text categories:
    ['current_smoker', 'ex_smoker', 'non_smoker', 'never_smoked', 'unknown']
    """
    if not isinstance(status, str):
        return "unknown"
    
    s = status.strip().lower()
    
    # Ex-smoker patterns
    if re.search(r"\bex[- ]?(smoker|cigarette|cigar|heavy|very heavy|moderate|light|roll)\b", s) or "former" in s:
        return "ex_smoker"
    
    # Current smoker patterns excluding ex, non, and never
    if (
        "smoker" in s or "cigarette" in s or "tobacco" in s or s == "attends practice smoking cessation clinic"
    ) and "ex" not in s and "non" not in s and "never" not in s and "passive" not in s:
        return "current_smoker"

    # Current smoker static patterns
    if (
        "pmh:copd ,depression,gord, smoker" in s or s == "referral to stop-smoking clinic" or "smoking" in s or s == "yes"

    ) and "non" not in s:
        return "current_smoker"

    # Never smoked
    if "never" in s:
        return "never_smoked"
    
    # Non-smoker
    if "non" in s or s == "environmental tobacco smoke exposure" or s == "no":
        return "non_smoker"
    
    # Unknown / Not Known
    if "unknown" in s or "not known" in s or "passive smoker" in s or "smoke" in s:
        return "unknown"
    
    # Default fallback
    return "tbd"



def format_structured_data(df_structured, label2id):
    # Standarise
    df_structured["smoking_score_label"] = df_structured["smoking_status"].apply(standardize_smoking_status)

    # Filter out tbd
    df_structured= df_structured[df_structured["smoking_score_label"] != "tbd"]

    # map score to the smoking status
    df_structured["smoking_score"] = df_structured["smoking_score_label"].map(label2id)

    # If the column currently is datetime, convert to datetime
    df_structured["event_dt_tm"] = pd.to_datetime(df_structured["event_dt_tm"], errors="coerce")  

    # Send as ISO text Snowflake parses as TIMESTAMP
    df_structured["event_dt_tm"] = df_structured["event_dt_tm"].dt.strftime("%Y-%m-%d %H:%M:%S")

    if "update_dt_tm" in df_structured.columns:
        # If the column currently is datetime, convert to datetime
        df_structured["update_dt_tm"] = pd.to_datetime(df_structured["update_dt_tm"], errors="coerce")  

        # Send as ISO text Snowflake parses as TIMESTAMP
        df_structured["update_dt_tm"] = df_structured["update_dt_tm"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df_structured

def preprocess_for_ml(df):

    # Run de-dup (this was done in the query before for snowflake data)

    df_cleaned = df.drop_duplicates(subset = 'event_id')

    # need to apply basic preprocessing (from the text_preprocessing.py file that removes contractions etx)
    # this is the only step done before (and outside) of the train-test function

    # Apply preprocessing to the text column
    df_cleaned["windows"]= df_cleaned["windows"].apply(lambda x: contractions.fix(x) ) # Expand contractions
    df_cleaned["windows"]= df_cleaned["windows"].apply(lambda x: re.sub(r'\W', ' ', x) ) # Remove special characters
    df_cleaned["windows"]= df_cleaned["windows"].apply(lambda x: re.sub("[0-9]+", ' ', x) ) # Remove digits
    df_cleaned["windows"]= df_cleaned["windows"].apply(lambda x: re.sub(r'\s+', ' ', x) ) # normalise spaces

    return df_cleaned


def log_inference(config, start_time):
    # --- record end time ---
    end_time = datetime.now()
    duration = end_time - start_time

    keys_to_log = ["week_start_date", "io_mode", "free_text_column", "is_preprocess_needed", "is_free_text_other_available", "is_structured_available", "is_clinical_output", "model_type","model_paths"]

    with open(config["logging"]["inference_log_file_name"], "w") as f:
        f.write(f"Script started:  {start_time}\n")
        f.write(f"Script ended:    {end_time}\n")
        f.write(f"Time taken:      {duration}\n")
        f.write("Config used:\n")
        for key in keys_to_log:
            if key in config:
                f.write(f"  {key}: {config[key]}\n")

    print("...Inference details logged successfully...")