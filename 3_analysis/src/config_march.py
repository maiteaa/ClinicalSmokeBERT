# Configuration Instructions

# required configuration
config = {
    "full_username": "",
    "io_mode": "snowflake", # data I/O (input/output) mode: 'csv', 'database', or 'snowflake'
    "cleaning": False,
    "inference": False, 
    "prevalence": False, 
    "stratified_prevalence": False,
    "statistical_analysis": True
}

# inference configuration
config_inference = {
    "free_text_column": "windows",  # column name containing free text
    "is_free_text_other_available": True,   # True or False- parameter to determine if structured smoking status is needed to be combined with model prediction.
    "is_structured_available": True,   # True or False- parameter to determine if structured smoking status is needed to be combined with model prediction.
    "use_mlflow": False,   # True or False- parameter to determine if the mlflow to log the run
    "model_type": "bert",  # model type: 'baseline' or 'bert'
    "model_paths": "Smoking Status/Pretained Models/Clinical BERT/Clinical Classifier/Output/Model/clf_clinical_SmokeClinicalBERT_unfrozen_tuning_best"   # path to the model to be used for prediction
    #"model_paths": "Smoking_status/archive/ML_clinical/models/xgb/best_model.pkl"
}

# prevalence analaysis configuration
config_prevalence_analysis = {
    "total_patients": 632054, 
    "view": "any"  # recent or any
}

# statistical analaysis configuration
config_statistical_analysis = {
    "PATIENT_ID_COL": "subject",
    "DATE_COL": "event_dt_tm" ,       # datetime column — extracted to year automatically
    "STATUS_COL": "smoking_score",
    "STATIC_VARS" : ["gender_desc", "ethnicity_grouped"], # Static variables (sociodemographic — one true value per patient)
    "DYNAMIC_VARS" : ["admission_type","tfc_group", "index_of_multiple_deprivation_decile", "age_at_event"], # Dynamic variables (can change over time within subject)
    "YEAR_VAR" : "year", # Year variable — derived from DATE_COL; do not need it pre-existing
    "NUMERICAL_VARS" : ["age_at_event"] ,   # Numerical variables — treated as continuous (int/float) in models, Everything NOT listed here is treated as categorical
    "REF_CATEGORIES": {"ethnicity_grouped": "White", "admission_type": 'Unplanned Admission'},   # override alphabetical default
    "GEE_CORR_STRUCTURE" : "independence", # "independence" or "exchangeable" 
    "ALPHA" : 0.05, # Significance threshold
    "MIN_SMOKERS_PER_CATEGORY": 10 # Minimum number of smokers in category to be included in uni and multi-variate analysis
}

# inference log file naming configuration
config_log_file_name = {
    "logging": {
    "inference_log_file_name": f"output/prevalence_log.txt",
    
}}

# database-specific configuration- snowflake
config_snowflake = {
    "db_config": {
        "input_free_text_query": f'''
        
        SELECT * FROM ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.WEEKLY_COHORT_FREETEXT_ANON_MARCH  WHERE           
         (blob_text ilike '%smok%' or blob_text ilike '%tobac%' or 
        blob_text ilike '%nicoti%' or blob_text ilike '%varenicline%' or
        blob_text ilike '%cig%' or blob_text ilike '%weed%' or 
        blob_text ilike '%cocaine%' or blob_text ilike '%marijuana%' or
        blob_text ilike '%canna%' or blob_text ilike '%bupropion%' or 
        blob_text ilike '%vap%' or blob_text ilike '%juul%')

        ''',
        "input_free_text_other_query": f'''
        
        SELECT * FROM ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.WEEKLY_COHORT_FREETEXT_OTHER_ANON_MARCH  WHERE            
         ( blob_text ilike '%smok%' or blob_text ilike '%tobac%' or 
        blob_text ilike '%nicoti%' or blob_text ilike '%varenicline%' or
        blob_text ilike '%cig%' or blob_text ilike '%weed%' or 
        blob_text ilike '%cocaine%' or blob_text ilike '%marijuana%' or
        blob_text ilike '%canna%' or blob_text ilike '%bupropion%' or 
        blob_text ilike '%vap%' or blob_text ilike '%juul%' )

        ''',
        "input_structured_query": f''' 
        
        WITH structured_data AS (
        SELECT *,
        row_number() over (partition by subject, event_dt_tm, smoking_status order by event_dt_tm) AS row_num
        from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.WEEKLY_COHORT_STRUCTURED_ANON_MARCH
        )
        SELECT * from structured_data where row_num = 1

        ''',
        
        "input_cleaned_query": f'''
        SELECT * FROM ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_PREVALENCE_FREETEXT_CLEANED_MARCH
        WHERE TO_TIMESTAMP(EVENT_DT_TM) >= '2022-01-01'  

        ''',
        "input_combined_demo_query": f'''
        SELECT * FROM ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_PREVALENCE_COMBINED_DEMO

        ''',
        "input_combined_epi_query":f'''
        SELECT * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_PREVALENCE_COMBINED_EPISODES

        ''',
        "input_combined_emergency_query": f'''
        SELECT * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_PREVALENCE_COMBINED_EMERGENCY_INPATIENTS

        ''',
        "input_combined_admission_type_query": f'''
        SELECT * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_PREVALENCE_COMBINED_ADMISSION_TYPE

        ''',
        "input_prevalence_statistical_analysis_query": f'''
        SELECT * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_PREVALENCE_ANALYSIS
        
        ''',
        "output_table_preprocess_free_text": "TRUST_COHORT_PREVALENCE_FREETEXT_CLEANED_MARCH",
        "output_table_combined": "TRUST_COHORT_PREVALENCE_COMBINED_MARCH",
        "output_table_combined_operational": "TRUST_COHORT_PREVALENCE_COMBINED_OPERATIONAL_MARCH",
        "user": f"{config['full_username']}",
        "account": "",
        "warehouse": "",
        "role": "",
        "schema": "SMOKING_STATUS_SANDBOX",
        "database": "ICHT_CA_SANDBOX_PROD" 
        
    }
}

label2id = {
    "unknown": 0,
    "never_smoked": 1,
    "non_smoker": 2,
    "ex_smoker": 3,
    "current_smoker": 4
}

# database-specific configuration- SQL Server
config_db = {
    "db_config": {
        "server": "server_name", # SQL Server host name
        "database": "database_name", # Name of the database to connect to
        "username": "username", # Username for authentication
        "password": "password", # Password for authentication
        "output_table": "[fft].[dbo].[output_algorithm]", # Table to write predictions to
        "input_query": "SELECT * FROM [fft].[dbo].[input_comments]" # Query to fetch input data
    }
}


# Window-level exclusions configuration

config_windows_exclusions = {
    "config_windows_exclusions": {

        "exclude_smoked_foods": {
            "terms": [
            "smoked paprika",
            "smoked fish",
            "smoked haddoc", 
            "smoked salmon", 
            ],
            "logic": "or"
        },
        "exclude_template_ED_Generic_Assessment_Forms": {
            "terms": [
            "**SHx - Smoking/alcohol consumption** Consent obtained for SCR",
            ],
            "logic": "or"
        },
        "exclude_template_medical_history": {
            "terms": [
            'Medical History: (mark all that apply: "X")',
            "Smoker PVD"
            ],
            "logic": "and"
        }
    }
}
