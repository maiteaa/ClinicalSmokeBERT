import pandas as pd
import numpy as np
from scipy import stats  # use t for small samples
import matplotlib.pyplot as plt
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas



def clean_age(smoking_status_df: pd.DataFrame) -> pd.DataFrame:

    if 'age' in smoking_status_df.columns:
        # Handle Decimal and NoneType in existing age column
        smoking_status_df['age'] = pd.to_numeric(smoking_status_df['age'], errors='coerce')
    else:
        # Ensure event_dt_tm is datetime
        smoking_status_df['event_dt_tm'] = pd.to_datetime(
            smoking_status_df['event_dt_tm'], errors='coerce'
        )

        # Use the birth year directly (it's year-only)
        birth_year = pd.to_numeric(smoking_status_df['birth_date'], errors='coerce')
        event_year = smoking_status_df['event_dt_tm'].dt.year

        # Compute age
        smoking_status_df['age'] = event_year - birth_year

    # Define age band bins and labels
    age_bins = [15, 19, 29, 39, 49, 59, 69, 79, 89, np.inf]
    age_labels = ['16-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80-89', '90+']

    # Coerce to numeric again as safety net before pd.cut (catches Decimal/None from computed age too)
    smoking_status_df['age'] = pd.to_numeric(smoking_status_df['age'], errors='coerce')

    smoking_status_df['age_band'] = pd.cut(
        smoking_status_df['age'], bins=age_bins, labels=age_labels, right=True, include_lowest=True
    )

    return smoking_status_df



def clean_tfc_group(df):
    df = df.copy()
    df['tfc_group'] = df['tfc_group'].replace('None', np.nan)
    return df


def recategorise_ethnicity(x):
    
    if x.lower() in [
        item.lower() for item in [
            "Asian - Any Other Asian Background", 
            "Asian or Asian British - Bangladeshi", 
            "Asian or Asian British - Indian", 
            "Asian or Asian British - Pakistani", 
            "Other - Chinese"
        ]
    ]:
        return "Asian"
    elif x.lower() in [
        item.lower() for item in [
            "Black - Any Other Black Background",
            "Black or Black British - African",
            "Black or Black British - Caribbean"
        ]
    ]:
        return "Black"
    elif x.lower() in [
        item.lower() for item in [
            "Mixed - Any Other Mixed Background",
            "Mixed - White and Asian",
            "Mixed - White and Black African",
            "Mixed - White and Black Caribbean"
        ]
    ]:
        return "Mixed"
    elif x.lower() in [
        item.lower() for item in [
            "White - Any Other White Background",
            "White - British",
            "White - Irish"

        ]
    ]:
        return "White"
    elif x.lower() in [
        item.lower() for item in [
            "Other - Not Known",
            "Other - Not Stated",
            "Other - Any Other Ethnic Group"
        ]
    ]:
        return "Others"
    elif x.lower() in [
        item.lower() for item in [
            "not known"
        ]
    ]:
        return "Unknown"
    else:
        return "Others"



