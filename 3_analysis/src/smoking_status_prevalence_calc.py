import pandas as pd
import numpy as np
from scipy import stats  # use t for small samples
import matplotlib.pyplot as plt
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

import src.prevalence_category_cleaning as prev_category_clean
import src.smoking_status_dataset as ss_dataset


def apply_hierarchy(
    df: pd.DataFrame
) -> pd.DataFrame:
    """For any duplicated subject-event_dt_tm we want to apply the hierarchy""" 
    
    keys = ["subject", "event_dt_tm"]

    #  sort then drop_duplicates 
    smoking_status_df = (
        df.sort_values(keys + ["smoking_score"], ascending=[True, True, False])
        .drop_duplicates(subset=keys, keep="first")
        .reset_index(drop=True)
        )
    return smoking_status_df


def completeness_plot_figure(
    smoking_status_df: pd.DataFrame,
    total_unique_patients=632054):
    """Calculate the completeness of smoking status with sources: struct, free text, struct + free text"""

    # ── Palette (colorblind-safe) ─────────────────────────────────────────────
    COLOR_KNOWN   = "#2C7BB6"
    COLOR_UNKNOWN = "#E8EDF2"
    FONT_FAMILY   = "Arial"

    # ── Compute counts & percentages ─────────────────────────────────────────
    filtered = smoking_status_df[smoking_status_df["smoking_score_label"] != "unknown"].copy()

    
    structured_count_records  = len(filtered[filtered['source'] == "structured"])
    free_text_count_records   = len(filtered[filtered['source'] == "free_text"])
    both_count_records        = len(filtered)

    structured_count  = filtered[filtered['source'] == "structured"].subject.nunique()
    free_text_count   = filtered[filtered['source'] == "free_text"].subject.nunique()
    both_count        = filtered["subject"].nunique()

    structured_pct  = structured_count  / total_unique_patients * 100
    free_text_pct   = free_text_count   / total_unique_patients * 100
    both_pct        = both_count        / total_unique_patients * 100

    categories  = ["Structured\nonly", "Unstructured\nonly", "Structured +\nUnstructured"]
    detected    = [structured_pct, free_text_pct, both_pct]
    not_detected = [100 - v for v in detected]

    # ── Figure setup ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))

    # Clean background
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x     = np.arange(len(categories))
    width = 0.45

    # ── Bars ──────────────────────────────────────────────────────────────────
    bars1 = ax.bar(x, detected,     width, label="Captured",     color=COLOR_KNOWN,   zorder=3)
    bars2 = ax.bar(x, not_detected, width, label="Not captured", color=COLOR_UNKNOWN,
                   bottom=detected, zorder=3, edgecolor="#CCCCCC", linewidth=0.5)

    # ── Data labels ───────────────────────────────────────────────────────────
    for i in range(len(categories)):
        # Percentage inside the coloured bar (only if tall enough)
        if detected[i] > 6:
            ax.text(x[i], detected[i] / 2,
                    f"{detected[i]:.1f}%",
                    ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold",
                    fontfamily=FONT_FAMILY)
        # Raw n= above each bar (records)
        n_val = [structured_count_records, free_text_count_records, both_count_records][i]
        ax.text(x[i], 102,
                f"n = {n_val:,}",
                ha="center", va="bottom",
                color="#444444", fontsize=8,
                fontfamily=FONT_FAMILY)
        # Raw N= above each bar (subjects)
        n_val = [structured_count, free_text_count, both_count][i]
        ax.text(x[i], 107,
                f"N = {n_val:,}",
                ha="center", va="bottom",
                color="#444444", fontsize=8,
                fontfamily=FONT_FAMILY)

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_ylabel("Percentage of total patients (%)",
                  fontsize=10, fontfamily=FONT_FAMILY, labelpad=10)
    ax.set_title(f"Completeness of smoking status capture\nby data source (N={total_unique_patients})",
                 fontsize=11, fontfamily=FONT_FAMILY,
                 fontweight="bold", pad=14)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, fontfamily=FONT_FAMILY)
    ax.set_ylim(0, 113)   # headroom for n= labels
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_tick_params(labelsize=9)

    # Remove top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")

    # Subtle horizontal gridlines behind bars
    ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ── Legend ────────────────────────────────────────────────────────────────
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper right",
        bbox_to_anchor=(0.0, 1.15),
        ncol=1,
        handlelength=1.2,
        handleheight=1.0
    )

    plt.tight_layout()
    plt.savefig("output/figures/completeness_bar_chart_trust_wide.png",
                dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print("...completeness figure saved successfully...")

def get_prediction_confidence_intervals(
    smoking_status_df: pd.DataFrame) -> pd.DataFrame:

    """Get confidence intervals for the prediction confidence scores"""

    pred_confidence_table = smoking_status_df.groupby('smoking_score_label')['pred_confidence'].agg(['count', 'mean', 'std']).rename(columns={"count":"n"})
    
    # standard error
    pred_confidence_table["se"] = pred_confidence_table["std"] / np.sqrt(pred_confidence_table["n"])
    
    # t critical (use 1.96 if n is large)
    pred_confidence_table["tcrit"] = stats.t.ppf(0.975, df=pred_confidence_table["n"]-1)
    pred_confidence_table["ci_low"]  = pred_confidence_table["mean"] - pred_confidence_table["tcrit"] * pred_confidence_table["se"]
    pred_confidence_table["ci_high"] = pred_confidence_table["mean"] + pred_confidence_table["tcrit"] * pred_confidence_table["se"]
    pred_confidence_table = pred_confidence_table.round(3)
    cols = ["mean", "ci_low", "ci_high"]
    pred_confidence_table[cols] = pred_confidence_table[cols].mul(100)       # same as df[cols] * 100

    pred_confidence_table.to_excel("output/tables/predicted_confidences.xlsx")

    print("...prediction confidence table saved succesfully...")



def merge_with_pct_threes(df, *, decimals=1, fraction=False, out_suffix="_merged", drop=False):
    """
    Create 'label (pct %)' columns for several (label, pct) pairs.
    - fraction=False: col2 already in percent units (e.g., 12.3 means 12.3%)
    - fraction=True:  col2 is a fraction (e.g., 0.123 -> 12.3%)
    """
    threes = [("percent_relative_total","ci_low_relative_total", "ci_high_relative_total"),("percent_relative_known","ci_low_relative_known","ci_high_relative_known")]

    for pct_col, lowCI, highCI in threes:
        pct_vals = pd.to_numeric(df[pct_col])
        if fraction:
            pct_vals = pct_vals * 100
        pct_str = pct_vals.round(decimals).map(lambda x: f"{x:.{decimals}f}")

        lowCI_str = df[lowCI].astype("string")
        highCI_str = df[highCI].astype("string")

        merged = pct_str + " (" + lowCI_str + "-" + highCI_str + ")"
        df[f"{pct_col}{out_suffix}"] = merged

    if drop:
        df.drop(columns=[c for three in threes for c in three], inplace=True)
    return df


def merge_with_pct(df, *, decimals=1, fraction=False, out_suffix="_merged", drop=False ):
    """
    Create 'label (pct %)' columns for several (label, pct) pairs.
    - fraction=False: col2 already in percent units (e.g., 12.3 means 12.3%)
    - fraction=True:  col2 is a fraction (e.g., 0.123 -> 12.3%)
    """
    df = df.copy() 

    pairs = [("known_smoking","known_smoking_pct_relative_total"),("current_smoker","current_smoker_pct_relative_known"),("ex_smoker","ex_smoker_pct_relative_known"),("non_smoker","non_smoker_pct_relative_known"),("never_smoked","never_smoked_pct_relative_known")]

    for label_col, pct_col in pairs:
        pct_vals = pd.to_numeric(df[pct_col])
        if fraction:
            pct_vals = pct_vals * 100
        pct_str = pct_vals.round(decimals).map(lambda x: f"{x:.{decimals}f}")

        label_str = df[label_col].astype("string")
        merged = label_str.where(pct_vals.isna(), label_str + " (" + pct_str + " %)")
        df[f"{pct_col}{out_suffix}"] = merged

    if drop:
        df.drop(columns=[c for pair in pairs for c in pair], inplace=True)
    return df

def proportions_table(
    config,
    connection,
    smoking_status_df: pd.DataFrame, 
    total_patients: int,
    view: str = "any",
    cat_col:str = 'smoking_score',              # e.g., 'smoking_score'
    id_col: str = 'subject',               # e.g., 'subject' (unique ID)
    categories: list = [0,1,2,3,4],           # optional order/list of categories to show
    alpha: float = 0.05,
    add_nonzero: bool = True,
    merged_pct: bool = True
) -> pd.DataFrame:
    """Return count, percent, and 95% CI per category."""
    
    df = smoking_status_df.copy()

    # Apply filter based on view type
    if view.lower() == "recent":
        # Keep latest record per patient
        df = (
            df.sort_values(['subject', 'event_dt_tm'])
              .drop_duplicates(subset='subject', keep='last')
        )
        # Save free_text output to specified CSV file or table
        ss_dataset.save_predictions(df, config, save_step= "combined_operational", connection= connection)
        
    elif view.lower() == "any":
        # National
        pass
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")


    # counts per category (unique IDs per category)
    counts = df.groupby(cat_col)[id_col].nunique().sort_index()

    # optionally enforce category order / include zero-count cats
    if categories is not None:
        counts = counts.reindex(categories, fill_value=0)

    pct_relative_total = counts / total_patients

    total_patients_known = df.loc[df['smoking_score'] != 0, 'subject'].nunique()
    pct_relative_known = counts / total_patients_known


   # default: per-category Wilson CIs (recommended)
    from statsmodels.stats.proportion import proportion_confint
    low_relative_total, high_relative_total = zip(*[proportion_confint(k, total_patients, alpha=alpha, method="wilson") for k in counts])
    low_relative_total = pd.Series(low_relative_total, index=counts.index)
    high_relative_total = pd.Series(high_relative_total, index=counts.index)

    low_relative_known, high_relative_known = zip(*[proportion_confint(k, total_patients_known, alpha=alpha, method="wilson") for k in counts])
    low_relative_known = pd.Series(low_relative_known, index=counts.index)
    high_relative_known = pd.Series(high_relative_known, index=counts.index)

    out = pd.DataFrame({
        "count": counts,
        "percent_relative_total": (pct_relative_total * 100),
        "ci_low_relative_total": (low_relative_total * 100),
        "ci_high_relative_total": (high_relative_total * 100),
        "percent_relative_known": (pct_relative_known * 100),
        "ci_low_relative_known": (low_relative_known * 100),
        "ci_high_relative_known": (high_relative_known * 100),
        "n_total": total_patients
    })

    if add_nonzero:
        k_non0 = df.loc[df['smoking_score'] != 0, 'subject'].nunique()
        p_non0 = k_non0 / total_patients
        lo, hi = proportion_confint(k_non0, total_patients, alpha=alpha, method="wilson")
        extra = pd.DataFrame(
            {"count": [k_non0],
             "percent_relative_total": [100*p_non0],
             "ci_low_relative_total": [100*lo],
             "ci_high_relative_total": [100*hi],
             "n_total": [total_patients]},
            index=["!=0"]  # label
        )

    out = pd.concat([out, extra])

    # Renaming categories
    label_map_smoking = {0: "Unknown", 1: "Never smoked", 2:  "Non-smoker", 3: "Ex-smoker", 4: "Current smoker", '!=0': "Known"}
    out = out.rename(index=label_map_smoking) 

    # Nice rounding
    out = out.assign(
        percent_relative_total = lambda d: d["percent_relative_total"].round(2),
        ci_low_relative_total = lambda d: d["ci_low_relative_total"].round(1),
        ci_high_relative_total = lambda d: d["ci_high_relative_total"].round(1),
        percent_relative_known = lambda d: d["percent_relative_known"].round(2),
        ci_low_relative_known = lambda d: d["ci_low_relative_known"].round(1),
        ci_high_relative_known = lambda d: d["ci_high_relative_known"].round(1)
    )

    if merged_pct:
        out = merge_with_pct_threes(out)
    
    if view.lower() == "recent":
        out.to_excel("output/tables/overall_prevalence_operational.xlsx")
    elif view.lower() == "any":
        out.to_excel("output/tables/overall_prevalence_national.xlsx")
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")
    
    
    print("...prevalence  table saved succesfully...")
    return out 


def prevalence_plot_figure(
    prev_df: pd.DataFrame,
    output_path: str = "output/figures/overall_prevalence.png"
):
    """
    Plot smoking status prevalence (relative to total and relative to known)
    with 95% Wilson CIs. Publication-ready figure.
    
    Expects the output of proportions_table() with merged_pct=False,
    with rows: Unknown, Never smoked, Non-smoker, Ex-smoker, Current smoker, Known
    """

    # ── Palette ───────────────────────────────────────────────────────────────
    COLOR_TOTAL   = "#6BAED6"
    COLOR_KNOWN   = "#FC8D59"
    FONT_FAMILY   = "Arial"

    # ── Select rows to plot (exclude 'Known' summary row and 'Unknown') ───────
    plot_cats = ["Never smoked", "Non-smoker", "Ex-smoker", "Current smoker"]
    df_plot = prev_df.loc[prev_df.index.isin(plot_cats)].reindex(plot_cats)

    # ── Compute error bar lengths (asymmetric) ────────────────────────────────
    yerr_total = np.array([
        df_plot["percent_relative_total"] - df_plot["ci_low_relative_total"],
        df_plot["ci_high_relative_total"] - df_plot["percent_relative_total"]
    ])
    yerr_known = np.array([
        df_plot["percent_relative_known"] - df_plot["ci_low_relative_known"],
        df_plot["ci_high_relative_known"] - df_plot["percent_relative_known"]
    ])

    # ── Figure setup ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x     = np.arange(len(plot_cats))
    width = 0.35

    # ── Bars ──────────────────────────────────────────────────────────────────
    bars_total = ax.bar(
        x - width / 2,
        df_plot["percent_relative_total"],
        width,
        yerr=yerr_total,
        label="Relative to total",
        color=COLOR_TOTAL,
        error_kw=dict(elinewidth=1.2, capsize=4, capthick=1.2, ecolor="#1a1a1a"),
        zorder=3
    )
    bars_known = ax.bar(
        x + width / 2,
        df_plot["percent_relative_known"],
        width,
        yerr=yerr_known,
        label="Relative to known",
        color=COLOR_KNOWN,
        error_kw=dict(elinewidth=1.2, capsize=4, capthick=1.2, ecolor="#1a1a1a"),
        zorder=3
    )

    # ── Data labels (% above each bar) ───────────────────────────────────────
    for bar in bars_total:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + yerr_total[1, list(bars_total).index(bar)] + 0.8,
            f"{h:.1f}%",
            ha="center", va="bottom",
            fontsize=7.5, color="#333333", fontfamily=FONT_FAMILY
        )
    for i, bar in enumerate(bars_known):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + yerr_known[1, i] + 0.8,
            f"{h:.1f}%",
            ha="center", va="bottom",
            fontsize=7.5, color="#333333", fontfamily=FONT_FAMILY
        )

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_ylabel("Prevalence (%)", fontsize=10, fontfamily=FONT_FAMILY, labelpad=10)
    ax.set_title(
        "Smoking status prevalence by category",
        fontsize=11, fontfamily=FONT_FAMILY, fontweight="bold", pad=14
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_cats, fontsize=10, fontfamily=FONT_FAMILY)
    ax.yaxis.set_tick_params(labelsize=9)

    # Add a little headroom above tallest bar + CI
    max_y = (df_plot["ci_high_relative_known"]).max()
    ax.set_ylim(0, max_y * 1.25)
    ax.set_yticks(range(0, int(max_y * 1.25) + 1, 10))

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")

    # Grid
    ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ── Legend ────────────────────────────────────────────────────────────────
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper right",
        bbox_to_anchor=(0.0, 1.15),
        ncol=1,
        handlelength=1.2,
        handleheight=1.0
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight",
                pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print("...prevalence figure saved successfully...")



def get_sample_size(connection, variable:str ):
    '''
    Get sample size for any of the following stratification analyses: 
    'admission_type','ward_name','tfc_group','year',
    'index_of_multiple_deprivation_decile','ethnicity_grouped','gender_desc', 'age_band'

    '''

    # --Patient type --
    if variable == "year":
        #  unique subject ids from YEARLY_TOTAL_PATIENT_COUNTS
        sample_size_d = {2022: 299172, 2023: 311146, 2024: 330308, 2025: 332526} 

    # --Admission type --
    elif variable == "admission_type":
        # elective inpatients (0) and non-elective i.e. through emergency (1) from the TRUST_COHORT_EPISODES_EMERGENCY 
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.PATIENT_TYPE_TOTAL_PATIENT_COUNTS 
        '''
        sample_size= load_data(connection, query )
        sample_size_d = sample_size.set_index(variable)['n_subjects'].to_dict()

    # --Ward name --
    elif variable == "ward_name":
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.WARD_TOTAL_PATIENT_COUNTS
        '''
        sample_size= load_data(connection, query )
        sample_size_d = sample_size.set_index(variable)['n_subjects'].to_dict()

    # --TFC name --
    elif variable == "tfc_group":
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TFC_TOTAL_PATIENT_COUNTS
        '''
        sample_size= load_data(connection, query )
        sample_size_d = sample_size.set_index(variable)['n_subjects'].to_dict()

    # --IMD decile --
    elif variable == "index_of_multiple_deprivation_decile":
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.IMD_TOTAL_PATIENT_COUNTS
        '''
        sample_size= load_data(connection, query )
        sample_size = sample_size.fillna('Unknown')
        sample_size_d = sample_size.set_index(variable)['n_subjects'].to_dict()

    # --Ethnicity grouped--
    elif variable == "ethnicity_grouped":
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_DEMO
        '''
        sample_size= load_data(connection, query )
        
        # Apply recategorisation ethnicity
        sample_size[variable] = sample_size["ethnicity_desc"].apply(lambda x: prev_category_clean.recategorise_ethnicity(str(x)))

        #sample_size_d = sample_size[variable].value_counts().to_dict()
        sample_size_d = (sample_size.groupby(variable)["subject"].nunique().to_dict())


    # --Gender --
    elif variable == "gender_desc":
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_DEMO
        '''
        sample_size= load_data(connection, query )
        # Gender
        #sample_size_d = sample_size[variable].value_counts().to_dict() 
        sample_size_d = (sample_size.groupby(variable)["subject"].nunique().to_dict())
    
    # --Age band--
    elif variable == "age_band":
        query= '''
        Select * from ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_DEMO
        '''
        sample_size= load_data(connection, query )
        
        # Define age band bins and labels
        age_bins = [0, 15, 19, 29, 39, 49, 59, 69, 79, 89, np.inf]
        age_labels = ['<16', '16-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80-89', '90+']

        sample_size[variable] = pd.cut(
            pd.to_numeric(sample_size['age']), bins=age_bins, labels=age_labels, right=True, include_lowest=True
        )

        #sample_size_d = sample_size[variable].value_counts().to_dict() 
        sample_size_d = (sample_size.groupby(variable)["subject"].nunique().to_dict())


    return sample_size_d


def current_smoker_trend(connection, smoking_status_df: pd.DataFrame, view: str = "recent"):

    df = smoking_status_df.copy()
    df['event_dt_tm'] = pd.to_datetime(df['event_dt_tm'], errors='coerce')
    df['year'] = df['event_dt_tm'].dt.year

    if view.lower() == "recent":
        df = (
            df.sort_values(['subject', 'year', 'event_dt_tm'])
              .drop_duplicates(subset=['subject', 'year'], keep='last')
        )
    elif view.lower() == "any":
        pass
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")

    trend_df = (
        df.groupby('year')
        .apply(lambda x: pd.Series({
            'known_smoking': x.loc[x['smoking_score'] != 0, 'subject'].nunique(),
            'current_smoker': x.loc[x['smoking_score'] == 4, 'subject'].nunique(),
            'ex_smoker': x.loc[x['smoking_score'] == 3, 'subject'].nunique(),
            'non_smoker': x.loc[x['smoking_score'] == 2, 'subject'].nunique(),
            'never_smoked': x.loc[x['smoking_score'] == 1, 'subject'].nunique(),
        }))
        .reset_index()
    )

    # Outside the loop — only needs computing once
    trend_df['total_patients'] = trend_df['year'].map(
        get_sample_size(connection, variable="year")
    )

    for col in ['known_smoking', 'current_smoker', 'ex_smoker', 'non_smoker', 'never_smoked']:
        trend_df[f'{col}_pct_relative_known'] = (trend_df[col] / trend_df['known_smoking'] * 100).round(2)
        if col == 'known_smoking':
            trend_df[f'{col}_pct_relative_total'] = (trend_df[col] / trend_df['total_patients'] * 100).round(2)

    trend_df['change_from_prev_year'] = trend_df['current_smoker_pct_relative_known'].diff().round(2)
    trend_df['pct_change_vs_prev'] = trend_df['current_smoker_pct_relative_known'].pct_change().mul(100).round(2)
    
    # write trend table
    output_path = f"output/tables/prevalence_{'operational' if view=='recent' else 'national'}_yearly_trend.xlsx"
    trend_df.to_excel(output_path, index=False)
    print(f"Saved yearly trend table → {output_path}")


    return trend_df



def plot_smoker_trend(trend_df: pd.DataFrame, view: str = "recent", plot_type= 'normal'):

    plt.figure(figsize=(8, 5))
    if plot_type== 'normal':
        # Plot the trend ---
        
        plt.plot(trend_df['year'], trend_df['current_smoker_pct_relative_known'], marker='o', linewidth=2)
        title = "prevalence_by_year"

    else:
        plt.plot(trend_df['year'], trend_df['current_smoker_pct_relative_known'], marker='o', linewidth=2, color='teal')
        title = "prevalence_by_year_with_trends"

        # Annotate with year-on-year change
        for i, row in trend_df.iterrows():
            if pd.notna(row['change_from_prev_year']):
                change = row['change_from_prev_year']
                color = 'black' if change < 0 else 'red'
                sign = '+' if change > 0 else ''
                plt.text(row['year'], row['current_smoker_pct_relative_known'] + 0.1, f"{sign}{change:.2f} pp", 
                        ha='center', fontsize=9, color=color)
    
    plt.title(
        f"Trend of Current Smokers ({'Operational' if view=='recent' else 'National'} Viewpoint)", 
        fontsize=14, 
        weight='bold'
    )
    plt.xticks(trend_df['year'].sort_values().unique())
    plt.xlabel('Year of Event', fontsize=12)
    plt.ylabel('Current Smoker Prevalence (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"output/figures/{title}_{'operational' if view=='recent' else 'national'}.png")
    plt.close()  


def load_data(connection, query: str ) -> pd.DataFrame:
    cur= connection.cursor()
    cur.execute(query)
    data = cur.fetchall()
    df = pd.DataFrame(data, columns= [ item[0].lower() for item in cur.description])
    return df
    


def compute_smoking_prevalence_by_factor(
    connection,
    smoking_status_df: pd.DataFrame,
    view: str = "any",
    grouping: str = "admission_type",
    is_trend: bool = False
):
    df = smoking_status_df.copy()
    df['event_dt_tm'] = pd.to_datetime(df['event_dt_tm'], errors='coerce')
    df['year'] = df['event_dt_tm'].dt.year

    if view.lower() == "recent":
        df = (
            df.sort_values(['subject', 'event_dt_tm'])
              .drop_duplicates(subset='subject', keep='last')
        )
        prevalence_type = "operational"
    elif view.lower() == "any":
        prevalence_type = "national"
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")

    def _summarize_by(group_col):
        grouped = (
            df.groupby(group_col)
            .apply(lambda x: pd.Series({
                'known_smoking': x.loc[x['smoking_score'] != 0, 'subject'].nunique(),
                'current_smoker': x.loc[x['smoking_score'] == 4, 'subject'].nunique(),
                'ex_smoker': x.loc[x['smoking_score'] == 3, 'subject'].nunique(),
                'non_smoker': x.loc[x['smoking_score'] == 2, 'subject'].nunique(),
                'never_smoked': x.loc[x['smoking_score'] == 1, 'subject'].nunique(),
            }))
            .reset_index()
        )

    
        for col in ['known_smoking', 'current_smoker', 'ex_smoker', 'non_smoker', 'never_smoked']:
            grouped['total_patients'] = pd.to_numeric(grouped[grouping].map(get_sample_size(connection, variable=grouping)))
            grouped[f'{col}_pct_relative_known'] = (grouped[col] / grouped['known_smoking'] * 100).round(2)
            if col == 'known_smoking':
                grouped[f'{col}_pct_relative_total'] = (grouped[col] / grouped['total_patients'] * 100).round(2)
        return grouped

    # Label maps per grouping
    label_maps = {
        "admission_type": {0: "Emergency", 1: "Unplanned Admission", 2: "Planned admission", 3: "Outpatients"},
    }

    df_grouped = _summarize_by(grouping)
    df_export = merge_with_pct(df_grouped)

    # Apply label map if applicable
    if grouping in label_maps:
        df_export[grouping] = df_export[grouping].replace(label_maps[grouping])

    # Add variable identifier column on the left
    df_export.insert(0, 'variable', grouping)

    return prevalence_type, df_export, df_grouped


def compute_all_smoking_prevalence(
    connection,
    smoking_status_df: pd.DataFrame,
    view: str = "any",
    groupings: list = None,
    is_trend: bool = False
):
    if groupings is None:
        groupings = [
            "age_band",
            "gender_desc",
            "ethnicity_grouped",
            "index_of_multiple_deprivation_decile",
            "admission_type",
            "ward_name",
            "tfc_group"
        ]

    all_tables = []
    prevalence_type = None

    for grouping in groupings:
        prevalence_type, df_export, _ = compute_smoking_prevalence_by_factor(
            connection=connection,
            smoking_status_df=smoking_status_df,
            view=view,
            grouping=grouping,
            is_trend=is_trend,
        )
        # Rename the grouping column to a generic name so tables stack cleanly
        df_export = df_export.rename(columns={grouping: 'category'})
        all_tables.append(df_export)

    combined = pd.concat(all_tables, ignore_index=True)

    output_path = f"output/tables/prevalence_{prevalence_type}_all_variables.xlsx"
    combined.to_excel(output_path, index=False)
    print(f"Saved combined table to {output_path}")

    return combined



def plot_smoker_by_factor(connection, df: pd.DataFrame, recent_summary_plot: pd.DataFrame, view: str = "recent", grouping: str = 'gender_desc', type: str = 'bar'):

    # Apply viewpoint logic 
    if view.lower() == "recent":
        prevalence_type = "operational"
    elif view.lower() == "any":
        prevalence_type = "national"
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")

    palette = ['#56B4E9', '#D55E00','#C8A2C8','#C8E6C9','#2E7D32']  

    dict_names = {'gender_desc': 'gender', 'ethnicity_grouped': 'ethnicity', 'age_band': 'age', 'admission_type':'admission type'}
    grouping_clean = dict_names.get(grouping)

    recent_summary_plot = recent_summary_plot.rename(columns={
    "known_smoking_pct_relative_total": "Known smoking status",
    "current_smoker_pct_relative_known": "Current smokers",
    "ex_smoker_pct_relative_known": "Ex-smokers",
    "non_smoker_pct_relative_known": "Non-smokers",
    "never_smoked_pct_relative_known": "Never-smoked",
    })

    if grouping == 'admission_type':
        label_map = {0: "Emergency", 1: "Unplanned Admission", 2:  "PLanned Admission", 3:"Outpatients"}
        recent_summary_plot['admission_type'] = recent_summary_plot['admission_type'].replace(label_map)


    if type == 'bar': 
        recent_summary_plot.plot(x=grouping, y=["Known smoking status","Current smokers","Ex-smokers", "Non-smokers", "Never-smoked"], kind="bar", color = palette, rot=0)
        plt.xlabel(f"{grouping_clean}")
        plt.ylabel("% patients")
        plt.title(f"Smoking prevalence by {grouping_clean}", fontsize=14)
        plt.legend(title="")
        plt.savefig(f"output/figures/prevalence_{prevalence_type}_by_{grouping_clean}_bar.png")
        plt.close()  

    elif type == 'line': 
        recent_summary_plot.plot(x=grouping, y=["Known smoking status","Current smokers","Ex-smokers", "Non-smokers", "Never-smoked"], kind="line", color = palette, rot=0, marker='o')
        plt.xlabel(f"{grouping_clean}")
        plt.ylabel("% patients")
        plt.title(f"Smoking prevalence by {grouping_clean}", fontsize=14)
        plt.legend(title="", loc='upper right')  # moved to top right
        plt.ylim(0, 100)                          # y-axis up to 100
        plt.grid(True, linewidth=0.5, alpha=0.4, linestyle="--")
        plt.savefig(f"output/figures/prevalence_{prevalence_type}_by_{grouping_clean}_line.png")
        plt.close()  

    elif type == 'pie':
        SCALE = 1 
        def to_pct(x):
            if isinstance(x, str):
                x = x.strip().replace('%','')
            return float(x) / SCALE

        def autopct_hide_small(min_pct=1):
            def _fmt(pct):
                return f"{pct:.0f}%" if pct >= min_pct else ""
            return _fmt

        CURRENT = '#D55E00'
        EX = '#C8A2C8'
        NON = '#C8E6C9'
        NEVER = '#2E7D32'

        n_plots = recent_summary_plot[grouping].nunique()
        n_cols = 2
        n_rows = np.ceil(n_plots / 2).astype(int)

        fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(8, 4*n_rows), constrained_layout=True)
        axes = np.atleast_1d(axes).ravel()

        for i, (_, row) in enumerate(recent_summary_plot.iterrows()):
            ax = axes[i]
            grouping_name = row.get(grouping, '')
            known = to_pct(row["Known smoking status"])
            
            current = to_pct(row["Current smokers"])
            ex = to_pct(row["Ex-smokers"])
            non = to_pct(row["Non-smokers"])
            never = to_pct(row["Never-smoked"])

            known = np.clip(known, 0, 100)
            current = np.clip(current, 0, known)
            non = np.clip(non, 0, known)
            never = np.clip(never, 0, known)

            # Single ring: Current, Ex, Non, Never smoker — no unknown, no outer ring
            sizes = [current, ex, non, never]
            colors = [CURRENT, EX, NON, NEVER]

            ax.pie(sizes, colors=colors, startangle=90,
                counterclock=False,
                wedgeprops=dict(width=0.45, edgecolor='white'),  # increased width to fill space
                autopct=autopct_hide_small(1),
                pctdistance=0.75)

            ax.set_title(str(grouping_name))

        for j in range(n_plots, n_rows * n_cols):
            fig.delaxes(axes[j])

        handles = [
            plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=CURRENT, markersize=10, label='Current smoker'),
            plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=EX, markersize=10, label='Ex-smoker'),
            plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=NON, markersize=10, label='Non-smoker'),
            plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=NEVER, markersize=10, label='Never-smoked'),
        ]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
        plt.savefig(f"output/figures/prevalence_{prevalence_type}_by_{grouping_clean}_pie.png")
        plt.close()
        print(f"...plot {grouping} saved successfully...")



def plot_smoker_by_imd(connection, recent_summary_plot: pd.DataFrame, view: str = "recent"):
        
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    # Apply viewpoint logic 
    if view.lower() == "recent":
        prevalence_type = "operational"
    elif view.lower() == "any":
        prevalence_type = "national"
    else:
        raise ValueError("Invalid view type. Use 'recent' or 'any'.")

    recent_summary_plot = recent_summary_plot.rename(columns={
        "known_smoking_pct_relative_total": "Known smoking status",
        "current_smoker_pct_relative_known": "Current smokers",
        "ex_smoker_pct_relative_known": "Ex-smokers",
        "non_smoker_pct_relative_known": "Non-smokers",
        "never_smoked_pct_relative_known": "Never-smoked",
    })

    colors = {
        "Known smoking status": "#56B4E9",
        "Current smokers": "#D55E00",
        "Ex-smokers":'#C8A2C8',
        "Non-smokers": '#C8E6C9',
        "Never-smoked": '#2E7D32'
    }

    # set IMD as the x-axis
    recent_summary_plot.plot(x="index_of_multiple_deprivation_decile", y=["Known smoking status","Current smokers", "Ex-smokers", "Non-smokers", "Never-smoked"], kind="line", color = colors, rot=45, marker = "o",ylim=(0, 100))
    plt.xlabel("Index of Multiple Deprivation (IMD)")
    plt.ylabel("% patients")
    plt.title("Smoking prevalence across IMD")
    plt.legend(title="", loc='upper right')  # moved to top right
    plt.ylim(0, 100)                          # y-axis up to 100
    plt.grid(True, linewidth=0.5, alpha=0.4, linestyle="--")
    plt.savefig(f"output/figures/prevalence_{prevalence_type}_by_imd.png")
    plt.close()
    print("...plot imd saved successfully...")

