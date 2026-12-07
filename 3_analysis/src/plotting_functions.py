"""
forest_plot_multi.py
====================
Forest plot for multivariate GEE results (Odds Ratios) only.
 
Usage
-----
    from forest_plot_multi import plot_forest_multi
 
    multi_df, result = gee_logistic(config, df, independent_vars)
 
    plot_forest_multi(
        multi_df         = multi_df,
        independent_vars = independent_vars,
        numerical_vars   = config["NUMERICAL_VARS"],
        output_path      = "forest_plot_multi.png",
        labels           = {
            "age_at_event"                       : "Age at event (per year)",
            "year"                               : "Calendar year",
            "gender_desc"                        : "Sex",
            "gender_desc_Male"                   : "Male",
            "ethnicity_grouped"                  : "Ethnicity",
            "ethnicity_grouped_White"            : "White",
            "index_of_multiple_deprivation_decile": "IMD decile",
        },
    )
 
labels keys can be:
  - a variable name            → renames the section header
  - a GEE term (var_category)  → renames that category row
  - a numerical var name       → renames the header (row label stays "Per unit increase")
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
 
 
GREEN = "#1D9E75"
RED   = "#E24B4A"
GREY  = "#888780"
 
 
# =============================================================================
# HELPERS
# =============================================================================
 
def _sig_label(p: float) -> str:
    if pd.isna(p):   return ""
    if p < 0.001:    return "***"
    if p < 0.01:     return "**"
    if p < 0.05:     return "*"
    return ""
 
 
def _label(key: str, labels: dict) -> str:
    """Return display label for a variable or term, falling back to the raw key."""
    return labels.get(key, key)
 
 
def _infer_ref_from_df(var: str, df, labels: dict, ref_categories: dict) -> str:
    """
    Infer the reference category from the source dataframe.
    Matches get_dummies(drop_first=True): drops sorted-first unique value.
    Applies labels dict to the raw category string if a match exists.
    """
    # Use explicitly set reference if available, otherwise sorted-first
    ref_raw = ref_categories.get(var)
    if ref_raw is None:
        cats = sorted(df[var].dropna().astype(str).unique())
        if not cats:
            return None
        ref_raw = cats[0]
    term_key = f"{var}_{ref_raw}"
    return labels.get(term_key, labels.get(ref_raw, ref_raw))
 
 
def _parse_multi(multi_df, independent_vars, numerical_vars, labels, source_df, ref_categories):
    """
    Build ordered plot rows from GEE output.
 
    Each row is a dict with:
        type        : "header" | "ref" | "data"
        label       : display string (after applying labels dict)
        variable    : parent variable name
        or_         : float | nan
        ci_lo/ci_hi : float | nan
        p_value     : float | nan
 
    GEE term format: "{variable}_{category}" for categoricals,
                     "{variable}"            for numericals.
    Reference categories are inferred from source_df (sorted-first category,
    matching get_dummies drop_first=True behaviour).
    """
    num_set   = set(numerical_vars or [])
    all_terms = multi_df["Term"].tolist()
    rows      = []
 
    def _make_row(type_, label, var, r=None):
        return {
            "type": type_, "label": label, "variable": var,
            "or_":     float(r["OR"])            if r is not None else np.nan,
            "ci_lo":   float(r["OR_95CI_lower"]) if r is not None else np.nan,
            "ci_hi":   float(r["OR_95CI_upper"]) if r is not None else np.nan,
            "p_value": float(r["p_value"])        if r is not None else np.nan,
        }
 
    for var in independent_vars:
 
        if var in num_set:
            # ── Numerical: term is exactly the variable name ──────────────────
            if var not in all_terms:
                print(f"  [forest plot] WARNING: numerical var '{var}' not found "
                      f"in GEE terms — skipping.\n"
                      f"  Available terms: {all_terms}")
                continue
            r = multi_df[multi_df["Term"] == var].iloc[0]
            rows.append(_make_row("header", _label(var, labels), var))
            rows.append(_make_row("data", "  Per unit increase", var, r))
 
        else:
            # ── Categorical: terms are "{var}_{category}" ─────────────────────
            prefix    = var + "_"
            var_terms = multi_df[multi_df["Term"].str.startswith(prefix)]
 
            if var_terms.empty:
                print(f"  [forest plot] WARNING: categorical var '{var}' not found "
                      f"in GEE terms — skipping.\n"
                      f"  Available terms: {all_terms}")
                continue
 
            ref_cat = _infer_ref_from_df(var, source_df, labels, ref_categories)
            ref_label = f"  {ref_cat} (ref)" if ref_cat else "  [reference category]"
 
            rows.append(_make_row("header", _label(var, labels), var))
            rows.append(_make_row("ref", ref_label, var))
 
            for _, r in var_terms.iterrows():
                term = r["Term"]
                cat  = term[len(prefix):]
                display = "  " + labels.get(term, labels.get(cat, cat))
                rows.append(_make_row("data", display, var, r))
 
    return rows
 
def sort_imd_terms(multi_df, imd_col="index_of_multiple_deprivation_decile"):
    prefix   = imd_col + "_"
    imd_mask = multi_df["Term"].str.startswith(prefix)
    imd_rows = multi_df[imd_mask].copy()
    other    = multi_df[~imd_mask]

    imd_rows["_sort"] = imd_rows["Term"].str.replace(prefix, "").astype(float).astype(int)  # <-- this line
    imd_rows = imd_rows.sort_values("_sort").drop(columns="_sort")

    return pd.concat([other, imd_rows]).reset_index(drop=True)


# =============================================================================
# MAIN
# =============================================================================
 
def plot_forest_multi(
    multi_df: pd.DataFrame,
    independent_vars: list,
    source_df: pd.DataFrame | None = None,
    numerical_vars: list | None = None,
    labels: dict | None = None,
    ref_categories: dict | None = None,  
    output_path: str = "forest_plot_multi.png",
    x_min: float = 0.1,
    x_max: float = 5.0,
    figsize: tuple = (11, None),
    dpi: int = 150,
    title: str = "Multivariate analysis — Odds Ratios (GEE)",
):
    """
    Parameters
    ----------
    multi_df        : DataFrame returned by gee_logistic()
    independent_vars: list of variable names (controls display order)
    source_df       : the analysis DataFrame passed to gee_logistic() — used to
                      infer reference categories automatically. If None, falls back
                      to "[reference category]".
    numerical_vars  : list of continuous variables (default: [])
    labels          : dict mapping raw variable/term names to display strings.
                      Keys can be:
                        - variable name        → renames the section header
                        - GEE term (var_cat)   → renames that category row
                        - raw category string  → renames matching category rows
                      Any key not found falls back to the raw string.
    output_path     : save path — .png or .pdf
    x_min / x_max   : x-axis limits (log scale)
    figsize         : (width, height) — height auto-computed if None
    dpi             : resolution for raster output
    title           : figure title
    """

    multi_df = sort_imd_terms(multi_df)

    numerical_vars = numerical_vars or []
    labels         = labels or {}
    ref_categories = ref_categories or {}
    plot_rows = _parse_multi(multi_df, independent_vars, numerical_vars, labels, source_df, ref_categories)
 
    n_rows = len(plot_rows)
    height = figsize[1] or max(4, n_rows * 0.25 + 1.5)
    fig, ax = plt.subplots(figsize=(figsize[0], height))
 
    y_positions = list(range(n_rows - 1, -1, -1))
 
    for row, ypos in zip(plot_rows, y_positions):
 
        if row["type"] == "header":
            ax.text(x_min * 0.98, ypos, row["label"],
                    fontsize=9, fontweight="bold",
                    va="center", ha="right", color="#2C2C2A")
            ax.axhline(ypos, color="#D3D1C7", linewidth=0.5)
            continue
 
        if row["type"] == "ref":
            ax.text(x_min * 0.98, ypos, row["label"],
                    fontsize=8.5, va="center", ha="right",
                    color=GREY, style="italic")
            ax.plot(1.0, ypos, "D", color=GREEN, markersize=5,
                    zorder=3, markeredgewidth=0, alpha=0.4)
            ax.text(1.03, ypos, "1.00 [ref]",
                    fontsize=7.5, va="center", color=GREY)
            continue
 
        # Data row
        ax.text(x_min * 0.98, ypos, row["label"],
                fontsize=8.5, va="center", ha="right", color="#2C2C2A")
 
        or_, lo, hi, p = row["or_"], row["ci_lo"], row["ci_hi"], row["p_value"]
 
        if not np.isnan(or_):
            if not (np.isnan(lo) or np.isnan(hi)):
                ax.plot([lo, hi], [ypos, ypos], color=GREEN, linewidth=1.4, zorder=2)
                ax.plot([lo, lo], [ypos - 0.15, ypos + 0.15], color=GREEN, lw=1.0)
                ax.plot([hi, hi], [ypos - 0.15, ypos + 0.15], color=GREEN, lw=1.0)
            ax.plot(or_, ypos, "D", color=GREEN, markersize=6,
                    zorder=3, markeredgewidth=0)
 
            ci_str = (f"{or_:.2f} ({lo:.2f}–{hi:.2f}){_sig_label(p)}"
                      if not (np.isnan(lo) or np.isnan(hi))
                      else f"{or_:.2f}{_sig_label(p)}")
            x_ann = max(hi, x_min) * 1.04 if not np.isnan(hi) else or_ * 1.04
            ax.text(x_ann, ypos, ci_str,
                    fontsize=7.5, va="center", color="#444441")
 
    # Reference line
    ax.axvline(x=1.0, color=RED, linewidth=1.2, linestyle="--", zorder=1, alpha=0.8)
 
    # Axes
    ax.set_xscale("log")
    ax.set_xlim(0.25, x_max)
    ax.set_ylim(-0.5, n_rows - 0.5)
    nice_ticks = [t for t in [0.25, 0.5, 1.0, 2.0, 3.0, 4.0] if x_min <= t <= x_max]
    ax.set_xticks(nice_ticks)
    ax.set_xticklabels([str(t) for t in nice_ticks], fontsize=8.5)
    for xt in nice_ticks:
        ax.axvline(x=xt, color="#D3D1C7", linewidth=0.5, linestyle="-", zorder=0)
    ax.set_xlabel("Odds Ratio (log scale)", fontsize=8.5, labelpad=6)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#B4B2A9")
    ax.tick_params(axis="x", colors="#5F5E5A", length=3)
 
    # Legend
    legend_elements = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor=GREEN,
               markersize=7, label="OR (95%CI)"),
        Line2D([0], [0], color=RED, linewidth=1.5, linestyle="--",
               label="Reference"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              fontsize=8, frameon=True, framealpha=0.9, edgecolor="#D3D1C7")
 
    fig.text(0.12, 0.01, "* p < 0.05   ** p < 0.01   *** p < 0.001",
             fontsize=7.5, color=GREY, ha="left")
 
    fig.suptitle(title, fontsize=11, fontweight="500", y=0.995)
    plt.tight_layout(rect=[0, 0.02, 1, 0.995])
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"  Forest plot saved → {output_path}")
    plt.show()
    return fig, ax
 
