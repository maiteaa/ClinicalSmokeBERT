import pandas as pd
import os
import re
import json
import numpy as np
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas
from typing import Any, List, TYPE_CHECKING
from dataclasses import dataclass
from typing import List, Tuple, Iterable, Optional
import bisect
from nltk.tokenize import RegexpTokenizer  # no model downloads needed
from bs4 import BeautifulSoup


# custom modules
import icare_textprocessing as it



def safe_clean_row(row):
    error_rows = []   

    try:
        return strip_html_css(row['final_blob_text'])
    except Exception as e:
        error_rows.append({
            'index': row.name,
            'event_id': row.get('event_id'),
            'error': str(e)[:300]  # truncate long messages
        })
        # return empty string (or row['blob_text'] if you prefer to keep original)
        return row['final_blob_text']



# Use an explicit “word” definition. Adjust if you want hyphens/apostrophes, etc.
WORD_TOKENIZER = RegexpTokenizer(r"\b\w+\b")

# 1) Tokenization with spans

@dataclass
class TokenIndex:
    text: str
    starts: List[int]
    ends: List[int]

def nltk_tokenize_with_spans(text: str) -> TokenIndex:
    if not text:
        return TokenIndex(text="", starts=[], ends=[])
    spans = list(WORD_TOKENIZER.span_tokenize(text))   # [(start, end), ...]
    starts = [s for s, _ in spans]
    ends   = [e for _, e in spans]
    return TokenIndex(text=text, starts=starts, ends=ends)

def tokenize_dataframe(df: pd.DataFrame, text_col: str, out_col: str = "tok") -> pd.DataFrame:
    """
    Tokenize once; store TokenIndex objects in df[out_col].
    """
    df = df.copy()
    df[out_col] = df[text_col].apply(nltk_tokenize_with_spans)
    return df


# 2) Keyword search 

def build_multi_substring_regex(substrings: List[str]) -> re.Pattern:
    """
    Build a regex that matches any word containing any of the given substrings.
    Equivalent to SQL ILIKE '%substr%'.
    """
    pattern_str = r"\b\w*(?:" + "|".join(map(re.escape, substrings)) + r")\w*\b"
    return re.compile(pattern_str, flags=re.IGNORECASE | re.UNICODE)

def build_substance_regex() -> re.Pattern:
    substrings = [
        "smok", "tobac", "nicoti", "varenicline", "cig",
        "weed", "cocaine", "marijuana", "canna", "bupropion", 
        "vap", "juul"]
    return build_multi_substring_regex(substrings)



# Sub-functions for the windowing function


# 1) Find multiple keyword matches

def find_multi_matches(text: str, compiled_re: re.Pattern) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in compiled_re.finditer(text)] if text else []

# 2) Take window for each match

def match_to_word_window(
    token_index: TokenIndex,
    match_span: Tuple[int, int],
    window: int
) -> Optional[Tuple[int, int]]:
    starts, ends = token_index.starts, token_index.ends
    n = len(starts)
    if n == 0:
        return None
    m_start, m_end = match_span
    # first word whose end > m_start
    i = bisect.bisect_right(ends, m_start)
    # last word whose start < m_end
    j = bisect.bisect_left(starts, m_end) - 1
    if i >= n or j < 0 or j < i:
        return None
    start_idx = max(0, i - window)
    end_idx_excl = min(n, j + 1 + window)
    return (start_idx, end_idx_excl)


# 3) Merge overlapping windows

def merge_windows(windows: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    windows = sorted(windows)
    merged: List[Tuple[int, int]] = []
    for s, e in windows:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        # If the next window’s start s ≤ last merged end, extend the last merged end to max(...).
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    return merged


# 4) Slice text by word-index windows

def slice_windows(token_index: TokenIndex, windows: Iterable[Tuple[int, int]]) -> List[str]:
    out = []
    n = len(token_index.starts)
    for s, e in windows:
        if s < 0 or e <= s or s >= n:
            continue
        e_adj = min(e, n)
        start_char = token_index.starts[s]
        end_char   = token_index.ends[e_adj - 1]
        out.append(token_index.text[start_char:end_char].strip())
    return out

# 5) Per-row de-dup

def dedup_list_preserve_order(lst: List[str]) -> List[str]:
    seen = set()
    return [x for x in lst if not (x in seen or seen.add(x))]



def _as_list_of_str(v: Any) -> List[str]:
    """
    Harden a value into a list[str].
    - list -> list[str]
    - str that looks like JSON array -> parse -> list[str]
    - plain str -> [str]
    - None -> []
    - anything else -> [str(value)]
    """
    if v is None:
        return []
    if isinstance(v, list):
        return ["" if x is None else str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return ["" if x is None else str(x) for x in parsed]
            except Exception:
                pass
        return [v]
    return [str(v)]

def windows_for_pattern(
    token_index: "TokenIndex",
    compiled_re: re.Pattern,
    window: int = 20,
    merge_overlaps: bool = True,
    dedup: bool = True,
) -> List[str]:
    """
    Return a list[str] of excerpts around regex matches.
    Ensures output is always list[str] (no None, no stray objects).
    """

    # Find all regex spans in the raw text and return a list of (start_char, end_char) for every match
    matches = find_multi_matches(token_index.text, compiled_re)
    if not matches:
        return []

    # Convert each match char-span to a word-index window
    raw_windows = []
    for span in matches:
        w = match_to_word_window(token_index, span, window)
        if w is not None:
            raw_windows.append(w)

    if not raw_windows:
        return []

    if merge_overlaps:
        raw_windows = merge_windows(raw_windows)

    excerpts = slice_windows(token_index, raw_windows)
    excerpts = ["" if x is None else str(x) for x in excerpts]
    return dedup_list_preserve_order(excerpts) if dedup else excerpts

def windows_for_pattern_series(
    tok_series: pd.Series,
    compiled_re: re.Pattern,
    window: int = 20,
    merge_overlaps: bool = True,
    dedup: bool = True,
) -> pd.Series:
    """
    Apply windows_for_pattern row-wise, then FORCE list[str] per row.
    """
    ser = tok_series.apply(
        lambda ti: windows_for_pattern(
            ti, compiled_re,
            window=window,
            merge_overlaps=merge_overlaps,
            dedup=dedup,
        )
    )
    return ser.apply(_as_list_of_str)


def generic_data_clean(df):
    
    # combine notes split notes
    df= it.combine_event_notes(df)

    # strip html and css tags
    df= it.clean_html_column(df= df, column= "blob_text", out_column= "final_blob_text_clean")

    # apply general free text cleaning
    df['final_blob_text_clean'] = df['final_blob_text_clean'].apply(it.clean_free_text_data)

    return df

def generic_data_clean_other(df):

    # strip html and css tags
    df= it.clean_html_column(df= df, column= "blob_text", out_column= "final_blob_text_clean")

    # apply general free text cleaning
    df['final_blob_text_clean'] = df['final_blob_text_clean'].apply(it.clean_free_text_data)
    df['event_id'] = None
    df['event_tag_txt'] = None
    df['event_title_txt'] = None
    df['encntr_id'] = None
    df['source_system'] = "Somerset"
    df['freetext_type'] = "Somerset free text"

    return df




def extract_windows(df_all):
    # ensure blob_text is string-ish
    df_all['final_blob_text_clean'] = df_all['final_blob_text_clean'].astype(str)

    # 1) Tokenise
    df_all = tokenize_dataframe(df_all, text_col="final_blob_text_clean", out_col="tok")

    # 2) Build the multi-substring regex once
    multi_re = build_substance_regex()

    # 3) Extract windows (20 words before/after; merge overlaps; dedup per row)
    df_all["windows"] = windows_for_pattern_series(df_all["tok"], compiled_re=multi_re, window=20)

    # 4) If you want the count per row:
    df_all["n_windows"] = df_all["windows"].apply(len)

    df_all_final = df_all[['subject','event_id','windows','n_windows','source_system','freetext_type', 'event_dt_tm',  'event_tag_txt', 'event_title_txt']]

    return df_all


def clean_preprocess_data(df_all_final):

    df_all_final = df_all_final[['subject','event_id','windows','n_windows','source_system','freetext_type', 'event_dt_tm', 'event_tag_txt', 'event_title_txt']] # ,'window_stems_all'

    #  Join strings with double line gap for streamlit app
    df_all_final["windows"] = df_all_final["windows"].apply(
        lambda lst: " \n\n ".join(lst) if isinstance(lst, list) else str(lst)
    )

    df_all_final["event_id"] = df_all_final["event_id"].astype(str)

    #  Make sure event_dt_tm is in correct format
    #  remove .000 for the somerset dates that are in different format
    #df_all_final['event_dt_tm'] = df_all_final['event_dt_tm'].str.strip().str.replace(r'\.\d{3}$', '', regex=True) 

    df_all_final["event_dt_tm"] = pd.to_datetime(df_all_final["event_dt_tm"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    df_all_final = df_all_final[df_all_final["windows"] != ""]

    return df_all_final



def window_matches_rule(window: str, terms, logic="or", case=False) -> bool:
    if window is None:
        return False

    text = str(window)
    if not case:
        text = text.lower()
        terms = [t.lower() for t in terms]

    if logic == "or":
        # any term is a substring of the window
        return any(t in text for t in terms)

    elif logic == "and":
        # all terms are substrings of the *same* window
        return all(t in text for t in terms)

    else:
        raise ValueError(f"Unknown logic: {logic}")



def filter_windows_in_column(df, config_exclusions, column="windows", case=False):
    df = df.copy()

    def filter_one_row(windows):
        # normalise to list
        if not isinstance(windows, (list, tuple)):
            windows = [windows]

        kept = []
        for w in windows:
            # does this window trigger ANY exclusion rule?
            excluded = False
            for rule in config_exclusions.values():
                if window_matches_rule(
                    w,
                    rule["terms"],
                    logic=rule.get("logic", "or"),
                    case=case,
                ):
                    excluded = True
                    break

            if not excluded:
                kept.append(w)

        return kept

    df[column] = df[column].apply(filter_one_row)

    df = df[df[column].map(lambda x: len(x) > 0)]
    

    return df
    
