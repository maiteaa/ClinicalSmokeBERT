# --- Imports ---
import streamlit as st
import numpy as np
import pandas as pd
import datetime
import re
import json
import html

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark.functions import col, lit
from typing import Any, List

# =============== CONFIG ===============
# Adjust these if your schema/table names differ
INPUT_TABLE    = "ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.TRUST_COHORT_ALL_FREE_TEXT"   # columns: EVENT_ID, SUBJECT, BLOB_TEXT
MAPPING_TABLE  = "ICHT_CA_SANDBOX_PROD.SMOKING_STATUS_SANDBOX.SMOKING_STATUS_USERNAME_EVENT_ID_MAPPING_2"  # columns: USERNAME, EVENT_ID
OUTPUT_TABLE   = "SMOKING_STATUS_LABELLED_OUTPUT_2"  # very important to use the test not actual labelled output
MAPPING_COLUMN = "EVENT_ID"


# =============== UTILS ===============
def highlight_keywords(text: str, all_keywords, group1, color1='yellow', color2='red'):
    """Escape HTML, then highlight keywords (simple stem-in-word match)."""
    if not text:
        return ""
    safe = html.escape(text)
    if not all_keywords:
        return safe
    pattern = '|'.join(re.escape(k) for k in all_keywords)
    regex = re.compile(r'\b[\w\-]*(' + pattern + r')[\w\-]*\b', re.IGNORECASE)

    def replacer(match):
        word = match.group(0)
        color = color1 if any(stem.lower() in word.lower() for stem in group1) else color2
        return f'<span style="background-color:{color}">{word}</span>'

    return regex.sub(replacer, safe)

def load_event_id_sets(session, username: str):
    """
    Returns: all_event_ids, completed_event_ids, remaining_event_ids
    """
    mapping_df = (
        session.table(MAPPING_TABLE)
        .filter(col("USERNAME") == lit(username))
        .select(MAPPING_COLUMN)
        .distinct()
    )
    all_event_ids = [r[MAPPING_COLUMN] for r in mapping_df.collect()]
    if not all_event_ids:
        return [], [], []

    out_df = (
        session.table(OUTPUT_TABLE)
        .filter(col("ANNOTATOR") == lit(username))
        .select("EVENT_ID")
        .distinct()
    )
    completed_event_ids = [r["EVENT_ID"] for r in out_df.collect()]
    remaining_event_ids = [e for e in all_event_ids if e not in set(completed_event_ids)]
    return all_event_ids, completed_event_ids, remaining_event_ids

def fetch_event_row(session, event_id: str):
    """Return dict with EVENT_ID, SUBJECT, WINDOWS, EVENT_DT_TM for one EVENT_ID."""
    df = (
        session.table(INPUT_TABLE)
        .filter(col("EVENT_ID") == lit(event_id))
        .select("EVENT_ID", "SUBJECT", "WINDOWS", "EVENT_DT_TM")
        .limit(1)
    )
    rows = df.collect()
    return rows[0].as_dict() if rows else None


def display_blob(blob_text: str):
    with st.expander("Labelling Definitions", expanded=True):
        st.markdown(
            "- **Current smoker:** smokes in the present or stopped smoking <=14 days ago.\n"
            "  If NRT mentioned, assume current smoker \n"
            "- **Ex-smoker:** smoked in the past but not present. \n"
            "  If >14 days without smoking, assume ex-smoker. \n"
            "- **Non-smoker:** does not smoke in the present and history of smoking is unknown,\n"
            "  or smoking: nil\n"
            "- **Never smoked:** does not smoke in the present or past\n"
            "- **Unknown:** no mention of smoking \n"
        )

    with st.expander("Common acronyms", expanded=False):
        st.markdown(
            "- **PY**: pack-years (frequency) ; **PPD**: packs per day ; **CPD**: cigarettes per day \n"
            "- **Qx**: quit x years ago ; **SHx**: smoking history ; **DH**: drug history \n"
            "- **CS**: current smoker ; **EXS**: ex-smoker ; **OCC**: occasional \n"
        )
    
    group1 = ["smok", "cig", "vape", "juul", "tobacco", "nicotin",
              "bupropion", "varenicline", "cessation",
              "cannabis", "weed", "cocaine"]
    group2 = ["F17", "H53.8", "K03.6", "P04.2", "X49", "Y19", "Z50.8", "Z58.7",
              "Z71.6", "Z72.0", "Z81.2", "Z86.4"]
    all_keywords = group1 + group2
    highlighted = highlight_keywords(blob_text or "", all_keywords, group1)

    # Add a header
    st.markdown(
    "<h6 style='margin-bottom:0px;'>Patient Note</h6>", 
    unsafe_allow_html=True
    )
    
    st.markdown(
        f"""
    <div style="border:2px solid #ccc; border-radius:10px; padding:20px; margin:10px;">
        {highlighted}
    </div>
    
    """, unsafe_allow_html=True)


# =============== INTERLEAVED, LIVE UI ===============
def render_labelling_ui(form_key: str):
    
    # ----- DRIVERS -----
    #cols = st.columns([4, 4]) 
    status = st.multiselect(
        "Smoking Status",
        ["Unknown", "Current smoker", "Ex-smoker", "Non-smoker", "Never smoked"],
        default=st.session_state.get(f"status_{form_key}", []),
        key=f"status_{form_key}",
    )
    
    # ----- SMOKING CONDITIONALS (right under Smoking Status) -----
    if {"Ex-smoker"}.issubset(set(status)):
         # Add a header
        
        flag_1428_default = st.session_state.flags.get(form_key, False)
        flagged_1428 = st.checkbox(
            "\n Did they quit 14-28 days ago? ",
            value=flag_1428_default,
            key=f"flag_1428_{form_key}",
            help="Tick if yes."
        )
        st.session_state.flags_1428[form_key] = bool(flagged_1428)
    
    st.text_area("Any comments or notes?", key=f"comments_{form_key}")

    # ----- Submit button in a tiny form (so we still have one click to save) -----
    _, _, col3 = st.columns([5,1,2])
    with col3:
        with st.form(f"submit_{form_key}", clear_on_submit=False):
            submitted = st.form_submit_button("Next >>")

    return submitted  # we’ll read values from st.session_state

# =============== MAIN APP ===============
def main():
    st.title("SmokStat Labelling")
    st.caption("Label each text blob with the smoking status. If more than one label applies, select all that apply.")

    session = get_active_session()
    username = st.user.user_name  

    # Session state
    if "case_index" not in st.session_state:
        st.session_state.case_index = 0
    if "flags_1428" not in st.session_state:
        st.session_state.flags_1428 = {}
    if "flags" not in st.session_state:
        st.session_state.flags = {}

    # Load assignments & progress
    all_event_ids, completed_event_ids, remaining_event_ids = load_event_id_sets(session, username)
    total_cases = len(all_event_ids)
    completed = len(completed_event_ids)
    remaining = len(remaining_event_ids)

    # st.markdown(f"**User:** `{username}`")
    st.markdown(f"**Progress:** {completed} of {total_cases} events completed")
    st.progress(0 if total_cases == 0 else completed / total_cases)

    if total_cases == 0:
        st.info("No events are mapped to your username yet.")
        return
    if remaining == 0:
        st.success("All your mapped events are completed. Nice work!")
        return

    # Keep index in bounds of remaining list
    if st.session_state.case_index >= remaining:
        st.session_state.case_index = 0

    # Current event
    event_id = remaining_event_ids[st.session_state.case_index]
    row = fetch_event_row(session, event_id)
    if not row:
        st.error(f"Could not load input data for EVENT_ID = {event_id}.")
        return

    #st.subheader(f"Event {st.session_state.case_index + 1} of {remaining}  •  EVENT_ID: {event_id}")

    # Source text
    display_blob(row.get("WINDOWS", ""))

    #st.caption(f"Patient year of birth: {row.get('BIRTH_DATE', '')}")
    st.caption(f"Clinical note date-time: {row.get('EVENT_DT_TM', '')}")

    # Add a header
    st.markdown(
    "<h6 style='margin-bottom:0px;'> \n Annotation Form</h6>", 
    unsafe_allow_html=True
    )

    # --- Flag UI (tickbox) ---
    flag_default = st.session_state.flags.get(event_id, False)
    flagged = st.checkbox(
        "Flag this case for second review",
        value=flag_default,
        key=f"flag_{event_id}",
        help="Tick to mark this case so someone can review it later."
    )
    st.session_state.flags[event_id] = bool(flagged)
    
    # Interleaved live UI for this event
    submitted = render_labelling_ui(form_key=str(event_id))

    if submitted:
        g  = st.session_state
        fk = str(event_id)

        status         = g.get(f"status_{fk}", [])
        flagged_1428   = g.get(f"flag_1428_{fk}", False)
        comments       = g.get(f"comments_{fk}", "")

        # Validate required drivers
        if not status:
            st.warning("Please select a smoking status before continuing.")
            return

        # Helpers
        def _to_num(x):
            if x in ("Unknown", "", None):
                return np.nan
            try:
                return float(x)
            except Exception:
                return np.nan
        def _clean(x): 
            return "" if x in ("Unknown","",None) else x


        # Build row
        annotation = {
            "EVENT_ID": row.get("EVENT_ID"),
            "SUBJECT_ID": row.get("SUBJECT"),
            "WINDOWS": row.get("WINDOWS"),
            "ANNOTATOR": username,
            "TIMESTAMP": datetime.datetime.now().isoformat(),
            "SMOKING_STATUS": json.dumps(status),
            "FLAG_1428": flagged_1428,
            "COMMENTS": comments,
            "FLAG_FOR_REVIEW": bool(st.session_state.flags.get(event_id, False)),            
        }

        # Save to Snowflake (table must already exist)
        df_save = pd.DataFrame([annotation])

        session.write_pandas(
            df_save,
            table_name= OUTPUT_TABLE,
            auto_create_table=True,  # table already exists
            # quote_identifiers=False,  # uncomment if the table was created quoted/lowercase
        )

        st.success("Saved!")

        # Recompute queue and advance
        all_event_ids, completed_event_ids, remaining_event_ids = load_event_id_sets(session, username)
        if not remaining_event_ids:
            st.success(" All your mapped events are completed. Thank you!")
            st.stop()

        st.session_state.case_index = 0  # start at first remaining
        st.rerun()

if __name__ == "__main__":
    main()
