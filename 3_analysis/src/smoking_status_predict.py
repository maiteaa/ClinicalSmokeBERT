# Import necessary packages
import pandas as pd
import re
import json
import numpy as np
import joblib
import contractions
import os, sys
import glob
import pickle

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_curve, auc, RocCurveDisplay
from sklearn.preprocessing import label_binarize
from sklearn.metrics import precision_recall_fscore_support


import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback, set_seed
from tqdm import tqdm # progress bar
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path

# custom modules
import src.smoking_status_data_utils as ss_data_utils

def run_model(
    df: pd.DataFrame,
    config: dict,
    id2label: dict
):
    """
    predict, append predictions as columns

    Parameters
    ----------
    df : DataFrame with at least [text_col, y_col]
    text_col : name of the text column (input to models)
    model_paths : list of filepaths or a glob/dir pattern (e.g. 'models/*.joblib')
    save_predictions_csv : optional path to save df with prediction columns
    """
    text_col= config['free_text_column']
    model_paths= config['model_paths']
    model_type= config['model_type']

    BASE_DIR = Path().resolve().parents[1]
    model_paths = BASE_DIR / model_paths


    if model_type == "baseline":
        print("...Using baseline model to predict...")

        df, model_name= run_ml_model(df,text_col,model_paths,model_type)

        print("... Completes Baseline model prediction ...")

        df = ss_data_utils.post_processing(df, model_type, id2label, model_name= model_name)

    elif model_type == "bert":
        print("...Using bert model to predict...")

        df = run_bert_model(df, text_col, model_paths)

        print("... Completes Bert model prediction ...")

        df = ss_data_utils.post_processing(df, model_type, id2label, model_name= None)

    else:
        print("...Invalid model type in run model function...")
            

    return df

class TemperatureScalerFixed:
    def __init__(self, temperature: float):
        self.temperature = temperature

    def predict_proba(self, logits: torch.Tensor):
        scaled_logits = logits / self.temperature
        return F.softmax(scaled_logits, dim=1)


def run_bert_model(df: pd.DataFrame, text_col: str, model_path):
    # Offline mode
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    # ── GPU Setup ──────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    def clean_text(text):
        # Remove leading/trailing whitespace
        text = text.strip()

        # Remove repeats of 2+ for (-, =, +, _, ?, X, *) — case-insensitive
        repeat_pattern = re.compile(r"([\-=_\+?Xx\*])\1{1,}", flags=re.IGNORECASE)
        text = repeat_pattern.sub("", text)

        return text

    def format_relevant_data(df):

        # Rename the column 'max_smoking_status_score' to 'label'
        df.rename(columns={'max_smoking_status_score': 'label'}, inplace=True)
        # Apply the clean_text function to every row in the 'windows' column
        #df['windows'] = df['windows'].astype(str).apply(clean_text)
        # Clean Free-text cleaning on the stripped free-text
        #df['windows'] = df['windows'].astype(str).apply(clean_free_text_data)

        return df

    # format free-text
    df = format_relevant_data(df)

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.eval().to(device)  # move model to GPU

    # Verify model is on GPU
    print(f"Model device: {next(model.parameters()).device}")

    # Initialise scaler with fixed T
    scaler = TemperatureScalerFixed(temperature=1.9720)  # Best T from validation

    # Inference
    true_labels, pred_labels, pred_confidence = [], [], []
    batch_size = 32

    for i in tqdm(range(0, len(df), batch_size)):
        batch_df = df.iloc[i: i + batch_size]
        texts = batch_df["windows"].tolist()
        #labels = batch_df["label"].tolist()

        inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding="max_length", max_length=512)

        # Move inputs to GPU
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Verify inputs are on GPU (first batch only)
        if i == 0:
            print(f"Input device: {inputs['input_ids'].device}")

        with torch.inference_mode():  
            logits = model(**inputs).logits
            #probs = F.softmax(logits, dim=-1)
            probs = scaler.predict_proba(logits) # Apply temperature scaling
            preds = logits.argmax(dim=-1).cpu().numpy()   # back to CPU for numpy

            pred_labels.extend(preds)
            #true_labels.extend(labels)
            pred_confidence.extend(probs.max(dim=-1).values.cpu().numpy())

    # Attach predictions to dataframe
    df["pred_label"] = pred_labels
    df["pred_confidence"] = pred_confidence

    print(f"Inference complete. {len(df)} rows processed.")

    '''
    # Confusion Matrix
    cm = confusion_matrix(true_labels, pred_labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", xticks_rotation=45)

    # Save plot
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # Print classification report
    print(classification_report(true_labels, pred_labels))
    '''

    return df




def run_ml_model(
    df: pd.DataFrame,
    text_col,
    model_paths,
    model_type
):
     #if isinstance(model_paths, str):
    #    raw_paths = sorted(glob.glob(model_paths))
    #else:
    #    raw_paths = list(model_paths)

    # Keep files only
    # paths = [p for p in raw_paths if os.path.isfile(p)]

    # if not paths:
    #     raise FileNotFoundError(f"No model files found for: {model_paths}\nExpanded: {raw_paths}")

    # print("Will load these files:\n  " + "\n  ".join(repr(p) for p in paths))


    # for p in paths:
    # Derive a clean model name from filename
    model_name = os.path.basename(os.path.dirname(model_paths))
    print(f"Loading model '{model_name}' ")

    # Load
    try:
        model = joblib.load(model_paths)
    except Exception as e:
        raise RuntimeError(f"Failed to load {repr(model_paths)}: {type(e).__name__}: {e}") from e

    # Predict labels
    y_pred = model.predict(df[text_col])

    # Add prediction column
    pred_col = f"pred_{model_name}"
    df[pred_col] = y_pred

    # Add prediction probabilities column
    y_proba = model.predict_proba(df[text_col])  # shape: (n_samples, n_classes)
    confidences = np.max(y_proba, axis=1)  # shape: (n_samples,)

    # Add prediction column
    pred_prob_col = f"pred_prob_{model_name}"
    df[pred_prob_col] = confidences

    # Create a DataFrame with the probabilities
    #proba_df = pd.DataFrame(y_proba, columns=[f"Prob_class_{i}" for i in range(y_proba.shape[1])])

    # Concatenate with the original df
    #df = pd.concat([df, proba_df], axis=1)
    
    return df, model_name