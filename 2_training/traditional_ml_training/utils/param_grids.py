from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# ---- Shared word-level options (apply to BOTH Count & TF-IDF) ----
SHARED_WORD = {
        "vec__ngram_range": [(1,1), (1,2)],         # each feature is a unigram (1,1), or features include unigrams + bigrams (1,2)
        "vec__min_df": [1, 2, 5],                   # ignore very rare words - 1 = keep words that appear in a minimum of 1, 2 or 5 docs 
        "vec__max_df": [0.9, 1.0],                  # ignore very common words (0.9 = remove terms appearing in more than 90% documents, 1.0 = keep everything)
        "vec__stop_words": [None, "english"],       # drop stopwords (None or from Engligh dictionary)
}

# ---- CountVectorizer-only grid (no TF-IDF params here) ----
COUNT_SPACE = { "vec": [CountVectorizer()], **SHARED_WORD }

# ---- TfidfVectorizer-only grid (includes TF-IDF weighting params) ----
TFIDF_SPACE = {
        "vec": [TfidfVectorizer()],
        **SHARED_WORD,
        # TF-IDF-specific knobs:
        "vec__use_idf": [True, False],              # True = applies the full TF-IDF weighting, False = skips IDF and just get term frequencies (like countvectoriser but with TF normalisation)
        "vec__smooth_idf": [True, False],           # use
        "vec__sublinear_tf": [True, False],         # True = uses log scaling (1+log(tf)), False = uses raw term frequencies (like counts)
        "vec__norm": ["l2", None],                  # normalises each document vector to unit length (so longer docs don't dominate)
}

# ---- Character n-gram spaces (strong baseline; optional) ----

CHAR_SPACE = {
        "vec": [TfidfVectorizer(analyzer="char"), TfidfVectorizer(analyzer="char_wb")],         # "char" = builds character n-grams over raw text (includes punctuation), "char_wb" = builds char over words (excludes punctation)
        "vec__ngram_range": [(3,5), (3,6)],                                                     # extracts all character sequences of length 3, 4, 5 or 3, 4, 5, 6
        "vec__min_df": [1, 2, 5],                                                               # keeps only n-grams that appear in at least 1, 2 or 5 documents
        "vec__max_df": [1.0],                                                                   # keeps all n-grams
}


# ---- Model-specific parameters ----

# Classifier-specific hyperparameters ONLY (prefixed with "clf__")
CLF_PARAMS = {
        "logreg": {
            'clf__C': [0.1, 1, 10],                         # Regularization strength 
            'clf__solver': ['liblinear', 'lbfgs'],          # Solvers for Logistic Regression
            'clf__multi_class': ['ovr', 'multinomial']      # One-vs-rest (multiple binary models together) or multinomial (one unified model with a softmax loss across all classes)
            }, 
        "svm": {
            'clf__C': [0.1, 1, 10],                         # Regularization strength
            'clf__kernel': ['linear', 'rbf'],               # SVM Kernel
            'clf__gamma': ['scale', 'auto'],                # Kernel coefficient
            'clf__decision_function_shape': ['ovr', 'ovo']  # optional
            }, 
        "rf": {
            'clf__n_estimators': [50, 100, 200],            # Number of trees in the Random Forest
            'clf__max_depth': [10, 20, None],               # Maximum depth of the tree
            'clf__min_samples_split': [2, 5, 10]            # Minimum samples to split a node
            },
        "mnb": {
            'clf__alpha': [0.5, 1.0, 2.0],                  # Additive smoothing parameter
            'clf__fit_prior': [True, False]                 # Whether to learn class prior probabilities
            },
        "xgb": {
            'clf__n_estimators': [50, 100, 200],            # number of boosting rounds 9how many trees to build)
            'clf__max_depth': [3, 5, 7],                    # depth of each tree
            'clf__learning_rate': [0.01, 0.1, 0.2],         # slow learning (more trees, better generalisation) vs fast learning (less trees, worse generalisation)
            'clf__subsample': [0.7, 1.0],                   # fraction of training data (adds randomness)
            'clf__colsample_bytree': [0.7, 1.0]             # fraction of features sampled for each tree
            },
}

# Grids per classifier+vectorizer
GRIDS = {
    "logreg": {
        "count": {**COUNT_SPACE, **CLF_PARAMS["logreg"]},
        "tfidf": {**TFIDF_SPACE, **CLF_PARAMS["logreg"]},
        "char":  {**CHAR_SPACE,  **CLF_PARAMS["logreg"]},
        "bert": {**CLF_PARAMS["logreg"]},
    },
    "svm": {
        "count": {**COUNT_SPACE, **CLF_PARAMS["svm"]},
        "tfidf": {**TFIDF_SPACE, **CLF_PARAMS["svm"]},
        "char":  {**CHAR_SPACE,  **CLF_PARAMS["svm"]},
        "bert": {**CLF_PARAMS["svm"]},
    },
    "mnb": {
        "count": {**COUNT_SPACE, **CLF_PARAMS["mnb"]},
        "tfidf": {**TFIDF_SPACE, **CLF_PARAMS["mnb"]},
        "bert": {**CLF_PARAMS["mnb"]},
    },
    "rf": {
        "count": {**COUNT_SPACE, **CLF_PARAMS["rf"]},
        "tfidf": {**TFIDF_SPACE, **CLF_PARAMS["rf"]},
        "bert": {**CLF_PARAMS["rf"]},
    },
    "xgb": {
        "count": {**COUNT_SPACE, **CLF_PARAMS["xgb"]},
        "tfidf": {**TFIDF_SPACE, **CLF_PARAMS["xgb"]},
        "bert": {**CLF_PARAMS["xgb"]},
    },
}

def get_grids(clf_key: str, estimator, which=("count","tfidf","char","bert")):
    """
    Return a list of param grids for a classifier key and a given estimator.
    Each grid has 'clf': [estimator] injected so you can pass them straight to GridSearchCV.
    """
    out = []
    for w in which:
        if w in GRIDS.get(clf_key, {}):
            g = dict(GRIDS[clf_key][w])  # copy
            g["clf"] = [estimator]
            out.append(g)
    return out


def get_grids_2(clf_key, estimator=None, which=None):
    spaces = GRIDS.get(clf_key, {})
    if not spaces:
        raise KeyError(f"Unknown clf_key={clf_key}. Available: {list(GRIDS)}")

    # normalize `which`
    if which is None:
        keys = list(spaces.keys())
    elif isinstance(which, str):
        keys = [which.strip()]                 # or map to lower() if your keys are lower-case
    else:
        keys = list(which)

    # keep only valid keys
    keys = [k for k in keys if k in spaces]

    if not keys:
        raise KeyError(f"`which`={which!r} not found for {clf_key}. Available: {list(spaces.keys())}")

    return [dict(spaces[k]) for k in keys]     # return list of dicts (copies)


    

