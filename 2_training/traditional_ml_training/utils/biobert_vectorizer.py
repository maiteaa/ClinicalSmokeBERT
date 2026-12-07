# Dummy wrapper to integrate BERT embeddings into a pipeline

import torch                           # <-- add this here
from transformers import AutoTokenizer, AutoModel
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np


class BioBERTVectorizer(BaseEstimator, TransformerMixin):   # Create a custom transformer names BioBERTVectorizer that can be used like a scikit-learn TFIDFVectorizer
    def __init__(self, model_path, pooling='cls'):   # stores the arguments passed when you initialize the class:
        self.model_path = model_path
        self.pooling = pooling  # 'cls' or 'mean'   

    def fit(self, X, y=None):  # Loads the tokenizer and the model from the local path
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            self.model_path, local_files_only=True, 
        )
        self.model.eval()
        return self

    def transform(self, X):
        embeddings = []
        with torch.no_grad():  # turn off gradient tracking (saves memory)
            for sentence in X:
                inputs = self.tokenizer(sentence, return_tensors='pt', truncation=True, padding=True, max_length=512)
                outputs = self.model(**inputs)
                if self.pooling == 'cls':
                    emb = outputs.last_hidden_state[:, 0, :].squeeze(0)  # CLS token
                else:
                    emb = outputs.last_hidden_state.mean(dim=1).squeeze(0)  # mean over all tokens
                embeddings.append(emb.numpy()) # convert to NumPy array
        return np.vstack(embeddings) # stack all embeddings into a 2D matrix