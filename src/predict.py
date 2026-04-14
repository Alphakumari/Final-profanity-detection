# src/predict.py
import re
import json
import pickle
import numpy as np
from tensorflow.keras.models              import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class ProfanityDetector:
    """Single inference class used by both the notebook and the web app."""

    def __init__(self,
                 model_path:     str = 'artifacts/best_model.keras',
                 tokenizer_path: str = 'artifacts/tokenizer.pkl',
                 config_path:    str = 'artifacts/model_config.json'):
        self.model = load_model(model_path)
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        with open(config_path) as f:
            cfg = json.load(f)
        self.max_len   = cfg['max_len']
        self.threshold = cfg['threshold']

    def _clean(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    def predict(self, text: str) -> dict:
        seq    = self.tokenizer.texts_to_sequences([self._clean(text)])
        padded = pad_sequences(seq, maxlen=self.max_len,
                               padding='post', truncating='post')
        score  = float(self.model.predict(padded, verbose=0)[0][0])
        label  = 'profane' if score >= self.threshold else 'clean'
        return {
            'text'      : text,
            'label'     : label,
            'score'     : round(score, 4),
            'confidence': f"{max(score, 1 - score) * 100:.1f}%"
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]