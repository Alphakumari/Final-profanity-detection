# src/predict.py
import re
import json
import pickle
import numpy as np
from tensorflow.keras.models              import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class ObfuscationNormalizer:
    """
    Normalize leet speak, symbols, spacing tricks, homoglyphs
    BEFORE the model sees the text.
    """

    LEET_MAP = {
        '@': 'a', '4': 'a', '3': 'e', '1': 'i',
        '!': 'i', '0': 'o', '5': 's', '$': 's',
        '7': 't', '+': 't', '8': 'b', '6': 'g', '9': 'g',
    }

    HOMOGLYPH_MAP = {
        'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p',
        'с': 'c', 'х': 'x', 'ƒ': 'f', 'ü': 'u',
        'ï': 'i', 'ö': 'o', 'ä': 'a',
    }

    def normalize(self, text: str) -> str:
        text = str(text).lower()
        # 1. homoglyphs
        text = ''.join(self.HOMOGLYPH_MAP.get(c, c) for c in text)
        # 2. asterisks  f**k → fk
        text = re.sub(r'\*+', '', text)
        # 3. repeated chars  stuuupid → stupid
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        # 4. spaced-out letters  "f u c k" → "fuck"
        #    only collapse sequences where every token is 1 char
        parts = text.split()
        if len(parts) > 1 and all(len(p) == 1 for p in parts):
            text = ''.join(parts)
        # 5. leet → plain letters  (after collapsing spaces)
        text = ''.join(self.LEET_MAP.get(c, c) for c in text)
        # 6. strip leftover noise
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()


class ProfanityDetector:
    """
    Inference pipeline — obfuscation normalizer runs first,
    then tokenizer + model.
    """

    def __init__(self,
                 model_path:     str = 'artifacts/best_model.keras',
                 tokenizer_path: str = 'artifacts/tokenizer.pkl',
                 config_path:    str = 'artifacts/model_config.json'):
        self.model = load_model(model_path)
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        with open(config_path) as f:
            cfg = json.load(f)
        self.max_len    = cfg['max_len']
        self.threshold  = cfg['threshold']
        self.normalizer = ObfuscationNormalizer()

    def _clean(self, text: str) -> str:
        # Step 1: obfuscation normalization
        text = self.normalizer.normalize(text)
        # Step 2: remove URLs / HTML
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        return re.sub(r'\s+', ' ', text).strip()

    def predict(self, text: str) -> dict:
        cleaned = self._clean(text)
        seq     = self.tokenizer.texts_to_sequences([cleaned])
        padded  = pad_sequences(seq, maxlen=self.max_len,
                                padding='post', truncating='post')
        score   = float(self.model.predict(padded, verbose=0)[0][0])
        label   = 'profane' if score >= self.threshold else 'clean'
        return {
            'text'         : text,
            'normalized'   : cleaned,       # ← shows what model actually saw
            'label'        : label,
            'score'        : round(score, 4),
            'confidence'   : f"{max(score, 1 - score) * 100:.1f}%"
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]