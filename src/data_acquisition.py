# src/data_acquisition.py
import os
import random
import pandas as pd
import numpy as np


class DataAcquisition:

    def load_jigsaw(self, csv_path: str) -> pd.DataFrame:
        """
        Load Jigsaw train.csv and collapse 6 label columns into one binary label.
        Profane = 1  |  Clean = 0
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Dataset not found at {csv_path}.\n"
                "Download from: https://www.kaggle.com/competitions/"
                "jigsaw-toxic-comment-classification-challenge/data"
            )
        df = pd.read_csv(csv_path)
        toxic_cols = ['toxic', 'severe_toxic', 'obscene',
                      'threat', 'insult', 'identity_hate']
        df['label'] = df[toxic_cols].max(axis=1).astype(int)
        df = df[['comment_text', 'label']].rename(
            columns={'comment_text': 'text'})
        df = df.dropna(subset=['text'])
        df['text'] = df['text'].astype(str)
        print(f"Loaded {len(df)} rows  |  "
              f"Profane: {df['label'].sum()}  |  "
              f"Clean: {(df['label']==0).sum()}")
        return df

    def load_csv(self, csv_path: str) -> pd.DataFrame:
        """Generic loader for any CSV with 'text' and 'label' columns."""
        df = pd.read_csv(csv_path)
        assert 'text' in df.columns and 'label' in df.columns, \
            "CSV must have 'text' and 'label' columns."
        return df

    # ── Augmentation: (i) Replace with synonyms ───────────────
    SYNONYM_MAP = {
        'stupid': ['dumb', 'idiotic', 'foolish'],
        'idiot':  ['moron', 'fool', 'imbecile'],
        'hate':   ['despise', 'loathe', 'detest'],
        'bad':    ['terrible', 'awful', 'dreadful'],
        'ugly':   ['hideous', 'grotesque', 'repulsive'],
        'liar':   ['deceiver', 'fraud', 'cheat'],
    }

    def replace_synonyms(self, text: str) -> str:
        words = text.split()
        return ' '.join(
            random.choice(self.SYNONYM_MAP[w.lower().strip('.,!?')])
            if w.lower().strip('.,!?') in self.SYNONYM_MAP and random.random() > 0.5
            else w
            for w in words
        )

    # ── Augmentation: (ii) Bigram flip ────────────────────────
    def bigram_flip(self, text: str) -> str:
        words = text.split()
        if len(words) < 2:
            return text
        idx = random.randint(0, len(words) - 2)
        words[idx], words[idx + 1] = words[idx + 1], words[idx]
        return ' '.join(words)

    # ── Augmentation: (iii) Back translate (stub) ─────────────
    def back_translate(self, text: str) -> str:
        """
        Uncomment when deep-translator is installed:
        from deep_translator import GoogleTranslator
        mid = GoogleTranslator(source='en', target='fr').translate(text)
        return GoogleTranslator(source='fr', target='en').translate(mid)
        """
        return text

    # ── Augmentation: (iv) Add noise ──────────────────────────
    def add_noise(self, text: str, p: float = 0.08) -> str:
        words = text.split()
        noisy = []
        for w in words:
            if random.random() < p and len(w) > 2:
                pos = random.randint(1, len(w) - 1)
                w = w[:pos] + random.choice('aeiou') + w[pos:]
            noisy.append(w)
        return ' '.join(noisy)

    def augment_minority(self, df: pd.DataFrame,
                         methods=('synonyms', 'flip', 'noise')) -> pd.DataFrame:
        """Augment only the profane class to help with class imbalance."""
        profane = df[df['label'] == 1].copy()
        new_rows = []
        for _, row in profane.iterrows():
            t = row['text']
            if 'synonyms' in methods:
                t = self.replace_synonyms(t)
            if 'flip' in methods:
                t = self.bigram_flip(t)
            if 'noise' in methods:
                t = self.add_noise(t)
            new_rows.append({'text': t, 'label': 1})
        augmented = pd.DataFrame(new_rows)
        result = pd.concat([df, augmented], ignore_index=True)
        result = result.sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"After augmentation: {len(result)} rows  |  "
              f"Profane: {result['label'].sum()}  |  "
              f"Clean: {(result['label']==0).sum()}")
        return result