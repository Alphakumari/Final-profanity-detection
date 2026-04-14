# src/feature_engineering.py
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from tensorflow.keras.preprocessing.text     import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


class TextVectorizer:
    """
    Feature Engineering (from your whiteboard):
    Text Vectorization → TF-IDF, BoW, One-hot, Word2Vec / Embeddings
    Encoding → Profane = 1 | Non-profane = 0
    """

    def __init__(self, vocab_size: int = 10000, max_len: int = 100):
        self.vocab_size = vocab_size
        self.max_len    = max_len
        self.tokenizer  = None
        self.tfidf      = None
        self.bow        = None

    # ── TF-IDF ────────────────────────────────────────────────
    def fit_tfidf(self, texts):
        self.tfidf = TfidfVectorizer(
            max_features=self.vocab_size,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        X = self.tfidf.fit_transform(texts)
        print(f"TF-IDF matrix shape: {X.shape}")
        return X

    def transform_tfidf(self, texts):
        return self.tfidf.transform(texts)

    # ── Bag of Words ──────────────────────────────────────────
    def fit_bow(self, texts):
        self.bow = CountVectorizer(max_features=self.vocab_size)
        X = self.bow.fit_transform(texts)
        print(f"BoW matrix shape: {X.shape}")
        return X

    # ── Keras sequence encoder (feeds Embedding / LSTM) ───────
    def fit_tokenizer(self, texts):
        self.tokenizer = Tokenizer(
            num_words=self.vocab_size,
            oov_token='<OOV>'
        )
        self.tokenizer.fit_on_texts(texts)
        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        return self

    def encode(self, texts) -> np.ndarray:
        seqs = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(seqs, maxlen=self.max_len,
                             padding='post', truncating='post')

    # ── GloVe embedding matrix (optional pretrained weights) ──
    def build_glove_matrix(self, glove_path: str,
                           embed_dim: int = 100) -> np.ndarray:
        """
        Download GloVe: https://nlp.stanford.edu/projects/glove/
        Use glove.6B.100d.txt  →  set embed_dim=100
        """
        print("Loading GloVe embeddings...")
        glove = {}
        with open(glove_path, encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                glove[parts[0]] = np.array(parts[1:], dtype='float32')

        matrix = np.zeros((self.vocab_size + 1, embed_dim))
        found  = 0
        for word, idx in self.tokenizer.word_index.items():
            if idx <= self.vocab_size and word in glove:
                matrix[idx] = glove[word]
                found += 1
        print(f"GloVe: matched {found} / "
              f"{min(len(self.tokenizer.word_index), self.vocab_size)} words")
        return matrix