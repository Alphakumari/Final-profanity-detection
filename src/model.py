# src/model.py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Bidirectional,
    Dense, Dropout, SpatialDropout1D
)
from tensorflow.keras.optimizers import Adam


class ProfanityRNN:
    """
    Modeling (from your whiteboard):
    DL - RNN → best option
    Architecture: Bidirectional LSTM
    """

    def __init__(self, vocab_size: int = 10001,
                 embed_dim: int = 128,
                 max_len: int = 100,
                 embedding_matrix=None):
        self.vocab_size       = vocab_size
        self.embed_dim        = embed_dim
        self.max_len          = max_len
        self.embedding_matrix = embedding_matrix
        self.model            = None

    def build(self, lstm1_units: int = 128,
              lstm2_units: int = 64,
              dropout_rate: float = 0.4,
              learning_rate: float = 1e-3):

        use_pretrained = self.embedding_matrix is not None

        embed = Embedding(
            input_dim    = self.vocab_size,
            output_dim   = self.embed_dim,
            input_length = self.max_len,
            weights      = [self.embedding_matrix] if use_pretrained else None,
            trainable    = not use_pretrained,
            name         = 'embedding'
        )

        self.model = Sequential([
            embed,
            SpatialDropout1D(0.2),
            Bidirectional(
                LSTM(lstm1_units, return_sequences=True,
                     dropout=0.2, recurrent_dropout=0.1),
                name='bilstm_1'
            ),
            Bidirectional(
                LSTM(lstm2_units, dropout=0.2, recurrent_dropout=0.1),
                name='bilstm_2'
            ),
            Dense(64, activation='relu'),
            Dropout(dropout_rate),
            Dense(1, activation='sigmoid', name='output')
        ], name='ProfanityDetector_BiLSTM')

        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        return self.model

    def summary(self):
        if self.model:
            self.model.summary()