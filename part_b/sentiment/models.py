"""The two models. They are identical except for the recurrent layer, so the comparison is fair:

    tokens [batch, 128] int32
      -> Embedding(vocab, 64, mask_zero)  (padding id 0 is masked: the recurrent layer skips those steps)
      -> SimpleRNN(64)  or  LSTM(64)      (only the final hidden state is used)
      -> Dropout(0.3)
      -> Dense(3, softmax)                -> probs [batch, 3]  (negative, neutral, positive)
"""

from __future__ import annotations

import keras
from keras import layers

from .config import MAX_LEN, NUM_CLASSES

EMBED_DIM = 64
UNITS = 64
DROPOUT = 0.3


def build_model(kind: str, vocab_size: int, max_len: int = MAX_LEN, embed_dim: int = EMBED_DIM,
                units: int = UNITS, dropout: float = DROPOUT) -> keras.Model:
    if kind not in ("rnn", "lstm"):
        raise ValueError(f"unknown model kind {kind!r}")
    recurrent = layers.SimpleRNN if kind == "rnn" else layers.LSTM
    tokens = keras.Input((max_len,), dtype="int32", name="tokens")
    # Without the mask a one-word review would be read as 127 padding steps + 1 word, and the padding would fill
    # the memory (measured: "Good" came out Negative). With it, every review is read only as its own words.
    x = layers.Embedding(vocab_size, embed_dim, mask_zero=True, name="embedding")(tokens)
    x = recurrent(units, name=kind)(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    probs = layers.Dense(NUM_CLASSES, activation="softmax", name="probs")(x)
    return keras.Model(tokens, probs, name=f"sentiment_{kind}")
