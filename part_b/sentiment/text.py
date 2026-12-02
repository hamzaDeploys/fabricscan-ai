"""Tokenizer, vocabulary and padding. Plain Python, no TensorFlow.

The rules are deliberately simple so the website can repeat them byte for byte in TypeScript
(web/src/partb/text.ts); web/src/partb/parity.json checks that both give the same token ids.

1. lower-case, curly apostrophes -> straight
2. tokens = runs of a-z / 0-9, optionally followed by an apostrophe part ("don't", "it's" stay one token)
3. ids: 0 = padding, 1 = unknown word, 2.. = vocabulary words (most frequent first)
4. keep the first MAX_LEN ids, then pad with 0 at the FRONT, so the recurrent layer reads the real words last
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .config import MAX_LEN, MIN_COUNT, OOV_ID, PAD_ID, VOCAB_SIZE

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("’", "'").replace("‘", "'"))


def build_vocab(texts: Iterable[str], size: int = VOCAB_SIZE, min_count: int = MIN_COUNT) -> list[str]:
    """Words of the training texts, most frequent first (ties alphabetical), at most ``size - 2`` of them."""
    counts = Counter(tok for text in texts for tok in tokenize(text))
    ranked = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    return ranked[: size - 2]


class Encoder:
    def __init__(self, words: list[str], max_len: int = MAX_LEN):
        self.words = list(words)
        self.max_len = max_len
        self.index = {w: i + 2 for i, w in enumerate(self.words)}

    @property
    def vocab_size(self) -> int:
        return len(self.words) + 2

    def ids(self, text: str) -> list[int]:
        """Token ids of one text, before truncation and padding."""
        return [self.index.get(tok, OOV_ID) for tok in tokenize(text)]

    def encode(self, text: str) -> list[int]:
        ids = self.ids(text)[: self.max_len]
        return [PAD_ID] * (self.max_len - len(ids)) + ids

    def encode_many(self, texts: Iterable[str]):
        import numpy as np

        return np.array([self.encode(t) for t in texts], dtype=np.int32)

    def save(self, path: Path) -> None:
        data = {"pad_id": PAD_ID, "oov_id": OOV_ID, "max_len": self.max_len, "padding": "pre",
                "truncation": "keep_first", "token_pattern": _TOKEN.pattern, "words": self.words}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Encoder":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["words"], data["max_len"])
