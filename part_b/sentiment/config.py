"""Part B constants shared by the data script, training, tests, predict.py and (via vocab.json) the website.

This module must stay importable without TensorFlow.
"""

from __future__ import annotations

from pathlib import Path

PART_B_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART_B_ROOT.parent

# Raw Kaggle download (not committed) and the committed, cleaned splits.
RAW_CSV = (PROJECT_ROOT / "data" / "external" / "kaggle" / "nicapotato__womens-ecommerce-clothing-reviews"
           / "Womens Clothing E-Commerce Reviews.csv")
DATA_DIR = PART_B_ROOT / "data"
WEIGHTS_DIR = PART_B_ROOT / "weights"
RESULTS_DIR = PART_B_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
WEB_DIR = PROJECT_ROOT / "web" / "public" / "part-b"

# Order matters: index i is the model's output unit i. Never reorder after training.
CLASS_NAMES: tuple[str, ...] = ("negative", "neutral", "positive")
DISPLAY_NAMES: dict[str, str] = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}
NUM_CLASSES = len(CLASS_NAMES)

# Star rating -> sentiment class.
RATING_TO_LABEL: dict[int, str] = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}

SEED = 42
SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS: tuple[str, ...] = tuple(SPLIT_RATIOS)

# Text encoding (the website repeats exactly these rules in web/src/partb/text.ts).
VOCAB_SIZE = 10_000  # including the two reserved ids below
MIN_COUNT = 2  # a word must appear at least this often in the training split to get its own id
MAX_LEN = 128  # tokens per review; longer reviews keep their first MAX_LEN tokens, shorter ones are pre-padded
PAD_ID = 0
OOV_ID = 1

MODEL_KINDS: tuple[str, ...] = ("rnn", "lstm")
MODEL_NAMES: dict[str, str] = {"rnn": "Simple RNN", "lstm": "LSTM"}
