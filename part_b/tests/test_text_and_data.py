"""Fast checks of the text pipeline, data split and metrics (no TensorFlow).  Run: pytest part_b/tests"""

import numpy as np

from sentiment.config import CLASS_NAMES, DATA_DIR, MAX_LEN, OOV_ID, PAD_ID, RATING_TO_LABEL, WEIGHTS_DIR
from sentiment.data import read_split, review_text, stratified_split
from sentiment.evaluation import confusion, summarize
from sentiment.text import Encoder, build_vocab, tokenize


def test_tokenize_keeps_negations_and_drops_punctuation():
    assert tokenize("Don’t BUY it!!! 10/10, it's bad.") == ["don't", "buy", "it", "10", "10", "it's", "bad"]
    assert tokenize("") == []


def test_vocab_is_frequency_ordered_and_min_count():
    words = build_vocab(["b a a", "c a b", "z"], size=10, min_count=2)
    assert words == ["a", "b"]  # z and c appear once


def test_encode_pre_pads_and_marks_unknown_words():
    enc = Encoder(["good", "bad"], max_len=5)
    assert enc.encode("good shirt") == [PAD_ID, PAD_ID, PAD_ID, 2, OOV_ID]
    assert enc.encode("good " * 9) == [2] * 5
    assert enc.vocab_size == 4


def test_rating_mapping_covers_all_stars():
    assert [RATING_TO_LABEL[r] for r in range(1, 6)] == ["negative", "negative", "neutral", "positive", "positive"]
    assert review_text("Great", " Soft fabric ") == "Great. Soft fabric"
    assert review_text("", "Soft") == "Soft"


def test_stratified_split_is_disjoint_and_keeps_proportions():
    rows = [{"id": i, "label": CLASS_NAMES[i % 3], "rating": 3, "text": str(i)} for i in range(300)]
    s = stratified_split(rows)
    ids = [r["id"] for part in s.values() for r in part]
    assert len(ids) == len(set(ids)) == 300
    assert {len(v) for v in s.values()} == {210, 45}
    assert sum(r["label"] == "neutral" for r in s["test"]) == 15


def test_committed_splits_do_not_overlap():
    texts = {name: {r["text"] for r in read_split(DATA_DIR / f"{name}.csv")} for name in ("train", "val", "test")}
    assert not texts["train"] & texts["test"]
    assert not texts["train"] & texts["val"]
    assert not texts["val"] & texts["test"]


def test_saved_vocab_round_trips():
    enc = Encoder.load(WEIGHTS_DIR / "vocab.json")
    assert enc.max_len == MAX_LEN
    assert len(enc.encode("love this dress")) == MAX_LEN


def test_metrics():
    y = np.array([0, 0, 1, 2, 2, 2])
    p = np.array([0, 1, 1, 2, 2, 0])
    assert confusion(y, p).tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]
    s = summarize(y, p, np.array([5, 50, 90, 5, 5, 5]))
    assert abs(s["accuracy"] - 4 / 6) < 1e-9
    assert s["by_length"][0]["n"] == 4
