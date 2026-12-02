"""Read the Kaggle CSV, turn star ratings into 3 sentiment classes and make a stratified train/val/test split."""

from __future__ import annotations

import csv
import html
import random
from collections import defaultdict
from pathlib import Path

from .config import CLASS_NAMES, RATING_TO_LABEL, SEED, SPLIT_RATIOS, SPLITS

FIELDS = ("id", "rating", "label", "title", "text")


def clean(s: str) -> str:
    """Undo HTML escaping left in the source file (some texts contain "&amp;#39;" for an apostrophe), squeeze spaces."""
    return " ".join(html.unescape(html.unescape(s or "")).split())


def review_text(title: str, body: str) -> str:
    """The model reads the review title followed by the review body."""
    title, body = title.strip(), body.strip()
    return f"{title}. {body}" if title else body


def load_raw(path: Path) -> list[dict]:
    """Rows with review text, label from the rating, exact duplicates removed (first one kept)."""
    rows, seen = [], set()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            body = clean(row.get("Review Text") or "")
            if not body:
                continue
            title = clean(row.get("Title") or "")
            text = review_text(title, body)
            if text in seen:
                continue
            seen.add(text)
            rating = int(row["Rating"])
            rows.append({"id": int(row[""]), "rating": rating, "label": RATING_TO_LABEL[rating], "title": title,
                         "text": text})
    return rows


def title_rows(rows: list[dict]) -> list[dict]:
    """The review titles on their own ("Love it!", "Disappointed"): short texts with the same label as the review."""
    return [{**r, "text": r["title"]} for r in rows if r["title"]]


def stratified_split(rows: list[dict], ratios: dict[str, float] = SPLIT_RATIOS, seed: int = SEED) -> dict[str, list[dict]]:
    """Same class proportions in every split; deterministic for a given seed."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for label in CLASS_NAMES:
        items = sorted(by_label[label], key=lambda r: r["id"])
        rng.shuffle(items)
        n_train = round(len(items) * ratios["train"])
        n_val = round(len(items) * ratios["val"])
        out["train"] += items[:n_train]
        out["val"] += items[n_train:n_train + n_val]
        out["test"] += items[n_train + n_val:]
    for s in SPLITS:
        out[s].sort(key=lambda r: r["id"])
    return out


def write_split(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in FIELDS} for r in rows)


def read_split(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [{**r, "id": int(r["id"]), "rating": int(r["rating"])} for r in csv.DictReader(f)]


def label_ids(rows: list[dict]):
    import numpy as np

    return np.array([CLASS_NAMES.index(r["label"]) for r in rows], dtype=np.int32)
