"""Build part_b/data/{train,val,test}.csv from the Kaggle "Women's E-Commerce Clothing Reviews" CSV.

    python part_b/scripts/prepare_data.py [--raw path/to/Womens Clothing E-Commerce Reviews.csv]

Download (CC0): https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
Steps: drop rows without review text, join title + body, drop exact duplicates, rating 1-2 -> negative,
3 -> neutral, 4-5 -> positive, stratified 70/15/15 split with seed 42. Also writes data/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentiment.config import CLASS_NAMES, DATA_DIR, RAW_CSV, SPLITS  # noqa: E402
from sentiment.data import load_raw, stratified_split, write_split  # noqa: E402
from sentiment.text import tokenize  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw", type=Path, default=RAW_CSV)
    p.add_argument("--out", type=Path, default=DATA_DIR)
    args = p.parse_args(argv)
    if not args.raw.is_file():
        print(f"Raw CSV not found: {args.raw}\nDownload it from Kaggle (link in this script's docstring).")
        return 1
    rows = load_raw(args.raw)
    splits = stratified_split(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"source": "Kaggle nicapotato/womens-ecommerce-clothing-reviews (CC0: Public Domain)",
               "total": len(rows), "classes": list(CLASS_NAMES), "splits": {}}
    for s in SPLITS:
        write_split(splits[s], args.out / f"{s}.csv")
        counts = Counter(r["label"] for r in splits[s])
        summary["splits"][s] = {"total": len(splits[s]), **{c: counts[c] for c in CLASS_NAMES}}
    words = sorted(len(tokenize(r["text"])) for r in rows)
    summary["words_per_review"] = {"median": words[len(words) // 2], "p95": words[int(len(words) * 0.95)],
                                   "max": words[-1]}
    summary["ratings"] = dict(sorted(Counter(r["rating"] for r in rows).items()))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
