"""Classify review text as Negative / Neutral / Positive with the trained Simple RNN or LSTM (ONNX, no TensorFlow).

    python part_b/predict.py "Love this top, the fabric is so soft!"           # LSTM (default)
    python part_b/predict.py "Ripped after one wash." --model rnn
    python part_b/predict.py --file reviews.txt                                 # one review per line
    python part_b/predict.py --eval                     # both models on data/test.csv (reviews, and titles alone)

Needs only numpy and onnxruntime. Files used: part_b/weights/{vocab.json, rnn.onnx, lstm.onnx}.
Model input: "tokens" int32 [batch, 128] (see sentiment/text.py); output: "probs" float32 [batch, 3].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sentiment.config import CLASS_NAMES, DATA_DIR, DISPLAY_NAMES, MODEL_NAMES, WEIGHTS_DIR  # noqa: E402
from sentiment.data import label_ids, read_split, title_rows  # noqa: E402
from sentiment.evaluation import summarize  # noqa: E402
from sentiment.text import Encoder, tokenize  # noqa: E402


def load(kind: str, weights: Path = WEIGHTS_DIR):
    import onnxruntime as ort

    return ort.InferenceSession(str(weights / f"{kind}.onnx"), providers=["CPUExecutionProvider"])


def predict(session, enc: Encoder, texts: list[str]) -> np.ndarray:
    x = enc.encode_many(texts)
    return np.concatenate([session.run(["probs"], {"tokens": x[i:i + 512]})[0] for i in range(0, len(x), 512)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("text", nargs="*", help="review text(s)")
    p.add_argument("--file", type=Path, help="text file, one review per line")
    p.add_argument("--model", choices=["rnn", "lstm"], default="lstm")
    p.add_argument("--eval", action="store_true", help="evaluate both models on part_b/data/test.csv")
    p.add_argument("--weights", type=Path, default=WEIGHTS_DIR)
    args = p.parse_args(argv)
    enc = Encoder.load(args.weights / "vocab.json")

    if args.eval:
        reviews = read_split(DATA_DIR / "test.csv")
        sets = {"reviews": reviews, "titles": title_rows(reviews)}  # titles = short-text test
        report = {}
        for kind in ("rnn", "lstm"):
            session = load(kind, args.weights)
            report[kind] = {}
            for name, rows in sets.items():
                y = label_ids(rows)
                words = np.array([len(tokenize(r["text"])) for r in rows])
                s = summarize(y, predict(session, enc, [r["text"] for r in rows]).argmax(1), words)
                report[kind][name] = {"accuracy": round(s["accuracy"], 4), "macro_f1": round(s["macro_f1"], 4)}
                print(f"{MODEL_NAMES[kind]:<11} test {name:<8} accuracy {s['accuracy']:.4f}   macro F1 "
                      f"{s['macro_f1']:.4f}   (n = {len(rows)})")
        print(json.dumps(report))
        return 0

    texts = list(args.text)
    if args.file:
        texts += [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        p.print_help()
        return 1
    probs = predict(load(args.model, args.weights), enc, texts)
    for text, pr in zip(texts, probs):
        k = int(pr.argmax())
        detail = "  ".join(f"{DISPLAY_NAMES[c]} {v:.1%}" for c, v in zip(CLASS_NAMES, pr))
        print(f"{DISPLAY_NAMES[CLASS_NAMES[k]]:<8} ({pr[k]:.1%})  [{detail}]  {text[:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
