"""Train the Simple RNN and the LSTM on the same data, compare them, export both to ONNX and publish to the website.

    python part_b/scripts/train.py                 # both models, default settings
    python part_b/scripts/train.py --epochs 3      # quick check
    python part_b/scripts/train.py --no-web        # do not touch web/

Both models get the same vocabulary, padding, optimiser (Adam 1e-3, clipnorm 1.0), batch size, class weights,
seed and early-stopping rule (best validation macro F1, patience 3). Only the recurrent layer differs.

Outputs
  part_b/weights/   vocab.json, rnn.keras, lstm.keras, rnn.onnx, lstm.onnx
  part_b/results/   metrics.json, figures/*.png
  web/public/part-b/  the two ONNX models, vocab.json, metrics.json, examples.json   (unless --no-web)
  web/src/partb/parity.json   tokenizer + model outputs the website tests compare against
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from sentiment import config  # noqa: E402
from sentiment.data import label_ids, read_split, title_rows  # noqa: E402
from sentiment.evaluation import macro_f1, summarize  # noqa: E402
from sentiment.text import Encoder, build_vocab, tokenize  # noqa: E402

PARITY_TEXTS = [
    "I absolutely love this dress, it fits perfectly and the fabric is soft!",
    "The material is cheap and it ripped after one wash. Returning it.",
    "It's okay. The color is nice but the sizing runs a bit large.",
    "Don’t buy this — the zipper broke on day 2 :(",
    "Good",
    "Not bad",
    "",
]


def set_seed(seed: int) -> None:
    import random

    import keras

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def class_weights(y: np.ndarray, mode: str = "sqrt") -> dict[int, float]:
    """balanced: n / (k * count), every class weighs the same in total. sqrt: the square root of that, a softer
    correction. Fully balanced weights (Positive 0.43 vs Neutral 2.67) pushed mildly positive texts ("good", "like
    the design") into Neutral / Negative, so the softer version is the default. none: all 1."""
    counts = np.bincount(y, minlength=config.NUM_CLASSES)
    balanced = len(y) / (config.NUM_CLASSES * counts)
    w = {"balanced": balanced, "sqrt": np.sqrt(balanced), "none": np.ones_like(balanced)}[mode]
    return {i: float(v) for i, v in enumerate(w)}


def read_handwritten() -> list[dict]:
    """30 everyday sentences written by the author (10 per class), a check on text unlike the dataset's reviews."""
    import csv

    path = config.DATA_DIR / "handwritten.csv"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def train_one(kind: str, enc: Encoder, data: dict, args) -> tuple[object, dict]:
    import keras

    from sentiment.models import build_model

    set_seed(args.seed)
    model = build_model(kind, enc.vocab_size)
    model.compile(optimizer=keras.optimizers.Adam(args.lr, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    (x_tr, y_tr), (x_va, y_va) = data["train"], data["val"]

    class BestValF1(keras.callbacks.Callback):
        """Records history, keeps the weights of the best validation macro F1, stops after `patience` bad epochs."""

        def __init__(self):
            super().__init__()
            self.history, self.best, self.best_epoch, self.wait, self.weights = [], -1.0, 0, 0, None

        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            secs = time.perf_counter() - self.t0
            f1 = macro_f1(y_va, self.model.predict(x_va, batch_size=512, verbose=0).argmax(1))
            row = {"epoch": epoch + 1, "loss": float(logs["loss"]), "accuracy": float(logs["accuracy"]),
                   "val_loss": float(logs["val_loss"]), "val_accuracy": float(logs["val_accuracy"]),
                   "val_macro_f1": f1, "seconds": round(secs, 1)}
            self.history.append(row)
            print(f"  [{kind}] epoch {epoch + 1}: loss {row['loss']:.4f}  val_loss {row['val_loss']:.4f}  "
                  f"val_acc {row['val_accuracy']:.4f}  val_macroF1 {f1:.4f}  ({secs:.0f}s)", flush=True)
            if f1 > self.best:
                self.best, self.best_epoch, self.wait, self.weights = f1, epoch + 1, 0, self.model.get_weights()
            else:
                self.wait += 1
                if self.wait >= args.patience:
                    self.model.stop_training = True

        def on_train_end(self, logs=None):
            if self.weights is not None:
                self.model.set_weights(self.weights)

    cb = BestValF1()
    t0 = time.perf_counter()
    model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs, batch_size=args.batch_size,
              class_weight=class_weights(y_tr, args.class_weights), callbacks=[cb], verbose=0, shuffle=True)
    info = {
        "kind": kind,
        "name": config.MODEL_NAMES[kind],
        "params": int(model.count_params()),
        "recurrent_params": int(model.get_layer(kind).count_params()),
        "epochs_run": len(cb.history),
        "best_epoch": cb.best_epoch,
        "best_val_macro_f1": cb.best,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "history": cb.history,
    }
    return model, info


def export_onnx(model, path: Path) -> None:
    import tensorflow as tf
    import tf2onnx

    spec = tf.TensorSpec((None, config.MAX_LEN), tf.int32, name="tokens")

    @tf.function(input_signature=[spec])
    def serve(tokens):
        return {"probs": model(tokens, training=False)}

    tf2onnx.convert.from_function(serve, input_signature=(spec,), opset=17, output_path=str(path))


def onnx_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # like the website (one WebAssembly thread)
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_probs(session, x: np.ndarray) -> np.ndarray:
    return np.concatenate([session.run(["probs"], {"tokens": x[i:i + 512]})[0] for i in range(0, len(x), 512)])


def latency_ms(session, x: np.ndarray, n: int = 200) -> float:
    for i in range(10):
        session.run(["probs"], {"tokens": x[i:i + 1]})
    t0 = time.perf_counter()
    for i in range(n):
        session.run(["probs"], {"tokens": x[i:i + 1]})
    return round((time.perf_counter() - t0) / n * 1000, 2)


def pick_examples(rows: list[dict], y: np.ndarray, preds: dict[str, np.ndarray], probs: dict[str, np.ndarray]) -> list[dict]:
    """Short test reviews for the website: clear cases per class, plus reviews where the two models disagree."""
    words = np.array([len(tokenize(r["text"])) for r in rows])
    short = (words >= 12) & (words <= 45)
    out, used = [], set()

    def add(idx: int, why: str) -> None:
        used.add(idx)
        r = rows[idx]
        out.append({"id": r["id"], "rating": r["rating"], "label": r["label"], "text": r["text"], "why": why,
                    "probs": {k: [round(float(v), 4) for v in probs[k][idx]] for k in probs}})

    for c, name in enumerate(config.CLASS_NAMES):
        both = np.where(short & (y == c) & (preds["rnn"] == c) & (preds["lstm"] == c))[0]
        both = sorted(both, key=lambda i: -(probs["lstm"][i][c] + probs["rnn"][i][c]))
        for i in both[:2]:
            add(int(i), f"both models agree: {name}")
    lstm_only = np.where(short & (preds["lstm"] == y) & (preds["rnn"] != y))[0]
    for c in range(config.NUM_CLASSES):
        cand = [int(i) for i in lstm_only if y[i] == c and int(i) not in used]
        cand.sort(key=lambda i: -probs["lstm"][i][y[i]])
        for i in cand[:1]:
            add(i, "only the LSTM is right")
    rnn_only = [int(i) for i in np.where(short & (preds["rnn"] == y) & (preds["lstm"] != y))[0] if int(i) not in used]
    rnn_only.sort(key=lambda i: -probs["rnn"][i][y[i]])
    for i in rnn_only[:1]:
        add(i, "only the Simple RNN is right")
    return out


def make_figures(metrics: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    colors = {"rnn": "#eb6834", "lstm": "#2a78d6"}
    models = metrics["models"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for k, m in models.items():
        ep = [h["epoch"] for h in m["history"]]
        axes[0].plot(ep, [h["loss"] for h in m["history"]], "--", color=colors[k], label=f"{m['name']} train")
        axes[0].plot(ep, [h["val_loss"] for h in m["history"]], "-", color=colors[k], label=f"{m['name']} val")
        axes[1].plot(ep, [h["val_accuracy"] for h in m["history"]], "-o", ms=3, color=colors[k], label=m["name"])
        axes[2].plot(ep, [h["val_macro_f1"] for h in m["history"]], "-o", ms=3, color=colors[k], label=m["name"])
        axes[2].axvline(m["best_epoch"], color=colors[k], alpha=0.3, lw=1)
    for ax, title in zip(axes, ["Loss (weighted train, val)", "Validation accuracy", "Validation macro F1"]):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=140)
    plt.close(fig)

    names = [config.DISPLAY_NAMES[c] for c in config.CLASS_NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (k, m) in zip(axes, models.items()):
        cm = np.array(m["test"]["confusion_matrix"], dtype=float)
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.55 else "black", fontsize=9)
        ax.set_xticks(range(3), names)
        ax.set_yticks(range(3), names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{m['name']} (test)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=140)
    plt.close(fig)

    labels = ["Accuracy", "Macro F1"] + [f"F1 {n}" for n in names]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4))
    for off, (k, m) in zip((-0.2, 0.2), models.items()):
        t = m["test"]
        vals = [t["accuracy"], t["macro_f1"]] + [t["per_class"][c]["f1"] for c in config.CLASS_NAMES]
        bars = ax.bar(x + off, vals, 0.38, color=colors[k], label=m["name"])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test set: Simple RNN vs LSTM")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    buckets = [b["bucket"] for b in models["lstm"]["test"]["by_length"]]
    x = np.arange(len(buckets))
    for off, (k, m) in zip((-0.2, 0.2), models.items()):
        vals = [b["macro_f1"] for b in m["test"]["by_length"]]
        bars = ax.bar(x + off, vals, 0.38, color=colors[k], label=m["name"])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, buckets)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test macro F1 by review length")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "f1_by_length.png", dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", choices=config.MODEL_KINDS, default=list(config.MODEL_KINDS))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--class-weights", choices=["sqrt", "balanced", "none"], default="sqrt")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--no-web", action="store_true")
    args = p.parse_args(argv)

    splits = {s: read_split(config.DATA_DIR / f"{s}.csv") for s in config.SPLITS}
    enc = Encoder(build_vocab(r["text"] for r in splits["train"]))
    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    enc.save(config.WEIGHTS_DIR / "vocab.json")
    # Training and validation also contain every review's title as a separate short example, so the models learn
    # short texts too ("Love it!", "Runs small"). The main test set stays the full reviews; the test titles are
    # reported separately as a short-text test.
    def encode(rows: list[dict]):
        return enc.encode_many(r["text"] for r in rows), label_ids(rows)

    data = {"train": encode(splits["train"] + title_rows(splits["train"])),
            "val": encode(splits["val"] + title_rows(splits["val"])),
            "test": encode(splits["test"])}
    test_titles = title_rows(splits["test"])
    handwritten = read_handwritten()
    y_hw = label_ids(handwritten) if handwritten else None
    x_tt, y_tt = encode(test_titles)
    words_tt = np.array([len(tokenize(r["text"])) for r in test_titles])
    x_te, y_te = data["test"]
    words_te = np.array([len(tokenize(r["text"])) for r in splits["test"]])
    oov = float(np.mean([t == config.OOV_ID for row in x_te for t in row if t != config.PAD_ID]))
    print(f"vocab {enc.vocab_size} ids, train {len(data['train'][1])} (reviews + titles), "
          f"val {len(data['val'][1])}, test {len(y_te)} reviews + {len(y_tt)} titles, test OOV rate {oov:.3%}")

    metrics = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": json.loads((config.DATA_DIR / "summary.json").read_text(encoding="utf-8")),
        "classes": list(config.CLASS_NAMES),
        "settings": {"vocab_size": enc.vocab_size, "max_len": config.MAX_LEN, "embed_dim": 64, "units": 64,
                     "dropout": 0.3, "optimizer": "Adam", "learning_rate": args.lr, "clipnorm": 1.0,
                     "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience,
                     "early_stopping": "best validation macro F1", "class_weights": class_weights(data["train"][1], args.class_weights),
                     "class_weight_mode": args.class_weights,
                     "seed": args.seed, "test_oov_rate": oov, "mask_padding": True,
                     "train_examples": {"reviews": len(splits["train"]), "titles": len(title_rows(splits["train"]))},
                     "val_examples": {"reviews": len(splits["val"]), "titles": len(title_rows(splits["val"]))},
                     "test_titles": len(test_titles)},
        "models": {},
    }
    preds, probs = {}, {}
    for kind in args.models:
        print(f"Training {config.MODEL_NAMES[kind]} ...", flush=True)
        model, info = train_one(kind, enc, data, args)
        model.save(config.WEIGHTS_DIR / f"{kind}.keras")
        onnx_path = config.WEIGHTS_DIR / f"{kind}.onnx"
        export_onnx(model, onnx_path)
        session = onnx_session(onnx_path)
        p_onnx = onnx_probs(session, x_te)
        p_keras = model.predict(x_te, batch_size=512, verbose=0)
        pt_onnx = onnx_probs(session, x_tt)
        pt_keras = model.predict(x_tt, batch_size=512, verbose=0)
        info["onnx_check"] = {
            "max_abs_diff": float(max(np.abs(p_onnx - p_keras).max(), np.abs(pt_onnx - pt_keras).max())),
            "argmax_agreement": float(np.concatenate([p_onnx.argmax(1) == p_keras.argmax(1),
                                                      pt_onnx.argmax(1) == pt_keras.argmax(1)]).mean())}
        info["latency_ms_per_review"] = latency_ms(session, x_te)
        info["onnx_kb"] = round(onnx_path.stat().st_size / 1024, 1)
        info["test"] = summarize(y_te, p_onnx.argmax(1), words_te)
        info["test_titles"] = summarize(y_tt, pt_onnx.argmax(1), words_tt)
        if handwritten:
            ph = onnx_probs(session, enc.encode_many(r["text"] for r in handwritten))
            info["handwritten"] = {
                "correct": int((ph.argmax(1) == y_hw).sum()), "total": len(handwritten),
                "per_class_correct": {c: int(((ph.argmax(1) == y_hw) & (y_hw == i)).sum())
                                      for i, c in enumerate(config.CLASS_NAMES)},
                "predictions": [{"text": r["text"], "label": r["label"],
                                 "predicted": config.CLASS_NAMES[int(q.argmax())],
                                 "probs": [round(float(v), 4) for v in q]} for r, q in zip(handwritten, ph)],
            }
            print(f"  hand-written check: {info['handwritten']['correct']}/{len(handwritten)} correct")
        preds[kind], probs[kind] = p_onnx.argmax(1), p_onnx
        metrics["models"][kind] = info
        t = info["test"]
        tt = info["test_titles"]
        print(f"  {info['name']}: test acc {t['accuracy']:.4f}  macro F1 {t['macro_f1']:.4f}  | titles acc "
              f"{tt['accuracy']:.4f}  macro F1 {tt['macro_f1']:.4f}  "
              f"onnx diff {info['onnx_check']['max_abs_diff']:.2e}  {info['latency_ms_per_review']} ms/review")

    if set(metrics["models"]) == {"rnn", "lstm"}:
        r, l = metrics["models"]["rnn"]["test"], metrics["models"]["lstm"]["test"]
        both_right = int(((preds["rnn"] == y_te) & (preds["lstm"] == y_te)).sum())
        metrics["comparison"] = {
            "winner": "lstm" if l["macro_f1"] >= r["macro_f1"] else "rnn",
            "macro_f1_gain": l["macro_f1"] - r["macro_f1"],
            "accuracy_gain": l["accuracy"] - r["accuracy"],
            "both_right": both_right,
            "only_lstm_right": int(((preds["lstm"] == y_te) & (preds["rnn"] != y_te)).sum()),
            "only_rnn_right": int(((preds["rnn"] == y_te) & (preds["lstm"] != y_te)).sum()),
            "both_wrong": int(((preds["rnn"] != y_te) & (preds["lstm"] != y_te)).sum()),
        }
        examples = pick_examples(splits["test"], y_te, preds, probs)
    else:
        examples = []

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_figures(metrics, config.FIGURES_DIR)

    # Parity fixture for the website tests: token ids from Python and probabilities from ONNX Runtime.
    parity = {"texts": []}
    for text in PARITY_TEXTS:
        ids = enc.encode(text)
        entry = {"text": text, "tokens": tokenize(text), "ids": ids}
        for kind in metrics["models"]:
            sess = onnx_session(config.WEIGHTS_DIR / f"{kind}.onnx")
            entry[kind] = [float(v) for v in sess.run(["probs"], {"tokens": np.array([ids], np.int32)})[0][0]]
        parity["texts"].append(entry)
    parity_path = config.PROJECT_ROOT / "web" / "src" / "partb" / "parity.json"
    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(json.dumps(parity, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_web:
        web = config.WEB_DIR
        web.mkdir(parents=True, exist_ok=True)
        for name in ["vocab.json"] + [f"{k}.onnx" for k in metrics["models"]]:
            shutil.copy2(config.WEIGHTS_DIR / name, web / name)
        (web / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (web / "examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
        figs = web / "figures"
        figs.mkdir(exist_ok=True)
        for f in config.FIGURES_DIR.glob("*.png"):
            shutil.copy2(f, figs / f.name)
        print(f"Website files written to {web}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
