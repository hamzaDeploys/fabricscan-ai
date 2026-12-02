# Project Part B: Simple RNN vs LSTM for review sentiment

**Assignment 3 · Deep Learning · Hamza · Superior University, Gold Campus · Instructor: Dr. Munir Ahmed**

A basic recurrent neural network (Simple RNN) and an LSTM are trained on the **same text dataset** with the **same
settings** to classify clothing reviews as **Positive, Neutral or Negative**, then compared. Only the recurrent layer
differs between the two models.

| | |
|---|---|
| **Live demo** | **https://fabricscan-ai.vercel.app/part-b/** (both models run in the browser; "Part B" tab in the navbar) |
| **Report** | [docs/REPORT.md](docs/REPORT.md) |
| **Dataset** | [data/](data/) (cleaned train / val / test CSV) · original: [Kaggle, CC0](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) |
| **Weights** | [weights/](weights/): `rnn.onnx`, `lstm.onnx`, `rnn.keras`, `lstm.keras`, `vocab.json` |
| **Metrics** | [results/metrics.json](results/metrics.json) · figures in [results/figures/](results/figures/) |

## Results (test set, 3,396 reviews never used for training or model selection)

| Model | Accuracy | Macro F1 | F1 Negative | F1 Neutral | F1 Positive | Parameters | Epochs (best) |
|---|---|---|---|---|---|---|---|
| Simple RNN | 73.3% | 54.7% | 43.6% | 33.0% | 87.5% | 487,811 | 5 (2) |
| **LSTM** | **75.1%** | **59.3%** | **55.5%** | **34.6%** | **87.9%** | 512,579 | 6 (3) |

Macro F1 by review length: short (< 40 words) RNN 58.3% / LSTM 58.8%, medium (40-79) 57.2% / 60.7%,
**long (80+) 49.1% / 57.3%**. The LSTM's advantage grows with the length of the review, as expected from its gated
cell state (no vanishing gradient over long sequences).

![Comparison](results/figures/comparison.png)

## Quick test

```bash
pip install numpy onnxruntime
python part_b/predict.py "Love this top, the fabric is so soft!"            # LSTM
python part_b/predict.py "Ripped after one wash." --model rnn               # Simple RNN
python part_b/predict.py --eval                                             # both models on data/test.csv
```

`--eval` prints `Simple RNN test accuracy 0.7329 macro F1 0.5470` and `LSTM test accuracy 0.7509 macro F1 0.5933`.

**Model input:** `tokens`, int32 `[batch, 128]`: lower-cased word ids from `weights/vocab.json` (0 = padding,
1 = unknown word, word *i* in the list = id *i + 2*), first 128 tokens kept, padded with 0 **at the front**.
**Output:** `probs`, float32 `[batch, 3]` in the order **negative, neutral, positive**. See
[sentiment/text.py](sentiment/text.py) for the exact tokenizer.

## Method in short

* **Data:** 23,486 reviews → 22,636 after removing empty texts and duplicates. Title + body is the input text.
  Rating 1-2 = Negative, 3 = Neutral, 4-5 = Positive. Stratified split 70 / 15 / 15 (seed 42).
* **Encoding:** vocabulary of the 7,488 words that occur at least twice in the training split (+ padding and unknown
  ids), sequences of 128 tokens (the longest review has 120).
* **Models:** `Embedding(7490, 64) → SimpleRNN(64) | LSTM(64) → Dropout(0.3) → Dense(3, softmax)`.
* **Training (identical for both):** Adam lr 1e-3 with clipnorm 1.0, batch 64, class weights for the imbalance
  (77% Positive), up to 15 epochs, early stopping on validation macro F1 (patience 3, best weights restored).
* **Export:** both models converted to ONNX (max difference to Keras < 4e-6) and run in the browser with ONNX
  Runtime Web.

## Re-run

```bash
pip install -r requirements.txt                       # from the repository root (TensorFlow 2.20, tf2onnx, ...)
python part_b/scripts/prepare_data.py                 # needs the Kaggle CSV, see the script's docstring
python part_b/scripts/train.py                        # trains both models (~4 min on a laptop CPU), writes
                                                      # weights/, results/ and web/public/part-b/
pytest part_b/tests                                   # tokenizer, split and metric checks
```

## Folder

```
part_b/
  sentiment/        config, tokenizer + vocabulary, data split, models, metrics
  scripts/          prepare_data.py (Kaggle CSV -> data/), train.py (train, evaluate, export, figures)
  data/             train.csv, val.csv, test.csv (id, rating, label, text) + summary.json
  weights/          rnn/lstm in ONNX and Keras format, vocab.json
  results/          metrics.json (all numbers, training history), figures/
  docs/REPORT.md    the report
  predict.py        command-line inference with ONNX Runtime
  tests/            pytest
```

Dataset licence: CC0 1.0 (public domain), "Women's E-Commerce Clothing Reviews" by nicapotato on Kaggle.
