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
| Simple RNN | 78.5% | 54.4% | 44.8% | 27.2% | **91.2%** | 487,747 | 6 (3) |
| **LSTM** | **79.5%** | **60.6%** | **54.2%** | **36.5%** | 91.0% | 512,515 | 8 (5) |

* The macro F1 gain of 6.1 points is significant (paired bootstrap 95% interval 3.5 to 8.8 points); the 1-point
  accuracy gain alone is not (McNemar p = 0.13).
* Macro F1 by review length: short (< 40 words) RNN 55.4% / LSTM 60.7%, medium (40-79) 55.2% / 60.3%,
  **long (80+) 52.7% / 60.6%**. The LSTM stays flat while the Simple RNN drops on long reviews (vanishing gradient).
* Short texts (the 2,942 test review titles alone, median 3 words): RNN 58.7% / LSTM 57.3%. With nothing to remember
  over many steps, the two cells are equal.

![Comparison](results/figures/comparison.png)

## Quick test

```bash
pip install numpy onnxruntime
python part_b/predict.py "Love this top, the fabric is so soft!"            # LSTM
python part_b/predict.py "Ripped after one wash." --model rnn               # Simple RNN
python part_b/predict.py --eval                                             # both models on data/test.csv
```

`--eval` prints, for full test reviews, `Simple RNN accuracy 0.7850 macro F1 0.5441` and
`LSTM accuracy 0.7951 macro F1 0.6055`, then the same for the test titles.

**Model input:** `tokens`, int32 `[batch, 128]`: lower-cased word ids from `weights/vocab.json` (0 = padding,
1 = unknown word, word *i* in the list = id *i + 2*), first 128 tokens kept, padded with 0 **at the front**.
**Output:** `probs`, float32 `[batch, 3]` in the order **negative, neutral, positive**. See
[sentiment/text.py](sentiment/text.py) for the exact tokenizer.

## Method in short

* **Data:** 23,486 reviews → 22,636 after removing empty texts and duplicates (HTML codes decoded). Title + body is
  the input text. Rating 1-2 = Negative, 3 = Neutral, 4-5 = Positive. Stratified split 70 / 15 / 15 (seed 42).
  Training and validation also use each review's title alone as a short example (13,778 + 2,951 titles); the test
  set stays the full reviews.
* **Encoding:** vocabulary of the 7,487 words that occur at least twice in the training reviews (+ padding and
  unknown ids), sequences of 128 tokens (the longest review has 120), padding masked.
* **Models (trained from scratch):** `Embedding(7489, 64, mask_zero) → SimpleRNN(64) | LSTM(64) → Dropout(0.3) →
  Dense(3, softmax)`.
* **Training (identical for both):** Adam lr 1e-3 with clipnorm 1.0, batch 64, class weights for the imbalance
  (77% Positive), up to 15 epochs, early stopping on validation macro F1 (patience 3, best weights restored).
* **Export:** both models converted to ONNX (max difference to Keras < 1e-5) and run in the browser with ONNX
  Runtime Web.

## Re-run

```bash
pip install -r requirements.txt                       # from the repository root (TensorFlow 2.20, tf2onnx, ...)
python part_b/scripts/prepare_data.py                 # needs the Kaggle CSV, see the script's docstring
python part_b/scripts/train.py                        # trains both models (~7 min on a laptop CPU), writes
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
