# Project Part B: Simple RNN vs LSTM for review sentiment

**Assignment 3 · Deep Learning · Hamza · Superior University, Gold Campus · Instructor: Dr. Munir Ahmed**

A basic recurrent neural network (Simple RNN) and an LSTM are trained on the **same text dataset** with the **same
settings** to classify clothing reviews as **Positive, Neutral or Negative**, then compared. Only the recurrent layer
differs between the two models.

| | |
|---|---|
| **Live demo** | **https://fabricscan-ai.vercel.app/part-b/** (both models run in the browser; "Part B" tab in the navbar) |
| **Report** | [docs/REPORT.md](docs/REPORT.md) |
| **Presentation** | [docs/Part_B_RNN_vs_LSTM_Presentation.pptx](docs/Part_B_RNN_vs_LSTM_Presentation.pptx) (14 slides, voice-over in the speaker notes and in [docs/VOICEOVER_SCRIPT.md](docs/VOICEOVER_SCRIPT.md)) |
| **Video** | Plays in a popup on the [Part B page](https://fabricscan-ai.vercel.app/part-b/#links) ("YouTube" buttons), or the file: [`part-b-presentation.mp4`](../web/public/video/part-b-presentation.mp4) (10 min) |
| **Dataset** | [data/](data/) (cleaned train / val / test CSV) · original: [Kaggle, CC0](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) |
| **Weights** | [weights/](weights/): `rnn.onnx`, `lstm.onnx`, `rnn.keras`, `lstm.keras`, `vocab.json` |
| **Metrics** | [results/metrics.json](results/metrics.json) · figures in [results/figures/](results/figures/) |

## Results (test set, 3,396 reviews never used for training or model selection)

| Model | Accuracy | Macro F1 | F1 Negative | F1 Neutral | F1 Positive | Hand-written (of 30) | Epochs (best) |
|---|---|---|---|---|---|---|---|
| Simple RNN | **80.4%** | 59.2% | 53.7% | 31.7% | **92.2%** | 24 | 5 (2) |
| **LSTM** | 80.2% | **60.9%** | **56.2%** | **34.9%** | 91.6% | **25** | 9 (6) |

* The LSTM has the higher macro F1 and wins on long reviews and on the Neutral class; overall accuracy is the same
  (McNemar p = 0.69) and the macro F1 gap is not significant (bootstrap 95% interval −0.9 to 4.1 points).
* Macro F1 by review length: short (< 40 words) RNN 61.7% / LSTM 62.8%, medium (40-79) 59.8% / 60.1%,
  **long (80+) 56.8% / 60.5%**. The Simple RNN drops on long reviews, the LSTM barely does.
* Short texts (the 2,942 test review titles alone, median 3 words): RNN 59.9% / LSTM 58.6%: equal.
* **Class-weight experiment:** with fully balanced class weights the Simple RNN fell to 54.4% macro F1 while the
  LSTM kept 60.5% (a significant gap), and both labelled mildly positive sentences Neutral. The final models use the
  square root of those weights. Details in the [report](docs/REPORT.md#56-experiment-how-strong-should-the-class-weights-be),
  numbers in [results/metrics_balanced_weights.json](results/metrics_balanced_weights.json).
* Hand-written check: 30 everyday sentences in [data/handwritten.csv](data/handwritten.csv) (labels by the author).

![Comparison](results/figures/comparison.png)

## Quick test

```bash
pip install numpy onnxruntime
python part_b/predict.py "Love this top, the fabric is so soft!"            # LSTM
python part_b/predict.py "Ripped after one wash." --model rnn               # Simple RNN
python part_b/predict.py --eval                                             # both models on data/test.csv
```

`--eval` prints, for full test reviews, `Simple RNN accuracy 0.8042 macro F1 0.5921` and
`LSTM accuracy 0.8015 macro F1 0.6091`, then the same for the test titles.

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
* **Training (identical for both):** Adam lr 1e-3 with clipnorm 1.0, batch 64, square-root class weights for the
  imbalance (77% Positive), up to 15 epochs, early stopping on validation macro F1 (patience 3, best weights restored).
* **Export:** both models converted to ONNX (max difference to Keras < 1e-5) and run in the browser with ONNX
  Runtime Web.

## Re-run

```bash
pip install -r requirements.txt                       # from the repository root (TensorFlow 2.20, tf2onnx, ...)
python part_b/scripts/prepare_data.py                 # needs the Kaggle CSV, see the script's docstring
python part_b/scripts/train.py                        # trains both models (~10-15 min on a laptop CPU), writes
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
