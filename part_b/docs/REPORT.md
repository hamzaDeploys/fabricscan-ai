# Project Part B: Simple RNN vs LSTM for 3-Class Review Sentiment

**Deep Learning · Assignment 3 (Project Part B: RNN and LSTM)** · Hamza · Superior University, Gold Campus ·
Instructor: Dr. Munir Ahmed · December 2026

**Live demo:** https://fabricscan-ai.vercel.app/part-b/ · **Code, data and weights:**
https://github.com/hamzaDeploys/fabricscan-ai/tree/main/part_b

---

## Abstract

A basic recurrent neural network (Simple RNN) and a Long Short-Term Memory network (LSTM) were trained on the same
text dataset, 22,636 customer reviews from the Kaggle "Women's E-Commerce Clothing Reviews" dataset, to classify each
review as **Positive, Neutral or Negative**. The labels come from the customers' star ratings. Both models share the
same vocabulary, embedding size, number of recurrent units, optimiser, class weights, seed and early-stopping rule;
only the recurrent layer differs. On a held-out test set of 3,396 reviews the LSTM reaches **75.1 % accuracy and a
macro F1 of 0.593**, against **73.3 % and 0.547** for the Simple RNN. The LSTM's advantage is largest on long reviews
(80+ words: macro F1 0.573 vs 0.491), which matches the theory: the Simple RNN suffers from vanishing gradients over
long sequences, while the LSTM's additive cell state carries information further. A McNemar test on the reviews where
the models disagree gives p = 0.011, so the accuracy difference is unlikely to be chance. Both models are exported to
ONNX and run side by side in the browser, where a visitor can type a review and watch how each model's opinion
changes word by word.

## 1. Problem statement

Online shops collect thousands of free-text reviews. Reading them by hand to find unhappy customers, or to see how a
product is received, does not scale. Sentiment classification answers the first question automatically: is a review
positive, negative or neutral? Text is a **sequence**: the meaning of "not" depends on the next word, and a review
that starts "Wanted to love this..." often ends negatively. Recurrent neural networks read a sequence one step at a
time while keeping a memory, which makes them a natural fit. The assignment asks how much the gated LSTM improves on
the basic RNN when everything else is kept equal.

## 2. Objectives

1. Prepare one text dataset with three sentiment classes and a clean, reproducible train / validation / test split.
2. Train a Simple RNN and an LSTM on it under identical conditions.
3. Compare them on accuracy, macro F1, per-class results, confusion matrices, review length, training cost and
   inference speed.
4. Publish code, data, weights, a live demo, this report, a presentation video and a LinkedIn post, in the same format
   as Part A.

## 3. Dataset

### 3.1 Source

"Women's E-Commerce Clothing Reviews" by nicapotato on Kaggle, licence **CC0 1.0 (public domain)**. It contains
23,486 anonymised reviews of women's clothing with the review title, the review text, a 1-5 star rating and product
categories. The topic links to Part A (textile and garment quality): many reviews talk about fabric, fit, stitching
and washing.

### 3.2 Labels

| Star rating | Class | Reviews |
|---|---|---|
| 1 and 2 | Negative | 2,370 (10.5 %) |
| 3 | Neutral | 2,823 (12.5 %) |
| 4 and 5 | Positive | 17,443 (77.1 %) |

No review was labelled by hand: the label is what the customer chose. This is cheap and objective, but noisy: some
3-star reviews are clearly positive or negative in tone, and some 5-star reviews contain complaints.

### 3.3 Cleaning and split

* 845 rows without review text removed; 5 exact duplicates (same title + text) removed → **22,636 reviews**.
* Input text = title + ". " + body (the title is often the strongest signal, e.g. "Disappointed.").
* Median length 62 words, 95th percentile 106, longest 120.
* **Stratified split 70 / 15 / 15** with seed 42, so every split has the same class proportions:

| Split | Negative | Neutral | Positive | Total |
|---|---|---|---|---|
| Train | 1,659 | 1,976 | 12,210 | 15,845 |
| Validation | 356 | 423 | 2,616 | 3,395 |
| Test | 355 | 424 | 2,617 | 3,396 |

The test split was used once, after training, for the final numbers. Model selection (early stopping) used only the
validation split. A unit test checks that no review text appears in two splits.

### 3.4 Text encoding

1. Lower-case; curly apostrophes become straight ones.
2. Tokens are runs of letters and digits, optionally with an apostrophe part, so negations such as "don't" and
   "isn't" stay one token. Punctuation is dropped. No stop words are removed, because "not" and "but" matter.
3. Vocabulary: every word that appears at least twice in the **training** split, most frequent first: 7,488 words,
   plus id 0 for padding and id 1 for unknown words (vocabulary size 7,490). Only 0.87 % of test tokens are unknown.
4. Each review becomes 128 ids (the longest has 120 tokens, so nothing is cut). Shorter reviews are padded with zeros
   **at the front**, so the recurrent layer reads the real words last and its final state is not diluted by padding.

The website repeats exactly these rules in TypeScript; an automated test compares its token ids with Python's.

## 4. Method

### 4.1 Models

Both models have the same structure:

```
tokens [128] → Embedding(7,490 × 64) → recurrent layer (64 units, final state only) → Dropout(0.3) → Dense(3, softmax)
```

**Simple RNN.** One hidden state that is rewritten at every word:

  h_t = tanh(W x_t + U h_(t−1) + b)

When the loss is back-propagated through time, the gradient is multiplied by U and the tanh slope at every step.
Over many steps it shrinks towards zero (vanishing gradient), so the network effectively learns from the last few
words only. Recurrent layer: 64·64 + 64·64 + 64 = 8,256 parameters.

**LSTM.** A separate cell state c_t controlled by three gates (forget f, input i, output o) and a candidate c̃:

  c_t = f_t ⊙ c_(t−1) + i_t ⊙ c̃_t,  h_t = o_t ⊙ tanh(c_t)

Because c_t is updated by addition, the gradient can flow back through many steps without being squashed, and the
forget gate decides what to keep. Recurrent layer: 4 × 8,256 = 33,024 parameters. Total parameters: Simple RNN
487,811, LSTM 512,579; most of both is the shared-size embedding (479,360).

### 4.2 Training (identical for both models)

| Setting | Value |
|---|---|
| Loss | sparse categorical cross-entropy with class weights (Negative 3.18, Neutral 2.67, Positive 0.43) |
| Optimiser | Adam, learning rate 0.001, gradient clipping (clipnorm 1.0) |
| Batch size / max epochs | 64 / 15 |
| Early stopping | best validation macro F1, patience 3, best weights restored |
| Seed | 42 (Python, NumPy, TensorFlow) |
| Hardware | laptop CPU (Intel i7-1165G7), TensorFlow 2.20 / Keras 3 |

**Why macro F1?** With 77 % Positive reviews, a model that always says "Positive" already scores 77 % accuracy and is
useless. Macro F1 averages the F1 score of the three classes equally, so the rare classes count as much as the common
one. Class weights make mistakes on Negative and Neutral reviews cost more during training for the same reason.

### 4.3 Deployment

Both trained models were converted to ONNX (tf2onnx, opset 17). On all 3,396 test reviews the ONNX outputs differ
from Keras by at most 1.1 × 10⁻⁶ (RNN) and 3.5 × 10⁻⁶ (LSTM), with identical predicted classes. The website
(React, TypeScript, ONNX Runtime Web) loads both models and the vocabulary, tokenizes the visitor's text exactly like
Python and runs both networks on every prefix of the review (word 1, words 1-2, ...) in one batch. This draws the
"opinion while reading" chart. Nothing is uploaded.

## 5. Results

### 5.1 Test set

| Model | Accuracy | Macro F1 | Precision / Recall / F1 Negative | Precision / Recall / F1 Neutral | Precision / Recall / F1 Positive |
|---|---|---|---|---|---|
| Simple RNN | 73.3 % | 0.547 | 0.370 / 0.530 / 0.436 | 0.272 / 0.420 / 0.330 | 0.951 / 0.811 / 0.875 |
| **LSTM** | **75.1 %** | **0.593** | **0.491 / 0.637 / 0.555** | **0.276 / 0.465 / 0.346** | **0.957 / 0.813 / 0.879** |

![Test metrics](../results/figures/comparison.png)

### 5.2 Confusion matrices

![Confusion matrices](../results/figures/confusion_matrices.png)

The LSTM finds more of the negative reviews (recall 63.7 % vs 53.0 %) and raises far fewer false alarms: it calls
79 positive reviews negative, against 160 for the Simple RNN. Both models struggle with Neutral: fewer than half of
the 3-star reviews are recognised, and many positive reviews are pulled into Neutral (411 for the LSTM, 334 for the
RNN), which is the price of the class weights.

### 5.3 Review length

![Macro F1 by length](../results/figures/f1_by_length.png)

| Length (words) | Test reviews | Simple RNN macro F1 | LSTM macro F1 | Gap |
|---|---|---|---|---|
| short (< 40) | 912 | 0.583 | 0.588 | +0.005 |
| medium (40-79) | 1,317 | 0.572 | 0.607 | +0.035 |
| long (80+) | 1,167 | 0.491 | 0.573 | **+0.082** |

On short reviews the two models are practically equal. The longer the review, the more the Simple RNN falls behind,
and on long reviews the gap is 8 points. This is the clearest evidence in the experiment of the vanishing-gradient
problem: when the decisive words ("Unflattering.", "Disappointed", "returned") are far from the end, the Simple RNN
loses them.

### 5.4 Training behaviour and cost

![Training curves](../results/figures/training_curves.png)

| Model | Epochs run | Best epoch | Best val. macro F1 | Time / epoch | Total training | Inference (ONNX, 1 CPU thread) |
|---|---|---|---|---|---|---|
| Simple RNN | 5 | 2 | 0.555 | ~9 s | 47 s | 2.0 ms per review |
| LSTM | 6 | 3 | 0.615 | ~26 s | 165 s | 0.25 ms per review |

Both models overfit quickly: training loss keeps falling while validation loss rises after epoch 2-3 (Simple RNN
training accuracy 91.7 % at epoch 5 against 77.3 % on validation). Early stopping restored the best epoch. Training the
LSTM takes about three times longer per epoch in Keras on a CPU, because each step computes four gate transforms
instead of one. In ONNX Runtime the order flips: the LSTM is converted to ONNX's built-in, optimised LSTM operator,
while the Simple RNN becomes a generic loop, so the RNN is slower at inference. This is a property of the export
tooling, not of the architectures.

### 5.5 Review-by-review agreement and significance

| | Reviews | Share |
|---|---|---|
| Both right | 2,243 | 66.0 % |
| Only the LSTM right | 307 | 9.0 % |
| Only the Simple RNN right | 246 | 7.2 % |
| Both wrong | 600 | 17.7 % |

McNemar's test uses only the 553 reviews where exactly one model is right: χ² = (|307 − 246| − 1)² / 553 = 6.51,
**p = 0.011**. The LSTM's higher accuracy is therefore statistically significant at the 5 % level for this test set.

### 5.6 Examples from the test set

| True label | Review (shortened) | Simple RNN | LSTM |
|---|---|---|---|
| Negative (2★) | "Not what it seems. So you're thinking this is a red and black skirt right? nope. it's an obnoxious cherry red netting…" | Positive 60 % | **Negative 94 %** |
| Neutral (3★) | "Baggy. I loved the lines in this jacket, but ended up returning it because they didn't show up how i expected…" | Positive 38 % | **Neutral 74 %** |
| Positive (5★) | "Great little slip or even summer dress. Great quality, flattering cut…" | Neutral 49 % | **Positive 85 %** |
| Positive (5★) | "Never too old. Lovely dress! … it is most certainly purple - a little more so…" | **Positive 94 %** | Neutral 49 % |
| Neutral (3★) | "Precious design. The dress is precious and looks good on all body types. however, the bust is extremely tight…" | Neutral 73 % | Neutral 72 % |

The first example is sarcastic: most of its words are neutral ("red", "black", "skirt", "right"), and the opinion sits
in the title and in single words such as "nope" and "obnoxious". A likely reason for the difference is that the LSTM
keeps those early signals, while the Simple RNN's state is dominated by the last words. All examples can be tried on
the website, where the "opinion while reading" chart shows each model's state word by word.

## 6. Discussion

* **The LSTM is the better model**, by 4.6 points of macro F1 and 1.8 points of accuracy, with the biggest gains on
  the Negative class and on long reviews. Its extra cost is small here: 4 % more parameters in total and about three
  minutes of CPU training.
* **The gap is moderate, not dramatic.** Most reviews are short enough (median 62 words) that a Simple RNN with
  gradient clipping can still use the end of the review, and the title often decides the sentiment. With longer
  documents the gap would likely widen.
* **Neutral is the real bottleneck** (F1 0.33-0.35 for both). A 3-star review usually mixes praise and complaints, so
  the boundary to Positive and Negative is fuzzy even for people, and the star label itself is noisy.
* **Accuracy alone would mislead.** Both models have 73-75 % accuracy, below the 77 % of always predicting Positive,
  because the class weights trade accuracy on Positive for much better recall on the rare classes. Macro F1 shows that
  trade-off honestly.

## 7. Problems faced and solutions

| Problem | Solution |
|---|---|
| 77 % of reviews are Positive, so a model can reach 77 % accuracy by always answering Positive | class weights in the loss from the start; model selection and reporting on macro F1 |
| Validation scores move a lot from epoch to epoch and both models overfit after 2-3 epochs | early stopping on validation macro F1 with best-weight restore; dropout 0.3; gradient clipping |
| The website must encode text exactly like Python | a deliberately simple tokenizer, the vocabulary exported as JSON, and an automated parity test (token ids from Python vs TypeScript) |
| Padding at the end would make the RNN's final state read many zeros | pre-padding, so the last steps are always real words |

## 8. Limitations

* Labels come from star ratings and are noisy, especially for Neutral.
* One run with one seed per model; the variance between seeds was not measured. The McNemar test covers the test-set
  sample, not training randomness.
* English only, women's clothing only; reviews of other products or in other languages are outside the training data.
* Some reviews contain left-over HTML codes from the original file (for example `&amp;#39;` for an apostrophe); they
  were kept as they are.
* Small models without pre-trained word embeddings; words seen fewer than two times in training are unknown.

## 9. Future work

* Several seeds per model and confidence intervals.
* Bidirectional LSTM / GRU, and pre-trained embeddings (GloVe) or a small Transformer as a stronger baseline.
* Clean HTML codes in the text and try an aspect-level output (fit, fabric, size, colour), which would connect the
  reviews back to the fabric defects of Part A.

## 10. Conclusion

Trained under identical conditions on 22,636 clothing reviews, the LSTM beats the Simple RNN on every summary metric
(macro F1 0.593 vs 0.547, accuracy 75.1 % vs 73.3 %), and the difference is statistically significant (McNemar
p = 0.011). The advantage comes mainly from long reviews and from negative reviews, exactly where the LSTM's gated
memory should help. Both models, the data and the full results are public, and the website lets anyone compare the
two networks on their own text.

## 11. Reproducing the results

```bash
pip install -r requirements.txt
python part_b/scripts/prepare_data.py     # Kaggle CSV → part_b/data/{train,val,test}.csv
python part_b/scripts/train.py            # both models → part_b/weights, part_b/results, web/public/part-b
python part_b/predict.py --eval           # test accuracy and macro F1 of both ONNX models
pytest part_b/tests
```

## References

1. nicapotato. *Women's E-Commerce Clothing Reviews*. Kaggle, CC0 1.0.
   https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
2. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179-211.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.
4. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult.
   *IEEE Transactions on Neural Networks*, 5(2), 157-166.
5. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
6. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages.
   *Psychometrika*, 12(2), 153-157.
7. Chollet, F. et al. Keras. https://keras.io · ONNX Runtime. https://onnxruntime.ai

*This report was drafted with the help of an AI assistant and checked against the project's results files
(`part_b/results/metrics.json`).*
