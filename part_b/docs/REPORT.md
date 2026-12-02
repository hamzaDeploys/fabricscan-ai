# Project Part B: Simple RNN vs LSTM for 3-Class Review Sentiment

**Deep Learning · Assignment 3 (Project Part B: RNN and LSTM)** · Hamza · Superior University, Gold Campus ·
Instructor: Dr. Munir Ahmed · December 2026

**Live demo:** https://fabricscan-ai.vercel.app/part-b/ · **Code, data and weights:**
https://github.com/hamzaDeploys/fabricscan-ai/tree/main/part_b

---

## Abstract

A basic recurrent neural network (Simple RNN) and a Long Short-Term Memory network (LSTM) were trained from scratch
on the same text dataset, 22,636 customer reviews from the Kaggle "Women's E-Commerce Clothing Reviews" dataset, to
classify each review as **Positive, Neutral or Negative**. The labels come from the customers' star ratings. Both
models share the same vocabulary, embedding size, number of recurrent units, padding mask, optimiser, class weights,
seed and early-stopping rule; only the recurrent layer differs. On a held-out test set of 3,396 reviews the LSTM
reaches **79.5 % accuracy and a macro F1 of 0.606**, against **78.5 % and 0.544** for the Simple RNN. The macro F1
gain of 0.061 is significant (paired bootstrap 95 % interval 0.035 to 0.088) and comes from the harder Negative and
Neutral classes; the 1-point accuracy gain is not significant on its own (McNemar p = 0.13). The LSTM's lead is
largest on long reviews, while on very short texts (review titles alone) the Simple RNN is as good or slightly
better, which matches the theory of the two cells. A first version of both models misread one-line reviews ("Good"
came out Negative); masking the padding and adding review titles as short training examples fixed most of these
cases. Both models are exported to ONNX and run side by side in the browser.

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
3. Compare them on accuracy, macro F1, per-class results, confusion matrices, review length, short texts, training
   cost and inference speed, with a significance test.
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
* HTML codes left in the source file are decoded (for example `&amp;#39;` → `'`); 7 texts that were escaped more
  than twice still contain a code.
* Input text = title + ". " + body (the title is often the strongest signal, e.g. "Disappointed.").
* Median length 62 words, 95th percentile 106, longest 120.
* **Stratified split 70 / 15 / 15** with seed 42, so every split has the same class proportions:

| Split | Negative | Neutral | Positive | Total |
|---|---|---|---|---|
| Train | 1,659 | 1,976 | 12,210 | 15,845 |
| Validation | 356 | 423 | 2,616 | 3,395 |
| Test | 355 | 424 | 2,617 | 3,396 |

* **Short examples:** 19,675 reviews have a title ("Love it!", "Runs small", "Disappointed"). Each title is also
  used as a separate example with the review's label, but only inside its own split: training uses 15,845 reviews +
  13,778 titles, validation 3,395 reviews + 2,951 titles. The **test set stays the 3,396 full reviews**; the 2,942
  test titles are reported separately as a short-text test.

The test split was used once, after training, for the final numbers. Model selection (early stopping) used only the
validation split. A unit test checks that no review text appears in two splits.

### 3.4 Text encoding

1. Lower-case; curly apostrophes become straight ones.
2. Tokens are runs of letters and digits, optionally with an apostrophe part, so negations such as "don't" and
   "isn't" stay one token. Punctuation is dropped. No stop words are removed, because "not" and "but" matter.
3. Vocabulary: every word that appears at least twice in the **training** reviews, most frequent first: 7,487 words,
   plus id 0 for padding and id 1 for unknown words (vocabulary size 7,489). Only 0.87 % of test tokens are unknown.
4. Each review becomes 128 ids (the longest has 120 tokens, so nothing is cut), padded with zeros at the front.
   The padding is **masked**: the recurrent layer skips padded steps, so a one-word review is read as one step, not
   as 127 padding steps followed by one word.

The website repeats exactly these rules in TypeScript; an automated test compares its token ids with Python's.

## 4. Method

### 4.1 Models

Both models have the same structure and were trained from random initial weights (no pre-trained embeddings):

```
tokens [128] → Embedding(7,489 × 64, padding masked) → recurrent layer (64 units, final state) → Dropout(0.3) → Dense(3, softmax)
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
487,747, LSTM 512,515; most of both is the embedding (479,296).

### 4.2 Training (identical for both models)

| Setting | Value |
|---|---|
| Loss | sparse categorical cross-entropy with class weights (Negative 3.19, Neutral 2.67, Positive 0.43) |
| Optimiser | Adam, learning rate 0.001, gradient clipping (clipnorm 1.0) |
| Batch size / max epochs | 64 / 15 |
| Early stopping | best validation macro F1, patience 3, best weights restored |
| Seed | 42 (Python, NumPy, TensorFlow) |
| Hardware | laptop CPU (Intel i7-1165G7), TensorFlow 2.20 / Keras 3 |

**Why macro F1?** With 77 % Positive reviews, a model that always says "Positive" already scores 77.1 % accuracy on
the test set and is useless. Macro F1 averages the F1 score of the three classes equally, so the rare classes count
as much as the common one. Class weights make mistakes on Negative and Neutral reviews cost more during training for
the same reason.

### 4.3 Deployment

Both trained models were converted to ONNX (tf2onnx, opset 17). On all test reviews and titles the ONNX outputs
differ from Keras by at most 1 × 10⁻⁵, with identical predicted classes. The website (React, TypeScript, ONNX Runtime
Web) loads both models and the vocabulary, tokenizes the visitor's text exactly like Python and runs both networks on
every prefix of the review (word 1, words 1-2, ...) in one batch. This draws the "opinion while reading" chart.
Nothing is uploaded.

## 5. Results

### 5.1 Test set (3,396 full reviews)

| Model | Accuracy | Macro F1 | Precision / Recall / F1 Negative | Precision / Recall / F1 Neutral | Precision / Recall / F1 Positive |
|---|---|---|---|---|---|
| Simple RNN | 78.5 % | 0.544 | 0.424 / 0.476 / 0.448 | 0.289 / 0.257 / 0.272 | 0.911 / 0.912 / **0.912** |
| **LSTM** | **79.5 %** | **0.606** | **0.484 / 0.614 / 0.542** | **0.349 / 0.382 / 0.365** | **0.935** / 0.887 / 0.910 |

![Test metrics](../results/figures/comparison.png)

### 5.2 Confusion matrices

![Confusion matrices](../results/figures/confusion_matrices.png)

The LSTM finds clearly more of the negative reviews (recall 61.4 % vs 47.6 %) and of the neutral ones (38.2 % vs
25.7 %). The Simple RNN pushes many neutral reviews into Positive (172 of 424, against 122 for the LSTM). On the
Positive class the two are equal (F1 0.912 vs 0.910). Neutral remains the hardest class for both.

### 5.3 Review length and short texts

![Macro F1 by length](../results/figures/f1_by_length.png)

| Test texts | Number | Simple RNN macro F1 | LSTM macro F1 | Gap |
|---|---|---|---|---|
| titles alone (median 3 words) | 2,942 | **0.587** | 0.573 | −0.014 |
| short reviews (< 40 words) | 912 | 0.554 | 0.607 | +0.053 |
| medium reviews (40-79 words) | 1,317 | 0.552 | 0.603 | +0.051 |
| long reviews (80+ words) | 1,167 | 0.527 | 0.606 | **+0.079** |

The LSTM's score stays flat as reviews get longer (0.607 → 0.606), while the Simple RNN's drops (0.554 → 0.527), so
the gap is widest on long reviews. On titles of a few words there is no long-range information to keep, and the
Simple RNN is as good as the LSTM (slightly better here). Together this is the pattern the theory predicts: the
LSTM's gated memory pays off when information has to travel over many steps.

### 5.4 Training behaviour and cost

![Training curves](../results/figures/training_curves.png)

| Model | Epochs run | Best epoch | Best val. macro F1 | Time / epoch | Total training | Inference (ONNX, 1 CPU thread) |
|---|---|---|---|---|---|---|
| Simple RNN | 6 | 3 | 0.583 | ~10 s | 67 s | 3.2 ms per review |
| LSTM | 8 | 5 | 0.615 | ~40 s | 332 s | 4.4 ms per review |

Both models overfit after a few epochs: training loss keeps falling, while validation loss is lowest at epoch 3 for
both and rises afterwards. Early stopping restored the epoch with the best validation macro F1. The LSTM costs about four times more training
time per epoch on a CPU, because each step computes four gate transforms instead of one, and is about 40 % slower at
inference. Both are fast enough for a browser.

### 5.5 Review-by-review agreement and significance

| | Reviews | Share |
|---|---|---|
| Both right | 2,441 | 71.9 % |
| Only the LSTM right | 259 | 7.6 % |
| Only the Simple RNN right | 225 | 6.6 % |
| Both wrong | 471 | 13.9 % |

* **Accuracy:** McNemar's test on the 484 reviews where exactly one model is right gives χ² = (|259 − 225| − 1)² /
  484 = 2.25, p = 0.13. The 1-point accuracy difference alone is **not** significant.
* **Macro F1:** a paired bootstrap (2,000 resamples of the test set, both models scored on the same resample) gives a
  macro F1 gain of 0.061 with a 95 % interval of **0.035 to 0.088**; no resample favoured the Simple RNN. The LSTM's
  advantage is significant where it matters, on the minority classes.

### 5.6 Short, hand-written reviews (before and after the fix)

The first trained version (without padding mask and title examples) scored somewhat lower on full reviews (LSTM
75.1 % accuracy, macro F1 0.593; Simple RNN 73.3 %, 0.547) and failed on one-line texts typed into the website. Twenty such sentences were checked by hand; some of them:

| Text | First LSTM | Final LSTM | Final Simple RNN |
|---|---|---|---|
| "Good" | Negative 54 % | Positive 52 % | Positive 38 % |
| "Terrible" | Negative 80 % | Negative 97 % | Negative 93 % (first RNN: Positive 65 %) |
| "I hate it" | Negative 51 % | Negative 70 % | Negative 62 % (first RNN: Positive 53 %) |
| "It's okay" | Negative 57 % | Neutral 53 % | Neutral 51 % |
| "The product is good" | Negative 61 % | still Negative 52 % | Neutral 58 % |
| "Not bad" | Negative 75 % | still Negative 65 % | still Negative 66 % |

Most cases were fixed. "Not bad" and "The product is good" are still wrong: double negations are rare in the data,
and in these clothing reviews "good" is a weak word that often appears in 3-star reviews ("good quality but..."),
while happy customers write "love". This is a limit of the data, not something more epochs would fix.

### 5.7 Examples from the test set

| True label | Review (shortened) | Simple RNN | LSTM |
|---|---|---|---|
| Negative (1★) | "Really wanted to luv this top buttt it ran small in arm length & in the front…" | Neutral 53 % | **Negative 100 %** |
| Neutral (3★) | "Sunset orange - not raspberry. Billowy top - perfect for casual comfort. the topic is definitely not raspberry…" | Positive 54 % | **Neutral 90 %** |
| Positive (5★) | "Great off the shoulder top. Off the shoulder is everywhere and this is a great shirt for the fall." | Neutral 47 % | **Positive 100 %** |
| Positive (5★) | "Cute shirt. Unlike other reviews, i did not have a problem with the seam…" | **Positive 99 %** | Neutral 65 % |
| Neutral (3★) | "Short. I really loved this dress. it ran small but it was also shorter than i imagined…" | Neutral 97 % | Neutral 97 % |

The first example starts positive ("wanted to luv") and turns negative; the LSTM keeps the turn, the Simple RNN ends
undecided. The fourth shows the opposite: the LSTM is misled by "problem with the seam" despite the negation. All
examples can be tried on the website, where the "opinion while reading" chart shows each model's state word by word.

## 6. Discussion

* **The LSTM is the better model overall**, by 6.1 points of macro F1 (significant) and 1.0 point of accuracy (not
  significant on its own). Its gains are on the Negative and Neutral classes and on long reviews. The cost is small:
  5 % more parameters, about five minutes of CPU training and a few milliseconds per review.
* **The Simple RNN is not useless.** On short texts and on the Positive class it matches the LSTM. When the opinion
  is in the last few words, its short memory is enough.
* **Neutral is the real bottleneck** (F1 0.27-0.37). A 3-star review usually mixes praise and complaints, so the
  boundary to Positive and Negative is fuzzy even for people, and the star label itself is noisy.
* **Accuracy alone would mislead.** Always answering "Positive" gives 77.1 %; both models are only 1-2 points above
  that in accuracy, but far above it in macro F1, because they actually recognise the rare classes.
* **Test on what users will type.** The first version looked fine on the test set and still failed on one-word
  inputs, because the test set contained no such texts. Checking the live demo by hand found the problem.

## 7. Problems faced and solutions

| Problem | Solution |
|---|---|
| 77 % of reviews are Positive, so a model can reach 77 % accuracy by always answering Positive | class weights in the loss from the start; model selection and reporting on macro F1 |
| Short inputs ("Good", "Terrible") were misclassified: a one-word review was read as 127 padding steps + 1 word, and short texts were rare in training | padding mask (`mask_zero=True`) and review titles as extra short training examples; a separate short-text test (test titles) |
| Validation scores move a lot from epoch to epoch and both models overfit after a few epochs | early stopping on validation macro F1 with best-weight restore; dropout 0.3; gradient clipping |
| The website must encode text exactly like Python | a deliberately simple tokenizer, the vocabulary exported as JSON, and an automated parity test (token ids from Python vs TypeScript) |
| HTML codes such as `&amp;#39;` inside the source texts | decoded during data preparation |

## 8. Limitations

* Labels come from star ratings and are noisy, especially for Neutral.
* One run with one seed per model; the variance between seeds was not measured. The significance tests cover the
  test-set sample, not training randomness.
* English only, women's clothing only; reviews of other products ("the product is good") or in other languages are
  outside the training data.
* Double negations ("not bad") and sarcasm are often misread.
* Small models without pre-trained word embeddings; words seen fewer than two times in training are unknown.

## 9. Future work

* Several seeds per model and confidence intervals over training runs.
* Bidirectional LSTM / GRU, and pre-trained embeddings (GloVe) or a small Transformer as a stronger baseline.
* An aspect-level output (fit, fabric, size, colour), which would connect the reviews back to the fabric defects of
  Part A.

## 10. Conclusion

Trained under identical conditions on 22,636 clothing reviews, the LSTM beats the Simple RNN on macro F1 (0.606 vs
0.544, 95 % interval of the gain 0.035 to 0.088) and slightly on accuracy (79.5 % vs 78.5 %). The advantage comes from
long reviews and from the rare Negative and Neutral classes, exactly where the LSTM's gated memory should help; on
very short texts the two cells are equal. Both models, the data and the full results are public, and the website lets
anyone compare the two networks on their own text.

## 11. Reproducing the results

```bash
pip install -r requirements.txt
python part_b/scripts/prepare_data.py     # Kaggle CSV → part_b/data/{train,val,test}.csv
python part_b/scripts/train.py            # both models → part_b/weights, part_b/results, web/public/part-b
python part_b/predict.py --eval           # accuracy and macro F1 of both ONNX models (test reviews and titles)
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
7. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
8. Chollet, F. et al. Keras. https://keras.io · ONNX Runtime. https://onnxruntime.ai

*This report was drafted with the help of an AI assistant and checked against the project's results files
(`part_b/results/metrics.json`).*
