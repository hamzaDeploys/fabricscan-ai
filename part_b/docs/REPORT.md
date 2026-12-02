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
reaches **80.2 % accuracy and a macro F1 of 0.609**, the Simple RNN **80.4 % and 0.592**. The LSTM is better on the
Neutral class and on long reviews (macro F1 0.605 vs 0.568 for 80+ words), but with the final, softer class weights
the overall gap is small and not statistically significant. An experiment with fully balanced class weights shows
where the LSTM's strength lies: there the Simple RNN dropped to a macro F1 of 0.544 while the LSTM held 0.605, a
significant difference. Testing the live demo with everyday sentences exposed two problems, misread one-line reviews
and mildly positive texts labelled Neutral; masking the padding, adding review titles as short training examples and
softening the class weights fixed most of them (LSTM: 21 → 25 of 30 hand-written sentences correct). Both models run
side by side in the browser.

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
   cost and inference speed, with significance tests.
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
* **Hand-written check:** 30 everyday sentences written by the author, 10 per class
  ([data/handwritten.csv](../data/handwritten.csv)), to see how the models handle text unlike the shop's reviews.
  The labels are the author's judgement, so this is a sanity check, not a benchmark.

The test split was used once per training run, after training. Model selection (early stopping) used only the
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
| Loss | sparse categorical cross-entropy with class weights (final: Negative 1.79, Neutral 1.63, Positive 0.66) |
| Optimiser | Adam, learning rate 0.001, gradient clipping (clipnorm 1.0) |
| Batch size / max epochs | 64 / 15 |
| Early stopping | best validation macro F1, patience 3, best weights restored |
| Seed | 42 (Python, NumPy, TensorFlow) |
| Hardware | laptop CPU (Intel i7-1165G7), TensorFlow 2.20 / Keras 3 |

**Why macro F1?** With 77 % Positive reviews, a model that always says "Positive" already scores 77.1 % accuracy on
the test set and is useless. Macro F1 averages the F1 score of the three classes equally, so the rare classes count
as much as the common one.

**Class weights.** Weights make mistakes on the rare classes cost more. "Balanced" weights (n / (3 · count): Negative
3.19, Neutral 2.67, Positive 0.43) make all classes weigh the same in total. The final models use the **square root**
of these, a softer correction; section 5.6 explains why and compares both.

### 4.3 Deployment

Both trained models were converted to ONNX (tf2onnx, opset 17). On all test reviews and titles the ONNX outputs
differ from Keras by at most 5 × 10⁻⁶, with identical predicted classes. The website (React, TypeScript, ONNX Runtime
Web) loads both models and the vocabulary, tokenizes the visitor's text exactly like Python and runs both networks on
every prefix of the review (word 1, words 1-2, ...) in one batch. This draws the "opinion while reading" chart.
Nothing is uploaded.

## 5. Results (final models, square-root class weights)

### 5.1 Test set (3,396 full reviews)

| Model | Accuracy | Macro F1 | Precision / Recall / F1 Negative | Precision / Recall / F1 Neutral | Precision / Recall / F1 Positive |
|---|---|---|---|---|---|
| Simple RNN | **80.4 %** | 0.592 | 0.445 / **0.679** / 0.537 | **0.365** / 0.281 / 0.317 | 0.938 / **0.906** / **0.922** |
| **LSTM** | 80.2 % | **0.609** | **0.497** / 0.648 / **0.562** | 0.345 / **0.354** / **0.349** | 0.938 / 0.895 / 0.916 |

![Test metrics](../results/figures/comparison.png)

### 5.2 Confusion matrices

![Confusion matrices](../results/figures/confusion_matrices.png)

The two models make different kinds of mistakes. The Simple RNN is more extreme: it calls 186 of the 424 neutral
reviews Negative (LSTM 154) and recognises only 28 % of them as Neutral. The LSTM uses the Neutral class more (35 % of
neutral reviews found), at the price of pulling more positive reviews into Neutral (196 vs 131). Neutral remains the
hardest class for both.

### 5.3 Review length and short texts

![Macro F1 by length](../results/figures/f1_by_length.png)

| Test texts | Number | Simple RNN macro F1 | LSTM macro F1 | Gap |
|---|---|---|---|---|
| titles alone (median 3 words) | 2,942 | **0.599** | 0.586 | −0.013 |
| short reviews (< 40 words) | 912 | 0.617 | 0.628 | +0.011 |
| medium reviews (40-79 words) | 1,317 | 0.598 | 0.601 | +0.003 |
| long reviews (80+ words) | 1,167 | 0.568 | 0.605 | **+0.037** |

The Simple RNN's score falls as reviews get longer (0.617 → 0.568) while the LSTM's barely moves (0.628 → 0.605), so
the gap is widest on long reviews. On titles of a few words the Simple RNN is as good as the LSTM. This is the pattern
the theory predicts: the LSTM's gated memory helps when information has to travel over many steps, and is not needed
when there are only a few. (For long reviews alone the bootstrap interval of the gain is −0.006 to 0.077: suggestive,
not conclusive.)

### 5.4 Training behaviour and cost

![Training curves](../results/figures/training_curves.png)

| Model | Epochs run | Best epoch | Best val. macro F1 | Time / epoch | Total training | Inference (ONNX, 1 CPU thread) |
|---|---|---|---|---|---|---|
| Simple RNN | 5 | 2 | 0.596 | ~27 s | 147 s | 10.1 ms per review |
| LSTM | 9 | 6 | 0.633 | ~71 s | 667 s | 11.8 ms per review |

Both models overfit after a few epochs: training loss keeps falling, while validation loss is lowest at epoch 2 for
both and rises afterwards. Early stopping restored the epoch with the best validation macro F1. The LSTM costs about
three times more training time per epoch, because each step computes four gate transforms instead of one, and
learns more slowly but for longer (best epoch 6 vs 2). Times were measured on a laptop that was also doing other work,
so only the ratio between the two models is meaningful; both are fast enough for a browser.

### 5.5 Review-by-review agreement and significance

| | Reviews | Share |
|---|---|---|
| Both right | 2,524 | 74.3 % |
| Only the LSTM right | 198 | 5.8 % |
| Only the Simple RNN right | 207 | 6.1 % |
| Both wrong | 467 | 13.8 % |

* **Accuracy:** McNemar's test on the 405 reviews where exactly one model is right gives χ² = 0.16, p = 0.69: no
  difference.
* **Macro F1:** a paired bootstrap (2,000 resamples of the test set) gives an LSTM gain of 0.017 with a 95 % interval
  of −0.009 to 0.041. The LSTM is ahead in 90 % of resamples, but the difference is not significant at the 5 % level.

### 5.6 Experiment: how strong should the class weights be?

The first training runs used fully balanced class weights. The live demo then showed that mildly positive sentences
("Very nice quality", "Nice shirt, I like the color") came out Neutral or even Negative. The reason: with weights
0.43 for Positive and 2.67 for Neutral, a Neutral mistake costs six times more than a Positive one, so the models
learned to answer Neutral whenever a text was not clearly enthusiastic. Both models were retrained with the square
root of the weights; nothing else changed.

| Class weights | Model | Accuracy | Macro F1 | Titles macro F1 | Hand-written (of 30) |
|---|---|---|---|---|---|
| balanced (3.19 / 2.67 / 0.43) | Simple RNN | 78.5 % | 0.544 | 0.587 | 24 |
| balanced | LSTM | 79.5 % | 0.605 | 0.573 | 21 (Positive 6 of 10) |
| **square root (1.79 / 1.63 / 0.66)** | Simple RNN | 80.4 % | 0.592 | 0.599 | 24 |
| **square root** | LSTM | 80.2 % | 0.609 | 0.586 | **25** (Positive 9 of 10) |

Softer weights improved almost every number for both models (the Simple RNN's hand-written score stayed at 24),
and the LSTM now recognises 9 of 10 positive everyday
sentences instead of 6. The interesting part is the comparison: with balanced weights the LSTM was clearly better
(macro F1 gain 0.061, bootstrap 95 % interval 0.035 to 0.088), and the Simple RNN gained most from the change
(+0.048 macro F1, against +0.004 for the LSTM). A plausible explanation: large class weights scale up the gradients
of the rare examples, and the LSTM's gated memory copes with these larger, noisier updates better than the Simple
RNN. With gentle weights the Simple RNN almost closes the gap on overall
scores, while the LSTM keeps its advantage on long reviews and on the Neutral class. The metrics of the balanced run
are kept in [results/metrics_balanced_weights.json](../results/metrics_balanced_weights.json).

### 5.7 Short, hand-written sentences

| Text | First LSTM (no mask, balanced) | Final LSTM | Final Simple RNN |
|---|---|---|---|
| "Good" | Negative 54 % | **Positive 76 %** | Positive 55 % |
| "Terrible" | Negative 80 % | Negative 97 % | Negative 74 % |
| "I hate it" | Negative 51 % | Negative 52 % | Neutral 38 % |
| "It's okay" | Negative 57 % | **Neutral 64 %** | Neutral 48 % |
| "The product is good" | Negative 61 % | Neutral 38 % | Neutral 40 % |
| "Not bad" | Negative 75 % | Negative 70 % | Negative 67 % |
| "Fabric was good, like the design, price range was quite good" | – | Neutral 48 % | Negative 49 % |

Most short sentences are now right, but three kinds still fail, and all three come from the data:

* **Double negations** ("Not bad") are rare in the reviews.
* **"Good" is a weak word here.** Happy customers write "love", "perfect", "gorgeous"; "good" often appears in
  3-star reviews ("good quality but...").
* **Praise of the fabric alone sounds like the start of a complaint.** In the training titles that mention "fabric",
  only 49 % are positive (77 % overall), because customers typically write "Beautiful fabric, but frumpy looking on
  me" or "Fabric was divine, but...". Even "Fabric is good" alone comes out Neutral or Negative. The last example in
  the table, a positive sentence, fails for this reason.

### 5.8 Examples from the test set

| True label | Review (shortened) | Simple RNN | LSTM |
|---|---|---|---|
| Negative (1★) | "Not flattering. The picture makes the pants appear flattering and comfortable. but they are not flat…" | Neutral 61 % | **Negative 96 %** |
| Neutral (3★) | "While this is gorgeous in person, if you have a larger bust the v-neck will look really weird…" | Positive 56 % | **Neutral 88 %** |
| Positive (5★) | "Very slimming. At first, i thought that this sweater would be too thin and show any imperfections, b…" | Neutral 56 % | **Positive 100 %** |
| Positive (5★) | "First, thanks retailer for not putting itchy wool or fur in this! it's so soft!…" | **Positive 96 %** | Neutral 76 % |
| Neutral (3★) | "Cute shirt but not worth the price. i did purchase it at 20% off…" | Neutral 65 % | Neutral 79 % |

The first three reviews change direction ("appear flattering… but they are not", "At first, i thought… too thin,
b[ut]…"); the LSTM follows the turn, the Simple RNN ends undecided. The fourth shows the opposite: the LSTM appears to be
misled by "itchy wool" despite the "not". All examples can be tried on the website, where the "opinion while reading" chart
shows each model's state word by word.

## 6. Discussion

* **The LSTM is the better model, but by less than expected.** It has the higher macro F1 (0.609 vs 0.592), handles
  long reviews and reviews that change direction better, and uses the Neutral class more sensibly. Overall accuracy is
  the same, and the overall macro F1 gap is not significant with the final training settings.
* **The LSTM is more robust to the training setup.** Under strong class weights the Simple RNN lost 5 points of macro
  F1 and the LSTM almost nothing. In practice this means the Simple RNN needs more careful tuning to reach the same
  result.
* **Reviews are short enough for a Simple RNN.** Median 62 words, and the title often decides the sentiment. With
  longer documents the gap would likely widen.
* **Neutral is the real bottleneck** (F1 0.32-0.35). A 3-star review usually mixes praise and complaints, so the
  boundary to Positive and Negative is fuzzy even for people, and the star label itself is noisy.
* **Accuracy alone would mislead.** Always answering "Positive" gives 77.1 %; both models are only 3 points above that
  in accuracy, but far above it in macro F1, because they actually recognise the rare classes.
* **Test on what users will type.** The test-set scores looked fine before every fix; the problems were found only by
  typing everyday sentences into the live demo.

## 7. Problems faced and solutions

| Problem | Solution |
|---|---|
| 77 % of reviews are Positive, so a model can reach 77 % accuracy by always answering Positive | class weights; model selection and reporting on macro F1 |
| Short inputs ("Good", "Terrible") were misclassified: a one-word review was read as 127 padding steps + 1 word, and short texts were rare in training | padding mask (`mask_zero=True`) and review titles as extra short training examples; a separate short-text test (test titles) |
| Mildly positive sentences came out Neutral / Negative | softer (square-root) class weights; a 30-sentence hand-written check |
| Validation scores move a lot from epoch to epoch and both models overfit after a few epochs | early stopping on validation macro F1 with best-weight restore; dropout 0.3; gradient clipping |
| The website must encode text exactly like Python | a deliberately simple tokenizer, the vocabulary exported as JSON, and an automated parity test (token ids from Python vs TypeScript) |
| HTML codes such as `&amp;#39;` inside the source texts | decoded during data preparation |

## 8. Limitations

* Labels come from star ratings and are noisy, especially for Neutral.
* One run with one seed per configuration; the variance between seeds was not measured, and with gaps this small a
  different seed could change the order of the two models on some metrics.
* English only, women's clothing only, with the shop's own style of writing; everyday sentences outside that style
  ("the product is good", "fabric is good") are often misread.
* Double negations ("not bad") and sarcasm are often misread.
* Small models without pre-trained word embeddings; words seen fewer than two times in training are unknown.

## 9. Future work

* Several seeds per model and confidence intervals over training runs.
* Pre-trained word embeddings (GloVe), which know that "good" is positive from general text, and a Bidirectional
  LSTM / GRU or a small Transformer as stronger baselines.
* Hand-labelled sentiment instead of star ratings for the Neutral class.
* An aspect-level output (fit, fabric, size, colour), which would connect the reviews back to the fabric defects of
  Part A.

## 10. Conclusion

Trained under identical conditions on 22,636 clothing reviews, the LSTM reaches a higher macro F1 than the Simple RNN
(0.609 vs 0.592) at the same accuracy (80.2 % vs 80.4 %). Its advantage shows where the theory says it should: on long
reviews, on reviews that change direction, and in staying stable when training conditions are harsh (balanced class
weights: 0.605 vs 0.544). On short texts the two cells are equal. Building the live demo was as instructive as the
training: everyday sentences revealed problems that the test set did not, and fixing them made both models better.
The models, data and full results are public, and the website lets anyone compare the two networks on their own text.

## 11. Reproducing the results

```bash
pip install -r requirements.txt
python part_b/scripts/prepare_data.py                          # Kaggle CSV → part_b/data/{train,val,test}.csv
python part_b/scripts/train.py                                 # final models (square-root class weights)
python part_b/scripts/train.py --class-weights balanced --no-web   # the balanced-weights experiment
python part_b/predict.py --eval                                # accuracy and macro F1 of both ONNX models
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
(`part_b/results/metrics.json`, `part_b/results/metrics_balanced_weights.json`).*
