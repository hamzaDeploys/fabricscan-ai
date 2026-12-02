# Part B presentation: voice-over script

Read one block per slide (about 45-60 seconds each, 10-12 minutes in total). The same text is in the speaker notes of
[Part_B_RNN_vs_LSTM_Presentation.pptx](Part_B_RNN_vs_LSTM_Presentation.pptx).

## Slide 1: Title

Hello, my name is Hamza, and this is Part B of my Deep Learning project, Assignment 3.
In Part A I built FabricScan AI, a CNN that finds defects in fabric photos. Part B is about text. I trained two recurrent neural networks, a basic Simple RNN and an LSTM, on the same set of customer reviews of clothing, and I compared them.
Each model reads a review word by word and decides if it is Positive, Neutral or Negative. Everything is the same for both models except the recurrent layer, so the comparison is fair.
Everything you see here is live on my website, under the Part B tab.

## Slide 2: The task

The assignment says: train a basic RNN and an LSTM on the same sequence dataset, then compare their performance.
I chose text, because text is a natural sequence: the meaning of a word depends on the words before it. My data is real customer reviews of clothing, which also connects to the textile topic of Part A.
Every review gets one of three labels: Positive, Neutral or Negative. On the right you can see one example of each.
The important rule of this project is fairness: same data, same vocabulary, same training settings, and only the recurrent layer changes.

## Slide 3: The dataset

The dataset is "Women's E-Commerce Clothing Reviews" from Kaggle. It is public domain. After removing empty reviews and duplicates I have 22,636 reviews.
Nobody labelled them by hand: the label comes from the star rating the customer gave. One or two stars is Negative, three stars is Neutral, four or five stars is Positive.
The chart shows the big challenge: 77 percent of the reviews are Positive. A lazy model that always says Positive would already get 77 percent accuracy. That is why I use macro F1, which gives the three classes equal weight, as my main score.
I split the data 70, 15 and 15 percent, with the same class mix in every part. The test set is only used once at the very end.

## Slide 4: From text to prediction

This is the pipeline, the same for both models.
First the review is split into words, and every word gets a number from a vocabulary of about 7,500 words that I built from the training reviews only.
Then an embedding layer turns every number into 64 learned values. The recurrent layer reads these vectors one by one and keeps a memory. Its final memory goes into a softmax layer that gives three probabilities.
Two details were important. First, the padding is masked, so the model only reads the real words. Second, I also train on the review titles, like "Love it" or "Runs small". Both changes came from testing the live demo: without them, short sentences like "Good" were classified wrongly.

## Slide 5: Two recurrent cells

Here is the only difference between the two models.
The Simple RNN has one hidden state. At every word it is completely rewritten using the new word and the old state. When the network learns, the error signal has to travel back through every word, and it gets multiplied again and again, so it becomes very small. This is the vanishing gradient problem. In practice the Simple RNN remembers mostly the last few words.
The LSTM adds a separate cell state with three gates: forget, input and output. The cell state is updated by addition, not by complete rewriting, so information can survive across many words. That is why the LSTM has four times more recurrent parameters: about 33 thousand instead of 8 thousand.
So my expectation was: the LSTM should be better, especially on long reviews.

## Slide 6: A fair comparison

To make the comparison fair, I kept everything else identical.
Both models use the same data split and the same random seed, the same vocabulary, the same size of embedding and memory, the same optimiser and batch size.
Because the classes are imbalanced, both models use class weights, so mistakes on the rare Negative and Neutral reviews count more. I used the square root of the fully balanced weights; I will explain why on a later slide.
Both models were trained for up to 15 epochs, and I kept the epoch with the best macro F1 on the validation set. The test set was only used at the end.

## Slide 7: Headline result

Here are the main results on the test set of 3,396 reviews that the models never saw during training.
The LSTM has the higher macro F1, about 61 percent against 59 percent for the Simple RNN. Accuracy is practically the same, about 80 percent for both. On my 30 hand-written everyday sentences the LSTM gets 25 right and the Simple RNN 24.
I also tested whether these differences are real or just luck. The accuracy difference is clearly not significant. The macro F1 difference is also not significant at the 5 percent level, so overall the two models are close. But as the next slides show, the LSTM is better exactly where the theory says it should be.

## Slide 8: Per class

Looking at each class separately: both models are very good on Positive reviews, about 92 percent F1.
The LSTM is better on Negative and on Neutral. Neutral is the hardest class for both models. A three-star review usually mixes praise and complaints, so even a person would often hesitate.
The confusion matrices show different styles. The Simple RNN is more extreme: it calls 186 of the 424 neutral reviews Negative. The LSTM uses the Neutral class more often, finds more of the neutral reviews, but also pulls some positive reviews into Neutral.

## Slide 9: Review length

This is, for me, the most interesting result. I split the test reviews by length.
On very short texts, the review titles of about three words, the two models are equal; the Simple RNN is even slightly better. With only a few words there is nothing to remember over a long distance.
But as reviews get longer, the Simple RNN drops: from about 62 percent on short reviews to about 57 percent on long reviews. The LSTM stays at about 60 percent. On reviews of 80 words or more the LSTM is almost 4 points better.
This is exactly the vanishing gradient story from the theory: the Simple RNN forgets the beginning of a long review, the LSTM does not.

## Slide 10: Class weight experiment

This slide shows an experiment that came from the live demo.
My first models used fully balanced class weights. When I typed mild sentences like "Very nice quality" into the website, the models often said Neutral. The reason: with balanced weights, a mistake on a neutral review cost six times more than a mistake on a positive review, so the models played it safe and said Neutral.
I retrained both models with softer weights, the square root of the balanced ones. Both models improved, and the LSTM now gets 9 of 10 positive everyday sentences right instead of 6.
The comparison is interesting too. With the harsh weights the LSTM was clearly and significantly better: about 61 against 54 percent macro F1. With gentle weights the Simple RNN caught up. So the LSTM is more robust: it works well even when the training settings are not ideal.

## Slide 11: Training

Here you can see how the validation macro F1 changed during training.
The Simple RNN reaches its best score already at epoch 2 and then gets worse; training stopped after 5 epochs. The LSTM keeps improving until epoch 6. Both models start to overfit after a few epochs, which early stopping handles by keeping the best epoch.
The LSTM is more expensive: about three times more time per epoch, because it computes four gates at every word instead of one. In total, training took about two and a half minutes for the Simple RNN and about eleven minutes for the LSTM on my laptop CPU, and the LSTM has just 5 percent more parameters, because most parameters are in the shared-size embedding.

## Slide 12: Live demo

Both trained models are exported to ONNX and run directly in the browser on my project website, under the Part B tab.
You can type any review, and both models answer while you type. You can also pick real reviews from the test set, including cases where only one of the two models is right.
The chart at the bottom is my favourite part: after every word it shows what each model currently thinks. You can literally watch the memory of the recurrent network at work. Nothing is uploaded; everything runs on your own device.

## Slide 13: Limitations

The models are not perfect, and I want to be honest about it. Short sentences like "Good" and "It's okay" are now correct, but some everyday sentences still fail.
"Not bad, not great" is read as Negative, because double negations are rare in the reviews. And a sentence like "Fabric was good, like the design, price range was quite good" comes out Neutral.
I checked the data to understand why. In these reviews, happy customers write "love" and "perfect", while "good" often comes before a "but". And praising only the fabric is typically how a complaint starts: "Beautiful fabric, but frumpy on me". Only 49 percent of the titles that mention fabric are positive. So the model learned the shop's way of writing. Pre-trained word embeddings could help here in future work.

## Slide 14: Conclusion

To conclude.
First: the LSTM is the better model, but by less than I expected. It has the higher macro F1, and the accuracy is the same.
Second: its memory pays off where the theory says it should, on long reviews. On short texts the two models are equal.
Third: the LSTM is more robust. With harsh class weights the Simple RNN fell far behind, the LSTM did not.
And one lesson for myself: always test a model with the kind of text real users will type. My live demo found problems that the test set did not show, and fixing them made both models better.
The code, the data, the trained weights and the full report are on GitHub, and the live demo is on my website. Thank you for watching.
