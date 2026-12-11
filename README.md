# SMS Spam Detection (NLP Project)

Classifies SMS messages as **spam** or **ham** (normal) using bigram language models.

## Dataset
`dataset/spam.csv` — SMS Spam Collection (5572 messages: 4825 ham, 747 spam).

## Files
| File | What it does |
|---|---|
| `data.py` | Loads the dataset (label + message). |
| `preprocessing.py` | Shows the text preprocessing steps: sentence segmentation, word tokenization, stop-word removal, punctuation/number removal, stemming. |
| `ngram.py` | Builds a bigram language model with Laplace (+1) smoothing and computes the probability of 3 sentences step by step (Markov assumption). |
| `classifier.py` | The spam detector: cleans the data, splits train/validation/test, trains one model per class (ham / spam), tunes settings on the validation set, and compares 3 models on the test set. |

## How it classifies
For each message: `score(class) = log P(class) + log P(message | class)`. The class with the higher score wins.

Three ways to compute `P(message | class)`:
1. **Word bigram, Laplace:** `P(w_i | w_(i-1)) = (C(w_(i-1), w_i) + 1) / (C(w_(i-1)) + V)`
2. **Word bigram, add-k + interpolation:** `P = λ·(C(w_(i-1), w_i) + k) / (C(w_(i-1)) + k·V) + (1-λ)·P_unigram(w_i)`; k and λ chosen on validation.
3. **Character n-gram, Witten-Bell:** reads the message letter by letter.
   `P(c | h) = (C(h, c) + T(h)·P(c | shorter h)) / (C(h) + T(h))`, where T(h) = number of different characters seen after h. n chosen on validation.
4. **TF-IDF (word + character n-grams) + Logistic Regression (final model):** a discriminative model that learns a weight for every word / character piece. Settings (C=30, balanced class weights, word 1–2-grams, char 1–5-grams) chosen with 5-fold cross-validation on the training data.

## Results (test set, 1034 messages)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Word bigram, Laplace | 0.964 | 1.000 | 0.718 | 0.836 |
| Word bigram, add-k (k=0.01) + interpolation (λ=0.7) | 0.983 | 0.959 | 0.901 | 0.929 |
| Character 3-gram, Witten-Bell | 0.991 | 0.969 | 0.962 | 0.966 |
| **TF-IDF (word + char) + Logistic Regression** | **0.992** | **0.992** | 0.947 | **0.969** |

## Run
```
pip install -r requirements.txt
python preprocessing.py
python ngram.py
python classifier.py
```
