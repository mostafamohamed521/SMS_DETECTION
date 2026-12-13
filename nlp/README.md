# SMS Spam Detection — Organized NLP Project

Classifies English SMS messages as ham or spam. The original four classification approaches are preserved, with separate training, evaluation and inference modules. The educational preprocessing and language-model demonstrations are not part of the production classifier.

## Structure

- `dataset/spam.csv`: original dataset, unchanged.
- `data.py`: centralized original classifier cleaning and deterministic stratified split.
- `preprocessing.py`: educational segmentation, tokenization, stopword removal, punctuation/digit removal, and Porter stemming.
- `ngram.py`: educational word bigram and Laplace probability calculation.
- `models/word_bigram.py`: Laplace and interpolated add-k word models.
- `models/character_ngram.py`: Witten-Bell character model.
- `models/logistic.py`: word and character TF-IDF with logistic regression.
- `evaluation.py`: shared confusion matrix and metrics.
- `classifier.py`: tuning, training, test evaluation and model export.
- `predict.py`: reusable inference interface and CLI.
- `classification.py` / `feature_extraction.py`: course BOW and TF-IDF with Naive Bayes, alpha tuned by cross-validation.
- `cv_logistic.py`: 5-fold cross-validation check of the logistic settings (training data only).
- `policy.py`: three-state cut-offs (ham / suspicious / spam) chosen on the validation set.
- `artifacts/`: trained logistic model, metrics and validation settings.
- `tests/`: automated checks.

## Setup (Windows PowerShell)

Python 3.14 target uses pandas 2.3.3; verified with Python 3.13.5 and 3.12. Run everything from the repository root (the folder that contains `nlp/`):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r nlp\requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader punkt_tab stopwords
.\.venv\Scripts\python.exe -m nlp.preprocessing
.\.venv\Scripts\python.exe -m nlp.ngram
.\.venv\Scripts\python.exe -m nlp.classifier
.\.venv\Scripts\python.exe -m nlp.classification
.\.venv\Scripts\python.exe -m nlp.cv_logistic
.\.venv\Scripts\python.exe -m nlp.policy
.\.venv\Scripts\python.exe -m unittest discover -s nlp/tests -t . -v
.\.venv\Scripts\python.exe -m nlp.predict "Congratulations! Claim your free cash prize now!"
```

Running a script from inside `nlp/` (for example `python ngram.py`) still works.

If NLTK data cannot be downloaded, `python classifier.py --skip-word` explicitly skips the two word models and still trains and evaluates both character and logistic models. `predict.py` needs no NLTK downloads and loads the bundled model without training. Only load trusted joblib files. Install the pinned versions for model compatibility.

## Evaluation

Original dataset: 5,572 rows; 5,169 unique cleaned messages (4,516 ham / 653 spam). Seed 42, 3,308 initial training, 827 validation, 1,034 test; retraining uses 4,135 combined training and validation rows. Spam is the positive class. Exact duplicate text does not overlap train and test in this dataset.

| Model | Accuracy | Precision | Recall | F1 | Status |
|---|---:|---:|---:|---:|---|
| Word bigram Laplace | 96.42% | 100% | 71.76% | 83.56% | Reproduced |
| Word bigram add-k + interpolation | 98.26% | 95.93% | 90.08% | 92.91% | Reproduced |
| Character 3-gram Witten-Bell | 99.13% | 96.92% | 96.18% | 96.55% | Reproduced |
| Word + char TF-IDF logistic regression | 99.23% | 99.20% | 94.66% | 96.88% | Reproduced |

`artifacts/metrics.json` records a full run with all four models (no `--skip-word`). The logistic settings are checked by `cv_logistic.py`: 5-fold cross-validation on the 4,135 training messages only, over C ∈ {1, 10, 30, 100} and class weights {none, balanced}; the used setting (C=30, balanced) ranks first with CV F1 0.967 ± 0.010 (`artifacts/logistic_cv.json`). Results are a reproduction on the original test split, not an independent external benchmark. Model probabilities are not calibrated risk guarantees.

## Web integration

```python
from predict import SpamPredictor

predictor = SpamPredictor()  # load once when the backend starts
result = predictor.predict("Hey, are we meeting tomorrow?")
```

Returns `label`, `spam_probability` (model score between 0 and 1), and `decision` (ham, suspicious or spam). The parent project includes the web API and UI. Do not train a model on each request. Avoid storing private submitted messages by default.

## Review notes

- Original training logic did not use the educational stemming/stopword removal. That separation remains intentional: numbers and symbols may be useful spam signals.
- The cleaning algorithm preserves original results; it may remove genuine trailing commas and the exact original wording of rows with extra CSV fields is not independently verified. Educational scripts now use the same cleaned dataset as the classifier, so their counts may change.
- The original likelihood formulas use a shared vocabulary size plus an unknown bucket but do not explicitly map unknown tokens to a single symbol. This is a future modeling improvement; no algorithmic change was made in this refactor.
- Original console error analysis and example loops are replaced by metrics and the standalone prediction CLI; individual errors can be inspected using the deterministic split. No raw messages are included in metrics.
- Current results are limited to this English SMS dataset; new domains/languages need external validation.

## Three-state decision policy

`predict.py` turns the logistic spam score into ham (score <= 0.15), spam (score >= 0.65) or suspicious (in between). `python -m nlp.policy` chooses these cut-offs on the validation set only (at most 2 validation spam passed as ham; at most 1% of validation ham labelled spam) and reports the result on the test set: 0 ham labelled spam, 3 spam passed as ham, 16 messages (1.5%) marked suspicious. Running `python -m nlp.classifier` without `--output` retrains and replaces `artifacts/spam_model.joblib`, the model used by the website (the same settings give the same model).


## Course-aligned BOW and TF-IDF classification

The core NLP source now includes `feature_extraction.py` (Section 6) and `classification.py` (Section 8). The web service is not affected by this workflow.

- Lowercase, punctuation removal, NLTK word tokenization and Porter stemming follow the classification lab. Digits are retained in this classification workflow. Punctuation is replaced by a space (apostrophes are dropped), so "details,So" becomes two words instead of "detailsso".
- Normalized duplicates and conflicting labels are removed before an 80/20 stratified split (seed 42). Vectorizers are fitted on training messages only to avoid leakage.
- `CountVectorizer(binary=False)` and `TfidfVectorizer()` are compared using the same `MultinomialNB()` settings.
- Naive Bayes smoothing (`alpha`) is then tuned by 5-fold cross-validation on the training messages only. The default `alpha=1` is too strong for TF-IDF, whose values are small: it drowns the real word evidence, so the model rarely predicts spam.

From the repository root (using the existing NLP environment):

```powershell
.\.venv\Scripts\python.exe -m nlp.classification
```

Executed on Python 3.13.5, with 5128 normalized unique messages, 4102 train and 1026 test.

| Model | Accuracy | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|
| BOW + Naive Bayes | 98.15% | 895 | 5 | 14 | 112 |
| TF-IDF + Naive Bayes | 95.22% | 900 | 0 | 49 | 77 |
| BOW + Naive Bayes, CV-tuned alpha=0.3 | 98.34% | 892 | 8 | 9 | 117 |
| TF-IDF + Naive Bayes, CV-tuned alpha=0.05 | 98.15% | 897 | 3 | 16 | 110 |

Tuning `alpha` raises TF-IDF spam recall from 61% to 87%, and BOW spam recall from 89% to 93%.

Rows are actual labels and columns are predicted labels, ordered Ham (0), Spam (1). The full metrics and console output are in `artifacts/classification_metrics.json` and `artifacts/classification_report.txt`. These are course-aligned historical test results, not an independent benchmark or a direct comparison to the four-model results (different preprocessing and split). Python 3.14 remains to be verified locally.
