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
- `artifacts/`: trained logistic model, metrics and validation settings.
- `tests/`: automated checks.

## Setup (Windows PowerShell)

Python 3.14 target uses pandas 2.3.3; verified here with Python 3.13.5. From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader punkt_tab stopwords
.\.venv\Scripts\python.exe preprocessing.py
.\.venv\Scripts\python.exe ngram.py
.\.venv\Scripts\python.exe classifier.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe predict.py "Congratulations! Claim your free cash prize now!"
```

If NLTK data cannot be downloaded, `python classifier.py --skip-word` explicitly skips the two word models and still trains and evaluates both character and logistic models. `predict.py` needs no NLTK downloads and loads the bundled model without training. Only load trusted joblib files. Install the pinned versions for model compatibility.

## Evaluation

Original dataset: 5,572 rows; 5,169 unique cleaned messages (4,516 ham / 653 spam). Seed 42, 3,308 initial training, 827 validation, 1,034 test; retraining uses 4,135 combined training and validation rows. Spam is the positive class. Exact duplicate text does not overlap train and test in this dataset.

| Model | Accuracy | Precision | Recall | F1 | Status |
|---|---:|---:|---:|---:|---|
| Word bigram Laplace | 96.4% | 100% | 71.8% | 83.6% | Original README, not rerun |
| Word bigram add-k + interpolation | 98.3% | 95.9% | 90.1% | 92.9% | Original README, not rerun |
| Character 3-gram Witten-Bell | 99.13% | 96.92% | 96.18% | 96.55% | Reproduced |
| Word + char TF-IDF logistic regression | 99.23% | 99.20% | 94.66% | 96.88% | Reproduced |

The included metrics file records the actual run with `--skip-word`, as NLTK punkt_tab and stopwords were unavailable in the verification environment. The word formula is unit-tested with injected tokens, not an end-to-end evaluation. The original README states that logistic settings came from 5-fold cross-validation; no cross-validation script is supplied, so that claim was not verified or repeated. Settings are preserved. Results are a reproduction on the original test split, not an independent external benchmark. Model probabilities are not calibrated risk guarantees.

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

## v2 experiment

From the repository root run `python -m nlp.improve` to reproduce the augmented model and metrics. The comparison above describes v1. See `../V2_REPORT.md`.


## Course-aligned BOW and TF-IDF classification

The core NLP source now includes `feature_extraction.py` (Section 6) and `classification.py` (Section 8). The original web service continues to use the existing v2 model unchanged.

- Lowercase, punctuation removal, NLTK word tokenization and Porter stemming follow the classification lab. Digits are retained in this classification workflow.
- Normalized duplicates and conflicting labels are removed before an 80/20 stratified split (seed 42). Vectorizers are fitted on training messages only to avoid leakage.
- `CountVectorizer(binary=False)` and `TfidfVectorizer()` are compared using the same `MultinomialNB()` settings.

From the repository root (using the existing NLP environment):

```powershell
.\nlp\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r nlp/requirements.txt
.\nlp\.venv\Scripts\python.exe -m nlp.classification
```

Executed on Python 3.13.5, with 5130 normalized unique messages, 4104 train and 1026 test.

| Model | Accuracy | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|
| BOW + Naive Bayes | 98.05% | 894 | 6 | 14 | 112 |
| TF-IDF + Naive Bayes | 94.15% | 900 | 0 | 60 | 66 |

Rows are actual labels and columns are predicted labels, ordered Ham (0), Spam (1). The full metrics and console output are in `artifacts/classification_metrics.json` and `artifacts/classification_report.txt`. These are course-aligned historical test results, not an independent benchmark or a direct comparison to v2 (different preprocessing and split). Python 3.14 remains to be verified locally.
