<div align="center">
  <img src="web/assets/hero-logo.png" width="112" alt="SpamGuard logo" />

  <h1>SpamGuard</h1>
  <p><strong>Intelligent SMS Spam Detection</strong></p>
  <p>Think before you trust.</p>
  <p>A local-first NLP application that transforms an SMS message into a clear, model-driven spam classification.</p>

  <img src="https://img.shields.io/badge/Python-3.12%20%7C%203.14-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12 or 3.14 target" />
  <img src="https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.8.0" />
  <img src="https://img.shields.io/badge/Test%20accuracy-99.23%25-22C55E?style=flat-square" alt="99.23% accuracy on the held-out test split" />
  <img src="https://img.shields.io/badge/Tests-18%2F18%20passed-22C55E?style=flat-square" alt="18 tests passed" />
  <img src="https://img.shields.io/badge/Interface-Vanilla%20JS-8B5CF6?style=flat-square&logo=javascript&logoColor=white" alt="Vanilla JavaScript" />

  <p><a href="#quick-start">Quick Start</a> · <a href="#interface">Interface</a> · <a href="#model-performance">Performance</a> · <a href="#system-architecture">Architecture</a> · <a href="#api-reference">API</a></p>

  <img src="docs/images/spamguard-ready.png" width="100%" alt="SpamGuard desktop interface, ready to analyze an SMS" />
</div>

---

## Overview

SpamGuard is an end-to-end English SMS classification project that combines statistical Natural Language Processing (NLP), supervised machine learning, and a responsive web interface. It addresses a simple question: **is this message likely to be spam?**

Rather than relying on fixed keyword rules, SpamGuard learns patterns from labeled SMS examples. The project explores four classification approaches, evaluates their performance on a held-out dataset, and serves the selected trained model through a lightweight local Python API.

The user experience is intentionally simple: paste a message, select **Analyze Message**, and receive a **Spam**, **Suspicious**, or **Not Spam (Ham)** decision with an estimated spam score.

> **99.23% accuracy · 96.88% F1 · 1,034 held-out test messages.** With the three-state policy, no legitimate test message is labelled spam, 3 spam messages pass as ham, and 16 uncertain messages (1.5%) are marked suspicious for the user to check.

## Three-state decisions

Instead of a single 50% cut-off, the website uses three states: a spam score at or below 15% is ham, at or above 65% is spam, and anything in between is suspicious, so the user is warned when the model is unsure. The cut-offs were chosen on the validation split only: the lower one lets at most 2 validation spam messages through as ham, the upper one labels at most 1% of validation ham as spam. `python -m nlp.policy` repeats this choice and reports the result (`nlp/artifacts/policy_metrics.json`). These are policy cut-offs, not calibrated probabilities.

## Key features

| Feature | Description |
| --- | --- |
| Real model inference | Uses a saved scikit-learn pipeline rather than simulated or hard-coded predictions. |
| Three-state SMS classification | Labels English messages as ham, suspicious or spam. |
| Spam score | Displays the estimated spam probability; amber means review. |
| Hybrid text features | Combines word-level and character-level TF-IDF to capture complementary patterns. |
| Four-model research pipeline | Compares word bigrams, interpolated bigrams, character n-grams and logistic regression. |
| Responsive interface | Dark neon-glass styling, distinct result states, message counter and informational dialogs. |
| Local-first execution | The packaged application performs inference locally; no external AI API, API key or Node.js runtime is required. |
| Reproducible evaluation | Deterministic split, explicit metrics, saved model and automated tests. |

## Interface

The interface is implemented in HTML, CSS and vanilla JavaScript. Its phone and logo graphics are derived from the approved visual reference; the form, navigation and result states are functional UI elements.

<table>
  <tr>
    <td width="50%" align="center"><strong>Not Spam (Ham)</strong><br/><img src="docs/images/spamguard-ham.png" alt="Green ham prediction interface" width="100%" /></td>
    <td width="50%" align="center"><strong>Spam</strong><br/><img src="docs/images/spamguard-spam.png" alt="Red spam prediction interface" width="100%" /></td>
  </tr>
</table>

<details>
<summary><strong>Mobile preview</strong></summary>
<br/>
<img src="docs/images/spamguard-mobile.png" alt="Responsive mobile interface" width="320" />
</details>

The screenshots show the ham and spam states; the suspicious state uses an amber colour. Screenshots demonstrate the implemented UI states using responses obtained from the real model. During the recorded browser test, those responses were injected into the test harness because direct localhost navigation was blocked. The distributed application calls the real API and does not contain mocked predictions.

## Quick Start

### Prerequisites

- Python 3.14 is the Windows target; verified on Python 3.13.5 and 3.12. Python 3.14 must still be verified locally.
- A modern web browser and a terminal.
- The complete project folder, including `nlp/artifacts/spam_model.joblib`.

Open a terminal in the extracted `SpamGuard` directory — the folder containing `server.py`.

**Windows (PowerShell)**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

**macOS / Linux** (with Python 3.12 installed)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python server.py
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

The trained model is loaded once at server startup. **No retraining is required.** The first installation requires access to the Python packages; subsequent inference is local.

If port 8000 is in use, run `python server.py --port 8001` using the virtual environment's Python interpreter and open `http://127.0.0.1:8001`. Stop the server with `Ctrl+C`.

### Try a message

| Example SMS | Expected category |
| --- | --- |
| `Hey, are we still meeting for lunch tomorrow?` | Not Spam (Ham) |
| `Congratulations! You have won a free cash prize. Claim now!` | Spam |

The examples are illustrative inputs, not a substitute for model evaluation. Predictions and probabilities depend on the trained artifact.

## System architecture

A three-state decision policy runs after the classifier.

```mermaid
flowchart LR
    subgraph Offline[Offline training and evaluation]
        A[SMS dataset] --> B[Cleaning and deduplication]
        B --> C[Deterministic class-wise split]
        C --> D[Model training and validation]
        D --> E[Held-out evaluation]
        D --> F[Saved logistic regression pipeline]
        E --> G[Metrics JSON]
    end
    subgraph Online[Local inference]
        H[Browser / SMS input] -->|POST /api/predict| I[Python HTTP server]
        I --> J[SpamPredictor]
        F --> J
        J --> K[Label and spam probability]
        K --> L[Ham / Suspicious / Spam]
    end
```

The application separates the offline training workflow from the online inference path. The web server does not train models on incoming messages; it loads the bundled artifact and performs prediction using the existing vectorizers and classifier.

### Technology stack

| Layer | Technologies |
| --- | --- |
| Frontend | HTML5, CSS3, SVG, vanilla JavaScript, Fetch API |
| Backend | Python standard library, `ThreadingHTTPServer`, JSON |
| NLP research | NLTK, Python counters, word and character n-grams |
| Machine learning | scikit-learn, TF-IDF, Logistic Regression |
| Data handling | pandas |
| Model persistence | joblib |
| Testing | Python unittest, HTTP and browser verification |

## Dataset and experimental design

The project uses the bundled **SMS Spam Collection** dataset at `nlp/dataset/spam.csv`. Labels are `ham` (normal SMS) and `spam` (unsolicited SMS). The source dataset contains 5,572 rows.

| Dataset statistic | Count |
| --- | ---: |
| Original messages | 5,572 |
| Original ham / spam | 4,825 / 747 |
| Duplicate rows removed after cleaning | 403 |
| Unique cleaned rows | 5,169 |
| Cleaned ham messages | 4,516 (87.37%) |
| Cleaned spam messages | 653 (12.63%) |

Cleaning reads the original Latin-1 CSV, reconstructs message text from message columns, decodes HTML entities and removes duplicate label/message pairs. The reconstruction follows the original classifier and may remove genuine trailing commas.

### Train / validation / test split

The project uses class-wise sampling with random seed `42` to preserve approximately the same class proportions across sets.

| Partition | Rows | Role |
| --- | ---: | --- |
| Initial training | 3,308 | Fit candidate language models |
| Validation | 827 | Select n-gram smoothing and order |
| Held-out test | 1,034 | Evaluate final models |
| Combined train + validation | 4,135 | Refit final models before testing |

The test set is excluded from the implemented n-gram tuning procedure. The logistic settings are checked by `python -m nlp.cv_logistic`: 5-fold cross-validation on the 4,135 training messages only (test set unused) over C ∈ {1, 10, 30, 100} and class weights {none, balanced}. The used setting (C=30, balanced) ranks first with CV F1 0.967 ± 0.010; see `nlp/artifacts/logistic_cv.json`.

### Educational preprocessing vs. actual inference

`preprocessing.py` demonstrates sentence segmentation, tokenization, stop-word removal, punctuation and digit removal, and Porter stemming. These steps are provided for learning and are **not** the preprocessing pipeline of the deployed classifier. The deployed model retains numeric and symbol patterns that can be useful for distinguishing spam messages; it decodes HTML entities before vectorization.

## Classification approaches

| Model | Core method | Role |
| --- | --- | --- |
| 01 | Word Bigram + Laplace Smoothing | Statistical baseline |
| 02 | Word Bigram + Add-k + Unigram Interpolation | Tunable statistical model |
| 03 | Character N-gram + Witten-Bell Smoothing | Character-level language model |
| 04 | Word + Character TF-IDF + Logistic Regression | Selected web inference model |

### Statistical language models

The generative approaches learn class-specific text distributions. They compare the log prior and log likelihood for each class:

```math
\operatorname{score}(y) = \log P(y) + \log P(x\mid y)
```

Laplace smoothing adds one to word bigram counts to prevent zero probability. The interpolated model tunes `k` and `lambda` on validation data, while the Witten-Bell character model recursively combines shorter histories and selects an n-gram order from 3 through 6. The recorded best character order is **3**.

### Selected model: TF-IDF + Logistic Regression

```mermaid
flowchart LR
    A[Input SMS] --> B[Word TF-IDF: 1-2 grams]
    A --> C[Character TF-IDF: 1-5 grams]
    B --> D[Feature union]
    C --> D
    D --> E[Logistic Regression]
    E --> F[HAM / SPAM + probability]
```

| Parameter | Implemented value |
| --- | --- |
| Word n-gram range | `(1, 2)` |
| Character n-gram range | `(1, 5)` |
| Character analyzer | `char_wb` |
| Sublinear term frequency | `True` |
| Logistic regularization parameter | `C=30` |
| Class weights | `balanced` |
| Maximum iterations | `3000` |

Word features represent lexical patterns, while character features help capture spelling variants, abbreviations and patterns within words. Balanced class weights address the unequal class frequencies during fitting. The two sparse feature sets are joined in a scikit-learn pipeline before classification.

## Model performance

Results are for the original held-out test split of 1,034 SMS messages. Spam is the positive class. All four rows were reproduced exactly by `python -m nlp.classifier` (full run including the word models); see `nlp/artifacts/metrics.json`.

| Model | Accuracy | Precision | Recall | F1-score | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Word Bigram + Laplace | 96.42% | 100.00% | 71.76% | 83.56% | Reproduced |
| Word Bigram + Add-k / Interpolation | 98.26% | 95.93% | 90.08% | 92.91% | Reproduced |
| Character 3-gram + Witten-Bell | 99.13% | 96.92% | **96.18%** | 96.55% | Reproduced |
| **TF-IDF + Logistic Regression** | **99.23%** | 99.20% | 94.66% | **96.88%** | Reproduced · used by the website |

The selected logistic model has the highest recorded accuracy and F1-score, with only one false positive. The character model has higher spam recall, detecting 126 of 131 spam messages rather than 124, illustrating the precision–recall trade-off.

### Confusion matrix — selected model

| Actual / Predicted | Ham | Spam | Total |
| --- | ---: | ---: | ---: |
| Ham | **902 TN** | 1 FP | 903 |
| Spam | 7 FN | **124 TP** | 131 |
| Total | 909 | 125 | 1,034 |

**1,026 correct predictions out of 1,034.** The eight errors consist of one legitimate message classified as spam and seven spam messages classified as ham.

| Metric | Calculation | Result |
| --- | --- | ---: |
| Accuracy | `(TP + TN) / N` | 99.23% |
| Precision | `TP / (TP + FP)` | 99.20% |
| Recall | `TP / (TP + FN)` | 94.66% |
| F1-score | `2 * precision * recall / (precision + recall)` | 96.88% |

A majority-class prediction would already achieve 87.33% accuracy on this test set (903/1,034), so precision, recall and F1 are important alongside accuracy. Full recorded metrics: [`nlp/artifacts/metrics.json`](nlp/artifacts/metrics.json).

## API reference

The frontend and backend share a local origin. The server serves the static website and accepts JSON predictions at one endpoint.

### `POST /api/predict`

**Content-Type:** `application/json`

**Request**

```json
{
  "message": "Hey, are we still meeting for lunch tomorrow?"
}
```

**Response structure** (illustrative probability, not a recorded result for the exact input above)

```json
{
  "label": "ham",
  "spam_probability": 0.02,
  "decision": "ham"
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `label` | string | `ham` or `spam` |
| `spam_probability` | number | Model-estimated probability of the spam class, from 0 to 1 |

The UI displays `spam_probability × 100` in every state. The `decision` field is `ham`, `spam`, or `suspicious`; `label` retains the binary model output for compatibility. The score is not a calibrated safety guarantee.

**PowerShell example** (server running):

```powershell
Invoke-RestMethod -Method Post `
  -Uri 'http://127.0.0.1:8000/api/predict' `
  -ContentType 'application/json' `
  -Body (@{ message = 'Hey, are we meeting tomorrow?' } | ConvertTo-Json)
```

| HTTP status | Meaning |
| --- | --- |
| `200` | Prediction completed |
| `400` | Empty, malformed, oversized or otherwise invalid request |
| `404` | Unknown POST endpoint |
| `415` | Unsupported content type |
| `500` | Model inference failed |

Messages must be non-empty and no longer than 500 UTF-16 code units (matching the web input limit). Request bodies are limited to 8,192 bytes. The server binds to `127.0.0.1` for local development.

## Project structure

```text
SpamGuard/
├── README.md                      # Project documentation
├── WEB_TEST_REPORT.md              # Recorded web verification
├── requirements.txt                # Runtime dependencies
├── server.py                       # Static web server + prediction API
├── docs/
│   └── images/                     # README screenshots
├── web/
│   ├── index.html                  # Page layout and accessible controls
│   ├── styles.css                  # Responsive neon-glass design
│   ├── app.js                      # API calls and result states
│   └── assets/                     # Brand and hero graphics
└── nlp/
    ├── README.md                   # Detailed NLP documentation
    ├── requirements.txt            # Training dependencies
    ├── data.py                     # Dataset loading and split
    ├── preprocessing.py            # Educational preprocessing demo
    ├── ngram.py                    # Educational bigram demo
    ├── classifier.py               # Training and evaluation orchestration
    ├── classification.py           # Course BOW / TF-IDF + Naive Bayes (alpha tuned by CV)
    ├── feature_extraction.py       # Bag of Words and TF-IDF helpers
    ├── cv_logistic.py              # Cross-validation check of the logistic settings
    ├── policy.py                   # Three-state cut-offs chosen on validation
    ├── evaluation.py               # Metrics and confusion matrix
    ├── predict.py                  # Reusable prediction interface and CLI
    ├── dataset/
    │   └── spam.csv
    ├── models/
    │   ├── word_bigram.py
    │   ├── character_ngram.py
    │   └── logistic.py
    ├── artifacts/
    │   ├── spam_model.joblib        # Bundled trained pipeline
    │   ├── metrics.json            # Recorded evaluation
    │   └── test_report.txt         # Recorded unit test results
    └── tests/
        ├── test_project.py
        ├── test_policy.py
        └── test_classification.py
```

## Training and testing

The runtime installation is sufficient to use the website. To reproduce the NLP experiments, install the additional training dependencies into the same virtual environment.

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r nlp\requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader punkt_tab stopwords
.\.venv\Scripts\python.exe -m nlp.preprocessing
.\.venv\Scripts\python.exe -m nlp.ngram
.\.venv\Scripts\python.exe -m nlp.classifier --output nlp\artifacts_retrained
.\.venv\Scripts\python.exe -m nlp.classification
.\.venv\Scripts\python.exe -m nlp.cv_logistic
.\.venv\Scripts\python.exe -m nlp.policy
.\.venv\Scripts\python.exe -m unittest discover -s nlp/tests -t . -v
.\.venv\Scripts\python.exe -m nlp.predict "Hey, are we meeting tomorrow?"
```

The alternative output directory keeps the bundled model and metrics intact. The CLI and website use `nlp/artifacts/spam_model.joblib`; running the classifier without `--output` retrains and replaces it (the same settings give the same model). Stop the web server before replacing its model, and restart it afterward.

Every command runs from the project root (running a script from inside `nlp/` also still works). If NLTK data cannot be downloaded, add `--skip-word` to the classifier command to skip the word language models. The recorded `nlp/artifacts/metrics.json` is a full run with all four models.

### Recorded quality checks

| Check | Recorded status |
| --- | --- |
| Dataset and deterministic split | Passed |
| Word smoothing formula unit test | Passed (injected tokens) |
| Character model, logistic model and metrics | Passed |
| Saved model prediction | Passed |
| Python unit test suite | 18 / 18 passed |
| Local HTTP API: ham, spam and empty input | Passed |
| Browser: both result states, dialogs, whitespace and mobile layout | Passed in separate test harness |
| Direct browser-to-local-API end-to-end run | Not verified due to environment navigation restrictions |

See [`WEB_TEST_REPORT.md`](WEB_TEST_REPORT.md) and [`nlp/artifacts/test_report.txt`](nlp/artifacts/test_report.txt) for the recorded evidence. These statuses refer to the supplied project's previous verification; they are not fresh CI results.

## Limitations and responsible use

- Only English SMS messages were validated; Arabic, other languages, email and new messaging domains require separate evaluation.
- A ham prediction does not prove a message is safe, and spam does not necessarily mean fraud. The system is a classifier, not a URL scanner or a comprehensive phishing detector.
- Reported performance is tied to the supplied dataset and split, not an external production benchmark. New data and distribution shifts can reduce accuracy.
- Model scores are estimated probabilities, not calibrated guarantees. Avoid using the classifier as the sole basis for high-stakes decisions.
- The bundled server is intended for local development. Public deployment would require appropriate production serving, request controls, HTTPS and privacy review.
- The implementation does not intentionally persist submitted SMS content. Avoid entering private or sensitive messages into shared or public deployments.
- Only load trusted joblib artifacts; loading untrusted serialized models can execute arbitrary code.

## Roadmap

Potential future extensions, **not included in the current implementation**:

- External test datasets and robustness evaluation for changing spam patterns.
- Probability calibration and threshold analysis.
- Multilingual support, including Arabic SMS.
- Interpretable feature contributions and optional batch analysis.
- Production-ready API hosting and automated end-to-end CI checks.

## Attribution and licensing

- Dataset: SMS Spam Collection, as supplied in `nlp/dataset/spam.csv`.
- NLP and ML libraries: NLTK, pandas, scikit-learn and joblib.
- UI: reference-derived SpamGuard brand graphics and implemented web layout.

No project `LICENSE` file was included in the supplied release. Confirm project ownership, dataset redistribution terms and graphic usage rights before publishing or distributing the repository publicly. No open-source license is asserted here.

---

<div align="center">
  <img src="web/assets/brand-mark.png" width="40" alt="SpamGuard mark" />
  <br/>
  <strong>SpamGuard — Think before you trust.</strong>
  <br/>
  <sub>Natural Language Processing · Machine Learning · Web Engineering</sub>
</div>


## Course-aligned BOW and TF-IDF classification

The core NLP source now includes `nlp/feature_extraction.py` (Section 6) and `nlp/classification.py` (Section 8). The web service is not affected by this workflow.

- Lowercase, punctuation removal, NLTK word tokenization and Porter stemming follow the classification lab. Digits are retained in this classification workflow. Punctuation is replaced by a space (apostrophes are dropped), so "details,So" becomes two words instead of "detailsso".
- Normalized duplicates and conflicting labels are removed before an 80/20 stratified split (seed 42). Vectorizers are fitted on training messages only to avoid leakage.
- `CountVectorizer(binary=False)` and `TfidfVectorizer()` are compared using the same `MultinomialNB()` settings.
- Naive Bayes smoothing (`alpha`) is also tuned by 5-fold cross-validation on the training messages only. The default `alpha=1` is too strong for TF-IDF, whose values are small: it drowns the real word evidence, so the model rarely predicts spam.

From the repository root (using the existing NLP environment):

```powershell
.\nlp\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r nlp/requirements.txt
.\nlp\.venv\Scripts\python.exe -m nlp.classification
```

Executed on Python 3.13.5, with 5128 normalized unique messages, 4102 train and 1026 test.

| Model | Accuracy | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|
| BOW + Naive Bayes | 98.15% | 895 | 5 | 14 | 112 |
| TF-IDF + Naive Bayes | 95.22% | 900 | 0 | 49 | 77 |
| BOW + Naive Bayes, CV-tuned alpha=0.3 | 98.34% | 892 | 8 | 9 | 117 |
| TF-IDF + Naive Bayes, CV-tuned alpha=0.05 | 98.15% | 897 | 3 | 16 | 110 |

Tuning `alpha` raises TF-IDF spam recall from 61% to 87%, and BOW spam recall from 89% to 93%.

Rows are actual labels and columns are predicted labels, ordered Ham (0), Spam (1). The full metrics and console output are in `nlp/artifacts/classification_metrics.json` and `nlp/artifacts/classification_report.txt`. These are course-aligned historical test results, not an independent benchmark or a direct comparison to the four-model results above (different preprocessing and split). Python 3.14 remains to be verified locally.
