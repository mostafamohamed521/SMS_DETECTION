# SpamGuard v2 — experimental release report

- Original data and split preserved; baseline model preserved in `nlp/artifacts/spam_model.joblib`.
- 32 hand-authored synthetic examples (16 per class) added to training. 14 separate synthetic examples are an exploratory challenge, not a real independent benchmark. They include scenario descriptions rather than representative modern SMS corpora.
- Augmented model accepted by original validation F1/false-positive gate. Threshold selection used original validation only. The known user-reported message was reserved as a regression test, not included verbatim in training.
- Final model refit on original training+validation plus augmentation. Historical test already used for earlier experiments; no claim of fresh independent testing.

| Historical test | v1 | v2 |
|---|---:|---:|
| Binary accuracy | 99.23% | 98.94% |
| Binary F1 | 96.88% | 95.75% |
| Spam labeled ham by policy | 7 | 2 |
| Ham labeled spam by policy | 1 | 0 |
| Deferred for review | 0 | 21 |
| Coverage | 100% | 97.97% |

On the 14 synthetic challenge examples, v1 binary accuracy was 64.29%, v2 92.86%; v2 policy deferred two cases and made no mistakes on the 12 decided cases. These tiny, same-author examples cannot establish real-world accuracy. The known banking regression went from spam score 43.56% to 82.49% (Spam).

Policy: score <= 0.15 ham; score >= 0.65 spam; otherwise suspicious. UI shows spam score for all three states. The model is not calibrated; ham never guarantees safety. No external corpus, ensemble or calibration is implemented. Python 3.13.5 / pandas 2.2.3 / scikit-learn 1.8.0 / joblib 1.5.3 used for this run. Python 3.14-specific pandas pin added; target platform not tested here.

Reproduce from repository root with full NLP requirements installed: `python -m nlp.improve`. Existing v1 metrics remain unchanged. See `nlp/artifacts/v2_metrics.json` and `nlp/artifacts/v2_test_report.txt`.

Fresh local HTTP smoke test: index served, ham/spam/suspicious responses verified, empty input rejected with HTTP 400. JavaScript syntax checked. Direct interactive browser rendering of v2 not verified in this run. See `V2_HTTP_TEST.json`.
