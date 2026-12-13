"""Three-state decision policy: ham / suspicious / spam.

The logistic model gives a spam score between 0 and 1. Instead of one cut-off at 0.5,
messages are labelled ham when the score is <= HAM_MAX, spam when it is >= SPAM_MIN,
and suspicious in between, so the user is warned when the model is unsure.

The cut-offs are chosen on the VALIDATION set only (test set not used):
- HAM_MAX: the largest value that lets at most 2 validation spam messages through as ham.
- SPAM_MIN: the smallest value that labels at most 1% of validation ham messages as spam.
Running this file repeats that choice and reports the policy on the test set.
Writes artifacts/policy_metrics.json. Loads the saved model; nothing is overwritten.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
if __package__:
    from .data import load_data, split_data
    from .models.logistic import build_logistic_regression
else:
    from data import load_data, split_data
    from models.logistic import build_logistic_regression

ART = Path(__file__).resolve().parent / 'artifacts'
HAM_MAX, SPAM_MIN = .15, .65
HAM_CANDIDATES = [.05, .10, .15, .20, .25, .30, .35]
SPAM_CANDIDATES = [.65, .70, .75, .80, .85, .90]


def spam_scores(model, messages):
    return model.predict_proba(list(messages))[:, list(model.classes_).index('spam')]


def apply_policy(labels, scores, ham_max=HAM_MAX, spam_min=SPAM_MIN):
    y = np.asarray(labels)
    decision = np.where(scores >= spam_min, 'spam', np.where(scores <= ham_max, 'ham', 'suspicious'))
    decided = decision != 'suspicious'
    return {'rows': len(y),
            'ham_as_spam': int(((y == 'ham') & (decision == 'spam')).sum()),
            'spam_as_ham': int(((y == 'spam') & (decision == 'ham')).sum()),
            'ham_to_review': int(((y == 'ham') & ~decided).sum()),
            'spam_to_review': int(((y == 'spam') & ~decided).sum()),
            'coverage': float(decided.mean()),
            'accuracy_on_decided': float((decision[decided] == y[decided]).mean()) if decided.any() else None}


def choose_thresholds(labels, scores):
    labels = np.asarray(labels)
    ham_max = max([t for t in HAM_CANDIDATES
                   if apply_policy(labels, scores, t, .75)['spam_as_ham'] <= 2], default=HAM_CANDIDATES[0])
    limit = .01 * (labels == 'ham').sum()
    spam_min = min([t for t in SPAM_CANDIDATES
                    if apply_policy(labels, scores, ham_max, t)['ham_as_spam'] <= limit], default=SPAM_CANDIDATES[-1])
    return ham_max, spam_min


def main(output=ART / 'policy_metrics.json'):
    sub, val, _, test = split_data(load_data())
    # Same procedure as the model: fit on the initial training part, choose cut-offs on validation.
    candidate = build_logistic_regression().fit(sub.message, sub.label)
    ham_max, spam_min = choose_thresholds(val.label, spam_scores(candidate, val.message))
    print(f'Chosen on validation: ham <= {ham_max}, spam >= {spam_min}')
    model = joblib.load(ART / 'spam_model.joblib')
    validation = apply_policy(val.label, spam_scores(candidate, val.message), ham_max, spam_min)
    result = apply_policy(test.label, spam_scores(model, test.message), ham_max, spam_min)
    for name, r in [('Validation', validation), ('Test (saved model)', result)]:
        print(f"{name}: spam->ham {r['spam_as_ham']}, ham->spam {r['ham_as_spam']}, "
              f"to review {r['ham_to_review'] + r['spam_to_review']}, coverage {r['coverage']:.2%}")
    report = {'ham_max': ham_max, 'spam_min': spam_min, 'validation': validation, 'test': result}
    Path(output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ART / 'policy_metrics.json')
    main(parser.parse_args().output)
