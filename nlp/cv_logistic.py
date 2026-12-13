"""Check the TF-IDF + Logistic Regression settings with 5-fold cross-validation.

Uses the TRAINING data only (train + validation, 4,135 messages); the test set is
never touched. Writes artifacts/logistic_cv.json. Does not change any saved model.
"""
import argparse
import json
from pathlib import Path
from sklearn.model_selection import GridSearchCV, StratifiedKFold
if __package__:
    from .data import load_data, split_data
    from .models.logistic import build_logistic_regression
else:
    from data import load_data, split_data
    from models.logistic import build_logistic_regression

OUTPUT = Path(__file__).resolve().parent / 'artifacts' / 'logistic_cv.json'
GRID = {'logisticregression__C': [1, 10, 30, 100],
        'logisticregression__class_weight': [None, 'balanced']}


def main(output=OUTPUT, jobs=-1):
    _, _, train, _ = split_data(load_data())
    y = (train.label == 'spam').astype(int)
    search = GridSearchCV(build_logistic_regression(), GRID, scoring=['f1', 'precision', 'recall'],
                          refit=False, cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=jobs)
    search.fit(train.message, y)
    r = search.cv_results_
    rows = []
    for i, params in enumerate(r['params']):
        rows.append({'C': params['logisticregression__C'],
                     'class_weight': params['logisticregression__class_weight'],
                     'f1': float(r['mean_test_f1'][i]), 'f1_std': float(r['std_test_f1'][i]),
                     'precision': float(r['mean_test_precision'][i]), 'recall': float(r['mean_test_recall'][i])})
    rows.sort(key=lambda row: -row['f1'])
    print(f"{'C':>5} {'class_weight':>13} {'F1':>8} {'+/-':>7} {'Prec':>7} {'Recall':>7}")
    for row in rows:
        print(f"{row['C']:>5} {str(row['class_weight']):>13} {row['f1']:8.4f} {row['f1_std']:7.4f} "
              f"{row['precision']:7.4f} {row['recall']:7.4f}")
    used = next(row for row in rows if row['C'] == 30 and row['class_weight'] == 'balanced')
    print(f"\nUsed setting (C=30, balanced): F1={used['f1']:.4f}, rank {rows.index(used) + 1} of {len(rows)}")
    report = {'data': 'train + validation (4,135 messages), test set not used', 'folds': 5,
              'seed': 42, 'used_setting': {'C': 30, 'class_weight': 'balanced'}, 'results': rows}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--jobs', type=int, default=-1, help='parallel jobs (-1 = all CPU cores)')
    args = parser.parse_args()
    main(args.output, args.jobs)
