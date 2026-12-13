"""Train and evaluate the four original classification approaches."""
import argparse
import json
from pathlib import Path
import joblib
import nltk
import pandas as pd
import sklearn
if __package__:
    from .data import DATASET, load_data, split_data
    from .evaluation import evaluate_with, show
    from .models.word_bigram import train_models, classify
    from .models.character_ngram import train_char_models, classify_char
    from .models.logistic import build_logistic_regression
else:
    from data import DATASET, load_data, split_data
    from evaluation import evaluate_with, show
    from models.word_bigram import train_models, classify
    from models.character_ngram import train_char_models, classify_char
    from models.logistic import build_logistic_regression

ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'


def train_and_evaluate(dataset=DATASET, output=ARTIFACTS, skip_word=False):
    if not skip_word:
        try:
            nltk.data.find('tokenizers/punkt_tab/english/')
        except LookupError as exc:
            raise RuntimeError('Run: python -m nltk.downloader punkt_tab stopwords') from exc
    data = load_data(dataset)
    sub, val, train, test = split_data(data)
    print(f'Cleaned: {len(data)} | train: {len(sub)} | validation: {len(val)} | test: {len(test)}', flush=True)
    results = {}
    tuning = {'word': [], 'character': []}
    best_word = None
    if not skip_word:
        models, V, prior = train_models(sub)
        for k in [1, .5, .1, .05, .01]:
            for lam in [1., .9, .7, .5]:
                r = evaluate_with(lambda m: classify(m, models, V, prior, k, lam)[0], val)
                tuning['word'].append({'k': k, 'lambda': lam, **r})
        best_word = max(tuning['word'], key=lambda r: r['f1'])
        print('Best word settings:', best_word, flush=True)
    for n in [3, 4, 5, 6]:
        cm, A, cp = train_char_models(sub, n)
        r = evaluate_with(lambda m: classify_char(m, cm, A, cp)[0], val)
        tuning['character'].append({'n': n, **r})
        print(f'Character n={n}: validation F1={r["f1"]:.4f}', flush=True)
        del cm
    best_n = max(tuning['character'], key=lambda r: r['f1'])['n']
    if best_word is not None:
        models, V, prior = train_models(train)
        results['word_bigram_laplace'] = evaluate_with(lambda m: classify(m, models, V, prior, 1, 1.)[0], test)
        results['word_bigram_interpolated'] = evaluate_with(lambda m: classify(m, models, V, prior, best_word['k'], best_word['lambda'])[0], test)
    cm, A, cp = train_char_models(train, best_n)
    results['character_ngram'] = evaluate_with(lambda m: classify_char(m, cm, A, cp)[0], test)
    logistic = build_logistic_regression().fit(train.message, train.label)
    results['tfidf_logistic_regression'] = evaluate_with(lambda m: logistic.predict([m])[0], test)
    for name, r in results.items():
        show(name, r)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(logistic, output / 'spam_model.joblib', compress=3)
    report = {'seed': 42, 'cleaned_rows': len(data), 'label_counts': data.label.value_counts().to_dict(), 'split': {'train': len(sub), 'validation': len(val), 'test': len(test)}, 'versions': {'pandas': pd.__version__, 'nltk': nltk.__version__, 'scikit-learn': sklearn.__version__}, 'word_models_skipped': skip_word, 'best_word': best_word, 'best_character_n': best_n, 'validation': tuning, 'test_results': results}
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--output', type=Path, default=ARTIFACTS)
    parser.add_argument('--skip-word', action='store_true', help='Skip word models if NLTK data is unavailable')
    args = parser.parse_args()
    train_and_evaluate(args.dataset, args.output, args.skip_word)
