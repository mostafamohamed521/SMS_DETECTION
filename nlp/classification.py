"""Train and compare BOW and TF-IDF on SpamGuard SMS data (Sections 6 and 8)."""
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
if __package__:
    from .preprocessing import prepare_data, normalize_text
    from .feature_extraction import bag_of_words, tf_idf
else:
    from preprocessing import prepare_data, normalize_text
    from feature_extraction import bag_of_words, tf_idf


ALPHAS = [1.0, 0.5, 0.3, 0.1, 0.05, 0.03, 0.01]


def tune_alpha(vectorizer, X_train, y_train):
    """Choose the Naive Bayes smoothing value (alpha) with 5-fold cross-validation
    on the TRAINING data only. The vectorizer is inside the pipeline, so every fold
    learns its vocabulary from its own training part (no leakage)."""
    search = GridSearchCV(make_pipeline(vectorizer, MultinomialNB()),
                          {'multinomialnb__alpha': ALPHAS}, scoring='f1',
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))
    search.fit(X_train, y_train)
    scores = {str(a): float(s) for a, s in zip(ALPHAS, search.cv_results_['mean_test_score'])}
    return float(search.best_params_['multinomialnb__alpha']), scores


def main():
    # 1. Data preprocessing
    df = prepare_data()
    print('Cleaned messages:', len(df))
    print(df.head())

    # 2. Split the data before learning the vocabulary (no data leakage).
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label'], test_size=0.2, random_state=42,
        stratify=df['label'])
    print('Training:', len(X_train), '| Testing:', len(X_test))

    # 3. Bag of Words
    bow_vect, X_train_bow, X_test_bow = bag_of_words(X_train, X_test)
    print('\nBOW feature shape:', X_train_bow.shape)
    # Show a small, readable part of the feature matrix.
    cols = np.unique(X_train_bow[:3].nonzero()[1])[:10]
    print(pd.DataFrame(X_train_bow[:3, cols].toarray(),
                       columns=bow_vect.get_feature_names_out()[cols]))

    # 4. Train and predict with Multinomial Naive Bayes
    bow_model = MultinomialNB()
    bow_model.fit(X_train_bow, y_train)
    predicted_bow = bow_model.predict(X_test_bow)

    # 5. TF-IDF
    tfidf_vect, X_train_tfidf, X_test_tfidf = tf_idf(X_train, X_test)
    print('\nTF-IDF feature shape:', X_train_tfidf.shape)
    cols = np.unique(X_train_tfidf[:3].nonzero()[1])[:10]
    print(pd.DataFrame(X_train_tfidf[:3, cols].toarray(),
                       columns=tfidf_vect.get_feature_names_out()[cols]).round(4))

    # 6. Train and predict with the same classifier
    tfidf_model = MultinomialNB()
    tfidf_model.fit(X_train_tfidf, y_train)
    predicted_tfidf = tfidf_model.predict(X_test_tfidf)

    # 7. Tune alpha (Laplace smoothing of Naive Bayes) on the training data only.
    # Default alpha=1 is strong for TF-IDF: its values are small (< 1), so adding 1
    # to every word drowns the real evidence and the model rarely predicts spam.
    tuning = {}
    for name, vectorizer in [('BOW', CountVectorizer(binary=False)), ('TF-IDF', TfidfVectorizer())]:
        alpha, cv_scores = tune_alpha(vectorizer, X_train, y_train)
        tuning[name] = {'best_alpha': alpha, 'cv_f1_by_alpha': cv_scores}
        print(f'\n{name}: 5-fold CV F1 on training data by alpha')
        for a, s in cv_scores.items():
            print(f'  alpha={a:<5} F1={s:.4f}' + ('   <- best' if float(a) == alpha else ''))
    tuned_bow = MultinomialNB(alpha=tuning['BOW']['best_alpha']).fit(X_train_bow, y_train)
    tuned_tfidf = MultinomialNB(alpha=tuning['TF-IDF']['best_alpha']).fit(X_train_tfidf, y_train)
    predicted_tuned_bow = tuned_bow.predict(X_test_bow)
    predicted_tuned_tfidf = tuned_tfidf.predict(X_test_tfidf)

    # 8. Accuracy and Confusion Matrix (0 = Ham, 1 = Spam)
    results = {}
    for name, predicted in [('BOW + Naive Bayes', predicted_bow),
                            ('TF-IDF + Naive Bayes', predicted_tfidf),
                            (f"BOW + Naive Bayes (tuned alpha={tuning['BOW']['best_alpha']})", predicted_tuned_bow),
                            (f"TF-IDF + Naive Bayes (tuned alpha={tuning['TF-IDF']['best_alpha']})", predicted_tuned_tfidf)]:
        accuracy = accuracy_score(y_test, predicted)
        matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
        print('\n' + name)
        print('Accuracy:', round(accuracy * 100, 2), '%')
        print('Confusion Matrix (actual rows, predicted columns):')
        print(matrix)
        print(classification_report(y_test, predicted, labels=[0, 1],
                                    target_names=['Ham', 'Spam'], zero_division=0))
        results[name] = {'accuracy': float(accuracy), 'confusion_matrix': matrix.tolist(),
                         'classification_report': classification_report(y_test, predicted, labels=[0, 1], target_names=['Ham', 'Spam'], zero_division=0, output_dict=True)}

    # 9. Classify new messages using the same preprocessing and vectorizer.
    for message in ['Congratulations! You won a free prize.', 'Are we meeting tomorrow after class?']:
        clean = normalize_text(message)
        print('\nMessage:', message)
        print('BOW:', 'spam' if bow_model.predict(bow_vect.transform([clean]))[0] == 1 else 'not spam')
        print('TF-IDF:', 'spam' if tfidf_model.predict(tfidf_vect.transform([clean]))[0] == 1 else 'not spam')
        print('TF-IDF (tuned):', 'spam' if tuned_tfidf.predict(tfidf_vect.transform([clean]))[0] == 1 else 'not spam')

    # 10. Save the website model: the tuned BOW + Naive Bayes evaluated above
    # (same vectorizer and classifier, trained on the training split only).
    artifacts = Path(__file__).resolve().parent / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    joblib.dump(make_pipeline(bow_vect, tuned_bow), artifacts / 'spam_model.joblib', compress=3)
    print(f"\nWebsite model saved: BOW + Naive Bayes (alpha={tuning['BOW']['best_alpha']}) -> artifacts/spam_model.joblib")

    # Save evaluation results.
    report = {'cleaned_rows': len(df), 'train_rows': len(X_train), 'test_rows': len(X_test),
              'label_order': ['ham', 'spam'], 'random_state': 42,
              'alpha_tuning': tuning, 'models': results}
    output = Path(__file__).resolve().parent / 'artifacts' / 'classification_metrics.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
