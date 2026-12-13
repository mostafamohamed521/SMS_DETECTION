"""Train and compare BOW and TF-IDF on SpamGuard SMS data (Sections 6 and 8)."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
if __package__:
    from .preprocessing import prepare_data, normalize_text
    from .feature_extraction import bag_of_words, tf_idf
else:
    from preprocessing import prepare_data, normalize_text
    from feature_extraction import bag_of_words, tf_idf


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

    # 7. Accuracy and Confusion Matrix (0 = Ham, 1 = Spam)
    results = {}
    for name, predicted in [('BOW + Naive Bayes', predicted_bow),
                            ('TF-IDF + Naive Bayes', predicted_tfidf)]:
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

    # 8. Classify new messages using the same preprocessing and vectorizer.
    for message in ['Congratulations! You won a free prize.', 'Are we meeting tomorrow after class?']:
        clean = normalize_text(message)
        print('\nMessage:', message)
        print('BOW:', 'spam' if bow_model.predict(bow_vect.transform([clean]))[0] == 1 else 'not spam')
        print('TF-IDF:', 'spam' if tfidf_model.predict(tfidf_vect.transform([clean]))[0] == 1 else 'not spam')

    # Save evaluation results without overwriting the website model.
    report = {'cleaned_rows': len(df), 'train_rows': len(X_train), 'test_rows': len(X_test),
              'label_order': ['ham', 'spam'], 'random_state': 42, 'models': results}
    output = Path(__file__).resolve().parent / 'artifacts' / 'classification_metrics.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
