"""Section 6: Bag of Words and TF-IDF."""
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def bag_of_words(X_train, X_test):
    vectorizer = CountVectorizer(binary=False)
    vectorizer.fit(X_train)
    X_train_bow = vectorizer.transform(X_train)
    X_test_bow = vectorizer.transform(X_test)
    return vectorizer, X_train_bow, X_test_bow


def tf_idf(X_train, X_test):
    vectorizer = TfidfVectorizer()
    vectorizer.fit(X_train)
    X_train_tfidf = vectorizer.transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return vectorizer, X_train_tfidf, X_test_tfidf
