from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

def build_logistic_regression():
    word_features = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                    token_pattern=r"(?u)\b\w+\b|[£$!]")
    char_features = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True)
    return make_pipeline(make_union(word_features, char_features),
                         LogisticRegression(C=30, max_iter=3000, class_weight="balanced"))
