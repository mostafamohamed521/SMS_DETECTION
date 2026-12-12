import math
from collections import Counter
from nltk.util import bigrams
from nltk.tokenize import sent_tokenize, word_tokenize

def tokenize(message):
    """Split a message into sentences, each with <s> ... </s>."""
    result = []
    for sentence in sent_tokenize(message):
        words = word_tokenize(sentence.lower())
        if words:
            result.append(["<s>"] + words + ["</s>"])
    return result

def train_models(df):
    """Train one bigram model for ham and one for spam."""
    models = {}
    vocabulary = set()
    for label in ["ham", "spam"]:
        unigram_count = Counter()   # C(previous word), used in the bigram formula
        bigram_count = Counter()
        word_count = Counter()      # how often each word appears, for the unigram model
        for message in df.loc[df["label"] == label, "message"]:
            for words in tokenize(message):
                unigram_count.update(words[:-1])
                bigram_count.update(bigrams(words))
                word_count.update(words[1:])
                vocabulary.update(words[1:])
        models[label] = (unigram_count, bigram_count, word_count, sum(word_count.values()))
    V = len(vocabulary) + 1   # +1 for unknown words
    prior = df["label"].value_counts(normalize=True)
    return models, V, prior

def log_probability(message, model, V, k, lam):
    """log P(message | class).

    Add-k smoothing:  P_bigram  = (C(w1, w2) + k) / (C(w1) + k*V)
                      (k = 1 is Laplace)
    Interpolation:    P = lam * P_bigram + (1 - lam) * P_unigram(w2)
    When a bigram was never seen, the unigram model still says how common
    the word itself is in this class.
    We add logs instead of multiplying, to avoid underflow."""
    unigram_count, bigram_count, word_count, total_words = model
    total = 0.0
    for words in tokenize(message):
        for previous_word, current_word in bigrams(words):
            p_bigram = (bigram_count[(previous_word, current_word)] + k) / (unigram_count[previous_word] + k * V)
            p_unigram = (word_count[current_word] + 1) / (total_words + V)
            total += math.log(lam * p_bigram + (1 - lam) * p_unigram)
    return total

def classify(message, models, V, prior, k, lam):
    ham_score = math.log(prior["ham"]) + log_probability(message, models["ham"], V, k, lam)
    spam_score = math.log(prior["spam"]) + log_probability(message, models["spam"], V, k, lam)
    return ("spam" if spam_score > ham_score else "ham"), ham_score, spam_score
