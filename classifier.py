import html
import math
import nltk
import pandas as pd
from collections import Counter, defaultdict
from nltk.util import bigrams
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

nltk.download("punkt_tab", quiet=True)

# ==================== 1) DATA CLEANING ====================
raw = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Some messages contain commas, so part of their text spilled into the extra columns.
# We join all columns back together so no message is cut.
raw["message"] = raw.iloc[:, 1:].fillna("").astype(str).agg(",".join, axis=1).str.rstrip(",")
data = raw[["v1", "message"]].rename(columns={"v1": "label"})

# "&lt;" and "&gt;" are HTML codes for "<" and ">"
data["message"] = data["message"].apply(html.unescape)

before = len(data)
data = data.drop_duplicates().reset_index(drop=True)

print("========== DATA CLEANING ==========")
print("Messages before:", before)
print("Duplicates removed:", before - len(data))
print("Messages after:", len(data))
print(data["label"].value_counts().to_string())

# ==================== 2) TRAIN / VALIDATION / TEST SPLIT ====================
# Test (20%) is kept aside and used ONLY ONCE at the end.
# Validation (20% of train) is used to choose the smoothing settings.
# The split is done per class so every set keeps the same ham/spam ratio.
train = data.groupby("label").sample(frac=0.8, random_state=42)
test = data.drop(train.index)
sub_train = train.groupby("label").sample(frac=0.8, random_state=42)
validation = train.drop(sub_train.index)

print("\n========== TRAIN / VALIDATION / TEST SPLIT ==========")
print("Train:", len(sub_train), " Validation:", len(validation), " Test:", len(test))


# ==================== 3) ONE BIGRAM MODEL PER CLASS ====================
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


def evaluate(models, V, prior, df, k, lam):
    TP = TN = FP = FN = 0
    for message, actual in zip(df["message"], df["label"]):
        predicted = classify(message, models, V, prior, k, lam)[0]
        TP += actual == "spam" and predicted == "spam"
        TN += actual == "ham" and predicted == "ham"
        FP += actual == "ham" and predicted == "spam"
        FN += actual == "spam" and predicted == "ham"
    accuracy = (TP + TN) / len(df)
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
            "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


# ==================== 4) CHOOSE k AND lambda ON THE VALIDATION SET ====================
models, V, prior = train_models(sub_train)

print("\n========== TUNING ON VALIDATION SET ==========")
print("   k     lambda   F1       Recall   Precision")
best = None
for k in [1, 0.5, 0.1, 0.05, 0.01]:
    for lam in [1.0, 0.9, 0.7, 0.5]:
        r = evaluate(models, V, prior, validation, k, lam)
        print(f"  {k:<6}  {lam:<6}  {r['f1']:.4f}   {r['recall']:.4f}   {r['precision']:.4f}")
        if best is None or r["f1"] > best[2]:
            best = (k, lam, r["f1"])

best_k, best_lam, _ = best
print(f"\nBest on validation: k = {best_k}, lambda = {best_lam}")
print("(k = 1, lambda = 1 is the original Laplace-only bigram model)")

# ==================== 5) CHARACTER N-GRAM MODEL (Witten-Bell) ====================
# Instead of words, the model reads the message letter by letter.
# Why? SMS spam is full of tricks a word model can't handle well:
#   "FREE", "fr33", "w1n", "txt", phone numbers, "£", "!!!"
# A character model sees pieces like "fre", "£10", "0906", "txt " even inside
# words it has never seen before, so unknown words are no longer a big problem.
#
# Witten-Bell smoothing mixes every order automatically (5-gram -> 4-gram -> ... -> uniform):
#   P(c | h) = ( C(h, c) + T(h) * P(c | shorter h) ) / ( C(h) + T(h) )
#   T(h) = number of DIFFERENT characters seen after h.
# If h was followed by many different characters, we trust the shorter history more.
# No k or lambda to tune: only the order n.

class CharNgramModel:
    def __init__(self, n):
        self.n = n
        # counts[k][history] = Counter of next characters, for history length k = 0 .. n-1
        self.counts = [defaultdict(Counter) for _ in range(n)]

    @staticmethod
    def to_chars(message):
        return list(message.lower())

    def pad(self, chars):
        return ["<s>"] * (self.n - 1) + chars + ["</s>"]

    def fit(self, messages):
        alphabet = set()
        for message in messages:
            chars = self.to_chars(message)
            alphabet.update(chars)
            padded = self.pad(chars)
            for i in range(self.n - 1, len(padded)):
                for k in range(self.n):
                    self.counts[k][tuple(padded[i - k:i])][padded[i]] += 1
        # for each history: (total count C(h), number of different next characters T(h))
        self.totals = [{h: (sum(c.values()), len(c)) for h, c in level.items()} for level in self.counts]
        return alphabet

    def log_probability(self, message, alphabet_size):
        padded = self.pad(self.to_chars(message))
        total = 0.0
        for i in range(self.n - 1, len(padded)):
            char = padded[i]
            p = 1.0 / alphabet_size                 # start from a uniform guess
            for k in range(self.n):                 # then history length 0, 1, ..., n-1
                history = tuple(padded[i - k:i])
                if history not in self.totals[k]:
                    break                           # never seen this history: keep the shorter one
                C, T = self.totals[k][history]
                p = (self.counts[k][history][char] + T * p) / (C + T)
            total += math.log(p)
        return total


def train_char_models(df, n):
    models = {}
    alphabet = set()
    for label in ["ham", "spam"]:
        models[label] = CharNgramModel(n)
        alphabet |= models[label].fit(df.loc[df["label"] == label, "message"])
    A = len(alphabet) + 2   # + </s> and unknown characters
    prior = df["label"].value_counts(normalize=True)
    return models, A, prior


def classify_char(message, models, A, prior):
    ham_score = math.log(prior["ham"]) + models["ham"].log_probability(message, A)
    spam_score = math.log(prior["spam"]) + models["spam"].log_probability(message, A)
    return ("spam" if spam_score > ham_score else "ham"), ham_score, spam_score


def evaluate_with(classify_function, df):
    TP = TN = FP = FN = 0
    for message, actual in zip(df["message"], df["label"]):
        predicted = classify_function(message)
        TP += actual == "spam" and predicted == "spam"
        TN += actual == "ham" and predicted == "ham"
        FP += actual == "ham" and predicted == "spam"
        FN += actual == "spam" and predicted == "ham"
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
            "accuracy": (TP + TN) / len(df), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0}


print("\n========== CHARACTER N-GRAM: CHOOSE n ON VALIDATION SET ==========")
print("   n    F1       Recall   Precision")
best_n, best_f1 = None, -1
for n in [3, 4, 5, 6]:
    cm, A, cprior = train_char_models(sub_train, n)
    r = evaluate_with(lambda m: classify_char(m, cm, A, cprior)[0], validation)
    print(f"   {n}    {r['f1']:.4f}   {r['recall']:.4f}   {r['precision']:.4f}")
    if r["f1"] > best_f1:
        best_n, best_f1 = n, r["f1"]
print(f"\nBest on validation: n = {best_n}")


# ==================== 6) TF-IDF + LOGISTIC REGRESSION (word + character features) ====================
# The n-gram models above are GENERATIVE: they learn "how ham/spam text looks"
# and ask which class makes the message more likely.
# Logistic Regression is DISCRIMINATIVE: it learns directly which features
# separate spam from ham, and gives each feature a weight (+ = spam, - = ham).
#
# Features (TF-IDF = how often a piece appears in the message,
# down-weighted if it appears in almost every message):
#   - words and word bigrams, plus the symbols £ $ !
#   - character n-grams of length 1..5 (inside word boundaries)
# class_weight="balanced": spam is only ~13% of the data, so mistakes on spam
#   count more during training -> higher recall.
# C = 30 (weak regularization). These settings were chosen with 5-fold
#   cross-validation on the training data only.

def build_logistic_regression():
    word_features = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                    token_pattern=r"(?u)\b\w+\b|[£$!]")
    char_features = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True)
    return make_pipeline(make_union(word_features, char_features),
                         LogisticRegression(C=30, max_iter=3000, class_weight="balanced"))


# ==================== 7) FINAL EVALUATION ON THE TEST SET ====================
# Retrain everything on all training data (train + validation), then test once.
models, V, prior = train_models(train)
char_models, A, char_prior = train_char_models(train, best_n)


def show(title, r):
    print(f"\n========== {title} ==========")
    print("                 Predicted ham   Predicted spam")
    print(f"Actual ham       {r['TN']:>13}   {r['FP']:>14}")
    print(f"Actual spam      {r['FN']:>13}   {r['TP']:>14}")
    print(f"Accuracy : {r['accuracy']:.4f}")
    print(f"Precision: {r['precision']:.4f}  (of messages we called spam, how many were spam)")
    print(f"Recall   : {r['recall']:.4f}  (of real spam messages, how many we caught)")
    print(f"F1-score : {r['f1']:.4f}")


logistic = build_logistic_regression()
logistic.fit(train["message"], train["label"])


def classify_logistic(message):
    return logistic.predict([message])[0]


results = {
    "1) Word bigram, Laplace (k=1)": evaluate(models, V, prior, test, 1, 1.0),
    f"2) Word bigram, add-k + interpolation (k={best_k}, lambda={best_lam})": evaluate(models, V, prior, test, best_k, best_lam),
    f"3) Character {best_n}-gram, Witten-Bell": evaluate_with(lambda m: classify_char(m, char_models, A, char_prior)[0], test),
    "4) TF-IDF (word + char) + Logistic Regression": evaluate_with(classify_logistic, test),
}
for title, r in results.items():
    show("TEST - " + title, r)

print("\n========== SUMMARY (TEST SET) ==========")
print(f"{'Model':<62} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
for title, r in results.items():
    print(f"{title:<62} {r['accuracy']:.3f}  {r['precision']:.3f}  {r['recall']:.3f}  {r['f1']:.3f}")

# ==================== 8) WHAT IS STILL WRONG? (final model) ====================
print("\n========== REMAINING MISTAKES ON TEST SET (Logistic Regression) ==========")
for message, actual in zip(test["message"], test["label"]):
    predicted = classify_logistic(message)
    if predicted != actual:
        kind = "MISSED SPAM " if actual == "spam" else "FALSE ALARM "
        print(f"{kind}| {message[:100]}")

# ==================== 9) TRY NEW MESSAGES ====================
examples = [
    "Congratulations! You have won a free ticket. Call 09061701461 now to claim your prize",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT! Your mobile number has been selected to receive a 2000 pound reward. Text WIN to 85023",
    "I'll call you when I get home, ok?",
    "FR33 entry!! txt W1N to 80082 4 ur chance 2 win £500",
]

print("\n========== TRY NEW MESSAGES ==========")
print(f"{'Message':<60} {'Char LM':>8} {'LogReg':>8}")
for message in examples:
    char_label = classify_char(message, char_models, A, char_prior)[0]
    print(f"{message[:58]:<60} {char_label.upper():>8} {classify_logistic(message).upper():>8}")
