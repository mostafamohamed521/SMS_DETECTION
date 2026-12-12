import math
from collections import Counter, defaultdict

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
