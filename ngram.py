import nltk
from collections import Counter
from nltk.util import bigrams, trigrams
from nltk.tokenize import sent_tokenize, word_tokenize
from data import sms_data

nltk.download("punkt_tab", quiet=True)

unigram_count = Counter()
bigram_count = Counter()
vocabulary = set()
dataset_sentences = []

for label, message in zip(sms_data["label"], sms_data["message"]):
    for sentence in sent_tokenize(message):
        words = word_tokenize(sentence.lower())

        if not words:
            continue

        dataset_sentences.append((label, sentence))
        vocabulary.update(words)

        words = ["<s>"] + words + ["</s>"]
        unigram_count.update(words[:-1])
        bigram_count.update(nltk.bigrams(words))

vocabulary.add("</s>")
V = len(vocabulary)

print("\n========== N-GRAM LANGUAGE MODEL ==========")
print("Messages:", len(sms_data))
print("Sentences:", len(dataset_sentences))
print("Vocabulary size (V):", V)

example_words = word_tokenize(dataset_sentences[0][1].lower())
print("\nExample from the dataset:", dataset_sentences[0][1])
print("Bigrams:", list(bigrams(example_words)))
print("Trigrams:", list(trigrams(example_words)))

print("\nMost Common Unigrams:")
print(unigram_count.most_common(10))
print("\nMost Common Bigrams:")
print(bigram_count.most_common(10))

selected_texts = [
    "Is that seriously how you spell his name?",
    "Valid 12 hours only.",
    "Lol your always so convincing."
]

selected_sentences = []

for target in selected_texts:
    matches = [
        (label, sentence)
        for label, sentence in dataset_sentences
        if sentence.strip() == target
    ]

    if not matches:
        raise ValueError("Sentence was not found in the dataset: " + target)

    selected_sentences.append(matches[0])

print("\n========== MARKOV ASSUMPTION ==========")
print("P(S) = P(w1 | <s>) * P(w2 | w1) * ... * P(</s> | wn)")
print("P(w_i | w_(i-1)) = (C(w_(i-1), w_i) + 1) / (C(w_(i-1)) + V)")

for number, (label, sentence) in enumerate(selected_sentences, start=1):
    words = ["<s>"] + word_tokenize(sentence.lower()) + ["</s>"]
    sentence_probability = 1.0
    factors = []

    print("\n" + "=" * 80)
    print("Sentence", number, "-", label.upper())
    print("Text:", sentence)
    print("Tokens:", words)
    print("\nCalculation steps:")

    for i in range(1, len(words)):
        previous_word = words[i - 1]
        current_word = words[i]

        pair_count = bigram_count[(previous_word, current_word)]
        previous_count = unigram_count[previous_word]

        numerator = pair_count + 1
        denominator = previous_count + V
        step_probability = numerator / denominator

        factors.append(step_probability)
        sentence_probability *= step_probability

        print(
            f"P({current_word} | {previous_word}) "
            f"= ({pair_count} + 1) / ({previous_count} + {V}) "
            f"= {numerator}/{denominator} "
            f"= {step_probability:.10f}"
        )

    print("\nMultiply all conditional probabilities:")
    print("P(S) = " + " * ".join(f"{value:.8g}" for value in factors))
    print(f"Final probability = {sentence_probability:.12e}")
