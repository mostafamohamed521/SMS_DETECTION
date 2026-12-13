import nltk
from collections import Counter
from nltk.util import bigrams
from nltk.tokenize import sent_tokenize, word_tokenize
if __package__:
    from .data import load_data
else:
    from data import load_data

def main():
    sms_data = load_data()
    unigram_count = Counter()
    bigram_count = Counter()
    vocabulary = set()
    dataset_sentences = []

    for message in sms_data["message"]:
        for sentence in sent_tokenize(message):
            words = word_tokenize(sentence.lower())

            if not words:
                continue

            dataset_sentences.append(sentence)
            vocabulary.update(words)

            words = ["<s>"] + words + ["</s>"]
            unigram_count.update(words[:-1])
            bigram_count.update(bigrams(words))

    vocabulary.add("</s>")
    V = len(vocabulary)

    print("\n========== N-GRAM LANGUAGE MODEL ==========")
    print("Messages:", len(sms_data))
    print("Sentences:", len(dataset_sentences))
    print("Vocabulary size (V):", V)

    example_words = word_tokenize(dataset_sentences[0].lower())
    print("\nExample from the dataset:", dataset_sentences[0])
    print("Bigrams:", list(bigrams(example_words)))

    print("\nMost Common Unigrams:")
    print(unigram_count.most_common(10))
    print("\nMost Common Bigrams:")
    print(bigram_count.most_common(10))

    selected_sentences = [
        ("ham", "Is that seriously how you spell his name?"),
        ("spam", "Valid 12 hours only."),
        ("ham", "Lol your always so convincing."),
    ]

    print("\n========== MARKOV ASSUMPTION ==========")
    print("P(S) = P(w1 | <s>) * P(w2 | w1) * ... * P(</s> | wn)")
    print("P(w_i | w_(i-1)) = (C(w_(i-1), w_i) + 1) / (C(w_(i-1)) + V)")

    for number, (label, sentence) in enumerate(selected_sentences, start=1):
        words = ["<s>"] + word_tokenize(sentence.lower()) + ["</s>"]
        sentence_probability = 1.0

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

            sentence_probability *= step_probability

            print(
                f"P({current_word} | {previous_word}) "
                f"= ({pair_count} + 1) / ({previous_count} + {V}) "
                f"= {numerator}/{denominator} "
                f"= {step_probability:.10f}"
            )

        print(f"\nFinal probability = {sentence_probability:.12e}")

if __name__ == "__main__":
    main()
