import re
import string
import nltk

from data import load_data
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def main():
    sms_data = load_data()
    sms_data["sentences"] = sms_data["message"].apply(sent_tokenize)

    tokens = []
    for sentences in sms_data["sentences"]:
        words = []
        for sentence in sentences:
            words.extend(word_tokenize(sentence))
        tokens.append(words)

    sms_data["tokens"] = tokens

    stop_words = set(stopwords.words("english"))
    sms_data["filtered_tokens"] = sms_data["tokens"].apply(
        lambda words: [word for word in words if word.lower() not in stop_words]
    )

    cleaned_tokens = []
    for words in sms_data["filtered_tokens"]:
        cleaned_words = []
        for word in words:
            word = re.sub(r"[0-9]", "", word)
            word = word.translate(str.maketrans("", "", string.punctuation))
            if word:
                cleaned_words.append(word)
        cleaned_tokens.append(cleaned_words)

    sms_data["clean_tokens"] = cleaned_tokens

    stemmer = PorterStemmer()
    sms_data["stemmed_tokens"] = sms_data["clean_tokens"].apply(
        lambda words: [stemmer.stem(word) for word in words]
    )

    print("\n TEXT PREPROCESSING ")
    print("\nOriginal Message:")
    print(sms_data["message"].iloc[0])
    print("\nSentence Segmentation:")
    print(sms_data["sentences"].iloc[0])
    print("\nWord Tokenization:")
    print(sms_data["tokens"].iloc[0])
    print("\nStop Words Removal:")
    print(sms_data["filtered_tokens"].iloc[0])
    print("\nPunctuation and Numbers Removal:")
    print(sms_data["clean_tokens"].iloc[0])
    print("\nStemming:")
    print(sms_data["stemmed_tokens"].iloc[0])

if __name__ == "__main__":
    main()
