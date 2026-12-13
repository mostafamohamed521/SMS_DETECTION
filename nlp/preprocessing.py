import re
import string
import nltk

if __package__:
    from .data import load_data
else:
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



def normalize_text(message):
    """Section 8: lowercase, remove punctuation, tokenize, Porter stemming."""
    # Apostrophes are dropped so "don't" stays one word ("dont"); every other
    # punctuation mark becomes a space so "details,So" does not become "detailsso".
    message = re.sub(r"['\u2019]", '', message.lower())
    message = re.sub(r'[^\w\s]', ' ', message)
    words = word_tokenize(message, preserve_line=True)
    stemmer = PorterStemmer()
    return ' '.join(stemmer.stem(word) for word in words)


def prepare_data():
    df = load_data()
    df['label'] = df.label.map({'ham': 0, 'spam': 1})
    df['message'] = df['message'].apply(normalize_text)
    df = df[df['message'].str.strip().ne('')].copy()
    # Remove collisions after normalization before splitting the dataset.
    conflicts = df.groupby('message')['label'].transform('nunique') > 1
    return df[~conflicts].drop_duplicates(subset='message').reset_index(drop=True)


if __name__ == "__main__":
    main()
