"""Load the website model (Bag of Words + Naive Bayes) without retraining."""
import argparse
import html
import json
from pathlib import Path
import joblib
if __package__:
    from .preprocessing import normalize_text
else:
    from preprocessing import normalize_text

MODEL = Path(__file__).resolve().parent / 'artifacts' / 'spam_model.joblib'


class SpamPredictor:
    def __init__(self, model_path=MODEL):
        # Load only trusted, locally generated model files.
        self.model = joblib.load(model_path)

    def predict(self, message):
        if not isinstance(message, str) or not message.strip():
            raise ValueError('A non-empty message is required')
        # Same preprocessing as training: decode HTML codes, then normalize_text.
        text = normalize_text(html.unescape(message))
        spam_probability = float(self.model.predict_proba([text])[0][list(self.model.classes_).index(1)])
        label = 'spam' if self.model.predict([text])[0] == 1 else 'ham'
        return {'label': label, 'spam_probability': spam_probability}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('message')
    print(json.dumps(SpamPredictor().predict(parser.parse_args().message), indent=2))
