"""Load the trained classifier without retraining, ready for backend integration."""
import argparse
import html
import json
from pathlib import Path
import joblib

MODEL = Path(__file__).resolve().parent / 'artifacts' / 'spam_model.joblib'


def decision_for(score, ham_max=.15, spam_min=.65):
    """Three-state policy; cut-offs chosen on the validation set (see policy.py)."""
    if score >= spam_min:
        return 'spam'
    if score <= ham_max:
        return 'ham'
    return 'suspicious'


class SpamPredictor:
    def __init__(self, model_path=MODEL):
        # Load only trusted, locally generated model files.
        self.model = joblib.load(model_path)

    def predict(self, message):
        if not isinstance(message, str) or not message.strip():
            raise ValueError('A non-empty message is required')
        text = html.unescape(message)
        label = self.model.predict([text])[0]
        probs = self.model.predict_proba([text])[0]
        score = float(probs[list(self.model.classes_).index('spam')])
        return {'label': str(label), 'spam_probability': score, 'decision': decision_for(score)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('message')
    print(json.dumps(SpamPredictor().predict(parser.parse_args().message), indent=2))
