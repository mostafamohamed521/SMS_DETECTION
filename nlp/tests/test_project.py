import math
import unittest
from collections import Counter
from unittest.mock import patch
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so tests run from anywhere
from nlp.data import load_data, split_data
from nlp.evaluation import evaluate_with
from nlp.models.character_ngram import train_char_models, classify_char
from nlp.models.logistic import build_logistic_regression
from nlp.models.word_bigram import log_probability
from nlp.predict import SpamPredictor, MODEL


class ProjectTests(unittest.TestCase):
    def test_dataset(self):
        data = load_data()
        self.assertEqual(len(data), 5169)
        self.assertEqual(data.label.value_counts().to_dict(), {'ham': 4516, 'spam': 653})
        self.assertFalse(data.duplicated().any())

    def test_split(self):
        data = load_data()
        sub, val, train, test = split_data(data)
        self.assertEqual((len(sub), len(val), len(train), len(test)), (3308, 827, 4135, 1034))
        self.assertFalse(set(train.index) & set(test.index))
        self.assertFalse(set(sub.index) & set(val.index))
        self.assertEqual(set(sub.index) | set(val.index), set(train.index))
        self.assertEqual(set(train.index) | set(test.index), set(data.index))
        self.assertFalse(set(train.message) & set(test.message))
        self.assertEqual(list(test.index), list(split_data(data)[3].index))

    def test_metrics(self):
        df = pd.DataFrame({'message': ['a','b','c','d'], 'label': ['ham','spam','ham','spam']})
        r = evaluate_with(lambda m: 'spam' if m in 'bc' else 'ham', df)
        self.assertEqual([r[k] for k in ['TP','TN','FP','FN']], [1,1,1,1])
        self.assertEqual(r['f1'], .5)

    def test_character(self):
        df = pd.DataFrame({'message': ['hello friend','hello friend','win cash','win cash'], 'label': ['ham','ham','spam','spam']})
        models, A, prior = train_char_models(df, 3)
        self.assertEqual(classify_char('win cash', models, A, prior)[0], 'spam')
        self.assertEqual(classify_char('hello friend', models, A, prior)[0], 'ham')

    def test_word_formula(self):
        model = (Counter({'<s>': 1, 'hi': 1}), Counter({('<s>','hi'): 1, ('hi','</s>'): 1}), Counter({'hi':1,'</s>':1}), 2)
        # Check the formula separately from the unavailable NLTK tokenizer data.
        with patch('nlp.models.word_bigram.tokenize', return_value=[['<s>','hi','</s>']]):
            self.assertAlmostEqual(log_probability('hi', model, 3, 1, 1), 2 * math.log(.5))

    def test_logistic(self):
        model = build_logistic_regression().fit(['hello friend','see you','win cash','free prize'], ['ham','ham','spam','spam'])
        self.assertEqual(model.predict(['win cash'])[0], 'spam')

    @unittest.skipUnless(MODEL.exists(), 'Train the model first')
    def test_saved_model(self):
        predictor = SpamPredictor()
        result = predictor.predict('Hey, are we still meeting for lunch tomorrow?')
        self.assertEqual(result['label'], 'ham')
        self.assertTrue(0 <= result['spam_probability'] <= 1)
        self.assertEqual(predictor.predict('Congratulations! Claim your free cash prize now!')['label'], 'spam')
        with self.assertRaises(ValueError):
            predictor.predict('  ')


if __name__ == '__main__':
    unittest.main()
