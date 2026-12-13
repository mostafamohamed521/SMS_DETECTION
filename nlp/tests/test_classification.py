import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so tests run from anywhere
from nlp.feature_extraction import bag_of_words, tf_idf
from nlp.preprocessing import normalize_text, prepare_data
from sklearn.model_selection import train_test_split

class SectionTests(unittest.TestCase):
    def test_bow(self):
        vect, train, test = bag_of_words(['free free prize', 'hello friend'], ['unseen free'])
        self.assertEqual(train[0, vect.vocabulary_['free']], 2)
        self.assertNotIn('unseen', vect.vocabulary_)
        self.assertEqual(test.shape[1], train.shape[1])
    def test_tfidf(self):
        vect, train, test = tf_idf(['free prize', 'hello friend'], ['unseen free'])
        self.assertNotIn('unseen', vect.vocabulary_)
        self.assertEqual(test.shape[1], train.shape[1])
        self.assertGreater(test.sum(), 0)
    def test_alpha_tuning(self):
        from nlp.classification import tune_alpha, ALPHAS
        from sklearn.feature_extraction.text import TfidfVectorizer
        x = ['free prize now', 'win cash prize', 'claim free cash', 'free entry win', 'prize call now',
             'see you soon', 'lunch at noon', 'call me later', 'how are you', 'meeting tomorrow']
        y = [1] * 5 + [0] * 5
        alpha, scores = tune_alpha(TfidfVectorizer(), x, y)
        self.assertIn(alpha, ALPHAS)
        self.assertEqual(len(scores), len(ALPHAS))
    def test_normalization(self):
        self.assertEqual(normalize_text('Running!'), 'run')
        self.assertEqual(normalize_text('details,So'), 'detail so')
        self.assertEqual(normalize_text("don't"), 'dont')
    def test_split(self):
        df = prepare_data()
        x_train,x_test,_,_ = train_test_split(df.message,df.label,test_size=.2,random_state=42,stratify=df.label)
        self.assertFalse(set(x_train) & set(x_test))
        self.assertEqual(set(df.label), {0,1})
