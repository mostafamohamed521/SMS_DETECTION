import unittest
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
    def test_normalization(self):
        self.assertEqual(normalize_text('Running!'), 'run')
    def test_split(self):
        df = prepare_data()
        x_train,x_test,_,_ = train_test_split(df.message,df.label,test_size=.2,random_state=42,stratify=df.label)
        self.assertFalse(set(x_train) & set(x_test))
        self.assertEqual(set(df.label), {0,1})
