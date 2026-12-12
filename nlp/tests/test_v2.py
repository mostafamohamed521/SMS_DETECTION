import unittest
from predict import SpamPredictor, decision_for

class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = SpamPredictor()
    def test_boundaries(self):
        for score, expected in [(0,'ham'),(.15,'ham'),(.1501,'suspicious'),(.5,'suspicious'),(.6499,'suspicious'),(.65,'spam'),(1,'spam')]:
            self.assertEqual(decision_for(score),expected)
    def test_known_regression(self):
        result=self.predictor.predict('URGENT! Your bank account has been suspended. Verify your account details immediately to restore access.')
        self.assertEqual(result['decision'],'spam')
    def test_normal(self):
        self.assertEqual(self.predictor.predict('Hey, are we still meeting for lunch tomorrow?')['decision'],'ham')
    def test_uncertainty(self):
        import json
        from pathlib import Path
        cases=json.loads((Path(__file__).resolve().parents[1]/'dataset/challenge_examples.json').read_text())
        self.assertTrue(any(self.predictor.predict(m)['decision']=='suspicious' for _,m in cases))
