import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so tests run from anywhere
import numpy as np
from nlp.predict import SpamPredictor, decision_for
from nlp.policy import apply_policy, choose_thresholds


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = SpamPredictor()

    def test_boundaries(self):
        for score, expected in [(0, 'ham'), (.15, 'ham'), (.1501, 'suspicious'), (.5, 'suspicious'),
                                (.6499, 'suspicious'), (.65, 'spam'), (1, 'spam')]:
            self.assertEqual(decision_for(score), expected)

    def test_policy_counts(self):
        r = apply_policy(['ham', 'ham', 'spam', 'spam'], np.array([.1, .7, .5, .9]))
        self.assertEqual((r['ham_as_spam'], r['spam_as_ham'], r['spam_to_review']), (1, 0, 1))

    def test_choose_thresholds(self):
        labels = ['ham'] * 10 + ['spam'] * 10
        scores = np.array([.01] * 10 + [.99] * 10)
        self.assertEqual(choose_thresholds(labels, scores), (.35, .65))

    def test_bank_scam_is_flagged(self):
        # Reported scam message: not called safe; the policy marks it suspicious.
        result = self.predictor.predict('URGENT! Your bank account has been suspended. '
                                        'Verify your account details immediately to restore access.')
        self.assertEqual(result['decision'], 'suspicious')

    def test_normal(self):
        self.assertEqual(self.predictor.predict('Hey, are we still meeting for lunch tomorrow?')['decision'], 'ham')

    def test_obvious_spam(self):
        self.assertEqual(self.predictor.predict('Congratulations! Claim your free cash prize now!')['decision'], 'spam')


if __name__ == '__main__':
    unittest.main()
