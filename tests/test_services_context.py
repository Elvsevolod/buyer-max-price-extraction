"""Synthetic checks for notebooks 27–29. No dialogue data or weights required."""

import unittest

from src.data import NONE
from src.services_context import candidates, marked_context, options, swap
from src.services_rank import vote
from src.services_review import dialogues, verify


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "messages": [
                {"side": False, "text": "Размер 500"},
                {"side": True, "text": "За 60 или 70?"},
                {"side": False, "text": "50 или 55"},
            ]
        }
        self.strong = (self.row, {"50": 4, "55": 0}, {"50": 3, "55": -1})
        self.weak = (self.row, {"50": -0.5}, {"50": -1.5})

    def test_mark_only_buyer_and_separate_number(self):
        text = marked_context(self.row, "50")
        self.assertEqual(text.count("[ 50 ]"), 1)
        self.assertIn("Продавец За 60", text)
        self.assertNotIn("Размер", text)
        self.assertNotIn("Продавец", marked_context(self.row, "50", False))

    def test_same_string_several_mentions(self):
        r = {
            "messages": [
                {"side": False, "text": s}
                for s in ["50 вчера", "50 сейчас", "50 всего"]
            ]
        }
        text = marked_context(r, "50", False)
        self.assertEqual(text.count("[ 50 ]"), 2)
        self.assertNotIn("сейчас", text)

    def test_candidates_deduplicate_exclude_seller_preserve_baseline(self):
        self.assertEqual(
            candidates(self.row, {"60": 5, "50": 4}, {"70": 7, "50": 2}, "55"),
            ["55", "50"],
        )
        self.assertEqual(candidates(*self.weak, NONE), [])

    def test_swap_only_changes_price_above_cut(self):
        data = [self.strong, self.weak]
        links = list(options(data))
        self.assertEqual(swap(data, links, [0.1, 0.4]), ["50", NONE])
        self.assertEqual(swap(data, links, [0.6, 0.8]), ["55", NONE])
        with self.assertRaises(ValueError):
            swap(data, links, [0.7])

    def test_verifier_operations_and_boundaries(self):
        data = [self.strong, self.weak]
        self.assertEqual(vote(data), ["50", NONE])
        results = verify(data, [0.2, 0.8])
        self.assertEqual(results["Отказы"], [NONE, NONE])
        self.assertEqual(results["Возвраты"], ["50", "50"])
        self.assertEqual(results["Оба"], [NONE, "50"])
        self.assertEqual(verify(data, [0.25, 0.75])["Оба"], vote(data))

    def test_no_recovery_from_seller_and_no_gold_in_features(self):
        data = [(self.row, {"60": -0.5}, {"60": -1.5})]
        self.assertEqual(verify(data, [1.0])["Оба"], [NONE])
        relabeled = [({**self.row, "target": "secret"}, *self.strong[1:])]
        self.assertEqual(dialogues([self.strong]), dialogues(relabeled))
        self.assertEqual(list(options([self.strong])), list(options(relabeled)))
