import unittest

from src.data import NONE
from src.services_mining import VARIANTS, boosted, hard_negatives


class Mining(unittest.TestCase):
    def setUp(self):
        self.false = {"chat_id": "a", "vertical": "Services", "target": NONE}
        self.true = {"chat_id": "b", "vertical": "Services", "target": "5к"}
        self.choices = [(2, 2, "5к")]
        self.hard = {"a": "5к"}

    def test_only_false_positives_from_services(self):
        high = {"5к": 6}
        inner = [
            (self.false, high, high),
            (self.true, high, high),
            (dict(self.false, chat_id="c", vertical="Goods"), high, high),
            (dict(self.false, chat_id="d"), high, {}),
        ]
        self.assertEqual(hard_negatives(inner), self.hard)

    def test_only_windows_with_the_exact_fragment(self):
        for row in [self.true, self.false]:
            for v in VARIANTS:
                self.assertFalse(boosted(row, [(3, 3, "5")], v, self.hard))
                self.assertFalse(
                    boosted(dict(row, vertical="Goods"), self.choices, v, self.hard)
                )
        self.assertFalse(boosted(self.false, self.choices, "hard", {}))

    def test_disjoint_effects(self):
        for v in VARIANTS:
            self.assertEqual(
                boosted(self.true, self.choices, v, self.hard), v != "hard"
            )
            self.assertEqual(
                boosted(self.false, self.choices, v, self.hard), v != "positive"
            )
