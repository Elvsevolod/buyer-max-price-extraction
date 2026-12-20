"""Synthetic regressions for the three Services experiments."""

import unittest

from src.services_edges import alternatives, edges_only, prefix_only
from src.services_numbers import amount, number_features
from src.services_windows import aggregate


class ServicesPrices(unittest.TestCase):
    def test_numeric_unit_and_precision(self):
        for phrase in ("12 500 ₽", "12\u00a0500 рублей", "12,5к", "12.50 тыс."):
            self.assertEqual(amount(phrase), (1250000, True))
        self.assertNotEqual(amount("12500"), amount("12,5к"))
        self.assertEqual(amount("1,1 млн"), (110000000, True))
        for bad in ("12-15", "03:45", "1.500", "200$", "пять"):
            self.assertIsNone(amount(bad))

    def test_order_and_range(self):
        row = {
            "messages": [
                {"side": False, "text": "От 15 до 17"},
                {"side": True, "text": "20?"},
            ]
        }
        feats = number_features(row, ["15", "17", "20", "5"])
        self.assertEqual(feats["17"][3:], [True, False, True, 1])
        self.assertEqual(feats["20"], [0] * 7)
        self.assertEqual(feats["5"], [0] * 7)
        self.assertEqual(feats["15"][4], True)

    def test_windows(self):
        one = [(1001, [("5к", 1005, 4)])]
        for mode in ("control", "average", "global"):
            self.assertEqual(aggregate([], mode), {})
            self.assertEqual(aggregate(one, mode), {"5к": 4})
            self.assertEqual(aggregate(one * 2, mode), {"5к": 4})
        pair = [(2, [("5к", 3, 1)]), (5, [("7к", 5.5, 0.5)])]
        self.assertEqual(aggregate(pair, "control"), aggregate(pair, "average"))
        self.assertGreater(
            aggregate(pair, "global")["7к"], aggregate(pair, "global")["5к"]
        )

    def test_same_mention_only(self):
        row = {
            "messages": [
                {"side": True, "text": "тысяч 50"},
                {"side": False, "text": "50 и 500"},
            ]
        }
        self.assertEqual(alternatives(row, {"50": 4}, {"тысяч 50": 3, "500": 2}), {})
        row["messages"][1]["text"] = "тысяч 50"
        sample = (row, {"50": 4}, {"50": 1, "тысяч 50": 3})
        self.assertEqual(prefix_only([sample]), ["тысяч 50"])
        self.assertEqual(edges_only([sample]), ["тысяч 50"])
        self.assertEqual(prefix_only([(row, {}, sample[2])]), ["NONE"])

    def test_protect_suffix(self):
        row = {"messages": [{"side": False, "text": "9500₽"}]}
        candidate = (row, {"9500₽": 5}, {"9500": 3, "9500₽": 1})
        self.assertEqual(edges_only([candidate]), ["9500"])
        self.assertEqual(prefix_only([candidate]), ["9500₽"])
