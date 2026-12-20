"""Regression checks with synthetic dialogues only."""

import unittest

from src.data import NONE
from src.ensemble import combine, select
from src.prices import extended


class Decisions(unittest.TestCase):
    def test_threshold_and_empty_candidates(self):
        self.assertEqual(select({}, -1), NONE)
        self.assertEqual(select({"500": -1}, -1), NONE)
        self.assertEqual(select({"800": 3, "900": 2}, 0), "800")

    def test_exact_text_votes(self):
        first = ("xlm", {"12,5к": 8}, 0, 1)
        second = ("span", {"12500": 10}, -1, 1)
        self.assertEqual(combine([first, second]), NONE)
        self.assertEqual(combine([first, first]), "12,5к")

    def test_offsets_after_repeated_prices(self):
        row = {
            "messages": [
                {"side": False, "text": "Было 20к, теперь 22к?"},
                {"side": True, "text": "22к?"},
                {"side": False, "text": "Да, 22к"},
            ]
        }
        self.assertEqual(
            [(s.message, s.text) for s in extended(row)],
            [(0, "20к"), (0, "22к"), (2, "22к")],
        )
