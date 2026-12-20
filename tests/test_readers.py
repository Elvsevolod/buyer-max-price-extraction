"""Synthetic checks of the Services-only adaptations in notebooks 41–46."""

import unittest
from unittest.mock import patch

from src.data import NONE
from src.ensemble import select
from src.gliner_reader import decode, dialogue
from src.services_readers import features, pick, pool, replace, single_cutoff


class ReadersTest(unittest.TestCase):
    def test_buyer_offsets_and_duplicates(self):
        text, buyers = dialogue(
            {
                "messages": [
                    {"side": True, "text": "За 15к."},
                    {"side": False, "text": "15к или 15к"},
                ]
            }
        )

        def item(start, p, length=3):
            return {
                "text": text[start : start + length],
                "start": start,
                "end": start + length,
                "confidence": p,
            }

        seller = item(text.index("15к"), 0.99)
        a, b = buyers[0]
        self.assertEqual(
            decode(text, buyers, [seller, item(a - 1, 0.8, 4), item(b - 1, 0.9, 2)]), {}
        )
        self.assertEqual(
            decode(text, buyers, [seller, item(a, 0.5), item(b - 3, 0.2)]), {"15к": 0.0}
        )

    def test_join_by_id_and_replace_one_side(self):
        data = [({"chat_id": k}, {"x": 2}, {"s": 1}) for k in ("b", "a")]
        new = {"a": {"3": 1}, "b": {"4": 1}}
        with patch("src.services_readers.scores", return_value=new):
            for number in (41, 42, 45):
                changed = replace(data, number, (0,), 42)
                self.assertEqual(changed[0][1:], ({"x": 2}, {"4": 1}))
            for number in (43, 44):
                changed = replace(data, number, (0,), 42)
                self.assertEqual(changed[1][1:], ({"3": 1}, {"s": 1}))
            with self.assertRaises(ValueError):
                replace(data, 46, (0,), 42)

    def test_inner_scores_use_only_assigned_rows(self):
        parts = [[({"chat_id": i}, {}, {})] for i in ("b", "a")]

        def predictions(number, train, seed):
            return {"a": {"4": train[0]}, "b": {"4": train[0]}}

        with patch("src.services_readers.scores", side_effect=predictions):
            mappings = pool(parts, [(0,), (1,)])
            self.assertEqual(mappings[42], {"a": {"4": 1}, "b": {"4": 0}})
            with self.assertRaises(AssertionError):
                pool(parts + parts, [(0,), (1,)] * 2)

    def test_missing_prices_and_selection_by_role(self):
        data = [
            ({"chat_id": i, "target": v, "vertical": "Services"}, {}, {})
            for i, v in enumerate(["4", NONE, "5"])
        ]
        good = {0: {"4": 1.0}, 1: {"7": 0.0}, 2: {}}
        flat = {0: {}, 1: {}, 2: {}}
        cut = single_cutoff(data, list(good.values()))
        self.assertEqual([select(d, cut) for d in good.values()], ["4", NONE, NONE])
        chosen, quality = pick(data, {41: flat, 42: good, 43: flat, 44: good, 45: flat})
        self.assertEqual(chosen, (44, 42))
        self.assertAlmostEqual(quality[44], 2 / 3)

    def test_extra_features_preserve_original_shortlist(self):
        row = {
            "messages": [{"text": "4к или 5к, а может 3к", "side": False}],
            "chat_id": "a",
        }
        extra = [{"a": {"4к": 0.0}}, {"a": {"5к": 1.0, "3к": 2.0}}]
        v = features([(row, {"4к": 2.0}, {"5к": 3.0})], extra)
        self.assertEqual(v.shape, (2, 6))
        self.assertEqual(v[0].tolist(), [1.0, 0.5, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(v[1, 5], 0.5)
        self.assertEqual(features([(row, {}, {})], extra).shape, (0, 6))
