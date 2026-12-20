"""Synthetic cases for the two diagnostics in notebooks 37 and 38."""

import unittest

import torch

from src.data import NONE
from src.services_selective import (
    Ranking,
    best_threshold,
    changes,
    conflict,
    counts,
    decide,
    rank_lists,
    top_k,
)


class SelectiveTest(unittest.TestCase):
    def test_equal_coverage_and_competing_prices(self):
        options = [[NONE, "4к", "3к"], [NONE, "5к"], [NONE]]
        logits = torch.tensor([[0, 0.1, 0.09], [0, -0.1, -1e4], [0, -1e4, -1e4]])
        scores = rank_lists(options, logits)
        self.assertEqual(decide(scores), ["4к", NONE, NONE])
        self.assertEqual(top_k(scores, 1, "share"), [NONE, "5к", NONE])
        self.assertEqual(top_k(scores, 0), [NONE] * 3)
        self.assertEqual(decide(scores, "share", -1), ["4к", "5к", NONE])
        with self.assertRaises(ValueError):
            top_k(scores, 3)

    def test_ties_keep_none_then_original_order(self):
        ranked = rank_lists([[NONE, "5", "6"], [NONE, "8", "9"]], torch.zeros(2, 3))
        self.assertEqual(decide(ranked), [NONE, NONE])
        self.assertEqual(top_k(ranked, 1), ["5", NONE])
        self.assertEqual(top_k(ranked, 1, "share"), ["5", NONE])

    def test_cutoff_keeps_tied_scores_and_counts_unavailable_gold(self):
        data = [({"target": t}, {}, {}) for t in ("a", NONE, "c", NONE, "z")]
        scores = [
            Ranking((p,), p, m, q)
            for p, m, q in [("a", 2, 0.8), ("b", 1, 0.6), ("c", 1, 0.6), ("d", -1, 0.2)]
        ] + [Ranking((), NONE, -float("inf"), 0)]
        for key in ("margin", "share"):
            result = decide(scores, key, best_threshold(data, scores, key))
            self.assertEqual(result, ["a", "b", "c", NONE, NONE])
            self.assertEqual(counts(data, result), (3, 3, 2))
            self.assertEqual(changes(data, [NONE] * 5, result), (3, 0, 0, 2, 0, 0, 1))

    def test_equal_f1_prefers_fewer_changes_from_control(self):
        # 2/(1+2) == 4/(4+2). The first answer alone matches the control.
        data = [({"target": t}, {}, {}) for t in ("a", NONE, NONE, "d")]
        scores = [
            Ranking((p,), p, m, q)
            for p, m, q in [
                ("a", 1, 0.6),
                ("b", 0, 0.5),
                ("c", -1, 0.3),
                ("d", -2, 0.1),
            ]
        ]
        cut = best_threshold(data, scores, "share")
        self.assertEqual(decide(scores, "share", cut), decide(scores))

    def test_training_filter_has_strict_thresholds(self):
        case = ({"target": NONE}, {"1к": 3}, {"1к": 2})
        self.assertTrue(conflict(case))
        self.assertFalse(conflict((case[0], {"1к": 2}, case[2])))
        self.assertFalse(conflict((case[0], case[1], {"1к": 1})))
        self.assertFalse(conflict(({"target": "1к"}, *case[1:])))
