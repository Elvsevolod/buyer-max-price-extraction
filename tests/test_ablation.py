"""Synthetic controls for soft weights and price-only reranking."""

import unittest

import torch

from src.data import NONE
from src.services_ablation import swap_only
from src.services_listwise import fit_linear, predict_linear
from src.services_selective import decide, rank


def example(target, score):
    row = {
        "target": target,
        "messages": [{"side": False, "text": "Можно за 500 или 600?"}],
    }
    return row, {"500": score, "600": 1.0}, {"500": score}


class AblationTest(unittest.TestCase):
    def test_swap_preserves_abstentions_and_number_of_answers(self):
        base = [NONE, "500", "600", NONE]
        self.assertEqual(
            swap_only(base, ["600", NONE, "500", NONE]),
            [NONE, "500", "500", NONE],
        )
        with self.assertRaises(ValueError):
            swap_only(base, [NONE])

    def test_rank_with_vectors_matches_original_decoder(self):
        data = [example("500", 4), example(NONE, -2)]
        x = torch.tensor([[2.0], [-1.0], [1.0], [-3.0]])
        params = fit_linear(data, vectors=x)
        expected = predict_linear(data, params, vectors=x)["Свободный"]
        self.assertEqual(decide(rank(data, params, vectors=x)), expected)

    def test_only_training_loss_uses_weights(self):
        data = [example("500", 4), example(NONE, 3), example("absent", -2)]
        ordinary = fit_linear(data)
        full = fit_linear(data, sample_weights=torch.ones(3))
        half = fit_linear(data, sample_weights=torch.tensor([1.0, 0.5, 1.0]))
        zero = fit_linear(data, sample_weights=torch.tensor([1.0, 0.0, 1.0]))
        ignored = fit_linear(data, sample_weights=torch.tensor([1.0, 0.5, 0.0]))
        for i in range(4):
            self.assertTrue(torch.equal(ordinary[i], full[i]))
            self.assertTrue(torch.equal(half[i], ignored[i]))
        for i in (0, 1):
            self.assertTrue(torch.equal(zero[i], full[i]))
            self.assertTrue(torch.equal(half[i], full[i]))
        self.assertFalse(torch.equal(zero[2], half[2]))
        self.assertFalse(torch.equal(half[2], full[2]))
        with self.assertRaises(ValueError):
            fit_linear(data, sample_weights=torch.ones(3, 1))
