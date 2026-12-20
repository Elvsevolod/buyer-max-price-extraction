"""Small synthetic checks for Services ranking. No cache or weights required."""

import unittest

import torch

from src.data import NONE
from src.services_domain import masked_examples
from src.services_joint import Joint, batch
from src.services_listwise import choices, decode, design, pack, targets


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "messages": [
                {"side": False, "text": "Плачу 20к или 19к"},
                {"side": True, "text": "21к?"},
            ],
            "target": "20к",
        }
        self.case = (self.row, {"20к": 3, "19к": 1}, {"20к": 5, "19к": 2})

    def test_candidates_and_target(self):
        for full in (False, True):
            values = choices(self.row, {"20к": 4, "21к": 3}, {"20к": 6, "19к": 1}, full)
            self.assertEqual(values, ["20к", "19к"])
        data = [
            self.case,
            ({**self.row, "target": "недоступно"}, {}, {}),
            ({**self.row, "target": NONE}, {}, {}),
        ]
        lists, links, x = design(data)
        self.assertEqual(targets(data, lists).tolist(), [1, -100, 0])
        self.assertEqual(x.shape, (2, 21))
        self.assertEqual(links, [(0, 1), (0, 2)])

    def test_padding_and_swaps(self):
        data = [self.case, (self.row, {}, {})]
        lists, links, _ = design(data)
        z = pack(lists, links, torch.tensor([-1.0, -2.0]))
        out = decode(data, lists, z)
        self.assertEqual(out["Свободный"], [NONE, NONE])
        self.assertEqual(out["Только замены"], ["20к", NONE])
        self.assertTrue(torch.all(z[1, 1:] < 0))
        self.assertEqual(
            decode(data, lists, pack(lists, links, torch.tensor([1.0, 2.0])))[
                "Только замены"
            ],
            ["19к", NONE],
        )

    def test_features_do_not_read_target(self):
        changed = ({k: v for k, v in self.row.items() if k != "target"}, *self.case[1:])
        self.assertTrue(torch.equal(design([self.case])[2], design([changed])[2]))
        _, x, mask, _ = batch([self.case, (self.row, {}, {})])
        model = Joint(21)
        scores, flags = model(x, mask)
        self.assertEqual(scores[1].argmax().item(), 0)
        self.assertTrue(torch.isfinite(flags).all())
        flags.sum().backward()
        self.assertIsNotNone(model.shared[0].weight.grad)

    def test_masking_excludes_special_positions(self):
        class Tokenizer:
            cls_token_id = 1
            sep_token_id = 2
            mask_token_id = 3

            def __call__(self, texts, **kwargs):
                return {"input_ids": [list(range(10, 110)) for _ in texts]}

        tokens, labels = masked_examples([self.case], Tokenizer(), 42)[0]
        self.assertEqual((len(tokens), tokens[0], tokens[-1]), (96, 1, 2))
        self.assertEqual(tokens.count(3), 6)
        self.assertEqual([x == 3 for x in tokens], [y != -100 for y in labels])
