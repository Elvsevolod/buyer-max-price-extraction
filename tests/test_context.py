"""Check the real window logic with one synthetic token per character."""

import unittest

from src.neural import encode


class Characters:
    cls_token_id = 1
    sep_token_id = 2
    mask_token = "!"

    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(map(ord, text)),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


class Context(unittest.TestCase):
    def test_exact_limit_and_overlap(self):
        def windows(n, limit):
            prefix = "Services Покупатель: "
            row = {
                "vertical": "Services",
                "messages": [{"side": False, "text": "а" * (n - len(prefix) - 3)}],
            }
            return list(encode(row, Characters(), "span", limit))

        for limit in (192, 384):
            self.assertEqual(len(windows(limit, limit)), 1)
            first, second = windows(limit + 1, limit)
            self.assertEqual(len(first[0]), limit)
            self.assertEqual(second[2][0][0], (limit - 2) // 2)
            self.assertEqual(second[2][-1][1], limit - 1)

    def test_markers_preserve_prices(self):
        row = {
            "vertical": "Services",
            "messages": [
                {"side": False, "text": "За 15к " + ("а" * 210) + " или 20к?"},
                {"side": True, "text": "Только 30к"},
            ],
        }
        short = list(encode(row, Characters(), "marked"))
        long = list(encode(row, Characters(), "marked", 384))
        self.assertEqual(short, list(encode(row, Characters(), "marked", 192)))
        self.assertGreater(len(short), len(long))
        for windows in (short, long):
            self.assertEqual({s for w in windows for _, _, s in w[1]}, {"15к", "20к"})

    def test_centered_alignment_and_repeated_prices(self):
        row = {
            "vertical": "Services",
            "messages": [
                {"side": False, "text": "а" * 210 + " 15к или 15к " + "б" * 210},
                {"side": True, "text": "30к"},
            ],
        }

        def centered(**kwargs):
            return list(encode(row, Characters(), "centered", **kwargs))

        train = centered()
        test = centered(scoring=True)
        self.assertEqual(len(train), 2)
        self.assertEqual([len(w[1]) for w in train], [2, 2])
        self.assertEqual([w[0] for w in test], [w[0] for w in train])
        for ids, choices, *_ in test:
            self.assertEqual(len(ids), 192)
            self.assertEqual(choices, [(96, 96, "15к")])
        row["target"] = "15к"
        self.assertEqual(test, centered(scoring=True))

    def test_centered_at_edges_and_other_categories(self):
        text = "За 1к или 2к " + "а" * 400 + " за 3к?"
        row = {"vertical": "Services", "messages": [{"side": False, "text": text}]}

        def windows(mode):
            return list(encode(row, Characters(), mode, scoring=True))

        self.assertEqual(
            [[s for l, r, s in w[1]] for w in windows("centered")],
            [["1к", "2к"], ["3к"]],
        )
        row["vertical"] = "Goods"
        self.assertEqual(windows("centered"), windows("marked"))
        row["vertical"] = "Services"
        row["messages"][0]["text"] = "Цена договорная"
        self.assertEqual(windows("centered"), [])
