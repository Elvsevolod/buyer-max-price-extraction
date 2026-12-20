import tempfile
import unittest
from pathlib import Path

from src.data import NONE, save, score, validate
from src.prices import extended


def row(text, target=NONE, vertical="Goods"):
    return {
        "chat_id": "007",
        "vertical": vertical,
        "target": target,
        "messages": [
            {"side": True, "text": "Цена 70000"},
            {"side": False, "text": text},
        ],
    }


class Contract(unittest.TestCase):
    def test_stepik(self):
        rows = [row("", x) for x in ("13 тысяч", NONE, "8.5к", "шесть сотен", NONE)]
        prices = ["13 тысяч", "1 лям", "8к", NONE, NONE]
        for vertical, n in [("Transport", 1), ("Realty", 3), ("Services", 3)]:
            rows.extend([row("", "100", vertical) for _ in range(n)])
            prices.extend(["100"] + [NONE] * (n - 1))
        metrics = score(rows, prices)
        self.assertAlmostEqual(metrics["Goods"], 1 / 3)
        self.assertAlmostEqual(metrics["macro"], 7 / 12)

    def test_exact_match(self):
        self.assertEqual(score([row("", "12,5к")], ["12500"])["Goods"], 0)
        self.assertEqual(
            score([row("", "12,5к"), row("")], ["12,5к", NONE])["Goods"], 1
        )

    def test_fragments(self):
        for price in [
            "12,5к",
            "13 тысяч",
            "15\u00a0000\u00a0₽",
            "шесть сотен",
            "45000",
            "1.2 млн",
        ]:
            sample = row(f"За {price} заберу?")
            parts = extended(sample)
            self.assertIn(price, [s.text for s in parts])
            for s in parts:
                self.assertEqual(s.message, 1)
                self.assertEqual(sample["messages"][1]["text"][s.start : s.end], s.text)
        self.assertFalse(extended(row("Дорого")))

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "answer.csv"
            rows = [row("За 12,5к заберу")]
            save(rows, ["12,5к"], path)
            self.assertIn('007,"12,5к"', path.read_text())
            self.assertEqual(validate(rows, path), {"007": "12,5к"})
            for body in [
                "",
                "007,",
                "007,NONE\n007,NONE",
                "7,NONE",
                "007,70000",
                "007,NONE\n008,NONE",
            ]:
                path.write_text("chat_id,target_price\n" + body)
                with self.assertRaises(ValueError):
                    validate(rows, path)
            path.write_text("id,price\n007,NONE")
            with self.assertRaises(ValueError):
                validate(rows, path)
