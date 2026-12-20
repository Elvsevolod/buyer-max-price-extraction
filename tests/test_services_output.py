"""Contract checks for a Services-only submission, without any real chats."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from predict_roles import generate, replace_services
from src.data import save, validate


class ServicesOutput(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "chat_id": str(i).zfill(3),
                "vertical": v,
                "messages": [{"side": False, "text": "Есть 10к или 12,5к"}],
            }
            for i, v in enumerate(
                ["Goods", "Services", "Realty", "Transport", "Services"]
            )
        ]
        self.baseline = {r["chat_id"]: "10к" for r in reversed(self.rows)}

    def test_exact_inputs_and_length(self):
        self.assertEqual(
            replace_services(self.rows, self.baseline, ["12,5к", "NONE"]),
            ["10к", "12,5к", "10к", "10к", "NONE"],
        )
        for wrong in [[], ["10к"], ["10к"] * 3]:
            with self.assertRaises(ValueError):
                replace_services(self.rows, self.baseline, wrong)

    def test_separate_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, base, out = [
                Path(tmp) / name for name in ("source.csv", "base.csv", "out.csv")
            ]
            save(self.rows, ["10к"] * 5, base)
            snapshot = base.read_bytes()
            for forbidden in (base, src):
                with self.assertRaises(ValueError):
                    generate(src, base, forbidden, ())
            with (
                patch("predict_roles.read", return_value=self.rows),
                patch("predict_roles.predict_pair", return_value=["12,5к", "NONE"]),
            ):
                generate(src, base, out, ())
            self.assertEqual(base.read_bytes(), snapshot)
            self.assertEqual(
                validate(self.rows, out),
                {**self.baseline, "001": "12,5к", "004": "NONE"},
            )
