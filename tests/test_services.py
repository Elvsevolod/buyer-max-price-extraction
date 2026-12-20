import unittest

from src.data import NONE
from src.services_rank import DEFAULT, calibrate, interval, matrix, shortlist, vote


class Services(unittest.TestCase):
    def setUp(self):
        self.row = {
            "vertical": "Services",
            "messages": [
                {"side": False, "text": "Бюджет 5к или 6к?"},
                {"side": True, "text": "За 8к"},
            ],
            "target": "6к",
        }
        self.sample = (self.row, {"5к": 0, "6к": 4}, {"6к": 3, "8к": 1})

    def test_exact_buyer_options(self):
        self.assertEqual(shortlist(*self.sample), ["6к", "5к"])
        self.assertEqual(shortlist(self.row, {}, {}), [])
        self.assertEqual(vote([self.sample]), ["6к"])

    def test_features_do_not_use_label(self):
        _, x, s = self.sample
        for context in (True, False):
            links, values = matrix([self.sample], context)
            new_links, new_values = matrix(
                [({**self.row, "target": NONE}, x, s)], context
            )
            self.assertEqual(links, new_links)
            self.assertEqual(values.tolist(), new_values.tolist())

    def test_tied_calibration_and_identical_predictions(self):
        data = [self.sample] * 5
        self.assertEqual(calibrate(data, [DEFAULT, (0, -1, 0.5, 0.4)]), DEFAULT)
        self.assertEqual(interval(data, vote(data), vote(data)).tolist(), [0, 0])
