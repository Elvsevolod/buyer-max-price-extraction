import unittest

from src.data import NONE
from src.neural import role_signs
from src.seed_votes import majority, mean_votes


class RoleSeeds(unittest.TestCase):
    def test_window_inside_message_and_leading_space(self):
        # The first token starts in a seller reply. The buyer mask owns a space.
        w = (
            None,
            None,
            [(30, 33), (34, 40), (40, 47), (47, 49)],
            [(14, 33, True), (41, 49, False)],
            None,
        )
        self.assertEqual(role_signs(w, 8), [0, -1, 0, 1, 1, 0, 0, 0])

    def test_padding_outside_messages(self):
        w = (None, None, [(0, 1), (2, 3), (4, 5)], [(2, 3, False)], None)
        self.assertEqual(role_signs(w, 5), [0, 0, 1, 0, 0])

    def test_voting(self):
        def run(price):
            return [({"chat_id": "007"}, {price: 5}, {price: 6})]

        a, b, c = map(run, ["5к", "5000", "5 к"])
        for decide in [mean_votes, majority]:
            self.assertEqual(decide([a, b, c]), [NONE])
            self.assertEqual(decide([a, b, a]), ["5к"])
            self.assertEqual(decide([a, a, a]), ["5к"])

    def test_order(self):
        for decide in [mean_votes, majority]:
            with self.assertRaises(ValueError):
                decide([[({"chat_id": "a"}, {}, {})], [({"chat_id": "b"}, {}, {})]])
