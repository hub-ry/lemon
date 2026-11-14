"""Size filter against Ryan's L/XL tops and 34/34 pants."""

import unittest

from sizing import (
    outfit_size_penalty,
    pants_fit,
    parse_shoe_size,
    parse_waist_length,
    shoe_fit,
    size_penalty,
    top_fit,
)

PROFILE = {
    "top_sizes": ["L", "XL"],
    "pant_waist": 34,
    "pant_length": 34,
    "shoe_size": None,
}
PROFILE_SHOE = dict(PROFILE, shoe_size=11.0)


class ParseTest(unittest.TestCase):
    def test_waist_length(self):
        self.assertEqual(parse_waist_length('34"'), (34, None))
        self.assertEqual(parse_waist_length("34x32"), (34, 32))
        self.assertEqual(parse_waist_length("W34 L34"), (34, 34))
        self.assertEqual(parse_waist_length("36"), (36, None))

    def test_shoe(self):
        self.assertEqual(parse_shoe_size("US 11.5"), 11.5)
        self.assertEqual(parse_shoe_size("11"), 11.0)
        self.assertIsNone(parse_shoe_size("L"))


class FitTest(unittest.TestCase):
    def test_tops(self):
        self.assertEqual(top_fit("L", PROFILE), "ok")
        self.assertEqual(top_fit("XL", PROFILE), "ok")
        self.assertEqual(top_fit("M", PROFILE), "soft")
        self.assertEqual(top_fit("XXL", PROFILE), "soft")
        self.assertEqual(top_fit("S", PROFILE), "drop")
        self.assertEqual(top_fit("XS", PROFILE), "drop")
        self.assertEqual(top_fit("10 years", PROFILE), "drop")
        self.assertEqual(top_fit("", PROFILE), "unknown")
        self.assertEqual(top_fit("Other", PROFILE), "unknown")

    def test_pants_accept_33_to_35(self):
        self.assertEqual(pants_fit('34"', PROFILE), "ok")
        self.assertEqual(pants_fit('33"', PROFILE), "ok")
        self.assertEqual(pants_fit('35"', PROFILE), "ok")
        self.assertEqual(pants_fit("34x32", PROFILE), "ok")
        self.assertEqual(pants_fit("34x36", PROFILE), "ok")  # 34+ length
        self.assertEqual(pants_fit('32"', PROFILE), "soft")
        self.assertEqual(pants_fit('36"', PROFILE), "soft")
        self.assertEqual(pants_fit('31"', PROFILE), "drop")
        self.assertEqual(pants_fit('40"', PROFILE), "drop")
        self.assertEqual(pants_fit("34x30", PROFILE), "drop")
        self.assertEqual(pants_fit("", PROFILE), "unknown")

    def test_shoes_unfiltered_until_set(self):
        self.assertEqual(shoe_fit("US 7", PROFILE), "ok")
        self.assertEqual(shoe_fit("US 11", PROFILE_SHOE), "ok")
        self.assertEqual(shoe_fit("US 11.5", PROFILE_SHOE), "ok")
        self.assertEqual(shoe_fit("US 10", PROFILE_SHOE), "soft")
        self.assertEqual(shoe_fit("US 7", PROFILE_SHOE), "drop")
        self.assertEqual(shoe_fit("", PROFILE_SHOE), "unknown")

    def test_unknown_is_kept_with_penalty(self):
        item = {"title": "Shirt", "size": ""}
        self.assertEqual(size_penalty(item, "top", PROFILE), 1)
        self.assertIsNone(size_penalty({"title": "Shirt", "size": "S"}, "top", PROFILE))

    def test_outfit_drops_if_any_piece_is_a_miss(self):
        pieces = {
            "top": {"size": "L"},
            "bottom": {"size": '34"'},
            "shoes": {"size": "US 11"},
        }
        self.assertEqual(outfit_size_penalty(pieces, PROFILE), 0)
        pieces["bottom"] = {"size": '42"'}
        self.assertIsNone(outfit_size_penalty(pieces, PROFILE))


if __name__ == "__main__":
    unittest.main()
