"""The five stylist filters drop only clear misses."""

import unittest

from principles import (
    drop_reasons,
    formality_of,
    passes,
    price_warning,
    total_amount,
)


def item(title, slot="top", **extra):
    return {"title": title, "slot": slot, **extra}


class PrinciplesTest(unittest.TestCase):
    def test_two_bold_patterns_drop(self):
        pieces = {
            "top": item("Vintage plaid flannel shirt"),
            "bottom": item("Checkered pants", "bottom"),
            "shoes": item("Black sneakers", "shoes"),
        }
        self.assertIn("patterns", drop_reasons(pieces))
        self.assertIn("pattern_scale", drop_reasons(pieces))

    def test_navy_and_brown_is_not_a_temperature_clash(self):
        pieces = {
            "top": item("Navy merino jumper"),
            "bottom": item("Brown trousers", "bottom"),
            "shoes": item("Burgundy loafers", "shoes"),
        }
        self.assertEqual(drop_reasons(pieces), [])
        self.assertTrue(passes(pieces))

    def test_red_vs_teal_is_a_temperature_clash(self):
        pieces = {
            "top": item("Bright red graphic tee"),
            "bottom": item("Teal cargo pants", "bottom"),
            "shoes": item("White sneakers", "shoes"),
        }
        self.assertIn("temperature", drop_reasons(pieces))

    def test_tee_plus_loafers_is_a_formality_miss(self):
        pieces = {
            "top": item("Cabela's khaki t-shirt"),
            "bottom": item("Dockers brown trousers", "bottom"),
            "shoes": item("G.h. bass loafers", "shoes"),
        }
        self.assertGreaterEqual(formality_of(pieces["shoes"]) - formality_of(pieces["top"]), 3)
        self.assertIn("formality", drop_reasons(pieces))

    def test_blazer_over_tee_with_sneakers_is_allowed(self):
        pieces = {
            "layer": item("Navy wool blazer", "layer"),
            "top": item("Plain white t-shirt"),
            "bottom": item("Black trousers", "bottom"),
            "shoes": item("New balance trainers", "shoes"),
        }
        self.assertNotIn("formality", drop_reasons(pieces))

    def test_blazer_over_boho_shirt_is_a_formality_miss(self):
        pieces = {
            "layer": item("Daniel hechter tailored jackets", "layer"),
            "top": item("Men's vintage brown retro boho indie shirt"),
            "bottom": item("Brooks brothers navy trousers", "bottom"),
            "shoes": item("Chaps brown loafers", "shoes"),
        }
        self.assertIn("formality", drop_reasons(pieces))

    def test_skinny_silhouette_drops(self):
        pieces = {
            "top": item("Black hoodie"),
            "bottom": item("Skinny black jeans", "bottom"),
            "shoes": item("Black sneakers", "shoes"),
        }
        self.assertIn("silhouette", drop_reasons(pieces))

    def test_price_is_a_warning_not_a_filter(self):
        pieces = {
            "top": item("Jos. a. bank jumper", price="$20"),
            "bottom": item("Banana republic trousers", "bottom", price="$55"),
            "shoes": item("Florsheim black boots", "shoes", price="$150"),
        }
        self.assertTrue(passes(pieces))
        self.assertGreaterEqual(total_amount(pieces), 150)
        self.assertIn("high", price_warning(pieces))


if __name__ == "__main__":
    unittest.main()
