"""Formula picker, stylist filters, and no unfiltered fallback."""

import unittest
from unittest.mock import patch

from outfit import build_styled_outfits, _listing_slot
from style_data import STYLE_DATA, formulas_for
from slots import classify_slot


PROFILE = {
    "top_sizes": ["L", "XL"],
    "pant_waist": 34,
    "pant_length": 34,
    "shoe_size": None,
}


def piece(title, slot, size=None, price="$10", url=None, **extra):
    default_size = {"top": "L", "layer": "L", "bottom": '34"', "shoes": "US 11"}
    item = {
        "title": title,
        "slot": slot,
        "size": size if size is not None else default_size[slot],
        "price": price,
        "url": url or f"https://www.depop.com/products/{title.replace(' ', '-')}/",
        "image_url": f"https://img/{title}",
        "brand": "Test",
    }
    item.update(extra)
    return item


class FormulaDataTest(unittest.TestCase):
    def test_streetwear_is_defined_with_formulas(self):
        self.assertIn("Streetwear", STYLE_DATA)
        self.assertGreaterEqual(len(STYLE_DATA["Streetwear"]["formulas"]), 3)
        ids = [f["id"] for f in formulas_for(["Dark Academia", "Streetwear"])]
        self.assertTrue(ids[0].startswith("combo-"))
        self.assertIn("basic-3", ids)
        self.assertIn("da-knit", ids)
        self.assertIn("sw-tee", ids)


class ListingSlotTest(unittest.TestCase):
    def test_blazer_found_in_a_loafers_search_is_still_a_top(self):
        item = piece(
            "Brooks brothers men's grey tailored jackets",
            "shoes",
            query="men's dark academia loafers",
        )
        self.assertEqual(_listing_slot(item), "top")
        self.assertEqual(classify_slot(item), "top")


class PickerTest(unittest.TestCase):
    def setUp(self):
        self.patcher = patch("sizing.load_profile", return_value=PROFILE)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_dark_academia_formula_pairs_a_blazer_with_a_dress_shirt(self):
        pool = {
            "top": [
                piece("Navy wool blazer", "top"),
                piece("White oxford button down shirt", "top", url="https://www.depop.com/products/shirt/"),
                piece("Plain white t-shirt", "top", url="https://www.depop.com/products/tee/"),
            ],
            "bottom": [piece("Pleated wool trousers", "bottom")],
            "shoes": [piece("Brown leather loafers", "shoes")],
        }
        seen = set()
        outfits = build_styled_outfits(pool, ["Dark Academia"], seen, 1)
        self.assertEqual(len(outfits), 1)
        pieces = outfits[0]["outfit"]
        self.assertEqual(outfits[0]["formula"], "da-blazer")
        self.assertIn("layer", pieces)
        self.assertIn("blazer", pieces["layer"]["title"].lower())
        self.assertIn("oxford", pieces["top"]["title"].lower())
        self.assertTrue(seen)

    def test_wrong_sizes_and_tee_plus_loafers_are_dropped_not_relaxed(self):
        pool = {
            "top": [
                piece("Cabela's khaki t-shirt", "top", size="XXL"),
                piece("Hollister brown shirt", "top", size="XS",
                      url="https://www.depop.com/products/xs-shirt/"),
            ],
            "bottom": [piece("Dockers brown trousers", "bottom")],
            "shoes": [piece("G.h. bass burgundy loafers", "shoes")],
        }
        outfits = build_styled_outfits(pool, ["Dark Academia"], set(), 5)
        self.assertEqual(outfits, [])

    def test_price_warning_does_not_drop_a_good_fit(self):
        pool = {
            "top": [piece("Navy merino jumper", "top", price="$20")],
            "bottom": [piece("Black trousers", "bottom", price="$40")],
            "shoes": [piece("Florsheim black boots", "shoes", price="$150")],
        }
        outfits = build_styled_outfits(pool, ["Dark Academia"], set(), 1)
        self.assertEqual(len(outfits), 1)
        self.assertTrue(outfits[0]["price_warning"])
        self.assertIn("high", outfits[0]["price_warning"])

    def test_features_are_stored_on_the_outfit(self):
        pool = {
            "top": [piece("Navy merino jumper", "top")],
            "bottom": [piece("Charcoal trousers", "bottom")],
            "shoes": [piece("Brown loafers", "shoes")],
        }
        outfits = build_styled_outfits(pool, ["Dark Academia"], set(), 1)
        self.assertEqual(len(outfits), 1)
        features = outfits[0]["features"]
        self.assertEqual(len(features["items"]), 3)
        self.assertIn("formality", features)

    def test_streetwear_tee_formula(self):
        pool = {
            "top": [piece("Graphic logo t-shirt", "top")],
            "bottom": [piece("Baggy cargo pants", "bottom")],
            "shoes": [piece("Nike dunk sneakers", "shoes")],
        }
        outfits = build_styled_outfits(pool, ["Streetwear"], set(), 1)
        self.assertEqual(len(outfits), 1)
        self.assertEqual(outfits[0]["formula"], "sw-tee")


    def test_kept_pieces_are_not_reused_across_outfits(self):
        pool = {
            "top": [
                piece("Navy merino jumper", "top", url="https://www.depop.com/products/jumper-a/"),
                piece("Grey merino jumper", "top", url="https://www.depop.com/products/jumper-b/"),
            ],
            "bottom": [
                piece("Charcoal trousers", "bottom", url="https://www.depop.com/products/pants-a/"),
                piece("Navy trousers", "bottom", url="https://www.depop.com/products/pants-b/"),
            ],
            "shoes": [
                piece("Brown loafers", "shoes", url="https://www.depop.com/products/loafers-a/"),
                piece("Black loafers", "shoes", url="https://www.depop.com/products/loafers-b/"),
            ],
        }
        outfits = build_styled_outfits(pool, ["Dark Academia"], set(), 2)
        self.assertEqual(len(outfits), 2)
        urls = [item["url"] for outfit in outfits for item in outfit["outfit"].values()]
        self.assertEqual(len(urls), len(set(urls)))

    def test_a_failing_first_formula_does_not_block_later_ones(self):
        # Many blazers/shirts that fail can_layer or filters should not
        # burn the attempt budget before da-knit can fill.
        tops = [piece(f"Navy wool blazer {i}", "top",
                      url=f"https://www.depop.com/products/blazer-{i}/")
                for i in range(8)]
        shirts = [piece("Men's vintage brown retro boho indie shirt", "top",
                        url=f"https://www.depop.com/products/boho-{i}/")
                  for i in range(8)]
        pool = {
            "top": tops + shirts + [piece("Navy merino jumper", "top",
                                          url="https://www.depop.com/products/jumper-ok/")],
            "bottom": [piece("Charcoal trousers", "bottom")],
            "shoes": [piece("Brown loafers", "shoes")],
        }
        outfits = build_styled_outfits(pool, ["Dark Academia"], set(), 1)
        self.assertEqual(len(outfits), 1)
        self.assertEqual(outfits[0]["formula"], "da-knit")
        self.assertIn("jumper", outfits[0]["outfit"]["top"]["title"].lower())


class IngestTest(unittest.TestCase):
    def test_generated_outfits_land_in_the_gallery(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import gallery

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dest_dir = Path(tmp.name)
        outfit = {
            "formula": "da-knit",
            "price_warning": "",
            "features": {"formula": "da-knit"},
            "outfit": {
                "top": piece("Navy merino jumper", "top"),
                "bottom": piece("Charcoal trousers", "bottom"),
                "shoes": piece("Brown loafers", "shoes"),
            },
        }
        with patch.object(gallery, "GALLERY_DIR", dest_dir), \
             patch.object(gallery, "write_composed", return_value=True) as writer:
            paths = gallery.ingest_generated_outfits([outfit], ["Dark Academia"])
        self.assertEqual(len(paths), 1)
        self.assertTrue(str(paths[0].name).startswith("gen_"))
        writer.assert_called_once()
        extra = writer.call_args.kwargs.get("extra") or writer.call_args[1].get("extra")
        self.assertTrue(extra["generated"])
        self.assertEqual(extra["formula"], "da-knit")


if __name__ == "__main__":
    unittest.main()
