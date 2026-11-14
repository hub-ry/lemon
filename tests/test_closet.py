"""Unit tests for the link-to-closet pipeline and closet storage."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile
from closet import (
    _format_price,
    _normalise_pieces,
    _parse_json_object,
    _rank_results,
    _short_title,
    _slot_from_attributes,
    _wrong_gender,
    _take_unique,
    _with_gender,
    build_closet,
    closet_from_image,
    closet_from_listing,
    complement_pieces,
    parse_depop_url,
    pieces_from_image,
)


def item(url: str, title: str = "item") -> dict:
    return {
        "url": url,
        "title": title,
        "price": "$10.00",
        "image_url": "https://media-photos.depop.com/x/P0.jpg",
    }


SEED = {
    "url": "https://www.depop.com/products/seed/",
    "title": "Seed jeans",
    "image_url": "https://media-photos.depop.com/seed/P0.jpg",
    "slot": "bottom",
    "category": "Jeans",
    "colour": "blue",
    "gender": "male",
    "brand": "Levi's",
    "price": "$15.00",
    "seller": "seller",
    "description": "Seed jeans",
}


class UrlTests(unittest.TestCase):
    def test_depop_product_urls(self):
        self.assertEqual(
            parse_depop_url("https://www.depop.com/products/blue-jeans-abc/"),
            "blue-jeans-abc",
        )
        self.assertEqual(
            parse_depop_url("https://depop.com/products/blue-jeans-abc"),
            "blue-jeans-abc",
        )
        self.assertEqual(
            parse_depop_url(
                "https://www.depop.com/products/blue-jeans-abc/?utm=1"
            ),
            "blue-jeans-abc",
        )

    def test_rejects_other_links(self):
        self.assertIsNone(parse_depop_url("https://www.depop.com/seller/"))
        self.assertIsNone(parse_depop_url("https://example.com/products/x/"))
        self.assertIsNone(parse_depop_url("not a url"))


class SlotTests(unittest.TestCase):
    def test_depop_groups_and_types(self):
        cases = [
            ({"group": "bottoms", "product_type": "jeans"}, "bottom"),
            ({"group": "tops", "product_type": "tshirts"}, "top"),
            ({"group": "coats-jackets", "product_type": "jackets"}, "outerwear"),
            ({"group": "footwear", "product_type": "ballet-shoes"}, "shoes"),
            ({"group": "dresses", "product_type": "dresses"}, "dress"),
            ({"group": "accessories", "product_type": "bag"}, "bag"),
            ({"group": "accessories", "product_type": "hat"}, "accessory"),
        ]
        for attributes, expected in cases:
            self.assertEqual(_slot_from_attributes(attributes), expected)


class FormattingTests(unittest.TestCase):
    def test_price(self):
        self.assertEqual(_format_price("15.00", "USD"), "$15.00")
        self.assertEqual(_format_price("9.5", "GBP"), "£9.50")
        self.assertEqual(_format_price(None, "USD"), "")
        self.assertEqual(_format_price("oops", "USD"), "")

    def test_short_title(self):
        self.assertEqual(_short_title("  a\n b  "), "a b")
        long = "word " * 30
        result = _short_title(long, limit=20)
        self.assertLessEqual(len(result), 23)
        self.assertTrue(result.endswith("..."))


class VisionPayloadTests(unittest.TestCase):
    def test_parse_json_from_prose_and_fences(self):
        raw = 'Here you go:\n```json\n{"pieces": []}\n```'
        self.assertEqual(_parse_json_object(raw), {"pieces": []})
        self.assertIsNone(_parse_json_object("no json here"))

    def test_normalise_filters_and_dedupes(self):
        payload = {
            "pieces": [
                {"slot": "top", "name": "Tee", "query": "white tee"},
                {"slot": "tops", "name": "Tee again", "query": "white tee"},
                {"slot": "spaceship", "name": "Nope", "query": "nope"},
                {"slot": "shoes", "name": "", "query": ""},
                {"slot": "bottom", "name": "Jeans", "query": "blue jeans"},
            ]
        }
        pieces = _normalise_pieces(payload)
        self.assertEqual(
            pieces,
            [
                {"slot": "top", "name": "Tee", "query": "white tee"},
                {"slot": "bottom", "name": "Jeans", "query": "blue jeans"},
            ],
        )

    def test_pieces_limit(self):
        payload = {
            "pieces": [
                {"slot": "top", "name": f"Tee {i}", "query": f"tee {i}"}
                for i in range(10)
            ]
        }
        self.assertEqual(len(_normalise_pieces(payload)), 6)


class AssemblyTests(unittest.TestCase):
    def test_gender_scoping(self):
        piece = {"slot": "top", "name": "Tee", "query": "white tee"}
        self.assertEqual(
            _with_gender(piece, "male")["query"], "men's white tee"
        )
        self.assertEqual(
            _with_gender(piece, "female")["query"], "women's white tee"
        )
        self.assertEqual(_with_gender(piece, "")["query"], "white tee")

    def test_rank_results_prefers_matching_descriptors(self):
        results = [
            item("https://x/1", "Siena men's tan and brown jacket"),
            item("https://x/2", "Navy nylon bomber jacket"),
            item("https://x/3", "Black leather jacket"),
        ]
        ranked = _rank_results(results, "navy nylon zip bomber jacket")
        self.assertEqual(ranked[0]["url"], "https://x/2")

    def test_rank_results_weights_colors(self):
        results = [
            item("https://x/1", "Cotton on men's green t-shirt"),
            item("https://x/2", "Gildan men's white t-shirt"),
        ]
        ranked = _rank_results(results, "white cotton oversized tee")
        self.assertEqual(ranked[0]["url"], "https://x/2")

    def test_wrong_gender_filter(self):
        self.assertTrue(_wrong_gender("Women's white tee", "male"))
        self.assertTrue(_wrong_gender("Woman's white tee", "male"))
        self.assertTrue(_wrong_gender("Girls' navy jacket", "male"))
        self.assertTrue(_wrong_gender("Boys' navy jacket", "female"))
        self.assertFalse(_wrong_gender("Men's white tee", "male"))
        self.assertFalse(_wrong_gender("Women's tee", ""))
        self.assertTrue(_wrong_gender("Men's jeans", "female"))

    def test_take_unique_skips_used_and_stops(self):
        used = {"https://x/1"}
        picked = _take_unique(
            [item("https://x/1"), item("https://x/2"), item("https://x/3")],
            used,
            limit=1,
        )
        self.assertEqual([p["url"] for p in picked], ["https://x/2"])
        self.assertEqual(used, {"https://x/1", "https://x/2"})

    def test_complements_use_distinct_slots_and_fill_gaps(self):
        payload = {
            "pieces": [
                {"slot": "top", "name": "Tee", "query": "white tee"},
                {"slot": "top", "name": "Other tee", "query": "black tee"},
                {"slot": "shoes", "name": "Sneakers", "query": "white sneakers"},
            ]
        }
        with patch("closet._vision_json", return_value=payload), \
                patch("closet.image_data_url", return_value="data:image/jpeg;base64,x"):
            pieces = complement_pieces(SEED)
        self.assertEqual(
            [piece["slot"] for piece in pieces],
            ["top", "shoes", "outerwear"],
        )

    def test_no_vision_key_is_a_clear_error(self):
        with patch("closet.get_vision_client", return_value=(None, None)):
            with self.assertRaises(ValueError):
                pieces_from_image("https://example.com/photo.jpg")

    def test_image_closet_assembly(self):
        analysed = {
            "title": "Test look",
            "pieces": [
                {"slot": "top", "name": "Tee", "query": "red tee"},
                {"slot": "bottom", "name": "Jeans", "query": "blue jeans"},
            ],
        }
        results = {
            "red tee": [item("https://x/1"), item("https://x/2")],
            "blue jeans": [item("https://x/3")],
        }
        with patch("closet.pieces_from_image", return_value=analysed), \
                patch("closet._search_piece",
                      side_effect=lambda p, limit, gender="": results[p["query"]]):
            closet = closet_from_image(
                "https://example.com/photo.jpg",
                "https://example.com/photo.jpg",
            )
        self.assertEqual(
            [section["slot"] for section in closet["sections"]],
            ["top", "bottom"],
        )
        self.assertEqual(closet["title"], "Test look")
        self.assertEqual(closet["item_count"], 3)

    def test_build_routes_depop_listing(self):
        with patch("closet.fetch_depop_listing", return_value=SEED), \
                patch("closet.closet_from_listing", return_value={"ok": True}):
            self.assertEqual(
                build_closet("https://www.depop.com/products/seed/"),
                {"ok": True},
            )

    def test_build_rejects_depop_non_product(self):
        with self.assertRaises(ValueError):
            build_closet("https://www.depop.com/some-seller/")

    def test_build_routes_image_page(self):
        with patch("closet.resolve_image_url",
                   return_value="https://img/x.jpg"), \
                patch("closet.closet_from_image",
                      return_value={"ok": True}) as build:
            self.assertEqual(
                build_closet("https://example.com/photo"), {"ok": True}
            )
            build.assert_called_once_with(
                "https://example.com/photo", "https://img/x.jpg"
            )

    def test_closet_assembly_dedupes_and_sorts(self):
        pieces = [
            {"slot": "shoes", "name": "Sneakers", "query": "white sneakers"},
            {"slot": "top", "name": "Tee", "query": "white tee"},
            {"slot": "outerwear", "name": "Jacket", "query": "black jacket"},
        ]
        results = {
            "white sneakers": [item("https://x/shoes"), item(SEED["url"])],
            "white tee": [item("https://x/top"), item("https://x/shoes")],
            "black jacket": [item("https://x/jacket")],
        }
        similar = [
            item("https://x/similar1"),
            item("https://x/top"),
            item("https://x/similar2"),
        ]
        with patch("closet.complement_pieces", return_value=pieces), \
                patch("closet._search_piece", side_effect=lambda p, limit, gender="": results[p["query"]]), \
                patch("closet.similar_items", return_value=similar):
            closet = closet_from_listing(SEED)

        self.assertEqual(
            [section["slot"] for section in closet["sections"]],
            ["outerwear", "top", "shoes", "similar"],
        )
        all_urls = [
            entry["url"]
            for section in closet["sections"]
            for entry in section["items"]
        ]
        self.assertEqual(len(all_urls), len(set(all_urls)))
        self.assertNotIn(SEED["url"], all_urls)
        self.assertEqual(closet["item_count"], 1 + len(all_urls))


class ClosetStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.original_path = profile.DB_PATH
        profile.DB_PATH = Path(self.tmp.name) / "profile.db"

    def tearDown(self):
        profile.DB_PATH = self.original_path
        self.tmp.cleanup()

    def test_save_load_and_upsert(self):
        closet = {
            "source_url": "https://www.depop.com/products/a/",
            "source_type": "depop",
            "title": "One",
            "image_url": "https://img/1.jpg",
            "item_count": 3,
            "sections": [],
        }
        profile.save_closet(closet)
        loaded = profile.load_closets()
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["closet"]["title"], "One")
        self.assertEqual(loaded[0]["closet"]["item_count"], 3)

        closet["title"] = "Updated"
        profile.save_closet(closet)
        loaded = profile.load_closets()
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["title"], "Updated")

    def test_delete(self):
        closet = {
            "source_url": "https://example.com/photo.jpg",
            "source_type": "image",
            "title": "Photo",
            "image_url": "https://example.com/photo.jpg",
            "item_count": 0,
            "sections": [],
        }
        profile.save_closet(closet)
        closet_id = profile.load_closets()[0]["id"]
        profile.delete_closet(closet_id)
        self.assertEqual(profile.load_closets(), [])


if __name__ == "__main__":
    unittest.main()
