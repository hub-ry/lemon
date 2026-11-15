"""Listing slots come from title/category, never the search query."""

import unittest

from slots import classify_keyword, classify_slot, garment_kind


class SlotTest(unittest.TestCase):
    def test_plural_and_synonym_vocab(self):
        cases = {
            "Brooks brothers men's grey tailored jackets": "top",
            "Chaps men's black jumper": "top",
            "Ralph lauren men's navy sweatshirt": "top",
            "Barbour men's black gilet": "top",
            "Florsheim men's black oxfords": "shoes",
            "Florsheim men's preloved brown brogues": "shoes",
            "G.h. bass men's burgundy loafers": "shoes",
            "Harris tweed men's grey and brown tailored jackets": "top",
        }
        for title, slot in cases.items():
            self.assertEqual(classify_slot({"title": title}), slot, title)

    def test_polo_loafers_are_shoes_not_tops(self):
        title = "Polo ralph lauren men's vintage designer brown preppy retro loafers"
        self.assertEqual(classify_slot({"title": title}), "shoes")
        self.assertEqual(garment_kind({"title": title}), "loafer")

    def test_nike_blazer_low_is_shoes(self):
        title = "Off-White Nike blazer Low sneakers"
        self.assertEqual(classify_slot({"title": title}), "shoes")
        self.assertEqual(garment_kind({"title": title}), "sneaker")

    def test_query_does_not_classify_a_blazer_as_shoes(self):
        item = {
            "title": "Brooks brothers men's grey and brown tailored jackets",
            "query": "men's dark academia loafers",
        }
        self.assertEqual(classify_slot(item), "top")
        self.assertEqual(garment_kind(item), "blazer")

    def test_category_can_slot_when_title_is_thin(self):
        self.assertEqual(
            classify_slot({"title": "Men's grey", "category": "Blazers"}),
            "top",
        )

    def test_search_query_planner_still_routes_keywords(self):
        self.assertEqual(classify_keyword("dark academia loafers"), "shoes")
        self.assertEqual(classify_keyword("baggy cargo pants"), "bottom")
        self.assertEqual(classify_keyword("streetwear puffer jacket"), "top")


class KindTest(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(garment_kind("Pendleton flannel shirt"), "overshirt")
        self.assertEqual(garment_kind("Hanes men's white t-shirt"), "tee")
        self.assertEqual(garment_kind("Dockers men's brown trousers"), "trouser")
        self.assertEqual(garment_kind("Levi's 501 jeans"), "jean")
        self.assertEqual(garment_kind("New balance men's trainers"), "sneaker")
        # oxford shoes vs oxford shirt
        self.assertEqual(garment_kind("Florsheim men's black oxfords"), "oxford")
        self.assertEqual(garment_kind("Brooks brothers oxford button down"), "dress_shirt")

    def test_boho_shirt_is_not_a_dress_shirt(self):
        item = {
            "title": "Men's vintage brown retro boho indie shirt",
            "query": "men's dark academia button up shirt",
        }
        self.assertIsNone(garment_kind(item))


    def test_url_slug_can_classify_but_query_cannot(self):
        jacket = {
            "title": "The north face men's navy and blue jacket",
            "query": "puffer jacket",
        }
        self.assertIsNone(garment_kind(jacket))
        jacket["url"] = "https://www.depop.com/products/x-the-north-face-navy-puffer-9c2c/?q=ignored"
        self.assertEqual(garment_kind(jacket), "closed_outer")
        from slots import listing_slug
        self.assertNotIn("ignored", listing_slug(jacket))

    def test_sweater_vest_slug_wins_over_jumper_title(self):
        item = {
            "title": "Chaps men's black jumper",
            "url": "https://www.depop.com/products/fug8hebins-black-chaps-cotton-sweater-vest-b514/?q=jumper",
        }
        self.assertEqual(garment_kind(item), "vest")
        from slots import listing_slug
        self.assertNotIn("jumper?q", listing_slug(item))
        self.assertEqual(garment_kind({"title": "Merino turtleneck jumper"}), "knit")


    def test_jordan_puffer_jacket_is_a_top(self):
        item = {
            "title": "Jordan men's red and black jacket",
            "url": "https://www.depop.com/products/merrinsok-jordan-blackred-puffer-jacket-with-ef2e/",
        }
        self.assertEqual(classify_slot(item), "top")
        self.assertNotEqual(garment_kind(item), "sneaker")
        self.assertNotEqual(classify_slot({"title": "Air Jordan 1 mid sneakers"}), "top")
        self.assertEqual(classify_slot({"title": "Nike Blazer Low sneakers"}), "shoes")

if __name__ == "__main__":
    unittest.main()
