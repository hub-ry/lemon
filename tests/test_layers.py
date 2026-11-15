"""Which tops can be layered: classification and pairing rules."""

import unittest

from layers import assign_layers, can_layer, classify, is_plain_tee, is_vest, needs_undershirt


def top(title, url=None, **extra):
    return {"title": title, "url": url or f"u/{title}", **extra}


class ClassifyTest(unittest.TestCase):
    def test_kinds_from_titles(self):
        cases = {
            "Ralph lauren men's grey tailored jacket": "blazer",
            "Hugo boss navy wool blazer": "blazer",
            "Vintage camel wool overcoat": "long_coat",
            "Burberry trench coat": "long_coat",
            "Pendleton flannel shirt": "overshirt",
            "Brooks brothers oxford button down": "dress_shirt",
            "Charles tyrwhitt men's white shirt": "dress_shirt",
            "Hanes men's white t-shirt": "tee",
            "The north face nuptse puffer jacket": "closed_outer",
            "Carhartt hoodie": "closed_outer",
            "Levi's denim jacket": "open_jacket",
            "Merino turtleneck sweater": "knit",
            "Navy merino cardigan": "cardigan",
        }
        for title, kind in cases.items():
            self.assertEqual(classify(top(title)), kind, title)

    def test_query_is_ignored_and_generic_titles_stay_unclassified(self):
        puffer = top("The north face men's black jacket",
                     query="men's streetwear puffer jacket")
        # No "puffer" in the title, so the search query must not classify it.
        self.assertIsNone(classify(puffer))
        coat = top("Men's preloved black coat", query="men's long wool overcoat")
        self.assertIsNone(classify(coat))
        self.assertIsNone(classify(top("Men's black jacket")))
        self.assertIsNone(classify(top("Men's multi colour shirt")))
        self.assertIsNone(classify(top("Off-White Nike blazer Low sneakers")))
        # A boho shirt found by a "button up" search is not a dress shirt.
        boho = top("Men's vintage brown retro boho indie shirt",
                   query="men's dark academia button up shirt")
        self.assertIsNone(classify(boho))

    def test_category_counts_and_vision_does_not(self):
        self.assertEqual(classify(top("Men's grey", category="Blazers")), "blazer")
        self.assertIsNone(
            classify(top("Men's navy jacket", vision_reason="classic peacoat wool overcoat")),
        )

    def test_plain_tee(self):
        self.assertTrue(is_plain_tee(top("Hanes men's white t-shirt")))
        self.assertFalse(is_plain_tee(top("Vintage band tour t-shirt black")))


    def test_vest_from_url_slug_even_when_title_says_jumper(self):
        chaps = top(
            "Chaps men's black jumper",
            url="https://www.depop.com/products/fug8hebins-black-chaps-cotton-sweater-vest-b514/",
        )
        self.assertEqual(classify(chaps), "vest")
        self.assertTrue(is_vest(chaps))
        self.assertTrue(needs_undershirt(chaps))

    def test_beachwear_tank_is_exempt(self):
        tank = top("Men's white beach tank top")
        self.assertFalse(needs_undershirt(tank))


class PairingTest(unittest.TestCase):
    def test_real_pairs(self):
        self.assertTrue(can_layer(top("Wool blazer"), top("White oxford shirt")))
        self.assertTrue(can_layer(top("Camel overcoat"), top("Grey wool blazer")))
        self.assertTrue(can_layer(top("Flannel shirt"), top("Plain white t-shirt")))

    def test_nonsense_pairs(self):
        puffer = top("North face nuptse puffer")
        self.assertFalse(can_layer(puffer, top("Plain black t-shirt")))
        self.assertFalse(can_layer(top("Wool blazer"), top("Plain black t-shirt")))
        self.assertFalse(can_layer(top("Flannel shirt"), top("Graphic band t-shirt")))
        self.assertFalse(can_layer(top("Grey hoodie"), top("White oxford shirt")))
        # A generic jacket now needs an undershirt and may sit over a plain tee.
        self.assertTrue(can_layer(top("Men's black jacket"), top("White t-shirt")))
        self.assertTrue(needs_undershirt(top("American eagle men's tan and brown jacket")))
        self.assertTrue(can_layer(top("Wool sweater vest"), top("White oxford button down")))
        self.assertTrue(can_layer(top("Wool sweater vest"), top("Plain black t-shirt")))

    def test_assign_layers(self):
        tee = top("Plain white t-shirt")
        outfits = [
            {"outfit": {"top": top("Black puffer jacket"), "bottom": top("jeans")}},
            {"outfit": {"top": tee, "bottom": top("cargos")}},
            {"outfit": {"top": top("Navy wool blazer"), "shoes": top("loafers")}},
        ]
        pool = [top("Graphic tee"), top("Red flannel shirt"),
                top("White oxford button down"), top("Taken flannel", url="u/x")]
        used = {"u/x"}
        assign_layers(outfits, pool, used)
        self.assertNotIn("layer", outfits[0]["outfit"])          # puffer
        self.assertEqual(outfits[1]["outfit"]["layer"]["title"], "Red flannel shirt")
        self.assertIs(outfits[1]["outfit"]["top"], tee)
        self.assertEqual(outfits[2]["outfit"]["top"]["title"], "White oxford button down")
        self.assertEqual(outfits[2]["outfit"]["layer"]["title"], "Navy wool blazer")
        self.assertEqual(list(outfits[2]["outfit"]), ["top", "layer", "shoes"])
        self.assertIn("u/Red flannel shirt", used)



    def test_titled_tee_is_not_a_vest(self):
        tee = {"title": "Hanes men's white t-shirt", "image_url": "", "_look": {"sleeveless": 1.0}}
        shirt = {"title": "Nordstrom men's white shirt", "image_url": "", "_look": {"sleeveless": 1.0}}
        self.assertFalse(is_vest(tee))
        self.assertFalse(is_vest(shirt))

if __name__ == "__main__":
    unittest.main()
