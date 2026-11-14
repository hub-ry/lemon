import json
import re
import unittest

from PIL import Image

import gallery
from cutout import CUTOUT_VERSION, quality_problems
from gallery_viewer import fit_data, viewer_html


def piece(w, h):
    return Image.new("RGBA", (w, h), (200, 30, 30, 255)), True


class FitDataTest(unittest.TestCase):
    def test_pieces_carry_rects_and_transparent_images(self):
        meta = {"name": "x", "items": [{"slot": "top", "title": "Tee", "price": "$10"},
                                       {"slot": "bottom", "title": "Jeans"},
                                       {"slot": "shoes", "title": "Boots"}]}
        fit = fit_data(meta, {"top": piece(300, 300), "bottom": piece(200, 500),
                              "shoes": piece(300, 150)}, ["shoes"])
        self.assertEqual({p["slot"] for p in fit["pieces"]}, {"top", "bottom", "shoes"})
        for p in fit["pieces"]:
            self.assertTrue(p["src"].startswith("data:image/webp;base64,"))
            self.assertTrue(all(0 <= v <= 1 for v in p["rect"]))
        self.assertEqual([i["ai"] for i in fit["items"]], [False, False, True])
        self.assertFalse(fit["layered"])

    def test_layered_top_gets_inner_and_outer_with_split_rects(self):
        meta = {"items": [{"slot": "top"}, {"slot": "layer"}, {"slot": "bottom"}]}
        fit = fit_data(meta, {"top": piece(300, 300), "layer": piece(320, 360),
                              "bottom": piece(200, 500)}, [])
        roles = {p["slot"]: p.get("role") for p in fit["pieces"]}
        self.assertEqual(roles, {"top": "inner", "layer": "outer", "bottom": None})
        self.assertTrue(fit["layered"])
        self.assertTrue(all("split" in p for p in fit["pieces"] if p.get("role")))

    def test_no_pieces_means_no_fit(self):
        self.assertIsNone(fit_data({}, {"top": None}, []))

    def test_fit_data_carries_a_saved_comment(self):
        meta = {
            "name": "da-knit",
            "items": [{"slot": "top", "title": "Jumper", "url": "https://d/a"}],
            "comment": "Love the knit, skip the loafers",
        }
        fit = fit_data(meta, {"top": piece(300, 300)}, [])
        self.assertEqual(fit["comment"], "Love the knit, skip the loafers")


class ViewerHtmlTest(unittest.TestCase):
    def test_fits_are_embedded_and_script_tags_escaped(self):
        fits = [{"name": "</script><b>", "total": "", "pieces": [], "items": [], "layered": False}]
        html = viewer_html(fits, 700)
        self.assertNotIn("</script><b>", html)
        data = re.search(r"let FITS = (.*);\n", html).group(1)
        self.assertEqual(json.loads(data.replace("<\\/", "</"))[0]["name"], "</script><b>")
        self.assertIn("ArrowRight", html)
        self.assertIn("ArrowUp", html)
        self.assertIn("ArrowDown", html)
        self.assertIn("👍", html)
        self.assertNotIn("__HEIGHT__", html)

    def test_comment_box_saves_on_enter_and_ignores_shortcuts_while_typing(self):
        html = viewer_html([], 700)
        self.assertIn('id="comment"', html)
        self.assertIn("save-comment", html)
        self.assertIn("saveComment", html)
        self.assertIn("Escape", html)
        self.assertIn("Enter", html)
        self.assertIn("typingInComment", html)
        self.assertIn("TEXTAREA", html)
        # Parent-document key hook must also bail out while the box is focused.
        self.assertIn("if (typingInComment()) return", html)


class QualityTest(unittest.TestCase):
    def test_untuned_hanger_and_box_scores_do_not_queue_ai_cleaning(self):
        self.assertEqual(quality_problems({"hanger": 1.0, "box": 0.3, "area": 0.3}, "shoes"), [])
        self.assertEqual(quality_problems({"hanger": 1.0, "area": 0.3}, "garment"), [])


class StaleTest(unittest.TestCase):
    def test_old_screenshots_never_stale_and_old_versions_are(self):
        self.assertFalse(gallery.is_stale({"source": "shots/x.png"}))
        self.assertTrue(gallery.is_stale({"source": "cached-compose", "cutout_version": CUTOUT_VERSION - 1}))


if __name__ == "__main__":
    unittest.main()
