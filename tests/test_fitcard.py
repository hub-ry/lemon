"""Flat-lay layout, composition, labels and the cutout cache."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import cutout
from fitcard import (
    ACCESSORY_COLUMN,
    flatten,
    split_rects,
    compose,
    fit_rect,
    label_parts,
    layout,
    parse_price,
    total_price,
)


def solid(size, alpha=255):
    return Image.new("RGBA", size, (40, 60, 90, alpha))


class LayoutTest(unittest.TestCase):
    def test_kts_positions(self):
        boxes = layout(["top", "bottom", "shoes"])
        top, bottom, shoes = boxes["top"], boxes["bottom"], boxes["shoes"]
        self.assertLess(top[3], bottom[1] + 0.001)        # top above pants
        self.assertLess(top[0], 0.1)                       # left column
        self.assertGreater(bottom[3] - bottom[1], 0.45)    # pants run long
        self.assertGreater(shoes[0], bottom[2])            # shoes right
        self.assertGreater(shoes[1], 0.45)                 # lower half

    def test_accessories_stack_in_right_column(self):
        boxes = layout(["top", "bottom", "shoes", "bag", "chain"])
        x0, y0, x1, y1 = ACCESSORY_COLUMN
        self.assertEqual(boxes["bag"][0], x0)
        self.assertLess(boxes["bag"][3], boxes["chain"][1] + 1e-9)
        self.assertLessEqual(boxes["chain"][3], y1)
        self.assertLess(boxes["chain"][3], boxes["shoes"][1])

    def test_fit_rect_preserves_aspect_and_centers(self):
        self.assertEqual(fit_rect((100, 200), (0, 0, 200, 200)), (50, 0, 150, 200))


class ComposeTest(unittest.TestCase):
    def test_white_canvas_and_hotspots(self):
        card, placed, _ = compose(
            {"top": (solid((300, 300)), True),
             "bottom": (solid((100, 300)), True),
             "shoes": None},
            canvas=(90, 160),
        )
        self.assertEqual(card.size, (90, 160))
        self.assertEqual(card.getpixel((89, 0)), (255, 255, 255))
        self.assertEqual(set(placed), {"top", "bottom"})
        x0, y0, x1, y1 = placed["top"]
        cx, cy = int((x0 + x1) / 2 * 90), int((y0 + y1) / 2 * 160)
        self.assertEqual(card.getpixel((cx, cy)), (40, 60, 90))

    def test_transparent_pixels_stay_white(self):
        card, _, _ = compose({"top": (solid((50, 50), alpha=0), True)}, (90, 160))
        self.assertEqual(card.getcolors(), [(90 * 160, (255, 255, 255))])


class LabelTest(unittest.TestCase):
    def test_parse_and_total(self):
        self.assertEqual(parse_price("$1,045.50"), ("$", 1045.5))
        self.assertIsNone(parse_price(""))
        items = [{"price": "$45.00"}, {"price": "$30.50"}, {"price": ""}]
        self.assertEqual(total_price(items), "$75.50")
        self.assertEqual(total_price([{"price": "$10"}, {"price": "£5"}]), "")
        self.assertEqual(total_price([]), "")

    def test_label_does_not_invent_fields(self):
        parts = label_parts({"price": "$20.00", "original_price": "$20.00"})
        self.assertEqual(parts["brand"], "")
        self.assertEqual(parts["size"], "")
        self.assertEqual(parts["original_price"], "")


class CutoutCacheTest(unittest.TestCase):
    def test_trim_to_alpha(self):
        image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        image.paste(solid((20, 30)), (10, 40))
        self.assertEqual(cutout.trim_to_alpha(image).size, (20, 30))

    def test_cache_hit_skips_download_and_failure_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            photo = Image.new("RGB", (200, 200), "red")
            with patch("cutout._download", return_value=photo), \
                    patch("cutout.remove_background_scored",
                          side_effect=RuntimeError("model missing")):
                image, ok = cutout.get_cutout("https://x/a.jpg", cache)
            self.assertFalse(ok)
            self.assertEqual(image.size, (200, 200))
            self.assertFalse(cutout.cache_path("https://x/a.jpg", cache).exists())

            with patch("cutout._download", return_value=photo), \
                    patch("cutout.remove_background_scored",
                          return_value=(solid((150, 180)), {"area": 0.5})):
                _, ok = cutout.get_cutout("https://x/a.jpg", cache)
            self.assertTrue(ok)
            with patch("cutout._download", side_effect=AssertionError):
                image, ok = cutout.get_cutout("https://x/a.jpg", cache)
            self.assertTrue(ok)
            self.assertEqual(image.size, (150, 180))

    def test_get_cutouts_maps_download_failures_to_none(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch("cutout._download", side_effect=OSError("offline")):
            result = cutout.get_cutouts(["https://x/1", "https://x/1", ""], Path(tmp))
        self.assertEqual(result, {"https://x/1": None})


if __name__ == "__main__":
    unittest.main()


class LayeringTest(unittest.TestCase):
    def test_compose_rests_outer_over_hidden_inner(self):
        card, placed, stack = compose(
            {"top": (solid((300, 300)), True),
             "layer": (solid((300, 360)), True),
             "bottom": (solid((100, 300)), True)},
            canvas=(90, 160),
        )
        self.assertEqual([p["slot"] for p in stack], ["top", "layer"])
        inner, outer = placed["top"], placed["layer"]
        # The inner piece sits wholly inside the outer one at rest.
        self.assertGreaterEqual(inner[0], outer[0])
        self.assertGreaterEqual(inner[1], outer[1])
        self.assertLessEqual(inner[2], outer[2])
        self.assertLessEqual(inner[3], outer[3])
        # The stack is drawn by the page, not baked into the image.
        cx = int((outer[0] + outer[2]) / 2 * 90)
        cy = int((outer[1] + outer[3]) / 2 * 160)
        self.assertEqual(card.getpixel((cx, cy)), (255, 255, 255))
        self.assertNotEqual(flatten(card, stack).getpixel((cx, cy)),
                            (255, 255, 255))
        # Hover state: side by side, inner left of outer, no overlap.
        self.assertLessEqual(stack[0]["split"][2], stack[1]["split"][0])

    def test_split_rects_fit_their_halves(self):
        left, right = split_rects((100, 100), (100, 120), (0.0, 0.0, 1.0, 0.5))
        self.assertLessEqual(left[2], 0.5)
        self.assertGreaterEqual(right[0], 0.5)


class PlaceholderTest(unittest.TestCase):
    def test_depop_other_is_treated_as_missing(self):
        parts = label_parts({"brand": "Other", "size": "OTHER", "price": "$4"})
        self.assertEqual((parts["brand"], parts["size"]), ("", ""))


class MaskCleanupTest(unittest.TestCase):
    def test_drops_small_specks_and_box_blobs(self):
        import numpy as np
        alpha = np.zeros((200, 200), dtype=np.uint8)
        yy, xx = np.ogrid[:200, :200]
        alpha[((yy - 60) ** 2 + (xx - 60) ** 2) < 45 ** 2] = 255   # garment
        alpha[120:190, 120:190] = 255                              # box
        alpha[5:9, 190:194] = 255                                  # speck
        keep = cutout.clean_mask(alpha)
        self.assertTrue(keep[60, 60])
        self.assertFalse(keep[150, 150])
        self.assertFalse(keep[6, 191])

    def test_cuts_the_box_under_shoes(self):
        import numpy as np
        mask = np.zeros((300, 300), dtype=bool)
        yy, xx = np.ogrid[:300, :300]
        mask[((yy - 90) / 50.0) ** 2 + ((xx - 150) / 110.0) ** 2 < 1] = True
        mask[140:290, 40:260] = True                     # box under the shoe
        gray = np.where(mask, 0.2, 1.0)
        gray[140:290, 40:260] = 0.8                      # box is lighter
        top = cutout.find_box_top(mask, gray)
        self.assertIsNotNone(top)
        self.assertTrue(125 <= top <= 145, top)

    def test_no_box_no_cut(self):
        import numpy as np
        mask = np.zeros((300, 300), dtype=bool)
        yy, xx = np.ogrid[:300, :300]
        mask[((yy - 150) / 80.0) ** 2 + ((xx - 150) / 120.0) ** 2 < 1] = True
        self.assertIsNone(cutout.find_box_top(mask, np.where(mask, 0.2, 1.0)))
