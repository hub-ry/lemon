"""Floor, hand and tag cleanup, quality scores, AI-cleaned replacements
and even spacing on the card."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import ai_clean
import cutout
from fitcard import CANVAS_SIZE, PIECE_GAP, compose, fit_rect

BEIGE = (214, 200, 170)
FLOOR = (95, 92, 88)
NAVY = (25, 30, 55)
SKIN = (224, 172, 140)


def pants_on_floor():
    """Two beige legs on a gray floor; rembg's mask also grabbed the floor
    wedge between the legs below the crotch."""
    rgb = np.full((300, 240, 3), FLOOR, dtype=np.uint8)
    rgb[40:120, 50:190] = BEIGE          # seat
    rgb[120:280, 50:110] = BEIGE         # left leg
    rgb[120:280, 130:190] = BEIGE        # right leg
    mask = np.zeros((300, 240), dtype=bool)
    mask[40:280, 50:190] = True          # includes the wedge
    return rgb, mask


class FloorWedgeTest(unittest.TestCase):
    def test_floor_between_the_legs_is_dropped(self):
        rgb, mask = pants_on_floor()
        floor = cutout.floor_pixels(rgb, mask)
        self.assertTrue(floor[260, 120])          # wedge
        self.assertFalse(floor[200, 80])          # leg
        self.assertFalse(floor[60, 120])          # seat

    def test_wedge_open_to_the_photo_edge_is_dropped(self):
        rgb, mask = pants_on_floor()
        rgb, mask = rgb[:280], mask[:280]          # legs run off the photo
        floor = cutout.floor_pixels(rgb, mask)
        self.assertTrue(floor[270, 120])
        self.assertFalse(floor[200, 80])

    def test_floor_coloured_garment_is_left_alone(self):
        rgb = np.full((300, 240, 3), FLOOR, dtype=np.uint8)
        mask = np.zeros((300, 240), dtype=bool)
        mask[40:280, 50:190] = True               # gray pants on gray floor
        self.assertFalse(cutout.floor_pixels(rgb, mask).any())


class HandOnShoeTest(unittest.TestCase):
    def test_hand_reaching_in_from_the_edge_is_dropped(self):
        rgb = np.full((240, 300, 3), (240, 240, 240), dtype=np.uint8)
        mask = np.zeros((240, 300), dtype=bool)
        rgb[80:180, 60:260] = NAVY
        mask[80:180, 60:260] = True               # shoe
        rgb[120:160, 0:90] = SKIN
        mask[120:160, 0:90] = True                # hand from the left edge
        skin = cutout.skin_pixels(rgb, mask)
        self.assertTrue(skin[140, 20])
        self.assertFalse(skin[100, 200])

    def test_tan_leather_away_from_the_edge_stays(self):
        rgb = np.full((240, 300, 3), (240, 240, 240), dtype=np.uint8)
        mask = np.zeros((240, 300), dtype=bool)
        rgb[80:180, 60:260] = SKIN                # tan boot, not touching edge
        mask[80:180, 60:260] = True
        self.assertFalse(cutout.skin_pixels(rgb, mask).any())


class TagTest(unittest.TestCase):
    def test_light_tag_on_dark_jacket_is_found(self):
        rgb = np.full((300, 300, 3), (235, 235, 235), dtype=np.uint8)
        mask = np.zeros((300, 300), dtype=bool)
        rgb[30:280, 30:270] = NAVY
        mask[30:280, 30:270] = True
        rgb[220:262, 220:250] = (200, 170, 120)   # kraft hang tag, lower right
        tags = cutout.tag_pixels(rgb, mask)
        self.assertTrue(tags[240, 235])
        self.assertFalse(tags[100, 100])

    def test_cleanup_paints_over_a_tag_inside_the_jacket(self):
        rgb = np.full((300, 300, 3), (235, 235, 235), dtype=np.uint8)
        rgb[30:280, 30:270] = NAVY
        rgb[200:240, 180:210] = (200, 170, 120)
        alpha = np.zeros((300, 300), dtype=np.uint8)
        alpha[30:280, 30:270] = 255
        raw = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
        out, _ = cutout.cleanup_with_score(raw, "garment", Image.fromarray(rgb))
        r, g, b, _ = out.getpixel((195 - 30, 220 - 30))
        self.assertLess(r, 120)                   # navy now, not kraft


    def test_tag_on_the_hem_at_the_photo_edge_is_painted_over(self):
        rgb = np.full((300, 300, 3), (235, 235, 235), dtype=np.uint8)
        rgb[30:300, 30:270] = NAVY                 # jacket runs off the bottom
        rgb[255:300, 200:235] = (200, 170, 120)    # tag lying on the hem
        alpha = np.zeros((300, 300), dtype=np.uint8)
        alpha[30:300, 30:270] = 255
        raw = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
        out, _ = cutout.cleanup_with_score(raw, "garment", Image.fromarray(rgb))
        r, g, b, a = out.getpixel((217 - 30, 285 - 30))
        self.assertEqual(a, 255)                   # no notch
        self.assertLess(r, 120)                    # navy, not kraft


class QualityScoreTest(unittest.TestCase):
    def test_clean_piece_passes(self):
        keep = np.zeros((200, 200), dtype=bool)
        keep[40:160, 50:150] = True
        score = cutout.score_mask(keep, None)
        self.assertEqual(cutout.quality_problems(score), [])

    def test_piece_running_off_the_photo_is_cropped(self):
        keep = np.zeros((200, 200), dtype=bool)
        keep[40:200, 20:180] = True               # runs off the bottom
        self.assertIn("cropped", cutout.quality_problems(cutout.score_mask(keep, None)))

    def test_ragged_holey_and_empty(self):
        rng = np.random.default_rng(0)
        keep = np.zeros((200, 200), dtype=bool)
        keep[30:170, 30:170] = True
        keep[30:170, 30:170] &= rng.random((140, 140)) > 0.25   # shredded
        problems = cutout.quality_problems(cutout.score_mask(keep, None))
        self.assertIn("ragged", problems)
        self.assertIn("holes", problems)
        tiny = np.zeros((200, 200), dtype=bool)
        tiny[5:10, 5:10] = True
        self.assertIn("empty", cutout.quality_problems(cutout.score_mask(tiny, None)))

    def test_model_skin_counts_but_beige_fabric_does_not(self):
        rgb = np.full((300, 240, 3), (240, 240, 240), dtype=np.uint8)
        rgb[40:280, 50:190] = BEIGE
        keep = np.zeros((300, 240), dtype=bool)
        keep[40:280, 50:190] = True
        self.assertEqual(cutout.score_mask(keep, rgb)["skin"], 0)
        rgb[40:280, 50:190] = NAVY
        rgb[230:280, 60:100] = SKIN                # bare ankle under the hem
        score = cutout.score_mask(keep, rgb)
        self.assertGreater(score["skin"], 0.02)
        # Skin alone is too noisy to regenerate a garment over; on shoes
        # (a hand left in the shot) it counts.
        self.assertNotIn("skin", cutout.quality_problems(score, "bottoms"))
        self.assertIn("skin", cutout.quality_problems(score, "shoes"))

    def test_trousers_worn_by_a_model_are_flagged(self):
        rgb = np.full((400, 200, 3), (240, 240, 240), dtype=np.uint8)
        keep = np.zeros((400, 200), dtype=bool)
        keep[20:390, 50:150] = True
        rgb[20:390, 50:150] = (110, 85, 60)        # brown flat-lay trousers
        self.assertNotIn("worn", cutout.quality_problems(cutout.score_mask(keep, rgb, "bottoms")))
        rgb[20:80, 50:150] = (40, 120, 60)         # green jumper above
        rgb[360:390, 50:150] = (15, 15, 15)        # black shoes below
        self.assertIn("worn", cutout.quality_problems(cutout.score_mask(keep, rgb, "bottoms")))

    def test_shoes_on_a_seated_person_are_flagged(self):
        rgb = np.full((400, 300, 3), (240, 240, 240), dtype=np.uint8)
        keep = np.zeros((400, 300), dtype=bool)
        keep[340:390, 60:240] = True
        rgb[340:390, 60:240] = (20, 20, 20)        # just a pair of shoes
        self.assertNotIn("worn", cutout.quality_problems(cutout.score_mask(keep, rgb, "shoes")))
        keep[20:340, 100:200] = True
        rgb[20:340, 100:200] = (60, 60, 70)        # trousers and jumper
        rgb[20:80, 120:180] = SKIN                 # face
        self.assertIn("worn", cutout.quality_problems(cutout.score_mask(keep, rgb, "shoes"), "shoes"))

    def test_score_is_saved_beside_the_cutout(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Image.new("RGB", (200, 200), "red")
            score = {"ragged": 1.0, "skin": 0, "holes": 0, "cropped": 0.9, "area": 0.5}
            with patch("cutout._download", return_value=photo), \
                    patch("cutout.remove_background_scored",
                          return_value=(Image.new("RGBA", (150, 150), "red"), score)):
                cutout.get_cutout("https://x/p.jpg", Path(tmp), "bottoms")
            saved = cutout.cached_score("https://x/p.jpg", Path(tmp), "bottoms")
            self.assertEqual(cutout.quality_problems(saved), ["cropped"])


class AiCleanTest(unittest.TestCase):
    def test_queue_once_then_use_the_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            url = "https://media.depop/abc.jpg"
            self.assertTrue(ai_clean.enqueue(url, "bottoms", ["skin"], d))
            self.assertFalse(ai_clean.enqueue(url, "bottoms", ["skin"], d))
            self.assertEqual(ai_clean.load_queue(d)[url]["kind"], "bottoms")
            self.assertIsNone(ai_clean.get_replacement(url, d))

            src = ai_clean.source_path(url, d)
            src.parent.mkdir(parents=True)
            Image.new("RGB", (400, 600), "white").save(src)
            cut = Image.new("RGBA", (300, 500), (10, 10, 10, 255))
            with patch("cutout.remove_background", return_value=cut):
                self.assertEqual(ai_clean.process_sources(d), [url])
                self.assertEqual(ai_clean.process_sources(d), [])
            self.assertEqual(ai_clean.get_replacement(url, d).size, (300, 500))
            self.assertEqual(ai_clean.replacement_path(url, d).stem, ai_clean.url_key(url))


class SpacingTest(unittest.TestCase):
    def test_valign(self):
        self.assertEqual(fit_rect((10, 10), (0, 0, 100, 200), "top")[1], 0)
        self.assertEqual(fit_rect((10, 10), (0, 0, 100, 200), "bottom")[3], 200)

    def test_bottoms_sit_an_even_gap_under_the_top(self):
        ch = CANVAS_SIZE[1]
        for top_size in ((500, 300), (500, 500), (300, 600)):
            pieces = {
                "top": (Image.new("RGBA", top_size, "black"), True),
                "bottom": (Image.new("RGBA", (300, 700), "black"), True),
                "shoes": (Image.new("RGBA", (400, 200), "black"), True),
            }
            _, placed, _ = compose(pieces)
            gap = placed["bottom"][1] - placed["top"][3]
            self.assertAlmostEqual(gap, PIECE_GAP, delta=2 / ch)
            for x0, y0, x1, y1 in placed.values():
                self.assertTrue(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1)


if __name__ == "__main__":
    unittest.main()
