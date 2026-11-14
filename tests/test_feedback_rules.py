"""Named stylist rules encoded from Ryan's Gallery votes and comments."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import cutout
import profile as profile_mod
import votes
from principles import (
    drop_reasons,
    folded_level,
    is_long_sleeve_dress_shirt,
    is_statement_piece,
    is_tailored_coat,
    outfit_features,
    passes,
    pieces_from_items,
    sandwiching_clash,
    sheer_pants_clash,
    statement_clash,
    tailoring_clash,
    undershirt_clash,
    all_black_brown_shoes_clash,
    comment_sentiment,
)


def item(title, slot="top", **extra):
    return {"title": title, "slot": slot, **extra}


class StatementRuleTest(unittest.TestCase):
    def test_tartan_pants_plus_boho_shirt_drop(self):
        # "Too many patterns going on, if something like the pants has
        # such an interesting color plus pattern, the rest of the fit
        # should be more boring."
        pieces = {
            "layer": item("Daniel hechter brown tailored jackets", "layer"),
            "top": item("Men's vintage brown retro boho shirt"),
            "bottom": item(
                "Brooks brothers men's navy and blue trousers",
                "bottom",
                url="https://www.depop.com/products/x-brooks-brothers-regent-fit-tartan-8e66/",
            ),
            "shoes": item("Chaps brown loafers", "shoes"),
        }
        self.assertIn("statement", drop_reasons(pieces))
        self.assertIsNotNone(statement_clash(pieces))

    def test_one_statement_with_quiet_rest_is_kept(self):
        pieces = {
            "top": item("Navy merino jumper"),
            "bottom": item(
                "Brooks brothers men's navy trousers",
                "bottom",
                url="https://www.depop.com/products/x-tartan-8e66/",
            ),
            "shoes": item("Brown leather loafers", "shoes"),
        }
        self.assertTrue(is_statement_piece(pieces["bottom"], "bottom"))
        self.assertFalse(is_statement_piece(pieces["top"], "top"))
        self.assertNotIn("statement", drop_reasons(pieces))

    def test_tailored_and_seller_slugs_are_not_statement_cues(self):
        # "red" inside "tailored"; "pink" in a seller username.
        blazer = item("Daniel hechter brown tailored jackets", "layer")
        pants = item(
            "Old navy men's cream and tan trousers",
            "bottom",
            url="https://www.depop.com/products/pink4il0s-old-navy-mens-vintage-baggy-4219/",
        )
        shoes = item("Chaps preppy y2_k indie loafers", "shoes")
        self.assertFalse(is_statement_piece(blazer, "layer"))
        self.assertFalse(is_statement_piece(pants, "bottom"))
        self.assertFalse(is_statement_piece(shoes, "shoes"))


class TailoringRuleTest(unittest.TestCase):
    def test_suit_coat_shown_alone_drops(self):
        # "the suit coat has nothing under it, i expect to basically
        # only see a long sleeve dress shirt."
        pieces = {
            "top": item("Ralph lauren men's black coat"),
            "bottom": item("Ralph lauren men's black trousers", "bottom"),
            "shoes": item("Nunn bush burgundy loafers", "shoes"),
        }
        self.assertTrue(is_tailored_coat(pieces["top"]))
        self.assertIn("tailoring", drop_reasons(pieces))
        self.assertIn("alone", tailoring_clash(pieces))

    def test_blazer_over_boho_or_tee_drops_but_oxford_passes(self):
        base = {
            "bottom": item("Charcoal trousers", "bottom"),
            "shoes": item("Brown loafers", "shoes"),
        }
        blazer = item("Navy wool blazer", "layer")
        boho = {
            **base,
            "layer": blazer,
            "top": item("Men's vintage brown retro boho indie shirt"),
        }
        tee = {**base, "layer": blazer, "top": item("Plain black t-shirt")}
        oxford = {
            **base,
            "layer": blazer,
            "top": item("Brooks brothers oxford button-down shirt"),
        }
        self.assertIn("tailoring", drop_reasons(boho))
        self.assertIn("tailoring", drop_reasons(tee))
        self.assertIsNone(tailoring_clash(oxford))
        self.assertTrue(is_long_sleeve_dress_shirt(oxford["top"]))
        self.assertFalse(is_long_sleeve_dress_shirt(boho["top"]))

    def test_casual_puffer_is_not_a_tailored_coat(self):
        item_ = item(
            "The north face men's navy and blue jacket",
            url="https://www.depop.com/products/x-the-north-face-navy-puffer-9c2c/",
        )
        self.assertFalse(is_tailored_coat(item_))
        pieces = {
            "top": item_,
            "bottom": item("Dickies men's black trousers", "bottom"),
            "shoes": item("White trainers", "shoes"),
        }
        self.assertNotIn("tailoring", drop_reasons(pieces))


class SandwichingRuleTest(unittest.TestCase):
    def test_navy_top_and_navy_shoes_around_black_pants_drop(self):
        # "Avoid sandwiching, when the shoes match the top of your outfit,
        # it is an outdated style trend."
        pieces = {
            "top": item("The north face men's navy jacket"),
            "bottom": item("Dickies men's black trousers", "bottom"),
            "shoes": item("Navy trainers", "shoes"),
        }
        self.assertIsNotNone(sandwiching_clash(pieces))
        self.assertIn("sandwiching", drop_reasons(pieces))

    def test_all_black_is_not_sandwiching(self):
        pieces = {
            "top": item("Black jumper"),
            "bottom": item("Black trousers", "bottom"),
            "shoes": item("Black loafers", "shoes"),
        }
        self.assertIsNone(sandwiching_clash(pieces))
        self.assertNotIn("sandwiching", drop_reasons(pieces))


class SheerPantsRuleTest(unittest.TestCase):
    def test_white_linen_title_drops(self):
        # "sheer white pants like this are not a style and will never be."
        pieces = {
            "top": item("Black t-shirt"),
            "bottom": item("Old navy men's white linen trousers", "bottom"),
            "shoes": item("Grey trainers", "shoes"),
        }
        self.assertIsNotNone(sheer_pants_clash(pieces))
        self.assertIn("sheer_pants", drop_reasons(pieces))

    def test_navy_wool_trousers_are_kept(self):
        pieces = {
            "top": item("Black t-shirt"),
            "bottom": item("Navy wool trousers", "bottom"),
            "shoes": item("Grey trainers", "shoes"),
        }
        self.assertIsNone(sheer_pants_clash(pieces))


class FoldedQualityTest(unittest.TestCase):
    def test_short_wide_pants_score_as_folded(self):
        keep = np.zeros((200, 240), dtype=bool)
        keep[40:160, 20:220] = True  # h/w ~ 0.6, fully inside the frame
        score = cutout.folded_score(keep)
        self.assertGreaterEqual(score, cutout.FOLDED_EXCLUDE)
        problems = cutout.quality_problems(
            cutout.score_mask(keep, None, "bottoms"), "bottoms"
        )
        self.assertIn("folded", problems)

    def test_full_length_pants_are_not_folded(self):
        keep = np.zeros((400, 160), dtype=bool)
        keep[20:380, 40:120] = True  # h/w ~ 3.0
        self.assertLess(cutout.folded_score(keep), cutout.FOLDED_SOFT)
        self.assertNotIn(
            "folded",
            cutout.quality_problems(cutout.score_mask(keep, None, "bottoms"), "bottoms"),
        )

    def test_cropped_short_pants_are_not_a_clear_fold(self):
        keep = np.zeros((200, 160), dtype=bool)
        keep[40:200, 30:130] = True  # runs off the bottom, aspect ~ 1.6? 160/100=1.6
        # Make a slightly short but cropped pair: 200 tall frame, piece 50-200 x 20-150
        keep[:, :] = False
        keep[50:200, 20:150] = True  # h=150, w=130, aspect=1.15, cropped at bottom
        score = cutout.folded_score(keep)
        self.assertLess(score, cutout.FOLDED_EXCLUDE)

    def test_folded_does_not_flag_a_jacket(self):
        keep = np.zeros((200, 240), dtype=bool)
        keep[40:160, 20:220] = True
        self.assertNotIn(
            "folded",
            cutout.quality_problems(cutout.score_mask(keep, None, "garment"), "garment"),
        )


class FeaturesAndBackfillTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "votes.db"
        self.patcher = patch.object(profile_mod, "DB_PATH", self.db)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_outfit_features_records_named_rules(self):
        pieces = {
            "top": item("Ralph lauren men's black coat"),
            "bottom": item("Ralph lauren men's black trousers", "bottom"),
            "shoes": item("Nunn bush loafers", "shoes"),
        }
        features = outfit_features(pieces, formula="academia-coat")
        self.assertEqual(features["formula"], "academia-coat")
        self.assertIn("tailoring", features["principles"])
        self.assertTrue(features["items"])

    def test_backfill_writes_features_for_empty_vote_and_comment(self):
        urls = ["https://depop.com/a", "https://depop.com/b", "https://depop.com/c"]
        items = [
            item("Navy merino jumper", "Top", url=urls[0]),
            item("Charcoal trousers", "Bottoms", url=urls[1]),
            item("Brown loafers", "Shoes", url=urls[2]),
        ]
        digest = votes.save_vote(urls=urls, label=-1, features={}, items=items)
        votes.save_comment(urls=urls, comment="note", features={}, items=items)
        self.assertEqual(json.loads(
            __import__("sqlite3").connect(self.db)
            .execute("SELECT features FROM outfit_votes").fetchone()[0]
        ), {})

        from principles import outfit_features, pieces_from_items
        rows = votes.rows_missing_features()
        self.assertEqual(len(rows), 2)
        for row in rows:
            features = outfit_features(
                pieces_from_items(row["items"]), formula=row["formula"]
            )
            votes.update_features(row["table"], row["outfit_hash"], features)
        self.assertFalse(votes.rows_missing_features())
        rec = votes.comment_record(digest)
        self.assertIn("principles", rec["features"])
        self.assertEqual(rec["features"]["items"][0]["title"], "Navy merino jumper")


class DownvotedFitsTest(unittest.TestCase):
    """The five Gallery fits Ryan thumbs-downed, when their cutouts exist."""

    def test_rules_reject_the_commented_fits(self):
        gallery = Path("/Users/ryanhubbart/depop-finder/.cache/gallery")
        expected = {
            "academia-blazer": {"statement", "tailoring"},
            "academia-coat": {"tailoring", "folded_pants"},
            "street-puffer": {"sandwiching"},
            "street-flannel": {"sheer_pants"},
        }
        found = {}
        if not gallery.exists():
            self.skipTest("gallery cache not present")
        for path in sorted(gallery.glob("new_*.json")):
            meta = json.loads(path.read_text())
            name = meta.get("name") or ""
            if name not in expected and name != "academia-knit":
                continue
            found[name] = set(drop_reasons(pieces_from_items(meta.get("items") or [])))
        if "academia-blazer" not in found:
            self.skipTest("downvoted gallery cards not present")
        for name, needed in expected.items():
            self.assertTrue(
                needed & found[name],
                f"{name} should be rejected for {needed}, got {found[name]}",
            )
        # The knit had no comment; the four named rules need not reject it.
        self.assertIn("academia-knit", found)



class UndershirtRuleTest(unittest.TestCase):
    def test_bare_vest_or_jacket_drops_but_vest_over_oxford_passes(self):
        # "we need an undershirt with any vest or sleeveless thing that
        # isn't like beachwear"
        vest = item(
            "Chaps men's black jumper",
            url="https://www.depop.com/products/fug8hebins-black-chaps-cotton-sweater-vest-b514/",
        )
        bare = {
            "top": vest,
            "bottom": item("Banana republic men's black trousers", "bottom"),
            "shoes": item("Black loafers", "shoes"),
        }
        self.assertIn("undershirt", drop_reasons(bare))
        self.assertIsNotNone(undershirt_clash(bare))
        layered = {
            "layer": vest,
            "top": item("Brooks brothers oxford button-down shirt"),
            "bottom": item("Banana republic men's black trousers", "bottom"),
            "shoes": item("Black loafers", "shoes"),
        }
        self.assertIsNone(undershirt_clash(layered))
        self.assertNotIn("undershirt", drop_reasons(layered))

        jacket = {
            "top": item("American eagle men's tan and brown jacket"),
            "bottom": item("Old navy men's black trousers", "bottom"),
            "shoes": item("Black loafers", "shoes"),
        }
        self.assertIn("undershirt", drop_reasons(jacket))

    def test_sleeved_knit_does_not_need_an_undershirt(self):
        pieces = {
            "top": item("Navy merino jumper"),
            "bottom": item("Charcoal trousers", "bottom"),
            "shoes": item("Brown loafers", "shoes"),
        }
        self.assertIsNone(undershirt_clash(pieces))

    def test_tartan_pants_plus_black_vest_and_shirt_is_one_statement(self):
        # Ryan's Club Room fit: tartan trousers + black vest is fine
        # under the statement rule once an undershirt is in the stack.
        pieces = {
            "layer": item(
                "Club room men's vintage black preppy jumper",
                "layer",
                url="https://www.depop.com/products/x-sweater-vest-cd74/",
            ),
            "top": item("White oxford button-down shirt"),
            "bottom": item(
                "Brooks brothers men's navy and blue trousers",
                "bottom",
                url="https://www.depop.com/products/x-brooks-brothers-regent-fit-tartan-8e66/",
            ),
            "shoes": item("Cole haan brown loafers", "shoes"),
        }
        self.assertTrue(is_statement_piece(pieces["bottom"], "bottom"))
        self.assertFalse(is_statement_piece(pieces["layer"], "layer"))
        self.assertFalse(is_statement_piece(pieces["top"], "top"))
        self.assertNotIn("statement", drop_reasons(pieces))
        self.assertIsNone(undershirt_clash(pieces))
        self.assertEqual(len(pieces), 4)


class AllBlackBrownShoesTest(unittest.TestCase):
    def test_all_black_with_brown_loafers_drops(self):
        # "if a fit is all black don't choose brown shoes."
        pieces = {
            "layer": item(
                "Chaps men's black jumper",
                "layer",
                url="https://www.depop.com/products/fug8hebins-black-chaps-cotton-sweater-vest-b514/",
            ),
            "top": item("Black t-shirt"),
            "bottom": item("Banana republic men's black trousers", "bottom"),
            "shoes": item("Chaps brown loafers", "shoes"),
        }
        self.assertIsNotNone(all_black_brown_shoes_clash(pieces))
        self.assertIn("all_black_brown_shoes", drop_reasons(pieces))

    def test_black_clothes_with_black_shoes_pass(self):
        pieces = {
            "top": item("Black jumper"),
            "bottom": item("Black trousers", "bottom"),
            "shoes": item("Black loafers", "shoes"),
        }
        self.assertIsNone(all_black_brown_shoes_clash(pieces))

    def test_navy_top_with_brown_shoes_is_not_all_black(self):
        pieces = {
            "top": item("Navy merino jumper"),
            "bottom": item("Black trousers", "bottom"),
            "shoes": item("Brown loafers", "shoes"),
        }
        self.assertIsNone(all_black_brown_shoes_clash(pieces))

    def test_near_black_navy_photo_counts_as_black(self):
        # Banana Republic "black" trousers photographed as [16, 16, 48].
        pieces = {
            "top": item("Chaps men's black jumper"),
            "bottom": item(
                "Banana republic men's black trousers",
                "bottom",
                _look={"dominant": [16, 16, 48]},
            ),
            "shoes": item("Chaps brown loafers", "shoes"),
        }
        self.assertIsNotNone(all_black_brown_shoes_clash(pieces))
        self.assertIn("all_black_brown_shoes", drop_reasons(pieces))


class CommentSentimentTest(unittest.TestCase):
    def test_unique_top_is_a_positive_note(self):
        text = (
            "need undershirt, really unique top piece that i like, i think "
            "you should remmeber that if a peice stands outthat much maybe "
            "keep thre rest basic like you did here."
        )
        sent = comment_sentiment(text)
        self.assertTrue(sent["positive"])
        self.assertIn("unique_piece", sent["themes"])
        self.assertIn("keep_rest_basic", sent["themes"])
        self.assertIn("undershirt", sent["themes"])
        self.assertEqual(sent["raw"], text)

    def test_dont_like_is_not_positive(self):
        sent = comment_sentiment("I don't like to see folded pants")
        self.assertFalse(sent["positive"])

if __name__ == "__main__":
    unittest.main()
