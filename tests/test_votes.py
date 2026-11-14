"""Gallery votes persist in sqlite with a feature snapshot."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import profile as profile_mod
import votes


class VotesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "votes.db"
        self.patcher = patch.object(profile_mod, "DB_PATH", self.db)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_save_and_count_toward_goal(self):
        features = {"formula": "da-knit", "items": []}
        digest = votes.save_vote(
            urls=["https://depop.com/a", "https://depop.com/b"],
            label=1,
            features=features,
            items=[{"slot": "top", "title": "Jumper"}],
            styles=["Dark Academia"],
            formula="da-knit",
        )
        self.assertEqual(votes.vote_count(), 1)
        self.assertEqual(votes.votes_for([digest])[digest], 1)
        tally = votes.vote_tally()
        self.assertEqual(tally["up"], 1)
        self.assertEqual(tally["down"], 0)
        self.assertEqual(tally["goal"], 50)
        # Re-voting overwrites the label, does not add a row.
        votes.save_vote(
            urls=["https://depop.com/a", "https://depop.com/b"],
            label=-1,
            features=features,
        )
        self.assertEqual(votes.vote_count(), 1)
        self.assertEqual(votes.votes_for([digest])[digest], -1)
        self.assertEqual(votes.vote_tally()["down"], 1)

    def test_hash_is_stable_regardless_of_url_order(self):
        a = ["u2", "u1", "u3"]
        b = ["u3", "u1", "u2"]
        self.assertEqual(votes.outfit_hash(a), votes.outfit_hash(b))

    def test_comment_saves_without_a_vote_and_can_be_updated(self):
        urls = ["https://depop.com/a", "https://depop.com/c"]
        digest = votes.save_comment(
            urls=urls,
            comment="Blazer works, loafers feel off",
            features={"formula": "da-blazer"},
            items=[{"slot": "top", "title": "Blazer"}],
            styles=["Dark Academia"],
            formula="da-blazer",
        )
        self.assertEqual(votes.vote_count(), 0)
        self.assertEqual(
            votes.comments_for([digest])[digest],
            "Blazer works, loafers feel off",
        )
        rec = votes.comment_record(digest)
        self.assertEqual(rec["comment"], "Blazer works, loafers feel off")
        self.assertEqual(rec["features"]["formula"], "da-blazer")
        self.assertEqual(rec["item_urls"], urls)
        created = rec["created_at"]
        votes.save_comment(urls=urls, comment="Updated: skip the loafers")
        rec2 = votes.comment_record(digest)
        self.assertEqual(rec2["comment"], "Updated: skip the loafers")
        self.assertEqual(rec2["created_at"], created)
        self.assertEqual(len(votes.comments_for([digest])), 1)

    def test_blank_comment_clears_the_row(self):
        urls = ["u1", "u2"]
        digest = votes.save_comment(urls=urls, comment="temp")
        self.assertIn(digest, votes.comments_for([digest]))
        votes.save_comment(urls=urls, comment="   ")
        self.assertEqual(votes.comments_for([digest]), {})
        self.assertIsNone(votes.comment_record(digest))

    def test_raw_text_is_kept_verbatim_for_the_learner(self):
        urls = ["u1"]
        text = "Too \"loud\" — not DA. 50% polyester?? \nline 2"
        digest = votes.save_comment(urls=urls, comment=text)
        self.assertEqual(votes.comment_record(digest)["comment"], text)

    def test_comment_and_vote_are_independent(self):
        urls = ["u1", "u2"]
        digest = votes.save_comment(urls=urls, comment="nice knit")
        votes.save_vote(urls=urls, label=1, features={"x": 1})
        self.assertEqual(votes.vote_count(), 1)
        self.assertEqual(votes.comments_for([digest])[digest], "nice knit")


if __name__ == "__main__":
    unittest.main()
