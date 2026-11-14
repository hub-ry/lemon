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


if __name__ == "__main__":
    unittest.main()
