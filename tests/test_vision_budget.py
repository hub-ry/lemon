"""Vision rerank must never stall past its hard time budget."""

import time
import unittest
from unittest.mock import patch

import vision


class VisionBudgetTest(unittest.TestCase):
    def tearDown(self):
        vision.clear_vision_budget()

    def test_rerank_skips_when_budget_already_exhausted(self):
        items = [
            {"title": f"item {i}", "image_url": f"https://example.com/{i}.jpg",
             "style": "Dark Academia"}
            for i in range(4)
        ]
        vision.start_vision_budget(0)
        with patch("vision._get_client", return_value=(object(), "model")):
            with patch("vision.score_item_for_style") as scored:
                out = vision.rerank_pool(items)
        scored.assert_not_called()
        self.assertEqual(out, items)

    def test_rerank_returns_before_slow_calls_finish(self):
        items = [
            {"title": f"item {i}", "image_url": f"https://example.com/{i}.jpg",
             "style": "Streetwear"}
            for i in range(8)
        ]

        def slow(*_args, **_kwargs):
            time.sleep(5)
            return {"score": 9, "reason": "too late"}

        vision.start_vision_budget(0.25)
        started = time.perf_counter()
        with patch("vision._get_client", return_value=(object(), "model")):
            with patch("vision.score_item_for_style", side_effect=slow):
                out = vision.rerank_pool(items)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(out), 8)

    def test_call_timeout_is_capped_by_the_budget(self):
        vision.start_vision_budget(1.5)
        self.assertLessEqual(vision._call_timeout(), 1.5)
        self.assertLessEqual(vision._call_timeout(), vision.VISION_CALL_TIMEOUT)

    def test_applies_cached_scores_when_budget_is_zero(self):
        items = [
            {"title": "cached blazer", "image_url": "https://example.com/a.jpg",
             "style": "Dark Academia"},
            {"title": "uncached vest", "image_url": "https://example.com/b.jpg",
             "style": "Dark Academia"},
        ]
        vision.start_vision_budget(0)
        with patch("vision._cached", side_effect=lambda url, style: (
            {"score": 9, "reason": "cached"} if url.endswith("a.jpg") else None
        )), patch("vision._get_client", return_value=(object(), "model")),              patch("vision.score_item_for_style") as scored:
            out = vision.rerank_pool(items)
        scored.assert_not_called()
        self.assertEqual(out[0]["title"], "cached blazer")
        self.assertEqual(out[0]["vision_score"], 9)
        self.assertEqual(out[1]["title"], "uncached vest")
        self.assertNotIn("vision_score", out[1])

    def test_default_timeout_is_far_below_the_old_120s(self):

        self.assertLessEqual(vision.VISION_CALL_TIMEOUT, 10)
        self.assertLessEqual(vision.VISION_RERANK_BUDGET, 20)


if __name__ == "__main__":
    unittest.main()
