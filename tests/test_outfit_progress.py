"""Style generates report progress and cap the similar-items crawl."""

import time
import unittest
from unittest.mock import patch

from outfit import (
    SIMILAR_LIMIT,
    _crawl_similar,
    outfit_candidates_from_styles,
    planned_search_jobs,
)


def _item(title: str, url: str, slot: str, query: str, style: str) -> dict:
    return {
        "title": title,
        "price": "$20.00",
        "url": url,
        "image_url": "https://media-photos.depop.com/x.jpg",
        "brand": "Acme",
        "size": "M",
        "original_price": "",
        "query": query,
        "slot": slot,
        "style": style,
        "score": 0,
    }


class PlannedJobsTest(unittest.TestCase):
    def test_dark_academia_streetwear_men_includes_both_brand_lists(self):
        jobs = planned_search_jobs("Men", ["Dark Academia", "Streetwear"])
        style_jobs = [job for job in jobs if job["kind"] == "style"]
        brand_jobs = [job for job in jobs if job["kind"] == "brand"]
        self.assertEqual(len(style_jobs), 10)
        self.assertEqual(len(brand_jobs), 12)  # 7 DA + 5 Streetwear
        self.assertEqual(len(jobs), 22)
        self.assertTrue(all(job["query"].startswith("men's ") for job in jobs))
        self.assertTrue(all(job["expand"] for job in style_jobs))
        self.assertTrue(all(not job["expand"] for job in brand_jobs))
        self.assertEqual(sum(1 for job in style_jobs if job["slot"] == "top"), 6)
        self.assertEqual(sum(1 for job in style_jobs if job["slot"] == "bottom"), 2)
        self.assertEqual(sum(1 for job in style_jobs if job["slot"] == "shoes"), 2)


class OutfitProgressTest(unittest.TestCase):
    def test_progress_callback_and_no_live_search(self):
        jobs = planned_search_jobs("Men", ["Streetwear"])
        batches = []
        titles = {
            "top": "black cotton shirt",
            "bottom": "black cotton jeans",
            "shoes": "black leather shoes",
            "brand": "black cotton jacket",
        }
        for job in jobs:
            slot = job["slot"]
            title = titles.get(slot, "black cotton shirt")
            batches.append([
                _item(f"{title} {i}", f"https://www.depop.com/products/{job['query']}-{i}/",
                      slot, job["query"], job["style"])
                for i in range(4)
            ])
        progress = []

        def fake_many(received, sort_by_score=False, on_progress=None):
            self.assertEqual(len(received), len(jobs))
            if on_progress is not None:
                on_progress("Searching tops 3/3")
            return batches

        with patch("outfit.search_listings_many", side_effect=fake_many),              patch("outfit.similar_items", return_value=[]),              patch("outfit.rerank_pool", side_effect=lambda items: items),              patch("outfit.search_listings") as fallback:
            pool = outfit_candidates_from_styles(
                "Men", ["Streetwear"], on_progress=progress.append
            )

        fallback.assert_not_called()
        self.assertTrue(any("Planning 10 Depop searches" in msg for msg in progress))
        self.assertTrue(any("similar" in msg.lower() for msg in progress))
        self.assertTrue(any("vision" in msg.lower() for msg in progress))
        self.assertGreaterEqual(len(pool["top"]), 3)
        self.assertGreaterEqual(len(pool["bottom"]), 3)
        self.assertGreaterEqual(len(pool["shoes"]), 3)

    def test_similar_crawl_stops_when_budget_runs_out(self):
        calls = []

        def slow(url, limit=SIMILAR_LIMIT):
            calls.append((url, limit))
            time.sleep(0.4)
            return []

        pools = {
            "top": [_item("black cotton shirt", "https://www.depop.com/products/t/", "top", "q", "s")],
            "bottom": [_item("black cotton jeans", "https://www.depop.com/products/b/", "bottom", "q", "s")],
            "shoes": [_item("black leather shoes", "https://www.depop.com/products/s/", "shoes", "q", "s")],
        }
        started = time.perf_counter()
        with patch("outfit.similar_items", side_effect=slow):
            _crawl_similar(pools, "Men", budget=0.2)
        elapsed = time.perf_counter() - started
        # Budget is below the 1.5s start threshold, so no seed should be fetched.
        self.assertEqual(calls, [])
        self.assertLess(elapsed, 0.5)

        calls.clear()
        started = time.perf_counter()
        with patch("outfit.similar_items", side_effect=slow):
            _crawl_similar(pools, "Men", budget=1.7)
        elapsed = time.perf_counter() - started
        # One 0.4s call can start; the next slot should see too little time left.
        self.assertEqual(len(calls), 1)
        self.assertLess(elapsed, 1.2)


if __name__ == "__main__":
    unittest.main()
