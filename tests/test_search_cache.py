"""Disk cache and concurrent search orchestration, without Playwright."""

import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import search


def _item(title: str, url: str) -> dict:
    return {
        "title": title,
        "price": "$10.00",
        "url": url,
        "image_url": "https://media-photos.depop.com/x.jpg",
        "brand": "Acme",
        "size": "M",
        "original_price": "",
    }


class SearchCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
        self.tmp.close()
        search.set_cache_path(self.tmp.name)
        self.addCleanup(lambda: Path(self.tmp.name).unlink(missing_ok=True))

    def test_put_then_get_round_trips_listings(self):
        listings = [_item("Navy blazer", "https://www.depop.com/products/a/")]
        search.search_cache_put("men's blazer", True, listings)
        cached = search.search_cache_get("men's blazer", True)
        self.assertEqual(cached, listings)

    def test_expand_flag_is_part_of_the_key(self):
        search.search_cache_put("oxford", True, [_item("A", "https://www.depop.com/products/a/")])
        self.assertIsNone(search.search_cache_get("oxford", False))

    def test_expired_rows_are_a_miss(self):
        search.search_cache_put("loafers", True, [_item("A", "https://www.depop.com/products/a/")])
        with sqlite3.connect(self.tmp.name) as conn:
            conn.execute("UPDATE search_results SET fetched_at = 0")
        self.assertIsNone(search.search_cache_get("loafers", True))

    def test_empty_results_are_not_cached(self):
        search.search_cache_put("nothing", True, [])
        self.assertIsNone(search.search_cache_get("nothing", True))

    def test_many_uses_cache_and_only_scrapes_misses(self):
        search.search_cache_put(
            "cached top", True, [_item("Cached", "https://www.depop.com/products/c/")]
        )
        scraped = []

        def fake(jobs, on_job_done=None):
            out = {}
            for index, query, expand in jobs:
                scraped.append((query, expand))
                items = [_item(query, f"https://www.depop.com/products/{index}/")]
                out[index] = items
                if on_job_done is not None:
                    on_job_done(index, query, items)
            return out

        progress = []
        with patch("search.scrape_queries_concurrent", side_effect=fake):
            results = search.search_listings_many(
                [
                    {"query": "cached top", "expand": True, "slot": "top"},
                    {"query": "fresh jeans", "expand": False, "slot": "bottom"},
                    {"query": "ralph lauren", "expand": False, "slot": "brand"},
                ],
                on_progress=progress.append,
            )

        self.assertEqual(scraped, [("fresh jeans", False), ("ralph lauren", False)])
        self.assertEqual(results[0][0]["title"], "Cached")
        self.assertEqual(results[1][0]["title"], "fresh jeans")
        self.assertTrue(any("tops" in msg and "1/1" in msg for msg in progress))
        self.assertTrue(any("bottoms" in msg for msg in progress))
        self.assertTrue(any("brands" in msg for msg in progress))
        # The miss should now be on disk for a warm hit.
        self.assertEqual(
            search.search_cache_get("fresh jeans", False)[0]["title"],
            "fresh jeans",
        )

    def test_similar_cache_round_trip(self):
        items = [_item("Like this", "https://www.depop.com/products/s/")]
        search.similar_cache_put("https://www.depop.com/products/seed/", 12, items)
        self.assertEqual(
            search.similar_cache_get("https://www.depop.com/products/seed/", 12),
            items,
        )


if __name__ == "__main__":
    unittest.main()
