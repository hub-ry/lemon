from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from swipe_deck.app import create_server
from swipe_deck.data import SwipeDeckStore


def _seed_test_env(tmp: Path) -> SwipeDeckStore:
    img_dir = tmp / "image_cache"
    img_dir.mkdir(parents=True, exist_ok=True)
    fake_jpg = b"\xff\xd8\xff\xe0" + (b"\x00" * 200) + b"\xff\xd9"
    cached_img = img_dir / "sample1.jpg"
    cached_img.write_bytes(fake_jpg)

    pf_db = tmp / "personal_finder.sqlite"
    conn = sqlite3.connect(str(pf_db))
    conn.executescript(
        """
        CREATE TABLE listings (
            listing_key TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            external_id TEXT NOT NULL,
            url TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            price REAL,
            currency TEXT NOT NULL DEFAULT 'USD',
            price_display TEXT NOT NULL DEFAULT '',
            brand TEXT NOT NULL DEFAULT '',
            size TEXT NOT NULL DEFAULT '',
            condition TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            color TEXT NOT NULL DEFAULT '',
            image_url TEXT NOT NULL DEFAULT '',
            image_cache_path TEXT NOT NULL DEFAULT '',
            source_query TEXT NOT NULL DEFAULT '',
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            raw_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE personal_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            listing_key TEXT NOT NULL,
            model_id TEXT NOT NULL,
            resolved_model TEXT,
            profile_hash TEXT NOT NULL,
            taste_prob REAL,
            sub_scores_json TEXT NOT NULL DEFAULT '{}',
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cost_usd REAL NOT NULL DEFAULT 0.0,
            latency_s REAL NOT NULL DEFAULT 0.0,
            image_status TEXT NOT NULL DEFAULT 'used',
            error TEXT,
            scored_at TEXT NOT NULL
        );
        CREATE TABLE personal_votes (
            listing_key TEXT PRIMARY KEY,
            label INTEGER NOT NULL CHECK(label IN (-1, 1)),
            note TEXT NOT NULL DEFAULT '',
            voted_at TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            brand TEXT NOT NULL DEFAULT '',
            price REAL,
            price_display TEXT NOT NULL DEFAULT '',
            size TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT '',
            url TEXT NOT NULL DEFAULT '',
            image_url TEXT NOT NULL DEFAULT ''
        );
        """
    )
    pf_rows = [
        ("vinted:101", "vinted", "101", "https://vinted.com/items/101", "Baggy Black Cargo Pants", 14.0, "$14", "Dickies", "W32", "Good", "mens baggy cargo pants", str(cached_img), "https://cdn.example/101.jpg", 0.88, 0.85, 0.90),
        ("depop:201", "depop", "201", "https://depop.com/products/201", "Vintage Dickies Cargo Pants", 20.0, "$20", "Dickies", "L", "Good", "mens baggy cargo pants", "", "https://cdn.example/201.jpg", 0.72, 0.70, 0.74),
        ("vinted:102", "vinted", "102", "https://vinted.com/items/102", "Barbour Waxed Royston Jacket", 115.0, "$115", "Barbour", "M", "Very good", "mens barbour jacket", str(cached_img), "https://cdn.example/102.jpg", 0.66, 0.71, 0.58),
        ("depop:202", "depop", "202", "https://depop.com/products/202", "Weird Patchwork Cargo Pants", 24.0, "$24", "Dickies", "W34", "Good", "mens baggy cargo pants", "", "https://cdn.example/202.jpg", 0.30, 0.62, 0.35),
        ("vinted:103", "vinted", "103", "https://vinted.com/items/103", "Washed Black Cargo Pants", 18.0, "$18", "Dickies", "W32", "Good", "mens baggy cargo pants", str(cached_img), "https://cdn.example/103.jpg", 0.81, 0.80, 0.82),
    ]
    for lk, src, eid, url, title, price, pdisp, brand, size, cond, sq, icp, iurl, tp, sv, pv in pf_rows:
        conn.execute(
            """INSERT INTO listings VALUES (?,?,?,?,?,?,'USD',?,?,?,?,'','',?,?,?,'2026-12-19T00:00:00Z','2026-12-19T00:00:00Z','{}')""",
            (lk, src, eid, url, title, price, pdisp, brand, size, cond, iurl, icp, sq),
        )
        conn.execute(
            """INSERT INTO personal_scores (listing_key, model_id, resolved_model, profile_hash, taste_prob, sub_scores_json, cost_usd, scored_at)
               VALUES (?, 'typesafe/jev-1.16', 'typesafe/jev-1.16', 'abc', ?, ?, 0.00008, '2026-12-19T01:00:00Z')""",
            (lk, tp, json.dumps({"taste_match": tp, "silhouette_vibe": sv, "price_value": pv})),
        )
    conn.commit()
    conn.close()

    st_db = tmp / "sell_tracker.sqlite"
    conn = sqlite3.connect(str(st_db))
    conn.executescript(
        """
        CREATE TABLE listings (
            listing_key TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            external_id TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            brand TEXT NOT NULL DEFAULT '',
            size TEXT NOT NULL DEFAULT '',
            condition TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            color TEXT NOT NULL DEFAULT '',
            currency TEXT NOT NULL DEFAULT 'USD',
            initial_price REAL,
            last_price REAL,
            price_display TEXT NOT NULL DEFAULT '',
            last_likes INTEGER,
            image_url TEXT NOT NULL DEFAULT '',
            image_cache_path TEXT NOT NULL DEFAULT '',
            posted_at TEXT NOT NULL,
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        );
        CREATE TABLE listing_queries (
            listing_key TEXT NOT NULL,
            source TEXT NOT NULL,
            query TEXT NOT NULL,
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            PRIMARY KEY (listing_key, query)
        );
        """
    )
    st_rows = [
        ("vinted:101", "vinted", "101", "https://vinted.com/items/101", "Baggy Black Cargo Pants", "Dickies", "W32", 14.0, 12, str(cached_img), "https://cdn.example/101.jpg", "mens baggy cargo pants"),
        ("vinted:301", "vinted", "301", "https://vinted.com/items/301", "Faded Carhartt Detroit Jacket", "Carhartt", "L", 75.0, 9, str(cached_img), "https://cdn.example/301.jpg", "mens vintage carhartt jacket"),
        ("depop:302", "depop", "302", "https://depop.com/products/302", "Canvas Carhartt Work Jacket", "Carhartt", "XL", 85.0, 4, "", "https://cdn.example/302.jpg", "mens vintage carhartt jacket"),
        ("vinted:303", "vinted", "303", "https://vinted.com/items/303", "Carhartt Chore Work Jacket", "Carhartt", "L", 95.0, 6, str(cached_img), "https://cdn.example/303.jpg", "mens vintage carhartt jacket"),
        ("depop:304", "depop", "304", "https://depop.com/products/304", "Heavy Carhartt Work Jacket", "Carhartt", "M", 105.0, 2, "", "https://cdn.example/304.jpg", "mens vintage carhartt jacket"),
        ("vinted:305", "vinted", "305", "https://vinted.com/items/305", "Loose Fit Dickies Cargo Pants", "Dickies", "W34", 22.0, 5, str(cached_img), "https://cdn.example/305.jpg", "mens baggy cargo pants"),
    ]
    for lk, src, eid, url, title, brand, size, price, likes, icp, iurl, sq in st_rows:
        conn.execute(
            """INSERT INTO listings VALUES (?,?,?,?,?,?,?,'Good','','','USD',?,?,?,?,?,?, '2026-12-19T00:00:00Z','2026-12-19T00:00:00Z','2026-12-19T00:00:00Z','active')""",
            (lk, src, eid, url, title, brand, size, price, price, "$" + str(int(price)), likes, iurl, icp),
        )
        conn.execute(
            "INSERT INTO listing_queries VALUES (?, ?, ?, '2026-12-19T00:00:00Z', '2026-12-19T00:00:00Z')",
            (lk, src, sq),
        )
    conn.commit()
    conn.close()

    cache_dir = tmp / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sc_db = cache_dir / "search.sqlite"
    conn = sqlite3.connect(str(sc_db))
    conn.execute(
        "CREATE TABLE search_results (cache_key TEXT PRIMARY KEY, query TEXT NOT NULL, expand INTEGER NOT NULL, fetched_at REAL NOT NULL, listings_json TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO search_results VALUES ('k1', 'mens baggy cargo pants', 1, 1.0, ?)",
        (
            json.dumps(
                [
                    {"title": "Dickies black cargo pants", "brand": "Dickies", "price": "$26.00", "url": "https://depop.com/products/cache1"},
                    {"title": "Dickies olive cargo pants", "brand": "Dickies", "price": "$19.00", "url": "https://depop.com/products/cache2"},
                ]
            ),
        ),
    )
    conn.commit()
    conn.close()

    return SwipeDeckStore(tmp, image_cache_dir=img_dir)


class SwipeDeckDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_merge_and_dedup(self) -> None:
        cards = self.store.get_cards(source="all", filter_mode="all")
        keys = [c["listing_key"] for c in cards]
        self.assertEqual(len(cards), 10)
        self.assertEqual(len(set(keys)), 10)
        c101 = next(c for c in cards if c["listing_key"] == "vinted:101")
        self.assertEqual(c101["likes"], 12)
        self.assertAlmostEqual(c101["jev"]["taste_prob"], 0.88)
        self.assertTrue(c101["has_local_image"])

    def test_comp_price_estimate_excludes_self_and_uses_search_cache(self) -> None:
        cards = self.store.get_cards(source="all", filter_mode="all")
        c101 = next(c for c in cards if c["listing_key"] == "vinted:101")
        est = c101["price_estimate"]
        self.assertEqual(est["comp_count"], 6)
        self.assertIn("same brand + cargo pants", est["comp_basis"])
        self.assertAlmostEqual(est["median"], 21.0)
        self.assertEqual(est["deal_status"], "below")
        self.assertEqual(est["deal_delta_pct"], -33)
        self.assertIn("33% below median", est["deal_label"])

    def test_wildcard_interleaving_20_percent(self) -> None:
        cards = self.store.get_cards(source="all", filter_mode="unrated")
        self.assertTrue(cards[4]["is_wildcard"])
        self.assertTrue(cards[9]["is_wildcard"])
        self.assertEqual(cards[0]["listing_key"], "vinted:101")

    def test_vote_and_undo_persistence(self) -> None:
        res = self.store.record_vote("vinted:101", "up")
        self.assertTrue(res["ok"])
        self.assertEqual(res["stats"]["yes"], 1)
        self.assertEqual(res["stats"]["unrated"], 9)

        conn = sqlite3.connect(str(self.store.personal_db_path))
        row = conn.execute("SELECT label, title, brand, price FROM personal_votes WHERE listing_key = 'vinted:101'").fetchone()
        log_row = conn.execute("SELECT vote, label, jev_score, comp_median_price, reverted_at FROM swipe_log WHERE listing_key = 'vinted:101'").fetchone()
        conn.close()
        self.assertEqual(row[0], 1)
        self.assertEqual(row[1], "Baggy Black Cargo Pants")
        self.assertEqual(row[2], "Dickies")
        self.assertEqual(log_row[0], "up")
        self.assertEqual(log_row[1], 1)
        self.assertAlmostEqual(log_row[2], 0.88)
        self.assertAlmostEqual(log_row[3], 21.0)
        self.assertIsNone(log_row[4])

        self.store.record_vote("vinted:101", "down")
        u1 = self.store.undo_last_vote()
        self.assertTrue(u1["ok"])
        self.assertEqual(u1["stats"]["yes"], 1)
        self.assertEqual(u1["stats"]["no"], 0)

        u2 = self.store.undo_last_vote()
        self.assertTrue(u2["ok"])
        self.assertEqual(u2["card"]["listing_key"], "vinted:101")
        self.assertIsNone(u2["card"]["vote"])
        self.assertEqual(u2["stats"]["rated"], 0)
        self.assertFalse(u2["stats"]["can_undo"])


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOCAL_NO_REDIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


class SwipeDeckHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        self.server = create_server(self.tmp, host="127.0.0.1", port=0, store=self.store)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _get_json(self, path: str) -> dict:
        with _LOCAL_OPENER.open(self.base + path) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_OPENER.open(req) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_index_and_cards_and_filters(self) -> None:
        with _LOCAL_OPENER.open(self.base + "/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Restyle them", html)
            self.assertIn('href="/deck"', html)
        with _LOCAL_OPENER.open(self.base + "/deck") as resp:
            self.assertIn(b"navOutfits", resp.read())
        with _LOCAL_OPENER.open(self.base + "/pieces/cargo.png") as resp:
            self.assertEqual(resp.getheader("Content-Type"), "image/png")

        data = self._get_json("/api/cards?source=all&filter=unrated")
        self.assertEqual(len(data["cards"]), 10)
        self.assertEqual(data["stats"]["total_cards"], 10)

        vinted_only = self._get_json("/api/cards?source=vinted&filter=unrated")
        self.assertTrue(all(c["source"] == "vinted" for c in vinted_only["cards"]))

        wild_only = self._get_json("/api/cards?source=all&filter=wildcards")
        self.assertTrue(all(c["is_wildcard"] for c in wild_only["cards"]))

    def test_image_serving_local_and_redirect(self) -> None:
        with _LOCAL_OPENER.open(self.base + "/api/image/vinted%3A101") as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("X-Image-Source"), "local-cache")
            body = resp.read()
            self.assertTrue(body.startswith(b"\xff\xd8\xff"))

        opener = _LOCAL_NO_REDIRECT_OPENER
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            opener.open(self.base + "/api/image/depop%3A201")
        self.assertEqual(ctx.exception.code, 302)
        self.assertEqual(ctx.exception.headers.get("Location"), "https://cdn.example/201.jpg")

    def test_vote_undo_and_stats_endpoints(self) -> None:
        v = self._post_json("/api/vote", {"listing_id": "vinted:101", "vote": "up"})
        self.assertTrue(v["ok"])
        self.assertEqual(v["stats"]["yes"], 1)

        s = self._get_json("/api/stats")
        self.assertEqual(s["rated"], 1)
        self.assertTrue(s["can_undo"])

        u = self._post_json("/api/undo", {})
        self.assertTrue(u["ok"])
        self.assertEqual(u["card"]["listing_key"], "vinted:101")
        self.assertEqual(u["stats"]["rated"], 0)

    def test_invalid_vote_returns_400(self) -> None:
        req = urllib.request.Request(
            self.base + "/api/vote",
            data=json.dumps({"listing_id": "vinted:101", "vote": "maybe"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _LOCAL_OPENER.open(req)
        self.assertEqual(ctx.exception.code, 400)
        try:
            body = json.loads(ctx.exception.read().decode("utf-8"))
        finally:
            ctx.exception.close()
        self.assertFalse(body.get("ok"))
        self.assertIn("error", body)





from swipe_deck.outfits import (
    OutfitComposer,
    assess_wearability,
    classify_slot,
    composer_slot,
    display_brand,
    layer_order,
    layer_tier,
    parse_size_rank,
    classify_visual_role,
    statement_balance,
    classify_silhouette,
    score_proportion_contrast,
    score_outfit,
    build_outfit_justification,
    score_sandwich,
)


def _add_liked_listing(store: SwipeDeckStore, key: str, title: str, brand: str, price: float, query: str, img: Path) -> None:
    conn = sqlite3.connect(str(store.personal_db_path))
    src, eid = key.split(":", 1)
    conn.execute(
        """INSERT INTO listings VALUES (?,?,?,?,?,?,'USD',?,?,?,?,'','',?,?,?,'2026-12-19T00:00:00Z','2026-12-19T00:00:00Z','{}')""",
        (key, src, eid, "https://example.com/" + eid, title, price, "$%g" % price, brand, "M", "Good",
         "https://cdn.example/" + eid + ".jpg", str(img), query),
    )
    conn.commit()
    conn.close()
    store.record_vote(key, "up")


class OutfitSlotClassificationTests(unittest.TestCase):
    def test_slot_keywords(self) -> None:
        cases = [
            ("Vintage 90s Carhartt Active Jacket", "jacket", "outerwear"),
            ("Barbour Waxed Royston Jacket", "waxed jacket", "outerwear"),
            ("1980s US Military M-65 Fishtail Parka with Liner", "jacket", "outerwear"),
            ("Vintage 50s Jacket Field Pile O D M-43 Liner Olive Small", "jacket", "outerwear"),
            ("Flint and Tinder Men's Quilted Waxed Shirt Jacket Grey", "waxed jacket", "outerwear"),
            ("FILA Red & Charcoal Colorblock Windbreaker Jacket", "cargo pants", "outerwear"),
            ("Cp company men's black hoodie", "jacket", "top"),
            ("Carhartt men's grey and black hoodie", "work jacket", "top"),
            ("Story mfg. men's cream and tan jumper", "sweater", "top"),
            ("Engineered Garments x Faribault Woolen Mills Olive Wool CPO Shirt M", "jacket", "top"),
            ("Story MFG Pull Over with Crochet Detail", "apparel", "top"),
            ("Kapital men's blue and white t-shirt", "shirt", "top"),
            ("y2k black faded baggy cargo pants", "cargo pants", "bottom"),
            ("Kapital Work Pants Size 1 Small Olive Green Sarouel Canvas", "pants", "bottom"),
            ("Dragon Baggy Skater Jeans Mens 38", "jeans", "bottom"),
            ("Kapital Bandana Socks One Size Blue", "apparel", "accessory"),
            ("Asics men's brown trainers", "apparel", "accessory"),
        ]
        for title, gt, expected in cases:
            with self.subTest(title=title):
                self.assertEqual(classify_slot(title, "", gt, ""), expected)

    def test_title_beats_query_derived_type(self) -> None:
        self.assertEqual(classify_slot("FILA Windbreaker Jacket", "FILA", "cargo pants", "mens baggy cargo pants"), "outerwear")


class OutfitComposerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        img = self.tmp / "image_cache" / "sample1.jpg"
        for key in ("vinted:101", "depop:201", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        self.store.record_vote("vinted:103", "down")
        extra = [
            ("vinted:401", "Engineered Garments Wool Jacket", "Engineered Garments", 180.0, "mens engineered garments jacket"),
            ("vinted:402", "Vintage Military Liner Jacket", "Alpha Industries", 40.0, "mens vintage military liner jacket"),
            ("depop:403", "Story mfg. Crochet Pullover", "Story Mfg.", 120.0, "mens story mfg"),
            ("depop:404", "Kapital Boro Shirt", "Kapital", 150.0, "mens kapital"),
            ("vinted:405", "Carhartt Thermal Lined Hoodie", "Carhartt", 45.0, "mens washed black detroit work jacket"),
            ("vinted:406", "Kapital Wide Leg Jeans", "Kapital", 140.0, "mens kapital"),
            ("depop:407", "Baggy Skater Jeans", "Empyre", 18.0, "mens faded black baggy denim"),
            ("depop:408", "Kapital Bandana Socks", "Kapital", 25.0, "mens kapital"),
            ("vinted:409", "Adidas Tang Frog Button Jacket", "Adidas", 120.0, "adidas tang frog button jacket"),
        ]
        for key, title, brand, price, query in extra:
            _add_liked_listing(self.store, key, title, brand, price, query, img)
        self.db_path = self.tmp / "swipe_deck_outfits.sqlite"
        self.composer = OutfitComposer(self.store, db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_slots_group_liked_and_exclude_muted(self) -> None:
        data = self.composer.get_slots()
        self.assertEqual(data["liked_total"], 13)
        self.assertEqual(data["muted_excluded_count"], 1)
        self.assertEqual(data["counts"], {"outerwear": 5, "top": 2, "bottom": 4, "accessory": 1})
        keys = {it["listing_key"] for s in data["slots"].values() for it in s}
        self.assertNotIn("vinted:103", keys)
        self.assertNotIn("vinted:409", keys)
        for s, items in data["slots"].items():
            for it in items:
                self.assertEqual(it["slot"], s)
                self.assertTrue(it["image_endpoint"].startswith("/api/image/"))

    def test_generate_reserves_wildcards_and_is_deterministic(self) -> None:
        g1 = self.composer.generate(count=6, seed=0)
        g2 = self.composer.generate(count=6, seed=0)
        self.assertEqual(g1["count"], 6)
        self.assertEqual(g1["wildcard_count"], 2)
        self.assertEqual([o["outfit_id"] for o in g1["outfits"]], [o["outfit_id"] for o in g2["outfits"]])
        self.assertEqual([o["is_wildcard"] for o in g1["outfits"]], [False, False, False, False, True, True])
        for o in g1["outfits"]:
            for core in ("top", "bottom"):
                self.assertIn(core, o["items"])
            if "outerwear" not in o["items"]:
                self.assertEqual(o["fit_kind"], "two_piece")
                self.assertIsNone(o["outerwear"])
            self.assertAlmostEqual(o["total_price"], round(sum(it["price"] for it in o["items"].values()), 2))
            self.assertTrue(o["title"])
            self.assertTrue(o["rationale"])
            for it in o["items"].values():
                self.assertNotIn("tang", it["title"].lower())
        self.assertEqual(self.composer.generate(count=4)["wildcard_count"], 1)

    def test_generate_respects_locks(self) -> None:
        top_key = self.composer.get_slots()["slots"]["top"][1]["listing_key"]
        g = self.composer.generate(count=6, seed=2, locks={"top": top_key})
        self.assertTrue(g["outfits"])
        for o in g["outfits"]:
            self.assertEqual(o["items"]["top"]["listing_key"], top_key)

    def test_save_list_delete_crud_uses_dedicated_db(self) -> None:
        slots = self.composer.get_slots()["slots"]
        items = {s: slots[s][0]["listing_key"] for s in ("outerwear", "top", "bottom")}
        saved = self.composer.save_outfit({"title": "Test fit", "vibe": "Rugged Workwear", "items": items})
        self.assertTrue(self.db_path.exists())
        listed = self.composer.list_saved()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["id"], saved["id"])
        self.assertEqual(set(listed[0]["items"]), {"outerwear", "top", "bottom"})
        self.assertGreater(listed[0]["total_price"], 0)
        with self.assertRaises(ValueError):
            self.composer.save_outfit({"items": {"top": "vinted:doesnotexist"}})
        with self.assertRaises(ValueError):
            self.composer.save_outfit({"items": {}})
        self.assertTrue(self.composer.delete_outfit(saved["id"]))
        self.assertFalse(self.composer.delete_outfit(saved["id"]))
        self.assertEqual(self.composer.list_saved(), [])
        conn = sqlite3.connect(str(self.store.personal_db_path))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        self.assertNotIn("saved_outfits", tables)

    def test_score_without_api_key_is_graceful(self) -> None:
        res = self.composer.score_with_jev({"top": "depop:404"}, api_key=None)
        self.assertFalse(res["ok"])
        self.assertIn("OPENROUTER_API_KEY", res["error"])

    def test_score_with_fake_transport_sends_photos(self) -> None:
        captured: dict = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({
                    "model": "typesafe/jev-1.16",
                    "answers": {
                        "silhouette_coherence": {"noul": 0.8},
                        "overall_fit": {"noul": 0.7},
                        "palette_harmony": {"noul": 0.6},
                    },
                    "usage": {"cost": 0.0001},
                }).encode()

        def fake_urlopen(req, timeout=0):
            captured["payload"] = json.loads(req.data.decode())
            captured["auth"] = req.headers.get("Authorization")
            return _Resp()

        slots = self.composer.get_slots()["slots"]
        items = {s: slots[s][0]["listing_key"] for s in ("outerwear", "top", "bottom")}
        res = self.composer.score_with_jev(items, api_key="test-key", urlopen_fn=fake_urlopen)
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["fit_score"], 0.7, places=3)
        self.assertEqual(captured["payload"]["model"], "typesafe/jev-1.16")
        self.assertTrue(captured["auth"].startswith("Bearer "))
        self.assertGreaterEqual(res["images_used"], 1)


class OutfitHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        img = self.tmp / "image_cache" / "sample1.jpg"
        for key in ("vinted:101", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        for key, title, brand, price, query in [
            ("depop:403", "Story mfg. Crochet Pullover", "Story Mfg.", 120.0, "mens story mfg"),
            ("vinted:405", "Carhartt Thermal Lined Hoodie", "Carhartt", 45.0, "mens carhartt"),
            ("vinted:406", "Kapital Wide Leg Jeans", "Kapital", 140.0, "mens kapital"),
            ("vinted:402", "Vintage Military Liner Jacket", "Alpha Industries", 40.0, "mens vintage military liner jacket"),
        ]:
            _add_liked_listing(self.store, key, title, brand, price, query, img)
        self.server = create_server(self.tmp, host="127.0.0.1", port=0, store=self.store)
        self.server.outfits.db_path = self.tmp / "swipe_deck_outfits.sqlite"
        self.server.outfits._ensure_table()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _json(self, path: str, payload: dict | None = None, method: str | None = None) -> tuple[int, dict]:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method or ("POST" if data is not None else "GET"))
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with _LOCAL_OPENER.open(req) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode())

    def test_outfits_endpoints_and_existing_routes(self) -> None:
        with _LOCAL_OPENER.open(self.base + "/") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("Lemon", resp.read().decode())
        for path in ("/deck", "/outfits"):
            with _LOCAL_OPENER.open(self.base + path) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("outfitsView", resp.read().decode())
        status, cards = self._json("/api/cards?source=all&filter=all")
        self.assertEqual(status, 200)
        self.assertEqual(len(cards["cards"]), 14)

        status, slots = self._json("/api/outfits/slots")
        self.assertEqual(status, 200)
        self.assertEqual(slots["counts"]["top"], 1)

        status, gen = self._json("/api/outfits/generate?count=6")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(gen["count"], 1)

        outfit = gen["outfits"][0]
        status, saved = self._json("/api/outfits/save", {"title": outfit["title"], "items": outfit["items"]})
        self.assertEqual(status, 200)
        oid = saved["saved"]["id"]
        status, listed = self._json("/api/outfits/saved")
        self.assertEqual(listed["count"], 1)
        status, deleted = self._json("/api/outfits/%d" % oid, method="DELETE")
        self.assertEqual(status, 200)
        self.assertTrue(deleted["ok"])
        status, missing = self._json("/api/outfits/%d" % oid, method="DELETE")
        self.assertEqual(status, 404)
        status, bad = self._json("/api/outfits/save", {"items": {}})
        self.assertEqual(status, 400)


class OutfitLayerOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        img = self.tmp / "image_cache" / "sample1.jpg"
        for key in ("vinted:101", "depop:201", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        extra = [
            ("vinted:401", "Engineered Garments Wool Jacket", "Engineered Garments", 180.0, "mens engineered garments jacket"),
            ("depop:403", "Story mfg. Crochet Pullover", "Story Mfg.", 120.0, "mens story mfg"),
            ("depop:404", "Kapital Boro Shirt", "Kapital K", 150.0, "mens kapital"),
            ("vinted:405", "Carhartt Thermal Lined Hoodie", "Carhartt", 45.0, "mens washed black detroit work jacket"),
            ("depop:tony-full-zip-goggle-hoodie", "Cp company men's black hoodie", "CP Company", 60.0, "mens hoodie"),
            ("vinted:406", "Kapital Wide Leg Jeans", "Kapital", 140.0, "mens kapital"),
            ("depop:407", "Baggy Skater Jeans", "Empyre", 18.0, "mens faded black baggy denim"),
        ]
        for key, title, brand, price, query in extra:
            _add_liked_listing(self.store, key, title, brand, price, query, img)
        self.composer = OutfitComposer(self.store, db_path=self.tmp / "swipe_deck_outfits.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_layer_tier_classification(self) -> None:
        self.assertEqual(layer_tier({"title": "Kapital men's blue and white t-shirt"}, "top"), "base")
        self.assertEqual(layer_tier({"title": "Story mfg. men's cream and tan jumper"}, "top"), "mid")
        self.assertEqual(layer_tier({"title": "Story MFG Pull Over with Crochet Detail"}, "top"), "mid")
        self.assertEqual(layer_tier({"title": "Engineered Garments x Faribault Woolen Mills Olive Wool CPO Shirt M"}, "top"), "mid")
        self.assertEqual(layer_tier({"title": "Barbour men's black jacket"}, "outerwear"), "outer")
        self.assertEqual(
            layer_tier({"title": "Carhartt men's grey and black hoodie", "listing_key": "depop:tony-vintage-cahartt-thermal-lined-faded"}, "top"),
            "outer",
        )
        self.assertEqual(
            layer_tier({"title": "Cp company men's black hoodie", "listing_key": "depop:jas-cp-company-full-zip-goggle-hoodie"}, "top"),
            "outer",
        )
        self.assertEqual(layer_tier({"title": "Champion men's black hoodie"}, "top"), "mid")

    def test_heavy_hoodies_move_to_outerwear_slot(self) -> None:
        self.assertEqual(composer_slot({"title": "Carhartt Thermal Lined Hoodie", "listing_key": "vinted:405"}), "outerwear")
        self.assertEqual(composer_slot({"title": "Cp company men's black hoodie", "listing_key": "depop:tony-full-zip-goggle-hoodie"}), "outerwear")
        self.assertEqual(composer_slot({"title": "Story mfg. Crochet Pullover"}), "top")
        slots = self.composer.get_slots()["slots"]
        outer_keys = {it["listing_key"] for it in slots["outerwear"]}
        top_keys = {it["listing_key"] for it in slots["top"]}
        self.assertIn("vinted:405", outer_keys)
        self.assertIn("depop:tony-full-zip-goggle-hoodie", outer_keys)
        self.assertNotIn("vinted:405", top_keys)
        self.assertTrue(top_keys, "top slot must not be starved")

    def test_size_rank_parsing(self) -> None:
        for size, expected in (("XS", 1), ("S", 2), ("M", 3), ("L", 4), ("XL", 5), ("XXL", 6), ("3XL", 7)):
            self.assertEqual(parse_size_rank(size, "top"), expected, size)
        self.assertEqual(parse_size_rank("W34", "bottom"), 4)
        self.assertEqual(parse_size_rank('32"', "bottom"), 3)
        self.assertEqual(parse_size_rank("W30", "bottom"), 2)
        self.assertEqual(parse_size_rank('40"', "bottom"), 5)
        self.assertIsNone(parse_size_rank("6", "outerwear"))
        self.assertIsNone(parse_size_rank("US 9", "accessory"))
        self.assertIsNone(parse_size_rank("", "top"))

    def test_size_compatibility_and_layer_order_checks(self) -> None:
        jacket_m = {"title": "American vintage jacket", "size": "M", "slot": "outerwear"}
        hoodie_xxl = {"title": "Carhartt thermal lined hoodie", "size": "XXL", "slot": "top"}
        bad = assess_wearability({"outerwear": jacket_m, "top": hoodie_xxl, "bottom": {"title": "jeans", "size": "W34"}})
        self.assertTrue(bad["layer_order_violation"])
        self.assertTrue(bad["top_larger_than_outerwear"])
        self.assertFalse(bad["valid_wearable"])

        tee_m = {"title": "Story mfg. t-shirt", "size": "M"}
        good = assess_wearability({"outerwear": jacket_m, "top": tee_m, "bottom": {"title": "jeans", "size": "W32"}})
        self.assertTrue(good["valid_wearable"], good)

        tee_xl = {"title": "Story mfg. t-shirt", "size": "XL"}
        bigger_top = assess_wearability({"outerwear": jacket_m, "top": tee_xl, "bottom": {"title": "jeans", "size": "W32"}})
        self.assertTrue(bigger_top["top_larger_than_outerwear"])
        self.assertFalse(bigger_top["layer_order_violation"])

        jacket_3xl = {"title": "jacket", "size": "3XL"}
        gap = assess_wearability({"outerwear": jacket_3xl, "top": tee_m, "bottom": {"title": "pants", "size": "W30"}})
        self.assertGreater(gap["upper_lower_gap"], 2)
        self.assertTrue(gap["size_mismatch"])

        order = layer_order({"outerwear": jacket_m, "top": {"title": "Story mfg. jumper", "size": "L"}})
        self.assertEqual([x["label"] for x in order], ["Mid", "Outer"])
        self.assertEqual([x["slot"] for x in order], ["top", "outerwear"])

    def test_generate_outputs_layer_order_and_wearable_fits(self) -> None:
        g = self.composer.generate(count=6, seed=0)
        self.assertTrue(g["outfits"])
        for o in g["outfits"]:
            self.assertIn("layer_order", o)
            self.assertTrue(o["layer_order_summary"])
            self.assertEqual(o["layer_order_summary"], " → ".join(x["label"] for x in o["layer_order"]))
            self.assertIn("wearability", o)
            self.assertTrue(o["wearability"]["valid_wearable"], o["wearability"])
            self.assertNotEqual(o["items"].get("top", {}).get("listing_key"), "vinted:405")
            for it in o["items"].values():
                self.assertIn("layer_tier", it)
                self.assertIn("size_rank", it)
                self.assertNotEqual(it["brand"], "Kapital K")
        self.assertEqual(display_brand("Kapital K"), "Kapital")
        slots = self.composer.get_slots()["slots"]
        self.assertTrue(all(it["brand"] != "Kapital K" for s in slots.values() for it in s))


class OutfitAnchorStatementTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        img = self.tmp / "image_cache" / "sample1.jpg"
        for key in ("vinted:101", "depop:201", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        extra = [
            ("vinted:401", "Engineered Garments Wool Jacket", "Engineered Garments", 180.0, "mens engineered garments jacket"),
            ("vinted:402", "Vintage Military Liner Jacket", "Alpha Industries", 40.0, "mens vintage military liner jacket"),
            ("depop:403", "Story mfg. Crochet Pullover", "Story Mfg.", 120.0, "mens story mfg"),
            ("depop:404", "Kapital Boro Shirt", "Kapital", 150.0, "mens kapital"),
            ("vinted:406", "Kapital Wide Leg Jeans", "Kapital", 140.0, "mens kapital"),
            ("depop:407", "Baggy Skater Jeans", "Empyre", 18.0, "mens faded black baggy denim"),
            ("depop:408", "Kapital Bandana Socks", "Kapital", 25.0, "mens kapital"),
            ("vinted:410", "Barbour Bedale Wax Jacket Olive", "Barbour", 150.0, "mens barbour jacket"),
            ("vinted:411", "Carhartt Detroit Jacket Black", "Carhartt", 80.0, "mens vintage carhartt jacket"),
            ("vinted:412", "Engineered Garments Madras Jacket", "Engineered Garments", 200.0, "mens engineered garments jacket"),
            ("vinted:413", "Plain Navy Oxford Shirt", "Brooks Brothers", 30.0, "mens dark academia oxford button down shirt"),
            ("vinted:414", "Red Plaid Flannel Shirt", "IZOD", 20.0, "mens dark academia oxford button down shirt"),
            ("vinted:415", "Baggy Tan Cargo Pants", "Wrangler", 25.0, "mens baggy cargo pants"),
            ("vinted:416", "Black Baggy Jeans", "Empyre", 20.0, "mens faded black baggy denim"),
            ("vinted:417", "Olive Cargo Pants", "Dickies", 22.0, "mens baggy cargo pants"),
            ("vinted:418", "Kapital Sarouel Work Pants Olive", "Kapital", 160.0, "mens kapital"),
        ]
        for key, title, brand, price, query in extra:
            _add_liked_listing(self.store, key, title, brand, price, query, img)
        self.composer = OutfitComposer(self.store, db_path=self.tmp / "swipe_deck_outfits.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_anchor_vs_statement_classification(self) -> None:
        anchors = [
            ("Vintage Carhartt Work Jacket", "Carhartt"),
            ("Barbour Bedale Wax Jacket Olive", "Barbour"),
            ("Barbour men's black jacket", "Barbour"),
            ("y2k black faded baggy cargo pants", "Other"),
            ("Kapital men's black jacket", "Kapital"),
            ("Story mfg. men's black t-shirt", "Story mfg."),
            ("Brooks brothers men's navy shirt", "Brooks Brothers"),
        ]
        statements = [
            ("Mens Engineered Garments Madras Jacket", "Engineered Garments"),
            ("Engineered Garments Men's Houndstooth Wool Jacket", "Engineered Garments"),
            ("Story MFG Pull Over with Crochet Detail", "Story mfg."),
            ("Kapital Boro Shirt", "Kapital"),
            ("Levi's Premium 501 Original Patchwork Jeans", "Levi's"),
            ("Dragon Baggy Skater Jeans Gray Embroidered", "Dragon"),
            ("Vintage US Army Camo Field Jacket", "US"),
            ("IZOD long sleeve plaid button down shirt red blue check", "IZOD"),
            ("Polo Ralph Lauren Striped Button Down Shirt", "Ralph Lauren"),
            ("Vintage Y2K Schott Pro ESP Armored Mesh Motorcycle Jacket", "Schott"),
            ("Kapital Work Pants Olive Green Sarouel Canvas", "Kapital"),
            ("FILA Red & Charcoal Colorblock Windbreaker Jacket", "FILA"),
            ("Kapital Bandana Socks One Size Blue", "Kapital"),
        ]
        for title, brand in anchors:
            with self.subTest(title=title):
                res = classify_visual_role({"title": title, "brand": brand})
                self.assertEqual(res["role"], "anchor", res)
                self.assertEqual(res["statement_signals"], [])
        for title, brand in statements:
            with self.subTest(title=title):
                res = classify_visual_role({"title": title, "brand": brand})
                self.assertEqual(res["role"], "statement", res)
                self.assertTrue(res["statement_signals"])
        slug = classify_visual_role(
            {"title": "Cp company men's black hoodie", "brand": "CP Company", "listing_key": "depop:x-cp-company-full-zip-goggle-hoodie-f515"}
        )
        self.assertEqual(slug["role"], "statement")

    def test_statement_balance_fields(self) -> None:
        anchor = {"title": "Carhartt jacket", "visual_role": "anchor"}
        stmt = {"title": "Boro shirt", "visual_role": "statement"}
        one = statement_balance({"outerwear": anchor, "top": stmt, "bottom": anchor})
        self.assertEqual((one["statement_count"], one["hero_slot"], one["statement_clash"]), (1, "top", False))
        two = statement_balance({"outerwear": stmt, "top": stmt, "bottom": anchor})
        self.assertEqual((two["statement_count"], two["hero_slot"], two["statement_clash"]), (2, None, True))
        zero = statement_balance({"outerwear": anchor, "top": anchor, "bottom": anchor})
        self.assertEqual((zero["statement_count"], zero["hero_slot"]), (0, None))

    def test_generate_caps_statement_pieces_and_labels_roles(self) -> None:
        slots = self.composer.get_slots()["slots"]
        for s, items in slots.items():
            for it in items:
                self.assertIn(it["visual_role"], ("statement", "anchor"))
        for count in (6, 50):
            g = self.composer.generate(count=count, seed=0)
            self.assertTrue(g["outfits"])
            self.assertEqual(g["max_statements_per_fit"], 1)
            for o in g["outfits"]:
                self.assertLessEqual(o["statement_count"], 1, o["title"])
                self.assertFalse(o["statement_clash"])
                self.assertTrue(o["wearability"]["valid_wearable"])
                stmt_slots = [s for s, it in o["items"].items() if it["visual_role"] == "statement"]
                self.assertEqual(o["statement_count"], len(stmt_slots))
                self.assertEqual(o["hero_slot"], stmt_slots[0] if len(stmt_slots) == 1 else None)
                if o["is_wildcard"] and any(
                    it["visual_role"] == "statement" for s in slots.values() for it in s
                ):
                    self.assertEqual(o["statement_count"], 1, "wildcard fit should showcase one hero piece")

    def test_batch_spreads_across_bottoms_and_families(self) -> None:
        slots = self.composer.get_slots()["slots"]
        n_bottoms = len(slots["bottom"])
        g = self.composer.generate(count=min(50, max(6, n_bottoms)), seed=0)
        bottoms = [o["items"]["bottom"]["listing_key"] for o in g["outfits"] if "bottom" in o["items"]]
        counts: dict[str, int] = {}
        for b in bottoms:
            counts[b] = counts.get(b, 0) + 1
        self.assertGreaterEqual(len(counts), min(len(bottoms), n_bottoms))
        self.assertLessEqual(max(counts.values()), 2)
        fams = {o["metrics"]["dominant_family"] for o in g["outfits"]}
        self.assertGreaterEqual(len(fams), 2)


class OutfitProportionAndTwoPieceTests(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        img = self.tmp / "image_cache" / "sample1.jpg"
        for key in ("vinted:101", "depop:201", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        extra = [
            ("depop:fitted-tee", "Fitted White Ribbed T-Shirt", "Uniqlo", 20.0, "mens tee"),
            ("depop:baggy-hoodie-top", "Oversized Baggy Heavyweight Hoodie", "Other", 30.0, "mens hoodie"),
            ("depop:stacy-trousers", "Stacy Adams Pleated Wide Trousers Black", "Stacy Adams", 34.0, "mens pleated trousers"),
            ("depop:puffer-long", "Long Oversized Puffer Parka Coat", "Other", 60.0, "mens parka"),
            ("depop:detroit-crop", "Carhartt Detroit Jacket Brown", "Carhartt", 80.0, "mens carhartt detroit jacket"),
            ("depop:wide-denim", "Baggy Wide Leg Jeans", "Empyre", 22.0, "mens baggy denim"),
        ]
        for key, title, brand, price, query in extra:
            _add_liked_listing(self.store, key, title, brand, price, query, img)
        self.composer = OutfitComposer(self.store, db_path=self.tmp / "swipe_deck_outfits.sqlite")
        slots = self.composer.get_slots()["slots"]
        self.by_key = {it["listing_key"]: it for s in slots.values() for it in s}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_silhouette_classification(self) -> None:
        self.assertEqual(classify_silhouette({"title": "Fitted White Ribbed T-Shirt"}, "top"), "fitted_or_cropped")
        self.assertEqual(classify_silhouette({"title": "Kapital men's blue and white t-shirt"}, "top"), "fitted_or_cropped")
        self.assertEqual(classify_silhouette({"title": "Boxy Cropped Tee"}, "top"), "fitted_or_cropped")
        self.assertEqual(classify_silhouette({"title": "Oversized Baggy Heavyweight Hoodie"}, "top"), "oversized_baggy")
        self.assertEqual(classify_silhouette({"title": "H&M Flannel Shirt Relaxed Fit"}, "top"), "oversized_baggy")
        self.assertEqual(classify_silhouette({"title": "Stacy Adams Pleated Wide Trousers"}, "bottom"), "wide_or_baggy")
        self.assertEqual(
            classify_silhouette({"title": "Stacy adams men's black trousers", "listing_key": "depop:x-vtg-pleated-black-slacks"}, "bottom"),
            "wide_or_baggy",
        )
        self.assertEqual(classify_silhouette({"title": "Slim Tapered Jeans"}, "bottom"), "slim_or_straight")
        self.assertEqual(classify_silhouette({"title": "Carhartt Detroit Jacket"}, "outerwear"), "cropped_or_boxy")
        self.assertEqual(classify_silhouette({"title": "Wool Bomber Jacket"}, "outerwear"), "cropped_or_boxy")
        self.assertEqual(classify_silhouette({"title": "Long Oversized Puffer Parka Coat"}, "outerwear"), "long_or_bulky")

    def test_big_pants_little_shirt_beats_baggy_on_baggy(self) -> None:
        tee = self.by_key["depop:fitted-tee"]
        baggy_top = self.by_key["depop:baggy-hoodie-top"]
        trousers = self.by_key["depop:stacy-trousers"]
        good = score_proportion_contrast(tee, trousers, None)
        bad = score_proportion_contrast(baggy_top, trousers, None)
        self.assertEqual(good["proportion_tag"], "Big pants, little shirt")
        self.assertGreaterEqual(good["proportion_score"], 0.08)
        self.assertLessEqual(bad["proportion_score"], -0.10)
        self.assertGreaterEqual(good["proportion_score"] - bad["proportion_score"], 0.18)
        good_fit = score_outfit({"top": tee, "bottom": trousers})
        bad_fit = score_outfit({"top": baggy_top, "bottom": trousers})
        self.assertGreater(good_fit["score"], bad_fit["score"] + 0.15)

    def test_two_piece_clean_pair_beats_bulky_outerwear_version(self) -> None:
        tee = self.by_key["depop:fitted-tee"]
        trousers = self.by_key["depop:stacy-trousers"]
        puffer = self.by_key["depop:puffer-long"]
        two = score_outfit({"top": tee, "bottom": trousers})
        bulky = score_outfit({"outerwear": puffer, "top": tee, "bottom": trousers})
        self.assertGreater(two["score"], bulky["score"])

        g = self.composer.generate(count=20, seed=0)
        self.assertGreater(g["two_piece_count"], 0, "2-piece fits should be generated")
        self.assertGreater(g["three_piece_count"], 0, "3-piece fits should still be generated")
        ids = {}
        for o in g["outfits"]:
            ids[(o["items"]["top"]["listing_key"], o["items"]["bottom"]["listing_key"],
                 o["items"].get("outerwear", {}).get("listing_key"))] = o["index"]
        pair2 = ids.get(("depop:fitted-tee", "depop:stacy-trousers", None))
        pair3 = ids.get(("depop:fitted-tee", "depop:stacy-trousers", "depop:puffer-long"))
        if pair2 is not None and pair3 is not None:
            self.assertLess(pair2, pair3)
        for o in g["outfits"]:
            self.assertLessEqual(o["statement_count"], 1)
            for it in o["items"].values():
                hay = (it["title"] + " " + it["brand"]).lower()
                for term in ("fireman", "tang", "frog button", "pacsun", "pac sun", "zara"):
                    self.assertNotIn(term, hay)
        for o in g["outfits"]:
            if o["fit_kind"] == "two_piece":
                self.assertEqual(o["fit_badge"], "2-Piece · No Outerwear")
                self.assertNotIn("outerwear", o["items"])


class OutfitRegisterAndJustificationTests(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)
        img = self.tmp / "image_cache" / "sample1.jpg"
        for key in ("vinted:101", "depop:201", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        extra = [
            ("depop:fitted-tee", "Fitted White Ribbed T-Shirt", "Uniqlo", 20.0, "mens tee"),
            ("depop:dress-shirt", "Blue Striped Button Down Dress Shirt", "Brooks Brothers", 25.0, "mens oxford button down shirt"),
            ("depop:pleated-trousers", "Stacy Adams Pleated Wide Trousers Black", "Stacy Adams", 34.0, "mens pleated trousers"),
            ("depop:tommy-tee", "Tommy Hilfiger White T-Shirt", "Tommy Hilfiger", 7.0, "mens tee"),
            ("depop:dockers-trousers", "Dockers Pleated Trousers Khaki", "Dockers", 20.0, "mens pleated trousers"),
            ("depop:detroit", "Carhartt Detroit Jacket Brown", "Carhartt", 80.0, "mens carhartt detroit jacket"),
            ("depop:wide-denim", "Baggy Wide Leg Jeans", "Empyre", 22.0, "mens baggy denim"),
        ]
        for key, title, brand, price, query in extra:
            _add_liked_listing(self.store, key, title, brand, price, query, img)
        self.composer = OutfitComposer(self.store, db_path=self.tmp / "swipe_deck_outfits.sqlite")
        slots = self.composer.get_slots()["slots"]
        self.by_key = {it["listing_key"]: it for s in slots.values() for it in s}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_every_fit_has_piece_specific_justification(self) -> None:
        g = self.composer.generate(count=20, seed=0)
        self.assertTrue(g["outfits"])
        for o in g["outfits"]:
            j = o.get("justification")
            self.assertIsInstance(j, str)
            self.assertGreater(len(j.strip()), 40, o["title"])
            self.assertEqual(j.count(". ") + (1 if j.endswith(".") else 0), 3, j)
            self.assertIn("Caveat:", j)
            names = []
            for it in o["items"].values():
                b = display_brand(it.get("brand") or "")
                if b and b.lower() not in ("other",):
                    names.append(b.lower())
            self.assertTrue(any(n in j.lower() for n in names) or not names, (j, names))
            self.assertIn("register_tags", o)

    def test_casual_tee_beats_dress_button_down_with_pleated_trousers(self) -> None:
        tee = self.by_key["depop:fitted-tee"]
        dress = self.by_key["depop:dress-shirt"]
        trousers = self.by_key["depop:pleated-trousers"]
        casual = score_outfit({"top": tee, "bottom": trousers})
        office = score_outfit({"top": dress, "bottom": trousers})
        self.assertTrue(office["office_drift"])
        self.assertIn("Drifts dressy / office", " ".join(office["register_tags"]))
        self.assertFalse(casual["office_drift"])
        self.assertTrue(casual["high_low_casual"])
        self.assertGreater(casual["score"], office["score"])
        self.assertIn("office", build_outfit_justification({"top": dress, "bottom": trousers}, office).lower())

    def test_mall_preppy_all_anchor_fit_is_penalised(self) -> None:
        tommy = self.by_key["depop:tommy-tee"]
        dockers = self.by_key["depop:dockers-trousers"]
        sc = score_outfit({"top": tommy, "bottom": dockers})
        self.assertTrue(sc["mall_preppy"])
        self.assertLess(sc["register_score"], 0.0)
        detroit = self.by_key["depop:detroit"]
        jeans = self.by_key["depop:wide-denim"]
        grounded = score_outfit({"outerwear": detroit, "top": tommy, "bottom": jeans})
        self.assertFalse(grounded["mall_preppy"])


class OutfitSandwichAndLiveRegisterTests(unittest.TestCase):

    @staticmethod
    def _live():
        fixtures = {
            "depop:thetravelicgmerchant-vtg-pleated-black-slacks-dress-1093": {
                "listing_key": "depop:thetravelicgmerchant-vtg-pleated-black-slacks-dress-1093",
                "title": "Stacy Adams vtg pleated black slacks dress pants",
                "brand": "Stacy Adams",
                "price": 24.0,
                "size": "34",
                "source_query": "mens pleated black trousers",
            },
            "vinted:8781186857": {
                "listing_key": "vinted:8781186857",
                "title": "Abercrombie & Fitch Men's Striped Button Down Shirt",
                "brand": "Abercrombie & Fitch",
                "price": 18.0,
                "size": "L",
                "source_query": "mens button down shirt",
            },
            "depop:stifledxvzntage-the-story-so-far-self-817a": {
                "listing_key": "depop:stifledxvzntage-the-story-so-far-self-817a",
                "title": "The Story So Far Self Titled Vintage Band T-Shirt",
                "brand": "Other",
                "price": 28.0,
                "size": "L",
                "source_query": "vintage band tee",
            },
            "depop:dinotdreds-story-mfg-size-xl-cream-3e9f": {
                "listing_key": "depop:dinotdreds-story-mfg-size-xl-cream-3e9f",
                "title": "Story mfg. men's white and cream t-shirt",
                "brand": "Story mfg.",
                "price": 55.0,
                "size": "XL",
                "source_query": "mens story mfg",
            },
            "depop:tbfigot8t-story-mfg-white-t-shirt-with-1155": {
                "listing_key": "depop:tbfigot8t-story-mfg-white-t-shirt-with-1155",
                "title": "Story mfg. white t-shirt with hand-dyed graphic",
                "brand": "Story mfg.",
                "price": 52.0,
                "size": "L",
                "source_query": "mens story mfg",
            },
        }
        return None, fixtures

    def test_sandwich_fit_penalised_and_tagged(self) -> None:
        jacket = {"listing_key": "x:j", "title": "Carhartt tan and brown jacket", "brand": "Carhartt", "price": 115.0}
        top = {"listing_key": "x:t", "title": "Story MFG Pull Over with Crochet Detail", "brand": "Story mfg.", "price": 200.0}
        pants = {"listing_key": "x:b", "title": "Wrangler men's tan and brown trousers", "brand": "Wrangler", "price": 15.0}
        fit = {"outerwear": jacket, "top": top, "bottom": pants}
        sw = score_sandwich(fit)
        self.assertTrue(sw["sandwich_fit"])
        self.assertLess(sw["sandwich_score"], 0.0)
        sc = score_outfit(fit)
        self.assertTrue(sc["sandwich_fit"])
        self.assertIn("Sandwich fit", " ".join(sc["register_tags"]))
        self.assertIn("Caveat:", build_outfit_justification(fit, sc))
        bj = {"listing_key": "x:bj", "title": "Black wool jacket", "brand": "Other", "price": 60.0}
        bt = {"listing_key": "x:bt", "title": "Black t-shirt", "brand": "Other", "price": 20.0}
        bp = {"listing_key": "x:bp", "title": "Black baggy jeans", "brand": "Other", "price": 30.0}
        wt = {"listing_key": "x:wt", "title": "White t-shirt", "brand": "Other", "price": 20.0}
        both = score_sandwich({"outerwear": bj, "top": bt, "bottom": bp})
        plain = score_sandwich({"outerwear": bj, "top": wt, "bottom": bp})
        self.assertTrue(both["sandwich_fit"] and plain["sandwich_fit"])
        self.assertLess(both["sandwich_score"], plain["sandwich_score"])
        contrast = score_sandwich({"outerwear": bj, "top": bt, "bottom": pants})
        self.assertFalse(contrast["sandwich_fit"])
        self.assertEqual(contrast["sandwich_score"], 0.0)
        self.assertFalse(score_sandwich({"top": bt, "bottom": bp})["sandwich_fit"])

    def test_live_casual_tee_beats_button_down_with_stacy_adams(self) -> None:
        comp, by = self._live()
        stacy = by.get("depop:thetravelicgmerchant-vtg-pleated-black-slacks-dress-1093")
        af = by.get("vinted:8781186857")
        story = by.get("depop:stifledxvzntage-the-story-so-far-self-817a")
        if not (stacy and af and story):
            self.skipTest("live listings not present")
        office = score_outfit({"top": af, "bottom": stacy})
        casual = score_outfit({"top": story, "bottom": stacy})
        self.assertTrue(office["office_drift"])
        self.assertGreater(casual["score"], office["score"])

    def test_live_white_story_tee_beats_button_down_with_stacy_adams(self) -> None:
        comp, by = self._live()
        stacy = by.get("depop:thetravelicgmerchant-vtg-pleated-black-slacks-dress-1093")
        af = by.get("vinted:8781186857")
        whites = [by[k] for k in ("depop:dinotdreds-story-mfg-size-xl-cream-3e9f", "depop:tbfigot8t-story-mfg-white-t-shirt-with-1155") if k in by]
        if not (stacy and af and whites):
            self.skipTest("live listings not present")
        office = score_outfit({"top": af, "bottom": stacy})
        self.assertTrue(office["office_drift"])
        for tee in whites:
            casual = score_outfit({"top": tee, "bottom": stacy})
            self.assertGreater(casual["score"], office["score"], tee["listing_key"])

    def test_closer_cut_only_when_listing_says_fitted(self) -> None:
        tee = {"listing_key": "x:tee", "title": "Story mfg. men's white and cream t-shirt", "brand": "Story mfg.", "price": 50.0}
        fit = {"listing_key": "x:fit", "title": "Fitted White Ribbed T-Shirt", "brand": "Uniqlo", "price": 20.0}
        pants = {"listing_key": "x:p", "title": "Baggy wide leg jeans", "brand": "Empyre", "price": 22.0}
        self.assertNotIn("closer-cut", build_outfit_justification({"top": tee, "bottom": pants}).lower())
        self.assertIn("closer-cut", build_outfit_justification({"top": fit, "bottom": pants}).lower())




class ReviewFixesTests(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = _seed_test_env(self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_three_piece_office_drift_with_non_grounding_outerwear(self) -> None:
        blazer = {"listing_key": "x:blz", "title": "Black wool tailored blazer coat", "brand": "Brooks Brothers", "size": "L", "price": 80.0}
        shirt = {"listing_key": "x:sh", "title": "White Oxford Button Down Dress Shirt", "brand": "Abercrombie", "size": "L", "price": 25.0}
        trousers = {"listing_key": "x:tr", "title": "Pleated black dress slacks trousers", "brand": "Stacy Adams", "size": "34", "price": 30.0}
        sc = score_outfit({"outerwear": blazer, "top": shirt, "bottom": trousers})
        self.assertTrue(sc["office_drift"])
        self.assertLess(sc["register_score"], 0.0)
        self.assertEqual(sc["proportion_tag"], "")

    def test_wearer_sizing_prefers_l_xl_and_allows_xxl_outer_with_34_waist(self) -> None:
        self.assertEqual(parse_size_rank("W34 L32", "bottom"), 4)
        self.assertEqual(parse_size_rank("34/32", "bottom"), 4)
        self.assertEqual(parse_size_rank("US M", "top"), 3)
        self.assertEqual(parse_size_rank("Men's L", "top"), 4)
        self.assertEqual(parse_size_rank("L (42-44)", "top"), 4)
        outer_xxl = {"listing_key": "x:o", "title": "Carhartt Detroit work jacket", "brand": "Carhartt", "size": "XXL", "price": 110.0}
        top_l = {"listing_key": "x:tl", "title": "Vintage graphic t-shirt", "brand": "Other", "size": "L", "price": 25.0}
        top_s = {"listing_key": "x:ts", "title": "Vintage graphic t-shirt", "brand": "Other", "size": "S", "price": 25.0}
        bottom_34 = {"listing_key": "x:b", "title": "Baggy wide leg carpenter jeans", "brand": "Carhartt", "size": "W34 L32", "price": 40.0}
        wear = assess_wearability({"outerwear": outer_xxl, "top": top_l, "bottom": bottom_34})
        self.assertTrue(wear["valid_wearable"])
        sc_l = score_outfit({"outerwear": outer_xxl, "top": top_l, "bottom": bottom_34})
        sc_s = score_outfit({"outerwear": outer_xxl, "top": top_s, "bottom": bottom_34})
        self.assertGreater(sc_l["wearer_size_score"], sc_s["wearer_size_score"])

    def test_core_outfit_deduplication_with_accessories(self) -> None:
        for key in ("vinted:101", "depop:201", "vinted:102", "vinted:301"):
            self.store.record_vote(key, "up")
        conn = sqlite3.connect(str(self.tmp / "personal_finder.sqlite"))
        for k, title in (("depop:top1", "Heavyweight white t-shirt"), ("depop:acc1", "Vintage leather belt"), ("depop:acc2", "Silver ring accessory")):
            conn.execute(
                "INSERT OR REPLACE INTO listings (listing_key, source, external_id, url, title, brand, price, price_display, size, source_query, first_seen_at, last_seen_at) VALUES (?, 'depop', ?, ?, ?, 'Other', 20.0, '$20', 'OS', 'mens belt', '2026-12-18T00:00:00Z', '2026-12-18T00:00:00Z')",
                (k, k.split(":")[1], f"https://www.depop.com/products/{k.split(':')[1]}/", title),
            )
        conn.commit()
        conn.close()
        self.store.record_vote("depop:top1", "up")
        self.store.record_vote("depop:acc1", "up")
        self.store.record_vote("depop:acc2", "up")
        comp = OutfitComposer(self.store, db_path=self.tmp / "outfits_dedup.sqlite")
        gen = comp.generate(count=6, seed=1)
        core_sigs = [
            tuple(o["items"][s]["listing_key"] for s in ("outerwear", "top", "bottom") if s in o["items"])
            for o in gen["outfits"]
        ]
        self.assertGreater(len(core_sigs), 0)
        self.assertEqual(len(core_sigs), len(set(core_sigs)))

    def test_concurrent_vote_and_undo_thread_safety(self) -> None:
        import concurrent.futures
        keys = ["vinted:101", "depop:201", "vinted:102", "vinted:301"]
        for k in keys:
            self.store.record_vote(k, "up")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(self.store.undo_last_vote) for _ in range(4)]
            results = [f.result() for f in futs]
        undone_keys = [r["undone"]["listing_key"] for r in results if r["ok"]]
        self.assertEqual(len(undone_keys), 4)
        self.assertEqual(set(undone_keys), set(keys))
        self.assertEqual(self.store.get_stats()["rated"], 0)

    def test_score_batch_invalid_limit_returns_400(self) -> None:
        import urllib.error, urllib.request
        srv = create_server(self.tmp, host="127.0.0.1", port=0, store=self.store)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/score-batch",
                data=b'{"limit": "not-an-int"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                _LOCAL_OPENER.open(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            try:
                body = json.loads(ctx.exception.read().decode("utf-8"))
            finally:
                ctx.exception.close()
            self.assertFalse(body.get("ok"))
            self.assertIn("limit", str(body.get("error", "")).lower())
        finally:
            srv.shutdown()
            srv.server_close()




class Pass2RegressionTests(unittest.TestCase):
    def test_h4_parse_size_rank_outerwear_numeric_and_x_large(self) -> None:
        from swipe_deck.outfits import parse_size_rank

        self.assertIsNone(parse_size_rank("44", "outerwear"))
        self.assertIsNone(parse_size_rank("48", "top"))
        self.assertEqual(parse_size_rank("L / 42/44", "outerwear"), 4)
        self.assertEqual(parse_size_rank("34", "bottom"), 4)
        self.assertEqual(parse_size_rank("X-Large", "top"), 5)
        self.assertEqual(parse_size_rank("Extra Large", "top"), 5)
        self.assertEqual(parse_size_rank("US 4XL", "outerwear"), 8)
        self.assertEqual(parse_size_rank("XXXS", "top"), 1)

    def test_m2_polo_ralph_lauren_tee_not_collared(self) -> None:
        from swipe_deck.outfits import is_collared_top

        tee = {"title": "White T-Shirt", "brand": "Polo Ralph Lauren", "listing_key": "depop:1", "url": ""}
        polo = {"title": "Polo Ralph Lauren Pique Polo Shirt", "brand": "Polo Ralph Lauren", "listing_key": "depop:2", "url": ""}
        self.assertFalse(is_collared_top(tee))
        self.assertTrue(is_collared_top(polo))

    def test_m6_is_muted_card_underscore_and_word_boundary(self) -> None:
        from swipe_deck.data import is_muted_card

        self.assertTrue(is_muted_card({"title": "cool jacket", "url": "https://depop.com/products/zara_jacket/"}))
        self.assertFalse(is_muted_card({"title": "Adidas Tangerine Track Jacket", "brand": "Adidas"}))
        self.assertTrue(is_muted_card({"title": "Adidas Tang Jacket", "brand": "Adidas"}))

    def test_h2_statement_accessory_does_not_drop_valid_1_hero_outfit(self) -> None:
        from swipe_deck.outfits import OutfitComposer

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = SwipeDeckStore(root)
            fake_cards = [
                {"listing_key": "depop:o1", "source": "depop", "title": "Black Wool Chore Coat", "brand": "Carhartt", "size": "L", "price": 90.0, "price_display": "$90", "url": "https://depop.com/o1", "image_url": "", "garment_type": "jacket", "source_query": "", "jev": {"taste_prob": 0.8}, "vote": "up"},
                {"listing_key": "depop:t1", "source": "depop", "title": "Leopard Print Graphic Tee", "brand": "Stussy", "size": "L", "price": 45.0, "price_display": "$45", "url": "https://depop.com/t1", "image_url": "", "garment_type": "shirt", "source_query": "", "jev": {"taste_prob": 0.85}, "vote": "up"},
                {"listing_key": "depop:b1", "source": "depop", "title": "Charcoal Wide Leg Trousers", "brand": "Dickies", "size": "34", "price": 50.0, "price_display": "$50", "url": "https://depop.com/b1", "image_url": "", "garment_type": "pants", "source_query": "", "jev": {"taste_prob": 0.8}, "vote": "up"},
                {"listing_key": "depop:a1", "source": "depop", "title": "Red Bandana Paisley Socks", "brand": "Kapital", "size": "OS", "price": 30.0, "price_display": "$30", "url": "https://depop.com/a1", "image_url": "", "garment_type": "", "source_query": "", "jev": {"taste_prob": 0.99}, "vote": "up"},
            ]
            store.get_cards = lambda **kw: fake_cards
            comp = OutfitComposer(store, db_path=root / "outfits.sqlite")
            res = comp.generate(count=3, seed=1)
            self.assertEqual(res["statement_filtered_combos"], 0)
            self.assertTrue(res["outfits"])
            self.assertLessEqual(res["outfits"][0]["metrics"]["statement_count"], 1)

    def test_h11_locks_and_save_outfit_reject_duplicates_and_mutes(self) -> None:
        from swipe_deck.outfits import OutfitComposer

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = SwipeDeckStore(root)
            fake_cards = [
                {"listing_key": "depop:t1", "source": "depop", "title": "White Heavyweight Tee", "brand": "Carhartt", "size": "L", "price": 30.0, "price_display": "$30", "url": "https://depop.com/t1", "image_url": "", "garment_type": "shirt", "source_query": "", "jev": {"taste_prob": 0.8}, "vote": "up"},
                {"listing_key": "depop:b1", "source": "depop", "title": "Black Cargo Pants", "brand": "Dickies", "size": "34", "price": 50.0, "price_display": "$50", "url": "https://depop.com/b1", "image_url": "", "garment_type": "pants", "source_query": "", "jev": {"taste_prob": 0.8}, "vote": "up"},
                {"listing_key": "depop:m1", "source": "depop", "title": "Zara Knit Sweater", "brand": "Zara", "size": "L", "price": 35.0, "price_display": "$35", "url": "https://depop.com/m1", "image_url": "", "garment_type": "sweater", "source_query": "", "jev": {"taste_prob": 0.8}, "vote": "up"},
            ]
            store.get_cards = lambda **kw: fake_cards
            comp = OutfitComposer(store, db_path=root / "outfits.sqlite")
            res = comp.generate(count=2, seed=1, locks={"top": "depop:m1", "outerwear": "depop:b1"})
            self.assertTrue(any("not found or muted" in w for w in res["warnings"]))
            self.assertTrue(any("belongs to bottom" in w for w in res["warnings"]))
            with self.assertRaises(ValueError):
                comp.save_outfit({"items": {"top": "depop:t1", "bottom": "depop:t1"}})

    def test_m3_m4_server_db_scoped_and_non_dict_json_400(self) -> None:
        from swipe_deck.app import create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srv = create_server(root, host="127.0.0.1", port=0)
            try:
                self.assertTrue(str(srv.outfits.db_path).startswith(str(root.resolve())))
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                port = srv.server_address[1]
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/vote",
                    data=b"[1, 2, 3]",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    _LOCAL_OPENER.open(req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
                try:
                    body = json.loads(ctx.exception.read().decode("utf-8"))
                finally:
                    ctx.exception.close()
                self.assertFalse(body.get("ok"))
                self.assertIn("json", str(body.get("error", "")).lower())
            finally:
                srv.shutdown()
                srv.server_close()


class Pass3RegressionTests(unittest.TestCase):
    def test_h1_wildcard_classification_invariant_across_filters_and_votes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = _seed_test_env(Path(td))
            all_unrated = {c["listing_key"]: c["is_wildcard"] for c in store.get_cards(filter_mode="unrated")}
            wild_filter = {c["listing_key"] for c in store.get_cards(filter_mode="wildcards")}
            vinted_unrated = {
                c["listing_key"]: c["is_wildcard"]
                for c in store.get_cards(source="vinted", filter_mode="unrated")
            }

            self.assertEqual(wild_filter, {k for k, w in all_unrated.items() if w})
            for k, w in vinted_unrated.items():
                self.assertEqual(w, all_unrated[k])

            store.record_vote("vinted:301", "up")
            after_vote = {c["listing_key"]: c["is_wildcard"] for c in store.get_cards(filter_mode="unrated")}
            for k, w in after_vote.items():
                self.assertEqual(w, all_unrated[k])

            for k in ("depop:302", "vinted:303", "depop:304", "vinted:305"):
                store.record_vote(k, "up")
            with store._connect_personal() as conn:
                logged = {
                    r["listing_key"]: bool(r["is_wildcard"])
                    for r in conn.execute("SELECT listing_key, is_wildcard FROM swipe_log").fetchall()
                }
            for k in ("vinted:301", "depop:302", "vinted:303", "depop:304", "vinted:305"):
                self.assertEqual(logged[k], all_unrated[k])

    def test_m8_normalize_brand_aliases_and_comp_pool_usd_url_dedup(self) -> None:
        from swipe_deck.data import normalize_brand

        self.assertEqual(normalize_brand("Story mfg."), normalize_brand("Story Mfg"))
        self.assertEqual(normalize_brand("C.P. Company"), normalize_brand("CP Company"))
        self.assertEqual(normalize_brand("Kapital K"), normalize_brand("Kapital"))

        with tempfile.TemporaryDirectory() as td:
            store = SwipeDeckStore(Path(td))
            merged = {
                "depop:1": {"price": 50.0, "currency": "USD", "price_display": "$50", "url": "https://www.depop.com/products/a/", "brand": "Kapital", "source_query": "kapital", "garment_type": "jacket", "source": "depop"},
                "depop:2": {"price": 50.0, "currency": "USD", "price_display": "$50", "url": "http://depop.com/products/a", "brand": "Kapital", "source_query": "kapital", "garment_type": "jacket", "source": "depop"},
                "depop:3": {"price": 15000.0, "currency": "JPY", "price_display": "¥15000", "url": "https://depop.com/products/b/", "brand": "Kapital", "source_query": "kapital", "garment_type": "jacket", "source": "depop"},
                "depop:4": {"price": 45.0, "currency": "", "price_display": "£45", "url": "https://depop.com/products/c/", "brand": "Kapital", "source_query": "kapital", "garment_type": "jacket", "source": "depop"},
            }
            pool = store._build_comp_pool(merged)
            self.assertEqual([r["id"] for r in pool], ["depop:1"])

    def test_m8_score_unscored_batch_lock_and_nonblocking_vote(self) -> None:
        import concurrent.futures
        from unittest import mock
        from personal_finder.store import PersonalScore

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = _seed_test_env(root)
            (root / "personal_taste_profile.json").write_text(
                json.dumps({"profile_hash": "test-hash", "style_notes": []}),
                encoding="utf-8",
            )

            started = threading.Event()
            release = threading.Event()
            scored_calls: list[list[str]] = []

            def fake_score(pf_store, records, profile, **kwargs):
                keys = [r.listing_key for r in records]
                scored_calls.append(keys)
                started.set()
                release.wait(timeout=3.0)
                for r in records:
                    pf_store.conn.execute(
                        "INSERT INTO personal_scores (listing_key, model_id, resolved_model, profile_hash, taste_prob, sub_scores_json, cost_usd, image_status, error, scored_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                        (r.listing_key, "test/model", "test/model", "test-hash", 0.75, '{"taste_match": 0.75}', 0.002, "cached", "2026-12-21T00:00:00Z"),
                    )
                pf_store.conn.commit()
                return {}, {"newly_scored": len(records), "total_cost_usd": 0.01}

            with mock.patch("personal_finder.ranker.load_dotenv_key", return_value="fake-key"),                  mock.patch("personal_finder.profile.load_taste_profile", return_value=mock.MagicMock(profile_hash="test-hash")),                  mock.patch("personal_finder.ranker.score_unscored_listings", side_effect=fake_score):
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    f1 = pool.submit(store.score_unscored_batch, 5)
                    self.assertTrue(started.wait(timeout=2.0))
                    f2 = pool.submit(store.score_unscored_batch, 5)
                    vote_res = store.record_vote("vinted:101", "up")
                    self.assertTrue(vote_res["ok"])
                    release.set()
                    r1 = f1.result(timeout=5)
                    r2 = f2.result(timeout=5)

            self.assertTrue(r1["ok"] and r2["ok"])
            self.assertEqual(r1["scored"], 5)
            self.assertEqual(r2["scored"], 0)
            self.assertEqual(len(scored_calls), 1)

    def test_m9_outfits_unhashable_key_polo_silhouette_and_jev_error_handling(self) -> None:
        from swipe_deck.outfits import OutfitComposer, classify_silhouette, is_collared_top

        hoodie = {"title": "Polo Ralph Lauren Heavyweight Hoodie", "brand": "Polo Ralph Lauren", "size": "XL"}
        self.assertEqual(classify_silhouette(hoodie, "top"), "regular")
        polo_sport_tee = {"title": "Polo Sport White T-Shirt", "brand": "Polo Ralph Lauren"}
        self.assertFalse(is_collared_top(polo_sport_tee))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = SwipeDeckStore(root)
            comp = OutfitComposer(store, db_path=root / "outfits.sqlite")
            with self.assertRaises(ValueError):
                comp.save_outfit({"items": {"top": {"listing_key": ["x"]}}})
            res_bad_key = comp.score_with_jev({"top": {"listing_key": ["x"]}}, api_key="k")
            self.assertFalse(res_bad_key["ok"])

            class _FakeResp:
                def __init__(self, body: bytes):
                    self._body = body
                def read(self) -> bytes:
                    return self._body
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    return False

            res_non_dict = comp.score_with_jev(
                {"top": {"listing_key": "depop:t1", "title": "Tee"}},
                api_key="k",
                urlopen_fn=lambda req, timeout=0: _FakeResp(b"[1, 2, 3]"),
            )
            self.assertFalse(res_non_dict["ok"])


if __name__ == "__main__":
    unittest.main()
