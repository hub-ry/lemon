from __future__ import annotations

import io
import json
import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

import personal_feed
from personal_finder.feed import select_morning_feed, write_feed_outputs
from personal_finder.image_cache import (
    cache_path_for_url,
    clear_image_memo,
    get_cached_image,
    resize_to_jpeg,
)
from personal_finder.ingest import (
    ingest_depop,
    ingest_vinted,
    normalize_depop_item,
    normalize_vinted_item,
)
from personal_finder.profile import build_taste_profile, load_taste_profile
from personal_finder.ranker import (
    DEFAULT_MODEL_ID,
    build_jev_decisions_payload,
    parse_jev_decisions_response,
    score_listing,
    score_unscored_listings,
)
from personal_finder.store import ListingRecord, PersonalFinderStore, PersonalScore


def _make_sample_user_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE preferences (key TEXT, value TEXT);
        CREATE TABLE user_preferences (id INTEGER, gender TEXT, styles TEXT);
        CREATE TABLE saved_items (item_id TEXT, title TEXT, price TEXT, image_url TEXT, timestamp TEXT);
        CREATE TABLE closets (id INTEGER, source_url TEXT, source_type TEXT, title TEXT, image_url TEXT, payload TEXT, timestamp TEXT);
        CREATE TABLE outfit_comments (outfit_hash TEXT, comment TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE piece_votes (
            piece_key TEXT, label INTEGER, reason TEXT, created_at TEXT, updated_at TEXT,
            source TEXT, slot TEXT, kind TEXT, brand TEXT, size TEXT, price TEXT,
            title TEXT, url TEXT, image_url TEXT
        );
        """
    )
    conn.execute("INSERT INTO preferences VALUES ('likes', ?)", (json.dumps(["dark academia", "streetwear"]),))
    conn.execute("INSERT INTO preferences VALUES ('dislikes', ?)", (json.dumps(["skinny"]),))
    conn.execute("INSERT INTO user_preferences VALUES (1, 'Men', ?)", (json.dumps(["Dark Academia", "Streetwear"]),))
    conn.execute(
        "INSERT INTO outfit_comments VALUES ('h1', 'Avoid clashing loud patterns; keep fit clean and relaxed', '2026-11-14', '2026-11-14')"
    )
    votes = [
        ("https://www.depop.com/products/p1/", 1, "top", "closed_outer", "Carhartt", "L", "$45.00", "Vintage Carhartt Detroit Canvas Jacket"),
        ("https://www.depop.com/products/p2/", 1, "top", "closed_outer", "Carhartt", "L", "$55.00", "Carhartt Chore Workwear Jacket"),
        ("https://www.depop.com/products/p3/", 1, "bottom", "trouser", "Ralph Lauren", '34"', "$28.00", "Ralph Lauren Pleated Wool Trousers"),
        ("https://www.depop.com/products/p4/", 1, "top", "knit", "Ralph Lauren", "L", "$32.00", "Ralph Lauren Cable Knit Sweater"),
        ("https://www.depop.com/products/p5/", 1, "top", "closed_outer", "Barbour", "L", "$60.00", "Barbour Waxed Cotton Jacket"),
        ("https://www.depop.com/products/p6/", 1, "bottom", "cargo", "Other", '34"', "$24.00", "Vintage Baggy Cargo Pants"),
        ("https://www.depop.com/products/p7/", -1, "shoes", "loafer", "Florsheim", "US 10", "$20.00", "Florsheim Shiny Formal Dress Shoes"),
        ("https://www.depop.com/products/p8/", -1, "shoes", "loafer", "Florsheim", "US 10", "$18.00", "Florsheim Pointy Dress Shoes"),
        ("https://www.depop.com/products/p9/", -1, "top", "dress_shirt", "Brooks Brothers", "M", "$15.00", "Brooks Brothers Skinny Checkered Shirt"),
        ("https://www.depop.com/products/p10/", -1, "top", "dress_shirt", "Brooks Brothers", "M", "$14.00", "Brooks Brothers Formal Striped Shirt"),
        ("https://www.depop.com/products/p11/", -1, "top", "tee", "Old Navy", "M", "$8.00", "Old Navy Basic Skinny Graphic Tee"),
        ("https://www.depop.com/products/p12/", -1, "top", "tee", "Old Navy", "M", "$9.00", "Old Navy Slim Formal Tee"),
    ]
    for url, lbl, slot, kind, brand, size, price, title in votes:
        conn.execute(
            "INSERT INTO piece_votes VALUES (?, ?, '', '2026-11-29', '2026-11-29', 'review', ?, ?, ?, ?, ?, ?, ?, 'https://img.example/x.jpg')",
            (url, lbl, slot, kind, brand, size, price, title, url),
        )
    conn.execute(
        "INSERT INTO saved_items VALUES ('https://www.depop.com/products/s1/', 'Vintage Flannel Overshirt', '$22.00', 'https://img.example/s1.jpg', '2026-11-05')"
    )
    conn.commit()
    conn.close()


def _make_sample_search_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE search_results (cache_key TEXT, query TEXT, expand INTEGER, fetched_at REAL, listings_json TEXT)"
    )
    listings = [
        {
            "title": "Vintage Carhartt Active Jacket",
            "price": "$48.00",
            "url": "https://www.depop.com/products/fresh-carhartt-1/",
            "image_url": "https://img.example/d1.jpg",
            "brand": "Carhartt",
            "size": "L",
            "original_price": "",
        },
        {
            "title": "Already Voted Piece",
            "price": "$45.00",
            "url": "https://www.depop.com/products/p1/",
            "image_url": "https://img.example/p1.jpg",
            "brand": "Carhartt",
            "size": "L",
            "original_price": "",
        },
        {
            "title": "Dark Academia Wool Pleated Trousers",
            "price": "$26.00",
            "url": "https://www.depop.com/products/fresh-trouser-2/",
            "image_url": "https://img.example/d2.jpg",
            "brand": "Ralph Lauren",
            "size": '34"',
            "original_price": "",
        },
    ]
    conn.execute(
        "INSERT INTO search_results VALUES ('q1', 'mens vintage carhartt jacket', 1, 1794632190.0, ?)",
        (json.dumps(listings),),
    )
    conn.commit()
    conn.close()


def test_profile_extraction_and_standing_queries(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    search_db = tmp_path / "search.sqlite"
    _make_sample_user_db(user_db)
    _make_sample_search_db(search_db)

    profile = build_taste_profile(user_db_path=user_db, search_db_path=search_db)
    assert profile.summary_counts["liked"] == 7
    assert profile.summary_counts["disliked"] == 6
    assert profile.gender == "Men"
    assert "Dark Academia" in profile.styles

    liked_brand_names = [b["brand"] for b in profile.liked_brands]
    disliked_brand_names = [b["brand"] for b in profile.disliked_brands]
    assert "Carhartt" in liked_brand_names
    assert "Other" not in liked_brand_names
    assert "Florsheim" in disliked_brand_names
    assert "Brooks Brothers" in disliked_brand_names

    liked_prices = profile.price_bands["liked"]
    assert liked_prices["count"] == 7
    assert liked_prices["median"] == 32.0
    assert 5 <= len(profile.standing_queries) <= 8

    out_path = profile.save(tmp_path / "personal_taste_profile.json")
    loaded = load_taste_profile(out_path)
    assert loaded.profile_hash == profile.profile_hash
    ctx = loaded.to_prompt_context()
    assert ctx["liked_price_band_usd"]["median"] == 32.0
    assert len(ctx["liked_examples"]) > 0
    assert len(ctx["disliked_examples"]) > 0


def test_vote_feedback_updates_profile(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    personal_db = tmp_path / "personal_finder.sqlite"
    _make_sample_user_db(user_db)

    p1 = build_taste_profile(user_db_path=user_db, personal_db_path=personal_db)
    with PersonalFinderStore(personal_db) as store:
        rec = ListingRecord(
            source="vinted",
            external_id="999",
            url="https://www.vinted.com/items/999-stussy-work-jacket",
            title="Stussy Heavyweight Work Jacket",
            price=42.0,
            price_display="$42.00",
            brand="Stussy",
            size="L",
        )
        store.upsert_listing(rec)
        store.record_vote("vinted:999", 1, note="great silhouette")

    p2 = build_taste_profile(user_db_path=user_db, personal_db_path=personal_db)
    assert p2.summary_counts["personal_votes"] == 1
    assert p2.summary_counts["liked"] == p1.summary_counts["liked"] + 1
    assert p2.profile_hash != p1.profile_hash
    assert any(b["brand"] == "Stussy" for b in p2.liked_brands)


def test_store_upsert_scores_and_feed_history(tmp_path: Path) -> None:
    with PersonalFinderStore(tmp_path / "pf.sqlite") as store:
        rec = ListingRecord(
            source="vinted",
            external_id="12345",
            url="https://www.vinted.com/items/12345",
            title="Vintage Carhartt Chore Coat",
            price=44.0,
            price_display="$44.00",
            brand="Carhartt",
            size="L",
            image_url="https://img.example/c1.jpg",
        )
        assert store.upsert_listing(rec) is True
        rec2 = ListingRecord(
            source="vinted",
            external_id="12345",
            url="https://www.vinted.com/items/12345",
            title="Vintage Carhartt Chore Coat Updated",
            price=40.0,
            price_display="$40.00",
            brand="Carhartt",
        )
        assert store.upsert_listing(rec2) is False
        fetched = store.get_listing("vinted:12345")
        assert fetched is not None
        assert fetched.price == 40.0
        assert fetched.size == "L"

        sc = PersonalScore(
            listing_key="vinted:12345",
            model_id=DEFAULT_MODEL_ID,
            resolved_model="typesafe/jev-1.16-20261216",
            profile_hash="abc123",
            taste_prob=0.87,
            sub_scores={"taste_match": 0.87, "silhouette_vibe": 0.91, "price_value": 0.82},
            cost_usd=0.000042,
            latency_s=0.35,
        )
        store.save_score(sc)
        found = store.get_scores_map(model_id=DEFAULT_MODEL_ID, profile_hash="abc123")
        assert "vinted:12345" in found
        assert found["vinted:12345"].taste_prob == pytest.approx(0.87)
        assert store.get_scores_map(model_id=DEFAULT_MODEL_ID, profile_hash="different") == {}

        store.record_feed_run("run-1", [("vinted:12345", 0.87)])
        assert "vinted:12345" in store.get_seen_listing_keys()


def test_image_cache_resize_and_reuse(tmp_path: Path) -> None:
    clear_image_memo()
    img = Image.new("RGB", (1400, 1000), color=(40, 80, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    jpeg_bytes, (w, h) = resize_to_jpeg(buf.getvalue())
    assert w * h <= 900_000

    url = "https://img.example/test-photo.jpg"
    target = cache_path_for_url(url, tmp_path)
    target.write_bytes(jpeg_bytes)

    data_url, local_path, status = get_cached_image(url, cache_dir=tmp_path)
    assert status == "cached"
    assert local_path == str(target)
    assert data_url is not None and data_url.startswith("data:image/jpeg;base64,")


def test_vinted_and_depop_normalization_and_ingest(tmp_path: Path) -> None:
    assert normalize_vinted_item({"id": "1", "url": "https://www.vinted.com/items/1", "title": "X", "is_sold": True}) is None
    v_rec = normalize_vinted_item(
        {
            "id": "555",
            "url": "https://www.vinted.com/items/555",
            "title": "Barbour Bedale Wax Jacket",
            "price": 65.0,
            "currency": "USD",
            "price_display": "$65.00",
            "brand": "Barbour",
            "size": "L",
            "image_url": "https://img.example/555.jpg",
        },
        source_query="mens barbour jacket",
    )
    assert v_rec is not None
    assert v_rec.listing_key == "vinted:555"

    d_rec = normalize_depop_item(
        {"title": "Polo Knit", "price": "$25.00", "url": "https://www.depop.com/products/seller-polo-knit-1234/", "brand": "Ralph Lauren"},
        source_query="mens knit",
    )
    assert d_rec is not None
    assert d_rec.listing_key == "depop:seller-polo-knit-1234"

    search_db = tmp_path / "search.sqlite"
    _make_sample_search_db(search_db)
    with PersonalFinderStore(tmp_path / "pf.sqlite") as store:
        d_stats = ingest_depop(
            store,
            ["mens vintage carhartt jacket"],
            search_db_path=search_db,
            limit_per_query=10,
            exclude_urls={"https://www.depop.com/products/p1/"},
        )
        assert d_stats["inserted"] == 2
        assert d_stats["skipped"] == 1

        fake_vinted_repo = tmp_path / "vinted-finder"
        (fake_vinted_repo / ".venv" / "bin").mkdir(parents=True)
        (fake_vinted_repo / ".venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
        (fake_vinted_repo / "cli.py").write_text("", encoding="utf-8")

        fake_proc = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=json.dumps({
                "status": "ok",
                "query": "mens vintage carhartt jacket",
                "domain": "vinted.com",
                "listings": [
                    {
                        "id": "777",
                        "url": "https://www.vinted.com/items/777",
                        "title": "Carhartt Blanket Lined Jacket",
                        "price": 52.0,
                        "currency": "USD",
                        "price_display": "$52.00",
                        "brand": "Carhartt",
                        "size": "L",
                        "image_url": "https://img.example/777.jpg",
                    }
                ],
            }),
            stderr="",
        )
        with patch("personal_finder.ingest.subprocess.run", return_value=fake_proc):
            v_stats = ingest_vinted(
                store,
                ["mens vintage carhartt jacket"],
                limit_per_query=5,
                vinted_repo=fake_vinted_repo,
            )
        assert v_stats["inserted"] == 1
        assert "vinted:777" in v_stats["listing_keys"]


def test_jev_ranker_payload_parsing_and_mocked_http(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    _make_sample_user_db(user_db)
    profile = build_taste_profile(user_db_path=user_db)

    rec = ListingRecord(
        source="vinted",
        external_id="888",
        url="https://www.vinted.com/items/888",
        title="Vintage Carhartt Detroit Jacket",
        price=48.0,
        price_display="$48.00",
        brand="Carhartt",
        size="L",
        image_url="https://img.example/888.jpg",
    )

    payload = build_jev_decisions_payload(
        rec,
        profile,
        image_data_url="data:image/jpeg;base64,AAAA",
    )
    assert payload["model"] == "typesafe/jev-1.16"
    assert isinstance(payload["state"], list) and len(payload["state"]) == 2
    assert payload["state"][1]["type"] == "image_url"
    assert set(payload["questions"].keys()) == {"taste_match", "silhouette_vibe", "price_value"}

    mock_body = {
        "model": "typesafe/jev-1.16-20261216",
        "answers": {
            "taste_match": {"noul": 0.912},
            "silhouette_vibe": {"noul": 0.885},
            "price_value": {"noul": 0.79},
        },
        "usage": {
            "input_tokens": 1800,
            "output_tokens": 0,
            "cost": 0.0000378,
        },
    }

    parsed = parse_jev_decisions_response(
        mock_body,
        listing_key="vinted:888",
        model_id=DEFAULT_MODEL_ID,
        profile_hash=profile.profile_hash,
        latency_s=0.31,
        image_status="used (cached)",
    )
    assert parsed.taste_prob == pytest.approx(0.912)
    assert parsed.sub_scores["silhouette_vibe"] == pytest.approx(0.885)
    assert parsed.cost_usd == pytest.approx(0.0000378)
    assert parsed.resolved_model == "typesafe/jev-1.16-20261216"

    mock_resp = MagicMock()
    mock_resp.__enter__.return_value.read.return_value = json.dumps(mock_body).encode("utf-8")
    urlopen_mock = MagicMock(return_value=mock_resp)

    with PersonalFinderStore(tmp_path / "pf.sqlite") as store:
        store.upsert_listing(rec)
        scores_map, stats1 = score_unscored_listings(
            store,
            [rec],
            profile,
            api_key="test-key",
            with_images=False,
            urlopen_fn=urlopen_mock,
        )
        assert stats1["newly_scored"] == 1
        assert urlopen_mock.call_count == 1
        assert scores_map["vinted:888"].taste_prob == pytest.approx(0.912)

        _, stats2 = score_unscored_listings(
            store,
            [rec],
            profile,
            api_key="test-key",
            with_images=False,
            urlopen_fn=urlopen_mock,
        )
        assert stats2["already_scored"] == 1
        assert stats2["newly_scored"] == 0
        assert urlopen_mock.call_count == 1


def test_feed_diversity_dedup_and_outputs(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    _make_sample_user_db(user_db)
    profile = build_taste_profile(user_db_path=user_db)

    listings = [
        ListingRecord("vinted", "1", "https://vinted.com/items/1", "Carhartt Jacket A", 45.0, "USD", "$45.00", "Carhartt", "L", source_query="q1"),
        ListingRecord("vinted", "2", "https://vinted.com/items/2", "Carhartt Jacket B", 46.0, "USD", "$46.00", "Carhartt", "L", source_query="q1"),
        ListingRecord("vinted", "3", "https://vinted.com/items/3", "Carhartt Jacket C", 47.0, "USD", "$47.00", "Carhartt", "L", source_query="q1"),
        ListingRecord("vinted", "4", "https://vinted.com/items/4", "Barbour Wax Coat", 60.0, "USD", "$60.00", "Barbour", "L", source_query="q2"),
        ListingRecord("depop", "d1", "https://depop.com/products/d1/", "Ralph Lauren Wool Trousers", 28.0, "USD", "$28.00", "Ralph Lauren", '34"', source_query="q3"),
        ListingRecord("depop", "d2", "https://depop.com/products/d2/", "Ralph Lauren Wool Trousers", 28.0, "USD", "$28.00", "Ralph Lauren", '34"', source_query="q3"),
        ListingRecord("depop", "d3", "https://depop.com/products/d3/", "Vintage Flannel Overshirt", 20.0, "USD", "$20.00", "Wrangler", "L", source_query="q4"),
    ]
    probs = {"vinted:1": 0.95, "vinted:2": 0.94, "vinted:3": 0.93, "vinted:4": 0.88, "depop:d1": 0.85, "depop:d2": 0.84, "depop:d3": 0.80}
    scores = {
        k: PersonalScore(k, DEFAULT_MODEL_ID, profile.profile_hash, p, {"taste_match": p, "silhouette_vibe": p, "price_value": 0.8})
        for k, p in probs.items()
    }

    feed = select_morning_feed(
        listings,
        scores,
        top_n=4,
        seen_keys={"vinted:4"},
        max_per_brand=2,
        max_per_source=2,
    )
    keys = [item.listing.listing_key for item in feed]
    assert len(keys) == 4
    assert "vinted:4" not in keys
    assert "vinted:3" not in keys
    assert "depop:d2" not in keys
    assert keys == ["vinted:1", "vinted:2", "depop:d1", "depop:d3"]

    json_path, md_path = write_feed_outputs(
        feed,
        output_prefix=tmp_path / "morning_feed",
        run_id="20261218-test",
        profile=profile,
        ingest_stats=[],
        scoring_stats={"model_id": DEFAULT_MODEL_ID, "resolved_models": ["typesafe/jev-1.16-20261216"], "newly_scored": 4, "already_scored": 0, "total_cost_usd": 0.0001, "mean_latency_s": 0.4},
    )
    assert json_path.exists() and md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data["items"]) == 4
    assert "Personal Clothing Morning Feed" in md_path.read_text(encoding="utf-8")


def test_cli_build_profile_and_vote(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    search_db = tmp_path / "search.sqlite"
    personal_db = tmp_path / "personal_finder.sqlite"
    profile_json = tmp_path / "profile.json"
    _make_sample_user_db(user_db)
    _make_sample_search_db(search_db)

    rc = personal_feed.main([
        "--db", str(personal_db),
        "--user-db", str(user_db),
        "--search-db", str(search_db),
        "--profile", str(profile_json),
        "build-profile",
    ])
    assert rc == 0
    assert profile_json.exists()

    rc2 = personal_feed.main([
        "--db", str(personal_db),
        "vote",
        "vinted:999",
        "up",
        "--note",
        "love the fit",
    ])
    assert rc2 == 0
    with PersonalFinderStore(personal_db) as store:
        votes = store.get_votes()
        assert len(votes) == 1
        assert votes[0]["listing_key"] == "vinted:999"
        assert votes[0]["label"] == 1


def test_personal_finder_store_chunked_in_queries(tmp_path: Path) -> None:
    with PersonalFinderStore(tmp_path / "pf_chunk.sqlite") as store:
        keys: list[str] = []
        for i in range(620):
            rec = ListingRecord(
                source="depop",
                external_id=f"slug-{i}",
                url=f"https://www.depop.com/products/slug-{i}/",
                title=f"Item {i}",
                price=25.0,
            )
            store.upsert_listing(rec)
            keys.append(rec.listing_key)
        fetched = store.get_listings(keys=keys)
        assert len(fetched) == 620
        scores = store.get_scores_map(model_id="m", profile_hash="h", listing_keys=keys)
        assert scores == {}


def test_ig_brands_to_usd_unknown_currency_and_atomic_save(tmp_path: Path, monkeypatch) -> None:
    from personal_finder import ig_brands

    monkeypatch.setattr(ig_brands, "fx_rates", lambda: {"USD": 1.0, "EUR": 0.9})
    assert ig_brands.to_usd(100.0, "USD") == 100.0
    assert ig_brands.to_usd(100.0, "ZZZ_UNKNOWN") is None
    cat_path = tmp_path / "catalog.json"
    ig_brands.save_catalog({"brands": [{"slug": "test"}]}, path=cat_path)
    assert ig_brands.load_catalog(cat_path) == {"brands": [{"slug": "test"}]}


def test_profile_hash_changes_on_style_notes_change(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    search_db = tmp_path / "search.sqlite"
    _make_sample_user_db(user_db)
    _make_sample_search_db(search_db)

    p1 = build_taste_profile(user_db_path=user_db, search_db_path=search_db)
    conn = sqlite3.connect(str(user_db))
    conn.execute(
        "UPDATE outfit_comments SET comment = ? WHERE outfit_hash = 'h1'",
        ("Prefer cropped work jackets over long coats; avoid office drift",),
    )
    conn.commit()
    conn.close()
    p2 = build_taste_profile(user_db_path=user_db, search_db_path=search_db)
    assert p1.style_notes != p2.style_notes
    assert p1.profile_hash != p2.profile_hash


def test_pass2_disliked_brands_no_overlap_and_generic_brand_fallback(tmp_path: Path) -> None:
    user_db = tmp_path / "user_profile.db"
    search_db = tmp_path / "search.sqlite"
    conn = sqlite3.connect(str(user_db))
    conn.execute("CREATE TABLE piece_votes (piece_key TEXT, url TEXT, title TEXT, brand TEXT, price TEXT, size TEXT, kind TEXT, slot TEXT, label INTEGER, created_at TEXT, updated_at TEXT)")
    rows = [
        ("u1", "https://example.com/1", "Coat 1", "Barbour", "$80", "L", "jacket", "outerwear", 1, "2026-12-01", "2026-12-01"),
        ("u2", "https://example.com/2", "Coat 2", "Barbour", "$80", "L", "jacket", "outerwear", -1, "2026-12-01", "2026-12-01"),
        ("u3", "https://example.com/3", "Coat 3", "Barbour", "$80", "L", "jacket", "outerwear", -1, "2026-12-01", "2026-12-01"),
        ("u4", "https://example.com/4", "Coat 4", "Barbour", "$80", "L", "jacket", "outerwear", -1, "2026-12-01", "2026-12-01"),
        ("u5", "https://example.com/5", "Shoe 1", "Florsheim", "$50", "11", "shoes", "accessory", -1, "2026-12-01", "2026-12-01"),
        ("u6", "https://example.com/6", "Shoe 2", "Florsheim", "$50", "11", "shoes", "accessory", -1, "2026-12-01", "2026-12-01"),
        ("u7", "https://example.com/7", "Chore Jacket", "Other", "$60", "L", "jacket", "outerwear", 1, "2026-12-01", "2026-12-01"),
    ]
    conn.executemany("INSERT INTO piece_votes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    sconn = sqlite3.connect(str(search_db))
    sconn.execute("CREATE TABLE search_results (query TEXT, listings_json TEXT)")
    sconn.execute(
        "INSERT INTO search_results VALUES (?, ?)",
        ("chore", json.dumps([{"url": "https://example.com/7", "brand": "Kapital", "title": "Chore Jacket"}])),
    )
    sconn.commit()
    sconn.close()

    prof = build_taste_profile(user_db_path=user_db, search_db_path=search_db)
    liked = {b["brand"] for b in prof.liked_brands}
    disliked = {b["brand"] for b in prof.disliked_brands}
    assert liked.isdisjoint(disliked)
    assert "Florsheim" in disliked
    assert "Kapital" in liked


def test_pass2_upsert_url_collision_and_empty_sources(tmp_path: Path) -> None:
    with PersonalFinderStore(tmp_path / "pf.sqlite") as store:
        rec1 = ListingRecord(source="depop", external_id="orig-1", url="https://depop.com/products/orig-1", title="Jacket", price=50.0)
        is_new1, k1 = store.upsert_listing_with_key(rec1)
        assert is_new1 is True and k1 == "depop:orig-1"

        rec2 = ListingRecord(source="vinted", external_id="dup-1", url="https://depop.com/products/orig-1", title="Jacket Updated", price=45.0)
        is_new2, k2 = store.upsert_listing_with_key(rec2)
        assert is_new2 is False
        assert k2 == "depop:orig-1"
        assert rec2.listing_key == "depop:orig-1"

        sc = PersonalScore(listing_key=rec2.listing_key, model_id=DEFAULT_MODEL_ID, profile_hash="h1", taste_prob=0.8)
        store.save_score(sc)
        assert store.get_listings(sources=[]) == []


def test_pass2_feed_sorts_before_dedup() -> None:
    r_low = ListingRecord(source="depop", external_id="a", url="https://depop.com/a", title="Carhartt Detroit Jacket", brand="Carhartt", price=90.0)
    r_high = ListingRecord(source="depop", external_id="b", url="https://depop.com/b", title="Carhartt Detroit Jacket", brand="Carhartt", price=90.0)
    scores = {
        r_low.listing_key: PersonalScore(listing_key=r_low.listing_key, model_id="m", profile_hash="h", taste_prob=0.40),
        r_high.listing_key: PersonalScore(listing_key=r_high.listing_key, model_id="m", profile_hash="h", taste_prob=0.92),
    }
    feed = select_morning_feed([r_low, r_high], scores, top_n=5)
    assert len(feed) == 1
    assert feed[0].listing.listing_key == r_high.listing_key


def test_pass2_ig_brands_none_usd_and_usd_no_network(tmp_path: Path, monkeypatch) -> None:
    import personal_finder.ig_brands as ig

    def boom(*a, **kw):
        raise AssertionError("fx_rates should not be called for USD")

    monkeypatch.setattr(ig, "fx_rates", boom)
    assert ig.to_usd(100.0, "USD") == 100.0

    monkeypatch.setattr(ig, "fx_rates", lambda: {"USD": 1.0})
    st = ig.price_stats([{"title": "Wool Coat", "product_type": "Outerwear", "variants": [{"price": "120"}]}], "ZZZ")
    assert st is not None and st["usd_median"] is None

    cat_file = tmp_path / "cat.json"
    cat_file.write_text(json.dumps({
        "brands": [{
            "name": "TestBrand", "slug": "testbrand", "lane": "workwear",
            "north_star_role": "core", "price_tier": "mid", "source": "ryan_seed",
            "scrape_ready": True, "live_price_range_usd": {"low": None, "median": None, "high": None},
        }]
    }), encoding="utf-8")
    monkeypatch.setattr(ig, "load_catalog", lambda path=None: json.loads(cat_file.read_text(encoding="utf-8")))
    assert ig.cmd_summary(None) == 0


def test_pass2_image_cache_ssrf_and_corrupt_recovery(tmp_path: Path, monkeypatch) -> None:
    import socket
    from personal_finder import image_cache as ic

    ic.clear_image_memo()
    data, path, status = ic.get_cached_image("http://127.0.0.1/secret.jpg", cache_dir=tmp_path)
    assert data is None and status == "failed: ValueError"

    data_ts, _, status_ts = ic.get_cached_image("http://100.64.0.1/secret.jpg", cache_dir=tmp_path)
    assert data_ts is None and status_ts == "failed: ValueError"

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(ic._SAFE_OPENER, "open", lambda *a, **kw: (_ for _ in ()).throw(OSError("network blocked in test")))

    bad_url = "https://img.example/bad.jpg"
    bad_path = ic.cache_path_for_url(bad_url, tmp_path.resolve())
    bad_path.write_bytes(b"<html>not a jpeg</html>")
    data2, _, status2 = ic.get_cached_image(bad_url, cache_dir=tmp_path, timeout=0.01)
    assert data2 is None and status2.startswith("failed:")
    assert not bad_path.exists()


def test_pass3_m1_cached_image_skips_dns_lookup(tmp_path: Path, monkeypatch) -> None:
    import io
    import socket
    from PIL import Image
    from personal_finder import image_cache as ic

    ic.clear_image_memo()
    url = "https://cdn.example.com/photo.jpg"
    cpath = ic.cache_path_for_url(url, tmp_path.resolve())
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format="JPEG")
    cpath.write_bytes(buf.getvalue())

    dns_calls: list[str] = []
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: dns_calls.append(str(a[0])) or [])

    d1, p1, s1 = ic.get_cached_image(url, cache_dir=tmp_path)
    d2, p2, s2 = ic.get_cached_image(url, cache_dir=tmp_path)
    assert s1 == "cached" and s2 == "cached"
    assert d1 and d2 and p1 == str(cpath) and p2 == str(cpath)
    assert dns_calls == []


def test_pass3_m2_failed_save_score_rolls_back_before_upsert(tmp_path: Path) -> None:
    db = tmp_path / "pf.sqlite"
    with PersonalFinderStore(db) as store:
        bad_score = PersonalScore(
            listing_key="depop:missing",
            model_id=None,
            resolved_model="m",
            profile_hash="h",
            taste_prob=0.5,
        )
        try:
            store.save_score(bad_score)
            assert False, "expected IntegrityError"
        except sqlite3.IntegrityError:
            pass
        assert not store.conn.in_transaction

        rec = ListingRecord(
            source="depop",
            external_id="persisted-1",
            url="https://www.depop.com/products/persisted-1/",
            title="Persisted Jacket",
            price=80.0,
        )
        is_new, key = store.upsert_listing_with_key(rec)
        assert is_new and key == "depop:persisted-1"

    with PersonalFinderStore(db) as store2:
        got = store2.get_listing("depop:persisted-1")
        assert got is not None and got.title == "Persisted Jacket"


def test_pass3_m6_profile_parse_price_amount_eu_decimals() -> None:
    from personal_finder.profile import parse_price_amount

    assert parse_price_amount("€45,50") == 45.5
    assert parse_price_amount("1.234,56 €") == 1234.56
    assert parse_price_amount("$1,234.50") == 1234.5
    assert parse_price_amount("$1,200") == 1200.0
