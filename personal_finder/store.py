from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class ListingRecord:
    source: str
    external_id: str
    url: str
    title: str
    price: float | None = None
    currency: str = "USD"
    price_display: str = ""
    brand: str = ""
    size: str = ""
    condition: str = ""
    category: str = ""
    color: str = ""
    image_url: str = ""
    image_cache_path: str = ""
    source_query: str = ""
    first_seen_at: str = ""
    last_seen_at: str = ""
    raw_json: str = "{}"

    @property
    def listing_key(self) -> str:
        return f"{self.source}:{self.external_id}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["listing_key"] = self.listing_key
        return d


@dataclass
class PersonalScore:
    listing_key: str
    model_id: str
    profile_hash: str
    taste_prob: float | None
    sub_scores: dict[str, float] = field(default_factory=dict)
    resolved_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    image_status: str = "not_requested"
    error: str | None = None
    scored_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS listings (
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

CREATE INDEX IF NOT EXISTS idx_listings_source ON listings(source);
CREATE INDEX IF NOT EXISTS idx_listings_first_seen ON listings(first_seen_at DESC);

CREATE TABLE IF NOT EXISTS personal_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_key TEXT NOT NULL REFERENCES listings(listing_key) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    resolved_model TEXT,
    profile_hash TEXT NOT NULL,
    taste_prob REAL,
    sub_scores_json TEXT NOT NULL DEFAULT '{}',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_s REAL NOT NULL DEFAULT 0.0,
    image_status TEXT NOT NULL DEFAULT 'not_requested',
    error TEXT,
    scored_at TEXT NOT NULL,
    UNIQUE(listing_key, model_id, profile_hash)
);

CREATE INDEX IF NOT EXISTS idx_personal_scores_lookup
    ON personal_scores(model_id, profile_hash, taste_prob DESC);

CREATE TABLE IF NOT EXISTS feed_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    listing_key TEXT NOT NULL REFERENCES listings(listing_key) ON DELETE CASCADE,
    rank INTEGER NOT NULL,
    taste_prob REAL,
    shown_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feed_history_listing ON feed_history(listing_key);

CREATE TABLE IF NOT EXISTS personal_votes (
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


class PersonalFinderStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA busy_timeout = 30000")
            self.conn.executescript(SCHEMA_SQL)
            self.conn.commit()
        except Exception:
            self.conn.close()
            raise

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "PersonalFinderStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def upsert_listing_with_key(self, rec: ListingRecord) -> tuple[bool, str]:
        now = utc_now_iso()
        first_seen = rec.first_seen_at or now
        last_seen = rec.last_seen_at or now
        key = rec.listing_key

        started_tx = not self.conn.in_transaction
        if started_tx:
            self.conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self.conn.execute(
                "SELECT listing_key, first_seen_at, image_cache_path FROM listings WHERE listing_key = ? OR url = ?",
                (key, rec.url),
            ).fetchone()

            if existing:
                keep_key = str(existing["listing_key"])
                cache_path = rec.image_cache_path or existing["image_cache_path"] or ""
                self.conn.execute(
                    """
                    UPDATE listings
                    SET title = CASE WHEN ? != '' THEN ? ELSE title END,
                        price = COALESCE(?, price),
                        currency = CASE WHEN ? != '' THEN ? ELSE currency END,
                        price_display = CASE WHEN ? != '' THEN ? ELSE price_display END,
                        brand = CASE WHEN ? != '' THEN ? ELSE brand END,
                        size = CASE WHEN ? != '' THEN ? ELSE size END,
                        condition = CASE WHEN ? != '' THEN ? ELSE condition END,
                        category = CASE WHEN ? != '' THEN ? ELSE category END,
                        color = CASE WHEN ? != '' THEN ? ELSE color END,
                        image_url = CASE WHEN ? != '' THEN ? ELSE image_url END,
                        image_cache_path = ?,
                        source_query = CASE WHEN ? != '' THEN ? ELSE source_query END,
                        last_seen_at = ?,
                        raw_json = CASE WHEN ? != '{}' THEN ? ELSE raw_json END
                    WHERE listing_key = ?
                    """,
                    (
                        rec.title, rec.title,
                        rec.price,
                        rec.currency, rec.currency,
                        rec.price_display, rec.price_display,
                        rec.brand, rec.brand,
                        rec.size, rec.size,
                        rec.condition, rec.condition,
                        rec.category, rec.category,
                        rec.color, rec.color,
                        rec.image_url, rec.image_url,
                        cache_path,
                        rec.source_query, rec.source_query,
                        last_seen,
                        rec.raw_json, rec.raw_json,
                        keep_key,
                    ),
                )
                if started_tx:
                    self.conn.commit()
                if keep_key != key and ":" in keep_key:
                    rec.source, rec.external_id = keep_key.split(":", 1)
                return False, keep_key

            self.conn.execute(
                """
                INSERT INTO listings (
                    listing_key, source, external_id, url, title, price, currency,
                    price_display, brand, size, condition, category, color,
                    image_url, image_cache_path, source_query, first_seen_at,
                    last_seen_at, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key, rec.source, rec.external_id, rec.url, rec.title, rec.price,
                    rec.currency, rec.price_display, rec.brand, rec.size,
                    rec.condition, rec.category, rec.color, rec.image_url,
                    rec.image_cache_path, rec.source_query, first_seen, last_seen,
                    rec.raw_json,
                ),
            )
            if started_tx:
                self.conn.commit()
            return True, key
        except Exception:
            if started_tx and self.conn.in_transaction:
                self.conn.rollback()
            raise

    def upsert_listing(self, rec: ListingRecord) -> bool:
        is_new, _ = self.upsert_listing_with_key(rec)
        return is_new

    def update_image_cache_path(self, listing_key: str, cache_path: str) -> None:
        try:
            self.conn.execute(
                "UPDATE listings SET image_cache_path = ? WHERE listing_key = ?",
                (cache_path, listing_key),
            )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

    def get_listing(self, listing_key: str) -> ListingRecord | None:
        row = self.conn.execute(
            "SELECT * FROM listings WHERE listing_key = ?",
            (listing_key,),
        ).fetchone()
        return self._row_to_listing(row) if row else None

    def get_listings(
        self,
        *,
        sources: list[str] | None = None,
        keys: list[str] | None = None,
    ) -> list[ListingRecord]:
        if (keys is not None and len(keys) == 0) or (sources is not None and len(sources) == 0):
            return []
        chunk_size = 500
        if keys and len(keys) > chunk_size:
            all_rows: list[sqlite3.Row] = []
            seen: set[str] = set()
            for i in range(0, len(keys), chunk_size):
                chunk = keys[i : i + chunk_size]
                clauses: list[str] = []
                params: list[Any] = []
                if sources:
                    placeholders = ",".join("?" for _ in sources)
                    clauses.append(f"source IN ({placeholders})")
                    params.extend(sources)
                placeholders = ",".join("?" for _ in chunk)
                clauses.append(f"listing_key IN ({placeholders})")
                params.extend(chunk)
                sql = "SELECT * FROM listings WHERE " + " AND ".join(clauses)
                for r in self.conn.execute(sql, params).fetchall():
                    k = r["listing_key"]
                    if k not in seen:
                        seen.add(k)
                        all_rows.append(r)
            all_rows.sort(
                key=lambda r: (r["last_seen_at"] or "", r["first_seen_at"] or ""),
                reverse=True,
            )
            return [self._row_to_listing(r) for r in all_rows]

        sql = "SELECT * FROM listings"
        clauses = []
        params = []
        if sources:
            placeholders = ",".join("?" for _ in sources)
            clauses.append(f"source IN ({placeholders})")
            params.extend(sources)
        if keys:
            placeholders = ",".join("?" for _ in keys)
            clauses.append(f"listing_key IN ({placeholders})")
            params.extend(keys)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY last_seen_at DESC, first_seen_at DESC"
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_listing(r) for r in rows]

    @staticmethod
    def _row_to_listing(row: sqlite3.Row) -> ListingRecord:
        return ListingRecord(
            source=row["source"],
            external_id=row["external_id"],
            url=row["url"],
            title=row["title"],
            price=row["price"],
            currency=row["currency"],
            price_display=row["price_display"],
            brand=row["brand"],
            size=row["size"],
            condition=row["condition"],
            category=row["category"],
            color=row["color"],
            image_url=row["image_url"],
            image_cache_path=row["image_cache_path"],
            source_query=row["source_query"],
            first_seen_at=row["first_seen_at"],
            last_seen_at=row["last_seen_at"],
            raw_json=row["raw_json"],
        )

    def save_score(self, score: PersonalScore) -> None:
        scored_at = score.scored_at or utc_now_iso()
        try:
            self.conn.execute(
                """
                INSERT INTO personal_scores (
                    listing_key, model_id, resolved_model, profile_hash, taste_prob,
                    sub_scores_json, input_tokens, output_tokens, cost_usd,
                    latency_s, image_status, error, scored_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(listing_key, model_id, profile_hash) DO UPDATE SET
                    resolved_model = excluded.resolved_model,
                    taste_prob = excluded.taste_prob,
                    sub_scores_json = excluded.sub_scores_json,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    cost_usd = excluded.cost_usd,
                    latency_s = excluded.latency_s,
                    image_status = excluded.image_status,
                    error = excluded.error,
                    scored_at = excluded.scored_at
                """,
                (
                    score.listing_key,
                    score.model_id,
                    score.resolved_model,
                    score.profile_hash,
                    score.taste_prob,
                    json.dumps(score.sub_scores, sort_keys=True),
                    score.input_tokens,
                    score.output_tokens,
                    score.cost_usd,
                    score.latency_s,
                    score.image_status,
                    score.error,
                    scored_at,
                ),
            )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

    def get_scores_map(
        self,
        *,
        model_id: str,
        profile_hash: str,
        listing_keys: list[str] | None = None,
    ) -> dict[str, PersonalScore]:
        base_sql = """
            SELECT * FROM personal_scores
            WHERE model_id = ? AND profile_hash = ? AND error IS NULL AND taste_prob IS NOT NULL
        """
        if listing_keys is not None and len(listing_keys) == 0:
            rows = []
        elif listing_keys and len(listing_keys) > 500:
            rows = []
            for i in range(0, len(listing_keys), 500):
                chunk = listing_keys[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(
                    self.conn.execute(
                        base_sql + f" AND listing_key IN ({placeholders})",
                        [model_id, profile_hash, *chunk],
                    ).fetchall()
                )
        else:
            params: list[Any] = [model_id, profile_hash]
            sql = base_sql
            if listing_keys:
                placeholders = ",".join("?" for _ in listing_keys)
                sql += f" AND listing_key IN ({placeholders})"
                params.extend(listing_keys)
            rows = self.conn.execute(sql, params).fetchall()
        out: dict[str, PersonalScore] = {}
        for r in rows:
            try:
                subs = json.loads(r["sub_scores_json"] or "{}")
            except json.JSONDecodeError:
                subs = {}
            out[r["listing_key"]] = PersonalScore(
                listing_key=r["listing_key"],
                model_id=r["model_id"],
                resolved_model=r["resolved_model"],
                profile_hash=r["profile_hash"],
                taste_prob=r["taste_prob"],
                sub_scores=subs,
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
                cost_usd=r["cost_usd"],
                latency_s=r["latency_s"],
                image_status=r["image_status"],
                error=r["error"],
                scored_at=r["scored_at"],
            )
        return out

    def get_seen_listing_keys(self) -> set[str]:
        rows = self.conn.execute("SELECT DISTINCT listing_key FROM feed_history").fetchall()
        return {r["listing_key"] for r in rows}

    def record_feed_run(self, run_id: str, items: list[tuple[str, float]]) -> None:
        now = utc_now_iso()
        try:
            self.conn.executemany(
                """
                INSERT INTO feed_history (run_id, listing_key, rank, taste_prob, shown_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(run_id, key, idx + 1, prob, now) for idx, (key, prob) in enumerate(items)],
            )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

    def record_vote(self, listing_key: str, label: int, *, note: str = "") -> dict[str, Any]:
        if label not in (-1, 1):
            raise ValueError("Vote label must be 1 or -1")
        listing = self.get_listing(listing_key)
        now = utc_now_iso()
        title = listing.title if listing else ""
        brand = listing.brand if listing else ""
        price = listing.price if listing else None
        price_display = listing.price_display if listing else ""
        size = listing.size if listing else ""
        source = listing.source if listing else listing_key.split(":", 1)[0]
        url = listing.url if listing else ""
        image_url = listing.image_url if listing else ""

        try:
            self.conn.execute(
                """
                INSERT INTO personal_votes (
                    listing_key, label, note, voted_at, title, brand, price,
                    price_display, size, source, url, image_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(listing_key) DO UPDATE SET
                    label = excluded.label,
                    note = excluded.note,
                    voted_at = excluded.voted_at,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE title END,
                    brand = CASE WHEN excluded.brand != '' THEN excluded.brand ELSE brand END,
                    price = COALESCE(excluded.price, price),
                    price_display = CASE WHEN excluded.price_display != '' THEN excluded.price_display ELSE price_display END,
                    size = CASE WHEN excluded.size != '' THEN excluded.size ELSE size END,
                    url = CASE WHEN excluded.url != '' THEN excluded.url ELSE url END,
                    image_url = CASE WHEN excluded.image_url != '' THEN excluded.image_url ELSE image_url END
                """,
                (
                    listing_key, label, note, now, title, brand, price,
                    price_display, size, source, url, image_url,
                ),
            )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise
        return {
            "listing_key": listing_key,
            "label": label,
            "note": note,
            "voted_at": now,
            "title": title,
            "brand": brand,
            "price_display": price_display,
            "url": url,
        }

    def get_votes(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM personal_votes ORDER BY voted_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_voted_keys_and_urls(self) -> tuple[set[str], set[str]]:
        rows = self.conn.execute("SELECT listing_key, url FROM personal_votes").fetchall()
        keys = {r["listing_key"] for r in rows if r["listing_key"]}
        urls = {r["url"] for r in rows if r["url"]}
        return keys, urls
