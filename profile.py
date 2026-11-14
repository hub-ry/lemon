"""Local user profile storage backed by SQLite."""

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).with_name("user_profile.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS user_preferences ("
        "id INTEGER PRIMARY KEY CHECK (id = 1), "
        "gender TEXT NOT NULL DEFAULT '', "
        "styles TEXT NOT NULL DEFAULT '[]')"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS saved_items ("
        "item_id TEXT PRIMARY KEY, "
        "title TEXT NOT NULL, "
        "price TEXT NOT NULL, "
        "image_url TEXT, "
        "timestamp TEXT NOT NULL DEFAULT (datetime('now')))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS closets ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "source_url TEXT NOT NULL UNIQUE, "
        "source_type TEXT NOT NULL, "
        "title TEXT NOT NULL, "
        "image_url TEXT, "
        "payload TEXT NOT NULL, "
        "timestamp TEXT NOT NULL DEFAULT (datetime('now')))"
    )
    return conn


def save_preference(key: str, value: Any) -> None:
    """Store one preference under a key. Values are JSON-encoded."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO preferences (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )


def load_profile() -> dict:
    """Return all stored preferences, JSON-decoded back to Python values."""
    with _connect() as conn:
        rows = conn.execute("SELECT key, value FROM preferences").fetchall()
    profile = {}
    for key, raw in rows:
        try:
            profile[key] = json.loads(raw)
        except json.JSONDecodeError:
            profile[key] = raw
    return profile


def save_user_preferences(gender: str, styles_list: list[str]) -> None:
    """Upsert the single user_preferences row. Styles are JSON-encoded."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO user_preferences (id, gender, styles) VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET gender = excluded.gender, "
            "styles = excluded.styles",
            (gender, json.dumps(styles_list)),
        )


def load_user_preferences() -> dict:
    """Return {"gender": str, "styles": list[str]}, with defaults when unset."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT gender, styles FROM user_preferences WHERE id = 1"
        ).fetchone()
    if row is None:
        return {"gender": "", "styles": []}
    try:
        styles = json.loads(row[1])
    except json.JSONDecodeError:
        styles = []
    return {"gender": row[0], "styles": styles}


def save_item(item: dict) -> None:
    """Insert one saved listing, keyed by its URL. Re-saving updates it."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO saved_items (item_id, title, price, image_url, timestamp) "
            "VALUES (?, ?, ?, ?, datetime('now')) "
            "ON CONFLICT(item_id) DO UPDATE SET title = excluded.title, "
            "price = excluded.price, image_url = excluded.image_url, "
            "timestamp = datetime('now')",
            (item["url"], item["title"], item["price"], item.get("image_url")),
        )


def load_saved_items() -> list[dict]:
    """Return all saved listings, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT item_id, title, price, image_url, timestamp "
            "FROM saved_items ORDER BY timestamp DESC"
        ).fetchall()
    return [
        {
            "url": item_id,
            "title": title,
            "price": price,
            "image_url": image_url,
            "timestamp": timestamp,
        }
        for item_id, title, price, image_url, timestamp in rows
    ]


def save_closet(closet: dict) -> None:
    """Upsert a built closet, keyed by its source link."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO closets "
            "(source_url, source_type, title, image_url, payload) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(source_url) DO UPDATE SET "
            "source_type = excluded.source_type, title = excluded.title, "
            "image_url = excluded.image_url, payload = excluded.payload, "
            "timestamp = datetime('now')",
            (
                closet["source_url"],
                closet["source_type"],
                closet["title"],
                closet.get("image_url"),
                json.dumps(closet),
            ),
        )


def load_closets() -> list[dict]:
    """Return saved closets newest first, with the decoded payload."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, source_url, source_type, title, image_url, payload, "
            "timestamp FROM closets ORDER BY timestamp DESC"
        ).fetchall()
    closets = []
    for closet_id, source_url, source_type, title, image_url, payload, stamp in rows:
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError:
            continue
        closets.append({
            "id": closet_id,
            "source_url": source_url,
            "source_type": source_type,
            "title": title,
            "image_url": image_url,
            "timestamp": stamp,
            "closet": decoded,
        })
    return closets


def delete_closet(closet_id: int) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM closets WHERE id = ?", (closet_id,))


# Body measurements used by the size filter. Tops and pants default to
# Ryan's sizes; shoe size stays unset until he provides one.
DEFAULT_SIZE_PROFILE = {
    "top_sizes": ["L", "XL"],
    "pant_waist": 34,
    "pant_length": 34,
    "shoe_size": None,
}


def save_size_profile(
    *,
    top_sizes: list[str] | None = None,
    pant_waist: int | None = None,
    pant_length: int | None = None,
    shoe_size: float | None = None,
    clear_shoe: bool = False,
) -> None:
    """Merge size fields into the preferences table."""
    current = load_size_profile()
    if top_sizes is not None:
        current["top_sizes"] = list(top_sizes)
    if pant_waist is not None:
        current["pant_waist"] = int(pant_waist)
    if pant_length is not None:
        current["pant_length"] = int(pant_length)
    if clear_shoe:
        current["shoe_size"] = None
    elif shoe_size is not None:
        current["shoe_size"] = float(shoe_size)
    save_preference("size_profile", current)


def load_size_profile() -> dict:
    """Return {top_sizes, pant_waist, pant_length, shoe_size} with defaults."""
    stored = load_profile().get("size_profile") or {}
    if not isinstance(stored, dict):
        stored = {}
    shoe = stored.get("shoe_size", DEFAULT_SIZE_PROFILE["shoe_size"])
    try:
        shoe = float(shoe) if shoe is not None and shoe != "" else None
    except (TypeError, ValueError):
        shoe = None
    try:
        waist = int(stored.get("pant_waist") or DEFAULT_SIZE_PROFILE["pant_waist"])
    except (TypeError, ValueError):
        waist = 34
    try:
        length = int(stored.get("pant_length") or DEFAULT_SIZE_PROFILE["pant_length"])
    except (TypeError, ValueError):
        length = 34
    tops = stored.get("top_sizes") or list(DEFAULT_SIZE_PROFILE["top_sizes"])
    if isinstance(tops, str):
        tops = [t.strip() for t in tops.split(",") if t.strip()]
    return {
        "top_sizes": list(tops) or ["L", "XL"],
        "pant_waist": waist,
        "pant_length": length,
        "shoe_size": shoe,
    }

