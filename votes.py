"""Persisted thumbs-up / thumbs-down and comments on Gallery fits.

Stores a feature snapshot with each vote and comment so a later learner
can train without rewriting history. Comments are raw text, stored even
without a vote. No ranking model lives here yet.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import profile as profile_mod

VOTE_GOAL = 50


def outfit_hash(urls: list[str]) -> str:
    key = "|".join(sorted(u for u in urls if u))
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(profile_mod.DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS outfit_votes ("
        "outfit_hash TEXT PRIMARY KEY, "
        "label INTEGER NOT NULL, "
        "created_at TEXT NOT NULL, "
        "source TEXT, "
        "styles TEXT, "
        "formula TEXT, "
        "item_urls TEXT NOT NULL, "
        "features TEXT, "
        "items TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS outfit_comments ("
        "outfit_hash TEXT PRIMARY KEY, "
        "comment TEXT NOT NULL, "
        "created_at TEXT NOT NULL, "
        "updated_at TEXT NOT NULL, "
        "source TEXT, "
        "styles TEXT, "
        "formula TEXT, "
        "item_urls TEXT, "
        "features TEXT, "
        "items TEXT)"
    )
    return conn


def save_vote(
    *,
    urls: list[str],
    label: int,
    features: dict[str, Any] | None = None,
    items: list[dict] | None = None,
    styles: list[str] | None = None,
    formula: str = "",
    source: str = "gallery",
) -> str:
    """Upsert one vote. `label` is +1 or -1. Returns the outfit hash."""
    if label not in (1, -1):
        raise ValueError("label must be +1 or -1")
    digest = outfit_hash(urls)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        conn.execute(
            "INSERT INTO outfit_votes "
            "(outfit_hash, label, created_at, source, styles, formula, "
            "item_urls, features, items) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(outfit_hash) DO UPDATE SET "
            "label = excluded.label, created_at = excluded.created_at, "
            "source = excluded.source, styles = excluded.styles, "
            "formula = excluded.formula, item_urls = excluded.item_urls, "
            "features = excluded.features, items = excluded.items",
            (
                digest,
                label,
                now,
                source,
                json.dumps(styles or []),
                formula,
                json.dumps(list(urls)),
                json.dumps(features or {}),
                json.dumps(items or []),
            ),
        )
    return digest


def vote_count() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) FROM outfit_votes").fetchone()
    return int(row[0]) if row else 0


def vote_tally() -> dict[str, int]:
    """{up, down, total, goal}."""
    with _connect() as conn:
        rows = conn.execute("SELECT label, COUNT(*) FROM outfit_votes GROUP BY label").fetchall()
    up = down = 0
    for label, count in rows:
        if label == 1:
            up = count
        elif label == -1:
            down = count
    return {"up": up, "down": down, "total": up + down, "goal": VOTE_GOAL}


def votes_for(hashes: list[str]) -> dict[str, int]:
    if not hashes:
        return {}
    placeholders = ",".join("?" * len(hashes))
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT outfit_hash, label FROM outfit_votes WHERE outfit_hash IN ({placeholders})",
            hashes,
        ).fetchall()
    return {h: int(label) for h, label in rows}


def save_comment(
    *,
    urls: list[str],
    comment: str,
    features: dict[str, Any] | None = None,
    items: list[dict] | None = None,
    styles: list[str] | None = None,
    formula: str = "",
    source: str = "gallery",
) -> str:
    """Upsert a raw-text comment, or clear it if blank. No vote required."""
    digest = outfit_hash(urls)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    text = "" if comment is None else str(comment)
    with _connect() as conn:
        if text.strip() == "":
            conn.execute(
                "DELETE FROM outfit_comments WHERE outfit_hash = ?",
                (digest,),
            )
            return digest
        row = conn.execute(
            "SELECT created_at FROM outfit_comments WHERE outfit_hash = ?",
            (digest,),
        ).fetchone()
        created = row[0] if row else now
        conn.execute(
            "INSERT INTO outfit_comments "
            "(outfit_hash, comment, created_at, updated_at, source, styles, "
            "formula, item_urls, features, items) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(outfit_hash) DO UPDATE SET "
            "comment = excluded.comment, updated_at = excluded.updated_at, "
            "source = excluded.source, styles = excluded.styles, "
            "formula = excluded.formula, item_urls = excluded.item_urls, "
            "features = excluded.features, items = excluded.items",
            (
                digest,
                text,
                created,
                now,
                source,
                json.dumps(styles or []),
                formula,
                json.dumps(list(urls)),
                json.dumps(features or {}),
                json.dumps(items or []),
            ),
        )
    return digest


def comments_for(hashes: list[str]) -> dict[str, str]:
    """outfit_hash -> raw comment text."""
    if not hashes:
        return {}
    placeholders = ",".join("?" * len(hashes))
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT outfit_hash, comment FROM outfit_comments "
            f"WHERE outfit_hash IN ({placeholders})",
            hashes,
        ).fetchall()
    return {h: text for h, text in rows}


def comment_record(digest: str) -> dict[str, Any] | None:
    """Full comment row (raw text, timestamps, features) for a later learner."""
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT outfit_hash, comment, created_at, updated_at, source, "
            "styles, formula, item_urls, features, items "
            "FROM outfit_comments WHERE outfit_hash = ?",
            (digest,),
        ).fetchone()
    if row is None:
        return None
    return {
        "outfit_hash": row["outfit_hash"],
        "comment": row["comment"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "source": row["source"],
        "styles": json.loads(row["styles"] or "[]"),
        "formula": row["formula"] or "",
        "item_urls": json.loads(row["item_urls"] or "[]"),
        "features": json.loads(row["features"] or "{}"),
        "items": json.loads(row["items"] or "[]"),
    }


def rows_missing_features() -> list[dict]:
    """Vote and comment rows whose features snapshot is empty."""
    out = []
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        for table in ("outfit_votes", "outfit_comments"):
            for row in conn.execute(f"SELECT * FROM {table}"):
                raw = row["features"] or ""
                try:
                    features = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    features = {}
                if features:
                    continue
                out.append({
                    "table": table,
                    "outfit_hash": row["outfit_hash"],
                    "item_urls": json.loads(row["item_urls"] or "[]"),
                    "items": json.loads(row["items"] or "[]"),
                    "styles": json.loads(row["styles"] or "[]"),
                    "formula": row["formula"] or "",
                })
    return out


def update_features(table: str, digest: str, features: dict) -> None:
    if table not in {"outfit_votes", "outfit_comments"}:
        raise ValueError(f"unknown table {table}")
    with _connect() as conn:
        conn.execute(
            f"UPDATE {table} SET features = ? WHERE outfit_hash = ?",
            (json.dumps(features), digest),
        )
