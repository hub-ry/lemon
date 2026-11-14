"""Persisted thumbs-up / thumbs-down on Gallery fits.

Stores a feature snapshot with each vote so a later learner can train
without rewriting history. No ranking model lives here yet.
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
