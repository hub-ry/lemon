"""SQLite persistence for prospects, dismissed items, threads, sessions, and cohort votes."""
import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict

from lemon_app.config import DB_PATH, DEFAULT_THREADS, utc_now
from lemon_app.peak_feedback import deleted_example, learn_render


class Click(TypedDict):
    listing_key: str
    clicked_at: str
    unsaved: bool


class Prospect(TypedDict):
    board: str
    note: str
    saved_at: str


class Vote(TypedDict):
    label: int
    arm: str
    presented_idx: int | None
    elapsed_ms: int | None


Outfit = dict[str, Any]


class ProspectStore:
    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # Close each connection explicitly: sqlite3's context manager commits without closing FDs.
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=NORMAL')
            db.execute('CREATE TABLE IF NOT EXISTS pinterest_boards (url TEXT PRIMARY KEY, enabled INTEGER DEFAULT 1)')
            db.execute("""
                CREATE TABLE IF NOT EXISTS prospects (
                    listing_key TEXT PRIMARY KEY,
                    board TEXT NOT NULL DEFAULT 'Dark',
                    note TEXT NOT NULL DEFAULT '',
                    saved_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dismissed (
                    listing_key TEXT PRIMARY KEY,
                    dismissed_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    preface TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT '',
                    max_price REAL,
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS threads (
                    slug TEXT PRIMARY KEY,
                    emoji TEXT NOT NULL DEFAULT '✨',
                    name TEXT NOT NULL,
                    keywords TEXT NOT NULL DEFAULT '',
                    vibe_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS cohort_votes (
                    cohort_id TEXT NOT NULL,
                    listing_key TEXT NOT NULL,
                    label INTEGER NOT NULL,
                    arm TEXT NOT NULL DEFAULT '',
                    voted_at TEXT NOT NULL,
                    presented_idx INTEGER,
                    elapsed_ms INTEGER,
                    PRIMARY KEY (cohort_id, listing_key)
                )
            """)
            # Backwards-compatible migration for existing SQLite files created before audit columns.
            cv_cols = {r[1] for r in db.execute('PRAGMA table_info(cohort_votes)').fetchall()}
            if 'presented_idx' not in cv_cols:
                db.execute('ALTER TABLE cohort_votes ADD COLUMN presented_idx INTEGER')
            if 'elapsed_ms' not in cv_cols:
                db.execute('ALTER TABLE cohort_votes ADD COLUMN elapsed_ms INTEGER')
            db.execute("""
                CREATE TABLE IF NOT EXISTS click_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    listing_key TEXT NOT NULL,
                    clicked_at TEXT NOT NULL
                )
            """)
            if not any(row[1] == 'unsaved' for row in db.execute('PRAGMA table_info(click_events)')):
                db.execute('ALTER TABLE click_events ADD COLUMN unsaved INTEGER NOT NULL DEFAULT 0')
            db.execute("""
                CREATE TABLE IF NOT EXISTS listing_status (
                    listing_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    checked_at TEXT NOT NULL
                )
            """)
            # Earlier sweeps treated HTTP 404 responses as confirmed sales.
            db.execute("""
                UPDATE listing_status SET status = 'unknown'
                WHERE status = 'sold' AND detail = 'http_404'
            """)
            if db.execute('SELECT count(*) FROM threads').fetchone()[0] == 0:
                now = utc_now()
                for t in DEFAULT_THREADS:
                    db.execute(
                        'INSERT INTO threads(slug, emoji, name, keywords, vibe_note, created_at) VALUES (?,?,?,?,?,?)',
                        (t['slug'], t['emoji'], t['name'], t['keywords'], t['vibe_note'], now),
                    )

    def init_peak_gallery(self, cache: Path) -> None:
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("""
                CREATE TABLE IF NOT EXISTS peak_runs (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    lead_keys TEXT NOT NULL,
                    outfits TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS peak_feedback (
                    id INTEGER PRIMARY KEY,
                    signature TEXT,
                    colors BLOB NOT NULL,
                    vectors BLOB
                )
            """)
            # Older renders shared one directory with single-item try-ons.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='earlier_renders'").fetchone():
                db.execute('CREATE TABLE earlier_renders (filename TEXT PRIMARY KEY, modified REAL NOT NULL)')
                db.executemany('INSERT INTO earlier_renders VALUES (?, ?)', (
                    (p.name, p.stat().st_mtime) for p in cache.glob('*.png')
                    if re.fullmatch(r'[0-9a-f]{18}\.png', p.name) and p.is_file()
                ))

    @staticmethod
    def _peak_cards(run_id: int | None, outfits: list[Outfit | None]) -> list[Outfit]:
        return [dict(outfit, peak_id=f'{run_id}:{slot}') for slot, outfit in enumerate(outfits) if outfit]

    def save_peak_run(self, keys: list[str], outfits: list[Outfit | None]) -> list[Outfit]:
        with self._connect() as db:
            cursor = db.execute('INSERT INTO peak_runs(created_at, lead_keys, outfits) VALUES (?, ?, ?)',
                                (utc_now(), json.dumps(keys), json.dumps(outfits)))
            return self._peak_cards(cursor.lastrowid, outfits)

    def peak_examples(self) -> list[tuple[str | None, bytes, bytes | None]]:
        with self._connect() as db:
            return db.execute('SELECT signature, colors, vectors FROM peak_feedback').fetchall()

    def update_peak_vectors(self, identity: int, vectors: bytes) -> None:
        with self._connect() as db:
            db.execute('UPDATE peak_feedback SET vectors = ? WHERE id = ?', (vectors, identity))

    def delete_peak(self, peak_id: object, cache: Path, *, encode: bool = True) -> bool:
        if not isinstance(peak_id, str):
            return False
        earlier = re.fullmatch(r'/photo/mannequin/([0-9a-f]{18}\.png)', peak_id)
        match = re.fullmatch(r'([1-9][0-9]{0,17}):([0-9]{1,6})', peak_id)
        if not earlier and not match:
            return False
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            outfit = None
            url = peak_id
            if earlier:
                if not db.execute('DELETE FROM earlier_renders WHERE filename = ?', (earlier[1],)).rowcount:
                    return False
            else:
                assert match is not None
                row = db.execute('SELECT outfits FROM peak_runs WHERE id = ?', (match[1],)).fetchone()
                if not row:
                    return False
                outfits = json.loads(row[0])
                slot = int(match[2])
                if slot >= len(outfits) or not outfits[slot]:
                    return False
                outfit = outfits[slot]
                url = outfit.get('mannequin_url')
                outfits[slot] = None
                db.execute('UPDATE peak_runs SET outfits = ? WHERE id = ?', (json.dumps(outfits), match[1]))

            raw = None
            if url and re.fullmatch(r'/photo/mannequin/[0-9a-f]{18}\.png', url):
                path = cache / Path(url).name
                db.execute('DELETE FROM earlier_renders WHERE filename = ?', (path.name,))
                if path.is_file() and not path.is_symlink():
                    raw = path.read_bytes()
                    if not db.execute('SELECT 1 FROM peak_runs WHERE instr(outfits, ?)', (url,)).fetchone():
                        path.unlink()
            signature, colors, crops = deleted_example(outfit, raw)
            identity = db.execute('INSERT INTO peak_feedback(signature, colors) VALUES (?, ?)',
                                  (signature, colors)).lastrowid
        if encode:
            learn_render(self, identity, crops)
        return True

    def peak_leads(self) -> list[str]:
        with self._connect() as db:
            rows = db.execute('SELECT lead_keys FROM peak_runs ORDER BY id')
            return [key for row in rows for key in json.loads(row[0])]

    def peak_gallery(self) -> tuple[list[Outfit], list[str]]:
        with self._connect() as db:
            rows = db.execute('SELECT id, outfits FROM peak_runs ORDER BY id DESC')
            outfits = [card for run_id, raw in rows for card in self._peak_cards(run_id, json.loads(raw))]
            earlier = [row[0] for row in db.execute('SELECT filename FROM earlier_renders ORDER BY modified DESC')]
        return outfits, earlier

    def get_prospects_map(self) -> dict[str, Prospect]:
        with self._connect() as db:
            rows = db.execute('SELECT listing_key, board, note, saved_at FROM prospects').fetchall()
        return {r[0]: {'board': r[1], 'note': r[2], 'saved_at': r[3]} for r in rows}

    def get_dismissed_set(self) -> set[str]:
        with self._connect() as db:
            return {r[0] for r in db.execute('SELECT listing_key FROM dismissed').fetchall()}

    def get_threads(self) -> list[dict[str, Any]]:
        prospects = self.get_prospects_map()
        counts: dict[str, int] = {}
        for info in prospects.values():
            counts[info['board']] = counts.get(info['board'], 0) + 1
        with self._connect() as db:
            rows = db.execute(
                'SELECT slug, emoji, name, keywords, vibe_note, created_at FROM threads ORDER BY rowid'
            ).fetchall()
        return [
            {
                'slug': r[0], 'emoji': r[1], 'name': r[2], 'keywords': r[3],
                'vibe_note': r[4], 'created_at': r[5], 'prospect_count': counts.get(r[2], 0),
            }
            for r in rows
        ]

    def create_thread(self, emoji: str, name: str, keywords: str = '', vibe_note: str = '') -> dict[str, str]:
        name = (name or '').strip()
        if not name:
            raise ValueError('Thread name is required')
        emoji = (emoji or '✨').strip()[:8]
        slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-') or f'thread-{hashlib.sha256(name.encode()).hexdigest()[:6]}'
        with self._connect() as db:
            db.execute(
                'INSERT OR REPLACE INTO threads(slug, emoji, name, keywords, vibe_note, created_at) VALUES (?,?,?,?,?,?)',
                (slug, emoji, name, (keywords or '').strip(), (vibe_note or '').strip(), utc_now()),
            )
        return {'slug': slug, 'emoji': emoji, 'name': name, 'keywords': keywords, 'vibe_note': vibe_note}

    def delete_thread(self, slug: str) -> None:
        with self._connect() as db:
            db.execute('DELETE FROM threads WHERE slug = ?', (slug,))

    def save_prospect(self, listing_key: str, board: str = 'Dark', note: str = '') -> None:
        board = (board or 'Dark').strip() or 'Dark'
        with self._connect() as db:
            db.execute(
                'INSERT OR REPLACE INTO prospects(listing_key, board, note, saved_at) VALUES (?,?,?,?)',
                (listing_key, board, note, utc_now()),
            )
            db.execute('DELETE FROM dismissed WHERE listing_key = ?', (listing_key,))
            db.execute('DELETE FROM click_events WHERE listing_key = ? AND unsaved = 1', (listing_key,))

    def remove_prospect(self, listing_key: str) -> None:
        with self._connect() as db:
            db.execute('DELETE FROM prospects WHERE listing_key = ?', (listing_key,))

    def dismiss_item(self, listing_key: str) -> None:
        with self._connect() as db:
            db.execute(
                'INSERT OR REPLACE INTO dismissed(listing_key, dismissed_at) VALUES (?,?)',
                (listing_key, utc_now()),
            )
            db.execute('DELETE FROM prospects WHERE listing_key = ?', (listing_key,))

    def log_session(self, preface: str, category: str, max_price: float | None) -> None:
        if not (preface or '').strip():
            return
        with self._connect() as db:
            db.execute(
                'INSERT INTO sessions(preface, category, max_price, created_at) VALUES (?,?,?,?)',
                (preface.strip(), category, max_price, utc_now()),
            )

    def get_recent_sessions(self, limit: int = 6) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                'SELECT preface, category, max_price, created_at FROM sessions ORDER BY id DESC LIMIT ?',
                (limit,),
            ).fetchall()
        return [{'preface': r[0], 'category': r[1], 'max_price': r[2], 'created_at': r[3]} for r in rows]

    def get_cohort_votes_map(self, cohort_id: str) -> dict[str, Vote]:
        with self._connect() as db:
            rows = db.execute(
                'SELECT listing_key, label, arm, presented_idx, elapsed_ms FROM cohort_votes WHERE cohort_id = ?',
                (cohort_id,),
            ).fetchall()
        return {
            r[0]: {'label': int(r[1]), 'arm': r[2], 'presented_idx': r[3], 'elapsed_ms': r[4]}
            for r in rows
        }

    def save_cohort_vote(
        self, cohort_id: str, listing_key: str, label: int, arm: str = '', prospect_board: str = '',
        presented_idx: int | None = None, elapsed_ms: int | None = None,
    ) -> None:
        lbl = 1 if int(label) > 0 else -1
        with self._connect() as db:
            db.execute(
                'INSERT OR REPLACE INTO cohort_votes(cohort_id, listing_key, label, arm, voted_at, presented_idx, elapsed_ms) '
                'VALUES (?,?,?,?,?,?,?)',
                (cohort_id, listing_key, lbl, arm or '', utc_now(), presented_idx, elapsed_ms),
            )
        if lbl == 1 and prospect_board:
            self.save_prospect(listing_key, board=prospect_board)

    def record_click(self, listing_key: str, *, unsaved: bool = False) -> None:
        if not listing_key:
            return
        with self._connect() as db:
            db.execute('''INSERT INTO click_events(listing_key, clicked_at, unsaved)
                          SELECT ?, ?, ? WHERE NOT EXISTS (
                              SELECT 1 FROM prospects WHERE listing_key = ? AND ? = 1
                          )''', (listing_key, utc_now(), unsaved, listing_key, unsaved))

    def get_recent_clicks(self, limit: int = 12) -> list[Click]:
        with self._connect() as db:
            rows = db.execute(
                'SELECT listing_key, clicked_at, unsaved FROM click_events ORDER BY id DESC LIMIT ?',
                (limit,),
            ).fetchall()
        return [{'listing_key': r[0], 'clicked_at': r[1], 'unsaved': bool(r[2])} for r in rows]

    def set_listing_status(self, listing_key: str, status: str, detail: str = '') -> None:
        with self._connect() as db:
            db.execute(
                'INSERT OR REPLACE INTO listing_status(listing_key, status, detail, checked_at) VALUES (?,?,?,?)',
                (listing_key, status, detail or '', utc_now()),
            )

    def get_listing_status(self, listing_key: str) -> dict[str, str] | None:
        with self._connect() as db:
            row = db.execute(
                'SELECT status, detail, checked_at FROM listing_status WHERE listing_key = ?',
                (listing_key,),
            ).fetchone()
        if not row:
            return None
        return {'status': row[0], 'detail': row[1], 'checked_at': row[2]}

    def get_sold_keys(self) -> set[str]:
        with self._connect() as db:
            return {r[0] for r in db.execute("SELECT listing_key FROM listing_status WHERE status = 'sold'").fetchall()}

    def board_choices(self) -> dict[str, bool]:
        with self._connect() as db:
            return {url: bool(enabled) for url, enabled in db.execute(
                'SELECT url, enabled FROM pinterest_boards ORDER BY rowid')}

    def add_board(self, url: str) -> None:
        with self._connect() as db:
            db.execute('INSERT OR IGNORE INTO pinterest_boards(url) VALUES (?)', (url,))

    def select_boards(self, urls: list[str]) -> None:
        with self._connect() as db:
            db.execute('UPDATE pinterest_boards SET enabled=0')
            db.executemany('UPDATE pinterest_boards SET enabled=1 WHERE url=?', [(url,) for url in urls])
