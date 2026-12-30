"""Lemon Pinterest-style exploration, Prospecting, Closet & AI Mannequin Outfit server."""
import argparse
import base64
import hashlib
import json
import mimetypes
import re
import sqlite3
import ssl
import statistics
import sys
import threading
import urllib.request
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import certifi
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'discovery_lab'))

from expert import SYSTEM_PROMPT, deterministic_reject_reason, load_api_key  # noqa: E402
from extract import OUT  # noqa: E402
from ingest_cohort import COHORTS_DIR, evaluate_cohort  # noqa: E402
from policy import fit  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / 'static'
DB_PATH = ROOT / 'lemon_prospects.sqlite'
BIBLE_PATH = ROOT / 'taste_bible.md'
STYLE_CONFIG_PATH = ROOT / 'personal_style.json'
CLOSET_DIR = Path('/Volumes/EXTREME/lemon-refs/closet')
INSPO_DIR = Path('/Volumes/EXTREME/lemon-refs/inspo')
SNAPSHOT_CACHE = OUT / 'snapshots'
MANNEQUIN_CACHE = OUT / 'mannequins'
BASES_DIR = OUT / 'tryon_lab/bases'
SNAPSHOT_CACHE.mkdir(parents=True, exist_ok=True)
MANNEQUIN_CACHE.mkdir(parents=True, exist_ok=True)

SSL_CTX = ssl.create_default_context(cafile=certifi.where())
TEXT_MODEL = 'gemini-2.5-flash'
IMAGE_MODEL_FAST = 'gemini-3.1-flash-lite-image'
IMAGE_MODEL_PRO = 'gemini-3-pro-image'
BFL_ENDPOINTS = {
    'bfl_pro': 'https://api.bfl.ai/v1/flux-2-pro',
    'bfl_4b': 'https://api.bfl.ai/v1/flux-2-klein-4b',
    'bfl_9b': 'https://api.bfl.ai/v1/flux-2-klein-9b',
    'bfl_2x2': 'https://api.bfl.ai/v1/flux-2-pro',
}

PREBAKED_BASES = {
    ('tops', 'tech_black_pants'): 'base_black_pants.png',
    ('knits', 'tech_black_pants'): 'base_black_pants.png',
    ('outerwear', 'tech_black_pants'): 'base_black_pants.png',
    ('tops', 'tech_olive_pants'): 'base_olive_pants.png',
    ('knits', 'tech_olive_pants'): 'base_olive_pants.png',
    ('outerwear', 'tech_olive_pants'): 'base_olive_pants.png',
    ('pants', 'charcoal_snap'): 'base_charcoal_top.png',
}

BOARDS = ['Outfits', 'Pants', 'Outerwear', 'Knits & Tops', 'Accessories']

DEFAULT_THREADS = [
    {
        'slug': 'dark',
        'emoji': '🖤',
        'name': 'Dark',
        'keywords': 'black charcoal wool coat overcoat trench pleated trousers pinstripe herringbone turtleneck scarf derby loafer knit',
        'vibe_note': 'Dark monochrome tailoring and drape - black wool coats, wide pleated dark trousers, moody scarves, black leather derbies.',
    },
    {
        'slug': 'dark-gorp',
        'emoji': '🌲',
        'name': 'Dark Gorp',
        'keywords': 'nylon tech technical anorak shell parka fleece sherpa oakley acg salomon barbour olive moss sage cargo windbreaker',
        'vibe_note': 'Stealth dark outdoor and technical layers - loose nylon pants, sage/olive anoraks, high-pile sherpa fleeces, matte shells.',
    },
    {
        'slug': 'indie',
        'emoji': '📼',
        'name': 'Indie',
        'keywords': 'canvas tan camel brown work jacket carhartt plaid flannel button-down crewneck ringer tee vintage faded parka',
        'vibe_note': 'Relaxed vintage everyday wear - faded canvas jackets over plaid collars, boxy washed crewnecks, layered tees.',
    },
    {
        'slug': 'wholesome',
        'emoji': '🧶',
        'name': 'Wholesome',
        'keywords': 'woolrich pendleton llbean eddie bauer merino knit cardigan henley corduroy flannel shearling earth scarf warm',
        'vibe_note': 'Warm, approachable heritage textures - heavy wool knits, tactile sherpa, earth tones, and clean classic layers.',
    },
]

DEFAULT_STYLE_CONFIG = {
    'mannequin_figure': 'faceless matte off-white mannequin-style male figure',
    'archetype': 'Dark · Dark Gorp · Indie · Wholesome',
    'what_it_says': 'Personal style notes are stored locally in personal_style.json (gitignored).',
    'body_rules': 'Configured locally in personal_style.json and taste_bible.md.',
    'gaps': [],
    'closet': [],
}

CATEGORY_RULES = [
    ('pants', re.compile(r'\b(pants?|trousers?|cargos?|jeans?|denim|slacks|chinos?|joggers?|shorts?)\b', re.I)),
    ('outerwear', re.compile(r'\b(jacket|coat|parka|anorak|bomber|trench|blazer|overcoat|vest|windbreaker|shell|fleece|shearling|sherpa)\b', re.I)),
    ('knits', re.compile(r'\b(sweater|knit|jumper|cardigan|pullover|hoodie|sweatshirt|crewneck|turtleneck|zip[- ]?up)\b', re.I)),
    ('tops', re.compile(r'\b(shirt|tee|t-shirt|flannel|polo|henley|button|overshirt|top|tank)\b', re.I)),
    ('accessories', re.compile(r'\b(scarf|hat|beanie|cap|bag|belt|gloves?|shoes?|boots?|loafers?|derby|sneakers?|clogs?)\b', re.I)),
]


def infer_category(title):
    for cat, pat in CATEGORY_RULES:
        if pat.search(title or ''):
            return cat
    return 'other'


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def load_optional_env(key_name):
    env_p = ROOT / '.env'
    if not env_p.is_file():
        return ''
    for line in env_p.read_text().splitlines():
        if line.startswith(f'{key_name}='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    return ''


class LemonState:
    def __init__(self):
        self.lock = threading.Lock()
        self._init_db()
        self.api_key = load_api_key()
        self.bfl_key = load_optional_env('BFL_API_KEY')
        self.bible = BIBLE_PATH.read_text() if BIBLE_PATH.exists() else ''
        self.style_cfg = {
            **DEFAULT_STYLE_CONFIG,
            **(json.loads(STYLE_CONFIG_PATH.read_text()) if STYLE_CONFIG_PATH.exists() else {}),
        }
        self._load_catalog()

    def _init_db(self):
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS prospects (
                    listing_key TEXT PRIMARY KEY,
                    board TEXT NOT NULL DEFAULT 'Outfits',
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
                    PRIMARY KEY (cohort_id, listing_key)
                )
            """)
            # Seed starter personality threads only if table is empty
            if db.execute('SELECT count(*) FROM threads').fetchone()[0] == 0:
                now = utc_now()
                for t in DEFAULT_THREADS:
                    db.execute(
                        'INSERT INTO threads(slug, emoji, name, keywords, vibe_note, created_at) VALUES (?,?,?,?,?,?)',
                        (t['slug'], t['emoji'], t['name'], t['keywords'], t['vibe_note'], now),
                    )

    def _load_catalog(self):
        data = np.load(OUT / 'photos.npz')
        rows = json.loads(str(data['rows']))
        siglip = normalize(np.load(OUT / 'siglip.npz')['x'])
        moda = normalize(np.load(OUT / 'moda.npz')['x'])
        combo = normalize(np.hstack([siglip, moda]))

        meta = {}
        brand_prices = {}
        with sqlite3.connect(f'file:{ROOT}/personal_finder.sqlite?mode=ro', uri=True) as db:
            for lk, size, url in db.execute('SELECT listing_key, size, url FROM personal_votes'):
                meta[lk] = {'size': size or '', 'url': url or ''}
        with sqlite3.connect(f'file:{ROOT}/sell_tracker.sqlite?mode=ro', uri=True) as db:
            for lk, brand, price, size in db.execute('SELECT listing_key, brand, last_price, size FROM listings'):
                if lk in meta and not meta[lk]['size'] and size:
                    meta[lk]['size'] = size
                b = (brand or '').strip().lower()
                if b and price is not None and price > 0:
                    brand_prices.setdefault(b, []).append(float(price))
        self.brand_med = {
            b: (round(statistics.median(ps), 1), len(ps))
            for b, ps in brand_prices.items() if len(ps) >= 3
        }

        # Fit enduring taste score on all past votes (leave-nothing-out for browsing exploration)
        y = np.array([int(r['label'] == 1) for r in rows])
        with threadpool_limits(limits=1):
            base_scores = fit(combo, y).decision_function(combo)

        # Load any already-computed 4-pillar critic notes
        expert_map = {}
        for fname in ('expert_40_v2.json', 'expert_40.json'):
            p = OUT / fname
            if p.exists():
                for k, v in json.loads(p.read_text()).items():
                    if k not in expert_map and v.get('score', -1) >= 0:
                        expert_map[k] = v

        # Load AI-generated / dropship photo authenticity flags
        auth_path = OUT / 'photo_authenticity.json'
        self.auth_map = json.loads(auth_path.read_text()) if auth_path.exists() else {}

        self.items = []
        self.by_id = {}
        self.by_key = {}
        vector_blocks = [combo]
        for i, r in enumerate(rows):
            lk = r['listing_key']
            m = meta.get(lk, {})
            size = m.get('size', '')
            cat = infer_category(r.get('title', ''))
            # Check deterministic gates (without price gate, since user sets session max price)
            reject_no_price = deterministic_reject_reason(
                {'price': 10.0, 'brand': r.get('brand'), 'title': r.get('title'), 'size': size},
                max_price=9999.0,
            )
            item = {
                'id': i,
                'listing_key': lk,
                'source': 'depop' if lk.startswith('depop:') else 'vinted',
                'cohort': 'archive',
                'is_fresh': False,
                'title': r.get('title') or '',
                'brand': r.get('brand') or '',
                'size': size,
                'price': float(r['price']) if r.get('price') is not None else None,
                'category': cat,
                'url': m.get('url', ''),
                'path': r['path'],
                'photo': f'/photo/item/{i}',
                'taste_score': round(float(base_scores[i]), 4),
                'past_vote': int(y[i]),
                'in_size_ok': reject_no_price is None,
                'reject_reason': reject_no_price,
                'expert': expert_map.get(lk),
                'auth': self.auth_map.get(lk),
            }
            self.items.append(item)
            self.by_id[i] = item
            self.by_key[lk] = item

        # Append any ingested fresh cohorts (unrated, point-in-time frozen scores)
        self.cohorts = []
        if COHORTS_DIR.is_dir():
            for cdir in sorted(COHORTS_DIR.iterdir()):
                npz_path = cdir / 'cohort.npz'
                if not cdir.is_dir() or not npz_path.is_file():
                    continue
                cid = cdir.name
                cnpz = np.load(npz_path)
                crows = json.loads(str(cnpz['rows']))
                c_sig = normalize(cnpz['siglip'])
                c_mod = normalize(cnpz['moda'])
                c_cmb = normalize(np.hstack([c_sig, c_mod]))
                keep_idx = []
                added = 0
                for j, cr in enumerate(crows):
                    lk = cr['listing_key']
                    if lk in self.by_key:
                        continue
                    idx = len(self.items)
                    keep_idx.append(j)
                    cat = cr.get('category') or infer_category(cr.get('title', ''))
                    item = {
                        'id': idx,
                        'listing_key': lk,
                        'source': cr.get('source') or 'web',
                        'cohort': cid,
                        'is_fresh': True,
                        'title': cr.get('title') or '',
                        'brand': cr.get('brand') or '',
                        'size': cr.get('size') or '',
                        'price': float(cr['price']) if cr.get('price') is not None else None,
                        'category': cat,
                        'url': cr.get('url') or '',
                        'path': cr['path'],
                        'photo': f'/photo/item/{idx}',
                        'taste_score': round(float(cr.get('frozen_combo', 0.0)), 4),
                        'frozen_siglip': float(cr.get('frozen_siglip', 0.0)),
                        'frozen_moda': float(cr.get('frozen_moda', 0.0)),
                        'frozen_combo': float(cr.get('frozen_combo', 0.0)),
                        'past_vote': None,
                        'in_size_ok': bool(cr.get('in_size_ok', True)),
                        'reject_reason': cr.get('reject_reason'),
                        'expert': expert_map.get(lk),
                        'auth': self.auth_map.get(lk),
                    }
                    self.items.append(item)
                    self.by_id[idx] = item
                    self.by_key[lk] = item
                    added += 1
                if keep_idx:
                    vector_blocks.append(c_cmb[keep_idx])
                    manifest_p = cdir / 'manifest.json'
                    mdata = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
                    self.cohorts.append({
                        'cohort_id': cid,
                        'count': added,
                        'in_size_ok': mdata.get('in_size_ok', added),
                        'frozen_at': mdata.get('frozen_at', ''),
                    })
        self.vectors = np.vstack(vector_blocks)

        # Index inspo photos
        self.inspo = []
        if INSPO_DIR.is_dir():
            for p in sorted(INSPO_DIR.glob('*.jpg')):
                if p.name.startswith('._') or 'hat_crop' in p.name:
                    continue
                self.inspo.append({
                    'id': p.stem,
                    'label': p.stem.replace('_', ' '),
                    'photo': f'/photo/inspo/{p.name}',
                    'path': str(p),
                })

        # Index closet photos from local gitignored personal_style.json
        self.closet = []
        for c in self.style_cfg.get('closet') or []:
            p = CLOSET_DIR / c['file']
            if p.is_file():
                self.closet.append({**c, 'photo': f'/photo/closet/{c["file"]}', 'path': str(p)})
        self.closet_by_id = {c['id']: c for c in self.closet}

    def get_prospects_map(self):
        with sqlite3.connect(str(DB_PATH)) as db:
            rows = db.execute('SELECT listing_key, board, note, saved_at FROM prospects').fetchall()
        return {r[0]: {'board': r[1], 'note': r[2], 'saved_at': r[3]} for r in rows}

    def get_dismissed_set(self):
        with sqlite3.connect(str(DB_PATH)) as db:
            return {r[0] for r in db.execute('SELECT listing_key FROM dismissed').fetchall()}

    def get_threads(self):
        prospects = self.get_prospects_map()
        counts = {}
        for info in prospects.values():
            counts[info['board']] = counts.get(info['board'], 0) + 1
        with sqlite3.connect(str(DB_PATH)) as db:
            rows = db.execute('SELECT slug, emoji, name, keywords, vibe_note, created_at FROM threads ORDER BY rowid').fetchall()
        return [
            {
                'slug': r[0], 'emoji': r[1], 'name': r[2], 'keywords': r[3], 'vibe_note': r[4],
                'created_at': r[5], 'prospect_count': counts.get(r[2], 0),
            }
            for r in rows
        ]

    def create_thread(self, emoji, name, keywords='', vibe_note=''):
        name = (name or '').strip()
        if not name:
            raise ValueError('Thread name is required')
        emoji = (emoji or '✨').strip()[:8]
        slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-') or f'thread-{hashlib.sha256(name.encode()).hexdigest()[:6]}'
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute(
                'INSERT OR REPLACE INTO threads(slug, emoji, name, keywords, vibe_note, created_at) VALUES (?,?,?,?,?,?)',
                (slug, emoji, name, (keywords or '').strip(), (vibe_note or '').strip(), utc_now()),
            )
        return {'slug': slug, 'emoji': emoji, 'name': name, 'keywords': keywords, 'vibe_note': vibe_note}

    def delete_thread(self, slug):
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute('DELETE FROM threads WHERE slug = ?', (slug,))

    def save_prospect(self, listing_key, board='Outfits', note=''):
        board = (board or 'Outfits').strip() or 'Outfits'
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute(
                'INSERT OR REPLACE INTO prospects(listing_key, board, note, saved_at) VALUES (?,?,?,?)',
                (listing_key, board, note, utc_now()),
            )
            db.execute('DELETE FROM dismissed WHERE listing_key = ?', (listing_key,))

    def remove_prospect(self, listing_key):
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute('DELETE FROM prospects WHERE listing_key = ?', (listing_key,))

    def dismiss_item(self, listing_key):
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute('INSERT OR REPLACE INTO dismissed(listing_key, dismissed_at) VALUES (?,?)', (listing_key, utc_now()))
            db.execute('DELETE FROM prospects WHERE listing_key = ?', (listing_key,))

    def log_session(self, preface, category, max_price):
        if not preface.strip():
            return
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute(
                'INSERT INTO sessions(preface, category, max_price, created_at) VALUES (?,?,?,?)',
                (preface.strip(), category, max_price, utc_now()),
            )

    def get_flagged_items(self):
        out = []
        for it in self.items:
            a = it.get('auth')
            if a and a.get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
                out.append({
                    'id': it['id'], 'listing_key': it['listing_key'], 'title': it['title'],
                    'brand': it['brand'], 'price': it['price'], 'size': it['size'],
                    'source': it['source'], 'photo': it['photo'], 'url': it['url'],
                    'label': a['label'], 'confidence': a.get('confidence', 0), 'reason': a.get('reason', ''),
                })
        return out

    def unflag_item(self, listing_key):
        self.auth_map[listing_key] = {'label': 'REAL_SECONDHAND', 'confidence': 100, 'reason': 'manually restored by Ryan'}
        if listing_key in self.by_key:
            self.by_key[listing_key]['auth'] = self.auth_map[listing_key]
        (OUT / 'photo_authenticity.json').write_text(json.dumps(self.auth_map, indent=2))

    def reload_catalog(self):
        with self.lock:
            self._load_catalog()
        return {'ok': True, 'total_items': len(self.items), 'cohorts': self.cohorts}

    def get_cohort_votes_map(self, cohort_id):
        with sqlite3.connect(str(DB_PATH)) as db:
            rows = db.execute(
                'SELECT listing_key, label, arm FROM cohort_votes WHERE cohort_id = ?',
                (cohort_id,),
            ).fetchall()
        return {r[0]: {'label': int(r[1]), 'arm': r[2]} for r in rows}

    def save_cohort_vote(self, cohort_id, listing_key, label, arm='', prospect_board=''):
        lbl = 1 if int(label) > 0 else -1
        with sqlite3.connect(str(DB_PATH)) as db:
            db.execute(
                'INSERT OR REPLACE INTO cohort_votes(cohort_id, listing_key, label, arm, voted_at) VALUES (?,?,?,?,?)',
                (cohort_id, listing_key, lbl, arm or '', utc_now()),
            )
        if lbl == 1 and prospect_board:
            self.save_prospect(listing_key, board=prospect_board)

    def get_blind_queue(self, cohort_id='', max_price=45.0, limit=60):
        """Interleave unrated fresh items across siglip / moda / combo / random arms blindly."""
        if not self.cohorts:
            return {'cohort_id': '', 'cohorts': [], 'rated': 0, 'remaining': 0, 'items': []}
        cid = cohort_id or self.cohorts[-1]['cohort_id']
        voted = self.get_cohort_votes_map(cid)
        pool = [
            it for it in self.items
            if it.get('cohort') == cid
            and it['listing_key'] not in voted
            and it['in_size_ok']
            and not (it.get('auth') and it['auth'].get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'))
            and (max_price is None or (it['price'] is not None and it['price'] <= max_price))
        ]
        # Fall back to any price if budget slice is exhausted
        if not pool and max_price is not None:
            pool = [it for it in self.items if it.get('cohort') == cid and it['listing_key'] not in voted and it['in_size_ok']]

        by_sig = sorted(pool, key=lambda x: -x.get('frozen_siglip', 0.0))
        by_mod = sorted(pool, key=lambda x: -x.get('frozen_moda', 0.0))
        by_cmb = sorted(pool, key=lambda x: -x.get('frozen_combo', 0.0))
        rng = np.random.default_rng(abs(hash(cid)) % (2**32))
        rand_pool = list(pool)
        rng.shuffle(rand_pool)

        arms = [('siglip', by_sig), ('moda', by_mod), ('combo', by_cmb), ('random', rand_pool)]
        ptrs = {name: 0 for name, _ in arms}
        picked = []
        picked_keys = set()
        while len(picked) < min(limit, len(pool)):
            progressed = False
            for name, arr in arms:
                while ptrs[name] < len(arr) and arr[ptrs[name]]['listing_key'] in picked_keys:
                    ptrs[name] += 1
                if ptrs[name] < len(arr):
                    it = arr[ptrs[name]]
                    ptrs[name] += 1
                    picked_keys.add(it['listing_key'])
                    picked.append({
                        'id': it['id'],
                        'listing_key': it['listing_key'],
                        'cohort_id': cid,
                        'arm': name,
                        'source': it['source'],
                        'title': it['title'],
                        'brand': it['brand'],
                        'size': it['size'],
                        'price': it['price'],
                        'category': it['category'],
                        'url': it['url'],
                        'photo': it['photo'],
                    })
                    progressed = True
                    if len(picked) >= min(limit, len(pool)):
                        break
            if not progressed:
                break

        return {
            'cohort_id': cid,
            'cohorts': self.cohorts,
            'rated': len(voted),
            'remaining': len(pool),
            'items': picked,
        }

    def get_cohort_metrics(self, cohort_id=''):
        if not self.cohorts:
            return {'cohort_id': '', 'status': 'no_cohorts'}
        cid = cohort_id or self.cohorts[-1]['cohort_id']
        return evaluate_cohort(cid, db_path=DB_PATH)

    def query_feed(self, q='', category='', max_price=None, strict_fit=True, seed_id=None, board='', thread='', cohort='all', limit=80):
        prospects = self.get_prospects_map()
        dismissed = self.get_dismissed_set()
        threads = self.get_threads()
        active_thread = next((t for t in threads if t['slug'] == thread), None) if thread and thread != 'all' else None

        # Per-thread live visual centroid (from prospects saved to this thread) OR global prospect centroid
        if active_thread:
            thread_idxs = [
                self.by_key[lk]['id']
                for lk, info in prospects.items()
                if lk in self.by_key and info['board'] == active_thread['name']
            ]
        else:
            thread_idxs = [self.by_key[lk]['id'] for lk in prospects if lk in self.by_key]

        prospect_centroid = None
        if thread_idxs:
            prospect_centroid = normalize(self.vectors[thread_idxs].mean(axis=0, keepdims=True))[0]

        # Build a soft visual anchor for the active personality thread from its keyword matches
        thread_words = [w for w in re.split(r'[\s,]+', (active_thread['keywords'] if active_thread else '').lower()) if len(w) >= 3]
        thread_anchor = None
        if thread_words:
            anchor_idxs = [
                it['id'] for it in self.items
                if sum(1 for w in thread_words if w in f"{it['title']} {it['brand']}".lower()) >= 1
            ]
            if anchor_idxs:
                thread_anchor = normalize(self.vectors[anchor_idxs].mean(axis=0, keepdims=True))[0]

        seed_vec = self.vectors[seed_id] if (seed_id is not None and seed_id in self.by_id) else None

        words = [w for w in re.split(r'\s+', (q or '').strip().lower()) if len(w) >= 2]
        candidates = []
        for it in self.items:
            lk = it['listing_key']
            if lk in dismissed:
                continue
            auth = it.get('auth')
            if auth and auth.get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
                continue
            if strict_fit and not it['in_size_ok']:
                continue
            if cohort == 'fresh' and not it.get('is_fresh'):
                continue
            if cohort == 'archive' and it.get('is_fresh'):
                continue
            if cohort not in ('', 'all', 'fresh', 'archive') and it.get('cohort') != cohort:
                continue
            if max_price is not None and (it['price'] is None or it['price'] > max_price):
                continue
            if category and it['category'] != category:
                continue
            if board and (lk not in prospects or prospects[lk]['board'] != board):
                continue

            hay = f"{it['title']} {it['brand']} {it['category']} {it['size']}".lower()
            text_hits = sum(1 for w in words if w in hay)
            if words and text_hits == 0 and seed_vec is None:
                continue

            vec = self.vectors[it['id']]
            if seed_vec is not None:
                rank_score = float(vec @ seed_vec) * 4.0 + 0.15 * it['taste_score']
            else:
                rank_score = it['taste_score']
                if active_thread:
                    t_hits = sum(1 for w in thread_words if w in hay)
                    rank_score = 0.45 * rank_score + 1.15 * min(t_hits, 3)
                    if thread_anchor is not None:
                        rank_score += 2.2 * float(vec @ thread_anchor)
                    if prospect_centroid is not None:
                        rank_score += 2.4 * float(vec @ prospect_centroid)
                elif prospect_centroid is not None:
                    rank_score += 1.2 * float(vec @ prospect_centroid)
                if words:
                    rank_score += 1.5 * (text_hits / len(words))

            p_info = prospects.get(lk)
            default_board = active_thread['name'] if active_thread else self._default_board(it['category'])
            candidates.append((rank_score, {
                'id': it['id'],
                'listing_key': lk,
                'source': it['source'],
                'title': it['title'],
                'brand': it['brand'],
                'size': it['size'],
                'price': it['price'],
                'category': it['category'],
                'url': it['url'],
                'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else default_board,
                'taste_score': it['taste_score'],
                'expert_verdict': it['expert']['verdict'] if it['expert'] else None,
            }))

        candidates.sort(key=lambda pair: -pair[0])
        return {
            'total': len(candidates),
            'items': [c[1] for c in candidates[:limit]],
            'seed': self.by_id[seed_id]['title'] if seed_id in self.by_id else None,
            'active_thread': active_thread,
            'prospect_count': len(prospects),
            'flagged_count': len(self.get_flagged_items()),
            'cohorts': self.cohorts,
            'fresh_count': sum(1 for it in self.items if it.get('is_fresh')),
        }

    def _default_board(self, category):
        return {
            'pants': 'Pants',
            'outerwear': 'Outerwear',
            'knits': 'Knits & Tops',
            'tops': 'Knits & Tops',
            'accessories': 'Accessories',
        }.get(category, 'Outfits')

    def suggest_closet_pairings(self, item):
        """Pick 1 complementary closet anchor so single-garment try-on hits a pre-baked NB Pro base."""
        cat = item['category']
        title_l = (item['title'] or '').lower()
        is_olive = any(w in title_l for w in ('olive', 'green', 'moss', 'sage', 'khaki'))
        if cat == 'pants':
            return ['charcoal_snap'] if 'charcoal_snap' in self.closet_by_id else ['duluth_henley']
        if cat in ('outerwear', 'knits', 'tops'):
            return ['tech_black_pants' if is_olive else 'tech_olive_pants']
        return ['tech_black_pants']

    def get_or_build_snapshot(self, item_id):
        it = self.by_id[item_id]
        lk = it['listing_key']
        cache_file = SNAPSHOT_CACHE / f'{hashlib.sha256(lk.encode()).hexdigest()[:16]}.json'

        verdict = it.get('expert')
        if not verdict and cache_file.exists():
            verdict = json.loads(cache_file.read_text())

        if not verdict:
            verdict = self._call_critic(it)
            if verdict.get('score', -1) >= 0:
                cache_file.write_text(json.dumps(verdict, indent=2))
                it['expert'] = verdict

        pair_ids = self.suggest_closet_pairings(it)
        paired = [self.closet_by_id[cid] for cid in pair_ids if cid in self.closet_by_id]
        # Prefer cached NB Pro render if already upgraded, else cached FLUX.2 pro default
        pro_key = self._mannequin_key(lk, pair_ids, backend='nb_pro')
        fast_backend = 'flux_2_bfl_pro' if self.bfl_key else 'gemini_31_lite'
        fast_key = self._mannequin_key(lk, pair_ids, backend=fast_backend)
        if (MANNEQUIN_CACHE / f'{pro_key}.png').is_file():
            m_url, m_backend = f'/photo/mannequin/{pro_key}.png', 'nb_pro'
        elif (MANNEQUIN_CACHE / f'{fast_key}.png').is_file():
            m_url, m_backend = f'/photo/mannequin/{fast_key}.png', fast_backend
        else:
            m_url, m_backend = None, None
        prospects = self.get_prospects_map()
        p_info = prospects.get(lk)
        return {
            'item': {
                'id': it['id'],
                'listing_key': lk,
                'source': it['source'],
                'title': it['title'],
                'brand': it['brand'],
                'size': it['size'],
                'price': it['price'],
                'category': it['category'],
                'url': it['url'],
                'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else self._default_board(it['category']),
            },
            'verdict': verdict,
            'paired_closet': paired,
            'all_closet': self.closet,
            'mannequin_url': m_url,
            'mannequin_backend': m_backend,
            'has_bfl': bool(self.bfl_key),
        }

    def _call_critic(self, item):
        img_b64 = base64.b64encode(Path(item['path']).read_bytes()).decode('ascii')
        b_low = (item.get('brand') or '').strip().lower()
        comp_str = 'no local brand comps'
        if b_low in self.brand_med:
            med, cnt = self.brand_med[b_low]
            comp_str = f'local brand median ${med} across {cnt} listings'
        price_str = f"${item['price']:.2f}" if item.get('price') is not None else 'Unknown'
        user_text = (
            f"LISTING TO EVALUATE:\n"
            f"- Title: {item.get('title') or 'Unknown'}\n"
            f"- Brand: {item.get('brand') or 'Unknown'}\n"
            f"- Asking price: {price_str} ({comp_str})\n"
            f"- Listed size: {item.get('size') or 'Not listed'}\n"
            f"- Market: {item.get('source')}\n\n"
            f"Inspect the attached photo and return your JSON evaluation."
        )
        payload = {
            'systemInstruction': {'parts': [{'text': SYSTEM_PROMPT + '\n\n' + self.bible}]},
            'contents': [{
                'role': 'user',
                'parts': [
                    {'inlineData': {'mimeType': 'image/jpeg', 'data': img_b64}},
                    {'text': user_text},
                ],
            }],
            'generationConfig': {
                'responseMimeType': 'application/json',
                'responseSchema': {
                    'type': 'OBJECT',
                    'properties': {
                        'verdict': {'type': 'STRING', 'enum': ['BUY', 'MAYBE', 'PASS']},
                        'score': {'type': 'INTEGER'},
                        'brand_read': {'type': 'STRING'},
                        'price_verdict': {'type': 'STRING', 'enum': ['STEAL', 'FAIR', 'OVERPRICED', 'RED_FLAG']},
                        'price_note': {'type': 'STRING'},
                        'fit_note': {'type': 'STRING'},
                        'archetype_note': {'type': 'STRING'},
                        'one_liner': {'type': 'STRING'},
                    },
                    'required': ['verdict', 'score', 'brand_read', 'price_verdict', 'price_note', 'fit_note', 'archetype_note', 'one_liner'],
                },
                'temperature': 0.2,
                'maxOutputTokens': 1024,
            },
        }
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{TEXT_MODEL}:generateContent?key={self.api_key}'
        req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=45, context=SSL_CTX) as resp:
                body = json.loads(resp.read().decode('utf-8'))
            parsed = json.loads(body['candidates'][0]['content']['parts'][0]['text'])
            parsed['score'] = int(parsed.get('score', 0))
            return parsed
        except Exception as exc:
            return {
                'verdict': 'MAYBE', 'score': -1, 'brand_read': '', 'price_verdict': 'FAIR',
                'price_note': '', 'fit_note': '', 'archetype_note': '',
                'one_liner': f'Could not run critic check: {type(exc).__name__}',
            }

    def _mannequin_key(self, listing_key, closet_ids, backend='gemini'):
        raw = f"v6|{backend}|{listing_key or 'closet_only'}|{'+'.join(sorted(closet_ids))}"
        return hashlib.sha256(raw.encode()).hexdigest()[:18]

    def _call_bfl_klein(self, prompt, img_b64_list, width=768, height=1152, endpoint='https://api.bfl.ai/v1/flux-2-klein-4b'):
        import time as _time
        payload = {'prompt': prompt, 'width': width, 'height': height, 'output_format': 'png'}
        for i, b64 in enumerate(img_b64_list[:4]):
            payload['input_image' if i == 0 else f'input_image_{i + 1}'] = b64
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'x-key': self.bfl_key},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as resp:
            job = json.loads(resp.read().decode('utf-8'))
        poll_url = job.get('polling_url') or f"https://api.bfl.ai/v1/get_result?id={job['id']}"
        for _ in range(80):
            _time.sleep(0.25)
            preq = urllib.request.Request(poll_url, headers={'x-key': self.bfl_key})
            with urllib.request.urlopen(preq, timeout=30, context=SSL_CTX) as presp:
                st = json.loads(presp.read().decode('utf-8'))
            if st.get('status') == 'Ready':
                sample_url = st['result']['sample']
                with urllib.request.urlopen(sample_url, timeout=30, context=SSL_CTX) as sresp:
                    return sresp.read()
            if st.get('status') in ('Error', 'Failed', 'Request Moderated', 'Content Moderated'):
                raise RuntimeError(f"BFL error: {st}")
        raise TimeoutError('BFL polling timed out')

    def generate_mannequin(self, item_id=None, closet_ids=None, shoe_style='black leather lug-sole derbies', backend=''):
        import time as _time
        t0 = _time.perf_counter()
        closet_ids = [cid for cid in (closet_ids or []) if cid in self.closet_by_id]
        it = self.by_id.get(item_id) if item_id is not None else None
        if not closet_ids and it is not None:
            closet_ids = self.suggest_closet_pairings(it)

        # Tiered routing: Closet/purchases default to NB Pro; Explore uses FLUX.2 [pro] credits (auto-fallback to Gemini 3.1 Lite)
        if not backend:
            if it is None:
                backend = 'nb_pro'
            elif self.bfl_key:
                backend = 'bfl_pro'
            else:
                backend = 'gemini_31_lite'

        use_bfl = backend in BFL_ENDPOINTS and bool(self.bfl_key)
        if use_bfl:
            active_backend = f'flux_2_{backend}'
        elif backend == 'nb_pro':
            active_backend = 'nb_pro'
        else:
            active_backend = 'gemini_31_lite'

        lk = it['listing_key'] if it else 'studio_closet'
        m_key = self._mannequin_key(lk, closet_ids, backend=active_backend)
        out_path = MANNEQUIN_CACHE / f'{m_key}.png'
        if out_path.is_file():
            return {'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': True, 'closet_ids': closet_ids, 'backend': active_backend, 'seconds': 0.0}

        # Prefer single-garment edit on a pre-baked 2:3 closet base mannequin (eliminates cross-garment bleed)
        base_path = None
        if it is not None and len(closet_ids) == 1 and backend != 'bfl_2x2':
            base_name = PREBAKED_BASES.get((it.get('category'), closet_ids[0]))
            if base_name and (BASES_DIR / base_name).is_file():
                base_path = BASES_DIR / base_name

        parts = []
        bfl_imgs = []
        if base_path is not None and it is not None:
            is_bottoms = it.get('category') == 'pants'
            slot_phrase = 'ONLY the pants/trousers' if is_bottoms else 'ONLY the upper-body top/jacket/sweater'
            keep_phrase = (
                'top pullover, white tee hem, shoes, pose, full head-to-toe framing, and studio background'
                if is_bottoms else
                'pants, shoes, pose, full head-to-toe framing, and studio background'
            )
            base_b64 = base64.b64encode(base_path.read_bytes()).decode('ascii')
            item_b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
            parts.append({'inlineData': {'mimeType': 'image/png', 'data': base_b64}})
            parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': item_b64}})
            bfl_imgs = [base_b64, item_b64]
            prompt = (
                f"Edit Image 1 by replacing {slot_phrase} on the mannequin with the EXACT garment photographed in Image 2. "
                f"Keep Image 1's {keep_phrase} completely identical from head to shoes (do not crop the head or shoes). "
                "Reproduce Image 2's exact color, solid/faded wash, fabric weave, pocket layout, buttons/zippers, and seam structure literally - "
                "preserve smooth plain panels if Image 2 has smooth plain panels; do not invent extra seams, knee patches, or distressing."
            )
        else:
            descriptions = []
            idx = 1
            if it is not None:
                slot_lbl = {'pants': 'BOTTOMS ONLY', 'outerwear': 'OUTERWEAR ONLY', 'knits': 'TOP ONLY', 'tops': 'TOP ONLY', 'accessories': 'ACCESSORY ONLY'}.get(it.get('category'), 'FEATURED GARMENT')
                item_b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
                parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': item_b64}})
                bfl_imgs.append(item_b64)
                descriptions.append(f"Image {idx} ({slot_lbl}): reproduce the exact garment photographed in Image {idx} - exact color, wash, pockets, and seam lines.")
                idx += 1
            for cid in closet_ids:
                c = self.closet_by_id[cid]
                c_slot = {'bottom': 'BOTTOMS ONLY', 'top': 'BASE TOP ONLY', 'mid': 'TOP ONLY', 'outer': 'OUTERWEAR ONLY'}.get(c.get('slot'), 'CLOSET PIECE')
                c_b64 = base64.b64encode(Path(c['path']).read_bytes()).decode('ascii')
                parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': c_b64}})
                bfl_imgs.append(c_b64)
                descriptions.append(f"Image {idx} ({c_slot}): reproduce the exact garment photographed in Image {idx} ({c['desc']}).")
                idx += 1

            figure_desc = self.style_cfg.get('mannequin_figure') or DEFAULT_STYLE_CONFIG['mannequin_figure']
            if backend == 'bfl_2x2':
                prompt = (
                    f"Generate ONE clean 2x2 four-angle studio turnaround sheet (top-left front view, top-right three-quarter view, bottom-left side profile, bottom-right back view) of a {figure_desc} "
                    "standing head-to-toe against a minimal warm light-stone studio backdrop (#ebe9e4). Dress the figure consistently across all 4 angles in:\n"
                    + "\n".join(f"- {d}" for d in descriptions)
                    + f"\n- Footwear: clean {shoe_style}."
                    + "\nKeep garments faithful and consistent across all 4 panels, clean catalog lighting, zero text or watermarks."
                )
            else:
                prompt = (
                    f"Generate ONE vertical 2:3 portrait full-body editorial studio fashion lookbook photograph of a {figure_desc} "
                    "standing naturally head-to-toe against a minimal warm light-stone studio backdrop (#ebe9e4). "
                    "Dress the figure accurately in ALL of the following real garments (no cutouts, realistic fabric drape and shadows):\n"
                    + "\n".join(f"- {d}" for d in descriptions)
                    + f"\n- Footwear: clean {shoe_style}."
                    + "\nEach reference image controls ONLY its own garment slot - keep each piece's exact color, pattern, and seam construction independent. "
                    + "If an outer jacket or zip hoodie is open with no base tee specified, layer a plain heavyweight white tee underneath. "
                    + "Keep trousers relaxed and loose with clean break over the shoes. Full body head-to-shoes, zero text or watermarks."
                )

        try:
            if use_bfl:
                w, h = (1408, 1408) if backend == 'bfl_2x2' else (768, 1152)
                try:
                    raw_img = self._call_bfl_klein(prompt, bfl_imgs, width=w, height=h, endpoint=BFL_ENDPOINTS[backend])
                except Exception:
                    # Seamless fallback to Gemini 3.1 Flash-Lite if BFL credits run out or rate-limit
                    active_backend = 'gemini_31_lite'
                    m_key = self._mannequin_key(lk, closet_ids, backend=active_backend)
                    out_path = MANNEQUIN_CACHE / f'{m_key}.png'
                    use_bfl = False
            if not use_bfl:
                gemini_model = IMAGE_MODEL_PRO if active_backend == 'nb_pro' else IMAGE_MODEL_FAST
                parts.append({'text': prompt})
                payload = {
                    'contents': [{'role': 'user', 'parts': parts}],
                    'generationConfig': {
                        'responseModalities': ['IMAGE'],
                        'imageConfig': {'aspectRatio': '2:3'},
                    },
                }
                url = f'https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={self.api_key}'
                req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(req, timeout=90, context=SSL_CTX) as resp:
                    body = json.loads(resp.read().decode('utf-8'))
                img_part = next((p for p in body['candidates'][0]['content']['parts'] if 'inlineData' in p), None)
                if not img_part:
                    return {'ok': False, 'error': 'Model returned no image'}
                raw_img = base64.b64decode(img_part['inlineData']['data'])
            out_path.write_bytes(raw_img)
            return {
                'ok': True,
                'mannequin_url': f'/photo/mannequin/{m_key}.png',
                'cached': False,
                'closet_ids': closet_ids,
                'backend': active_backend,
                'prebaked': base_path is not None,
                'seconds': round(_time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def get_closet_and_profile(self):
        prospects = self.get_prospects_map()
        prospected_items = []
        all_boards = list(dict.fromkeys([t['name'] for t in self.get_threads()] + BOARDS))
        by_board = {b: [] for b in all_boards}
        for lk, info in sorted(prospects.items(), key=lambda kv: kv[1]['saved_at'], reverse=True):
            it = self.by_key.get(lk)
            if not it:
                continue
            row = {
                'id': it['id'], 'listing_key': lk, 'title': it['title'], 'brand': it['brand'],
                'price': it['price'], 'size': it['size'], 'category': it['category'],
                'photo': it['photo'], 'url': it['url'], 'board': info['board'], 'saved_at': info['saved_at'],
            }
            prospected_items.append(row)
            by_board.setdefault(info['board'], []).append(row)
        with sqlite3.connect(str(DB_PATH)) as db:
            recent_sessions = [
                {'preface': r[0], 'category': r[1], 'max_price': r[2], 'created_at': r[3]}
                for r in db.execute('SELECT preface, category, max_price, created_at FROM sessions ORDER BY id DESC LIMIT 6').fetchall()
            ]
        return {
            'closet': self.closet,
            'prospects': prospected_items,
            'by_board': by_board,
            'boards': list(by_board.keys()),
            'threads': self.get_threads(),
            'inspo': self.inspo,
            'recent_sessions': recent_sessions,
            'taste_profile': {
                'archetype': self.style_cfg.get('archetype', DEFAULT_STYLE_CONFIG['archetype']),
                'what_it_says': self.style_cfg.get('what_it_says', DEFAULT_STYLE_CONFIG['what_it_says']),
                'body_rules': self.style_cfg.get('body_rules', DEFAULT_STYLE_CONFIG['body_rules']),
                'gaps': self.style_cfg.get('gaps', []),
                'signals': {
                    'past_votes': len(self.items),
                    'closet_photos': len(self.closet),
                    'inspo_photos': len(self.inspo),
                    'active_prospects': len(prospected_items),
                },
            },
        }


def serve(port):
    state = LemonState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, status=HTTPStatus.OK):
            raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self):
            n = int(self.headers.get('Content-Length', '0') or '0')
            return json.loads(self.rfile.read(n).decode('utf-8')) if n > 0 else {}

        def _send_file(self, path, cache='public, max-age=3600'):
            p = Path(path)
            if not p.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw = p.read_bytes()
            ctype = mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', cache)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ('/', '/index.html'):
                return self._send_file(STATIC_DIR / 'index.html', cache='no-store')
            if path in ('/architecture', '/architecture.html'):
                return self._send_file(STATIC_DIR / 'architecture.html', cache='no-store')
            if path == '/api/flagged':
                return self._json({'items': state.get_flagged_items()})
            if path == '/api/threads':
                return self._json({'threads': state.get_threads()})
            if path == '/api/feed':
                q = qs.get('q', [''])[0]
                cat = qs.get('category', [''])[0]
                mp_raw = qs.get('max_price', [''])[0]
                max_price = float(mp_raw) if mp_raw else None
                strict_fit = qs.get('strict_fit', ['1'])[0] != '0'
                seed_raw = qs.get('seed_id', [''])[0]
                seed_id = int(seed_raw) if seed_raw.isdigit() else None
                board = qs.get('board', [''])[0]
                thread = qs.get('thread', [''])[0]
                cohort = qs.get('cohort', ['all'])[0]
                return self._json(state.query_feed(q=q, category=cat, max_price=max_price, strict_fit=strict_fit, seed_id=seed_id, board=board, thread=thread, cohort=cohort))
            if path == '/api/blind_queue':
                cid = qs.get('cohort', [''])[0]
                mp_raw = qs.get('max_price', ['45'])[0]
                max_price = float(mp_raw) if mp_raw else None
                return self._json(state.get_blind_queue(cohort_id=cid, max_price=max_price))
            if path == '/api/cohort_metrics':
                cid = qs.get('cohort', [''])[0]
                return self._json(state.get_cohort_metrics(cohort_id=cid))
            if path == '/api/closet':
                return self._json(state.get_closet_and_profile())
            if path.startswith('/api/snapshot/'):
                sid = path.split('/')[-1]
                if not sid.isdigit() or int(sid) not in state.by_id:
                    return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
                return self._json(state.get_or_build_snapshot(int(sid)))
            if path.startswith('/photo/item/'):
                sid = path.split('/')[-1]
                if sid.isdigit() and int(sid) in state.by_id:
                    return self._send_file(state.by_id[int(sid)]['path'])
                return self.send_error(HTTPStatus.NOT_FOUND)
            if path.startswith('/photo/closet/'):
                return self._send_file(CLOSET_DIR / Path(path).name)
            if path.startswith('/photo/inspo/'):
                return self._send_file(INSPO_DIR / Path(path).name)
            if path.startswith('/photo/mannequin/'):
                return self._send_file(MANNEQUIN_CACHE / Path(path).name)
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = urlparse(self.path).path
            body = self._read_body()
            if path == '/api/prospect':
                lk = body.get('listing_key', '')
                board = body.get('board', 'Outfits')
                state.save_prospect(lk, board=board, note=body.get('note', ''))
                return self._json({'ok': True, 'listing_key': lk, 'board': board})
            if path == '/api/unprospect':
                lk = body.get('listing_key', '')
                state.remove_prospect(lk)
                return self._json({'ok': True, 'listing_key': lk})
            if path == '/api/dismiss':
                lk = body.get('listing_key', '')
                state.dismiss_item(lk)
                return self._json({'ok': True, 'listing_key': lk})
            if path == '/api/unflag':
                lk = body.get('listing_key', '')
                state.unflag_item(lk)
                return self._json({'ok': True, 'listing_key': lk})
            if path == '/api/threads':
                try:
                    t = state.create_thread(body.get('emoji', '✨'), body.get('name', ''), body.get('keywords', ''), body.get('vibe_note', ''))
                    return self._json({'ok': True, 'thread': t})
                except ValueError as exc:
                    return self._json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)
            if path == '/api/threads/delete':
                state.delete_thread(body.get('slug', ''))
                return self._json({'ok': True})
            if path == '/api/session':
                state.log_session(body.get('preface', ''), body.get('category', ''), body.get('max_price'))
                return self._json({'ok': True})
            if path == '/api/mannequin':
                item_id = body.get('item_id')
                closet_ids = body.get('closet_ids') or []
                shoes = body.get('shoes') or 'black leather lug-sole derbies'
                backend = body.get('backend') or ''
                return self._json(state.generate_mannequin(item_id=item_id, closet_ids=closet_ids, shoe_style=shoes, backend=backend))
            if path == '/api/cohort_vote':
                state.save_cohort_vote(
                    body.get('cohort_id', ''),
                    body.get('listing_key', ''),
                    body.get('label', -1),
                    arm=body.get('arm', ''),
                    prospect_board=body.get('prospect_board', ''),
                )
                return self._json({'ok': True})
            if path == '/api/cohort/reload':
                return self._json(state.reload_catalog())
            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Lemon Pinterest Explorer live at http://127.0.0.1:{port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8767)
    serve(parser.parse_args().port)
