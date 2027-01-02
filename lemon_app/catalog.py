"""Catalog, cohort, inspo, and closet index with a self-contained synthetic demo builder."""
import hashlib
import json
import os
import sqlite3
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from lemon_app.config import CLOSET_DIR, COHORTS_DIR, INSPO_DIR, OUT, ROOT
from lemon_app.discovery_ops import (
    compute_deal_signal,
    fit_meta_ranker,
    infer_category,
    multi_interest_scores,
    normalize_size,
)
from lemon_app.filters import deterministic_reject_reason, fit


def _board_inspiration(url):
    from lemon_app import pinterest_capture as capture

    board = capture.DEFAULT_BOARDS_DIR.resolve() / capture.board_slug(url)
    manifest = json.loads((board / 'manifest.json').read_text())
    if manifest.get('board_url') != capture.normalize_board_url(url):
        raise ValueError('Pinterest capture does not match the selected board')
    if manifest.get('stop_reason') not in {'limit', 'max_scrolls', 'end_of_board'}:
        raise ValueError('Incomplete Pinterest capture')
    images = board / 'images'
    pins = {}
    for pin in manifest['pins']:
        if not pin.get('local_path'):
            continue
        path = (board / pin['local_path']).resolve()
        if path.parent != images or path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            raise ValueError('Unexpected Pinterest image path')
        if not path.is_file():
            continue
        key = hashlib.sha256(path.read_bytes()).hexdigest()
        pins[key] = {
            'id': key, 'label': pin.get('title') or 'Pinterest pin',
            'photo': f'/photo/inspo/{key}', 'path': str(path),
        }
    if not pins:
        raise ValueError('Capture the Pinterest board with image downloads enabled first')
    return list(pins.values()), board


def oof_decision_scores(X, y, n_splits=5):
    """Score training items out-of-fold so archived rows never carry overfit in-sample scores."""
    y_arr = np.asarray(y, dtype=int)
    pos = int(y_arr.sum())
    neg = int(len(y_arr) - pos)
    k = min(n_splits, pos, neg)
    if k < 2:
        return np.zeros(len(y_arr), dtype=np.float64)
    oof = np.zeros(len(y_arr), dtype=np.float64)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    with threadpool_limits(limits=1):
        for tr, va in skf.split(X, y_arr):
            oof[va] = fit(X[tr], y_arr[tr]).decision_function(X[va])
    return oof


@dataclass(frozen=True)
class History:
    rows: list[dict[str, Any]]
    labels: np.ndarray
    raw: np.ndarray
    stripped: np.ndarray | None

    @property
    def training_vectors(self) -> np.ndarray:
        return self.stripped if self.stripped is not None else self.raw


@dataclass(frozen=True)
class Cohort:
    path: Path
    manifest: dict[str, Any]
    mode: str


def _vectors(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return normalize(data['x'])


def _load_history(cache_dir: Path) -> History:
    with np.load(cache_dir / 'photos.npz') as data:
        rows = json.loads(str(data['rows']))
    labels = np.array([int(row['label'] == 1) for row in rows])
    raw = normalize(np.hstack([_vectors(cache_dir / 'siglip.npz'), _vectors(cache_dir / 'moda.npz')]))
    stripped = None
    sig, mod = cache_dir / 'siglip_nobg.npz', cache_dir / 'moda_nobg.npz'
    if sig.is_file() and mod.is_file():
        siglip, moda = _vectors(sig), _vectors(mod)
        if len(siglip) == len(moda) == len(rows):
            stripped = normalize(np.hstack([siglip, moda]))
    return History(rows, labels, raw, stripped)


def _cohorts(directory: Path) -> list[Cohort]:
    result = []
    for path in sorted(directory.glob('*/cohort.npz')):
        if not path.is_file():
            continue
        manifest_path = path.with_name('manifest.json')
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if 'strip_bg' in manifest:
            stripped = manifest['strip_bg']
        else:
            with np.load(path) as data:
                stripped = bool(data['strip_bg']) if 'strip_bg' in data.files else False
        result.append(Cohort(path, manifest, 'nobg' if stripped else 'raw'))
    return result


class CatalogIndex:
    def __init__(self, style_cfg, demo=False, demo_dir=None, cache_dir=None, cohorts_dir=None):
        self.style_cfg = style_cfg
        self.demo = demo
        self.demo_dir = Path(demo_dir) if demo_dir else None
        self.cache_dir = Path(cache_dir) if cache_dir else OUT
        self.cohorts_dir = Path(cohorts_dir) if cohorts_dir else COHORTS_DIR
        self.embedding_mode = 'raw'
        self.items = []
        self.by_id = {}
        self.by_key = {}
        self.vectors = np.zeros((0, 8), dtype=np.float32)
        self.brand_med = {}
        self.auth_map = {}
        self.cohorts = []
        self.inspo = []
        self.inspo_by_id = {}
        self.inspo_vecs = None
        self.inspo_affinity = np.zeros(0, dtype=np.float32)
        self.rank_weights = {'taste': 1.0, 'inspo': 0.0, 'deal': 1.0}
        self.liked_brands = set()
        self.closet = []
        self.closet_by_id = {}
        self.reload()

    def reload(self):
        if self.demo:
            self._load_synthetic_demo()
        else:
            self._load_local_catalog()

    def _load_local_catalog(self) -> None:
        history = _load_history(self.cache_dir)
        meta = self._load_metadata()
        scores = oof_decision_scores(history.training_vectors, history.labels)
        cohorts = _cohorts(self.cohorts_dir)
        # Training can use cutouts even when all retrieval candidates use raw photos.
        use_stripped = history.stripped is not None and (not cohorts or any(c.mode == 'nobg' for c in cohorts))
        self.embedding_mode = 'nobg' if use_stripped else 'raw'
        self._index_archive(history, meta, scores)
        self._append_cohorts(cohorts, history.training_vectors if use_stripped else history.raw)
        board_url = self._load_inspiration()
        self._fit_weights(history, board_url)
        self._load_closet()

    def _load_metadata(self) -> dict[str, dict[str, str]]:
        meta = {}
        brand_prices: dict[str, list[float]] = {}
        pf_db = ROOT / 'personal_finder.sqlite'
        st_db = ROOT / 'sell_tracker.sqlite'
        if pf_db.is_file():
            with sqlite3.connect(f'file:{pf_db}?mode=ro', uri=True) as db:
                for lk, size, url in db.execute('SELECT listing_key, size, url FROM personal_votes'):
                    meta[lk] = {'size': size or '', 'url': url or ''}
        if st_db.is_file():
            with sqlite3.connect(f'file:{st_db}?mode=ro', uri=True) as db:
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
        return meta

    def _index_archive(
        self, history: History, meta: dict[str, dict[str, str]], base_scores: np.ndarray,
    ) -> None:
        cache_dir = self.cache_dir
        auth_path = cache_dir / 'photo_authenticity.json'
        self.auth_map = json.loads(auth_path.read_text()) if auth_path.exists() else {}

        pq_path = cache_dir / 'photo_quality.json'
        self.photo_quality = json.loads(pq_path.read_text()) if pq_path.exists() else {}

        self.items, self.by_id, self.by_key = [], {}, {}
        for i, r in enumerate(history.rows):
            lk = r['listing_key']
            m = meta.get(lk, {})
            size_raw = m.get('size', '')
            title = r.get('title') or ''
            size = normalize_size(size_raw)['canonical'] or size_raw
            cat = infer_category(title)
            price = float(r['price']) if r.get('price') is not None else None
            reject_no_price = deterministic_reject_reason(
                {'price': 10.0, 'brand': r.get('brand'), 'title': title, 'size': size_raw, 'category': cat},
                max_price=9999.0,
            )
            item = {
                'id': i,
                'listing_key': lk,
                'source': 'depop' if lk.startswith('depop:') else 'vinted',
                'cohort': 'archive',
                'embedding_mode': self.embedding_mode,
                'is_fresh': False,
                'is_training_item': True,
                'title': title,
                'brand': r.get('brand') or '',
                'size': size,
                'price': price,
                'category': cat,
                'deal': compute_deal_signal(price, r.get('brand'), self.brand_med),
                'url': m.get('url', ''),
                'path': r['path'], 'digest': r.get('digest'),
                'photo': f'/photo/item/{i}',
                'taste_score': round(float(base_scores[i]), 4),
                'past_vote': int(history.labels[i]),
                'in_size_ok': reject_no_price is None,
                'reject_reason': reject_no_price,
                'expert': None,
                'auth': self.auth_map.get(lk),
                'photo_quality': float(self.photo_quality.get(lk, 0.78)),
            }
            self._add_item(item)

    def _add_item(self, item: dict[str, Any]) -> None:
        self.items.append(item)
        self.by_id[item['id']] = item
        self.by_key[item['listing_key']] = item

    def _append_cohorts(self, cohorts: list[Cohort], archive_vectors: np.ndarray) -> None:
        self.cohorts = []
        vector_blocks = [archive_vectors]
        for cohort in cohorts:
            with np.load(cohort.path) as cnpz:
                rows = json.loads(str(cnpz['rows']))
                vectors = normalize(np.hstack([normalize(cnpz['siglip']), normalize(cnpz['moda'])]))
            keep = []
            for index, row in enumerate(rows):
                if row['listing_key'] not in self.by_key:
                    self._add_item(self._cohort_item(cohort, row))
                    keep.append(index)
            if keep:
                vector_blocks.append(vectors[keep])
                self.cohorts.append({
                    'cohort_id': cohort.path.parent.name,
                    'count': len(keep),
                    'in_size_ok': cohort.manifest.get('in_size_ok', len(keep)),
                    'frozen_at': cohort.manifest.get('frozen_at', ''),
                    'embedding_mode': cohort.mode,
                })
        self.vectors = np.vstack(vector_blocks)

    def _cohort_item(self, cohort: Cohort, cr: dict[str, Any]) -> dict[str, Any]:
        lk = cr['listing_key']
        idx = len(self.items)
        cat = cr.get('category') or infer_category(cr.get('title', ''))
        c_price = float(cr['price']) if cr.get('price') is not None else None
        size_tag = cr.get('size_raw', cr.get('size')) or ''
        c_size = normalize_size(size_tag)['canonical'] or size_tag
        return {
            'id': idx,
            'listing_key': lk,
            'source': cr.get('source') or 'web',
            'cohort': cohort.path.parent.name,
            'embedding_mode': cohort.mode,
            'is_fresh': True,
            'is_training_item': False,
            'title': cr.get('title') or '',
            'brand': cr.get('brand') or '',
            'size': c_size,
            'measurements': cr.get('measurements') or [],
            'fit_status': cr.get('fit_status'),
            'conflicts': cr.get('conflicts') or [],
            'tag_size': cr.get('tag_size') or '',
            'condition': cr.get('condition') or '',
            'shipping': cr.get('shipping'),
            'currency': cr.get('currency') or 'USD',
            'price': c_price,
            'category': cat,
            'deal': compute_deal_signal(c_price, cr.get('brand'), self.brand_med),
            'url': cr.get('url') or '',
            'path': cr['path'], 'digest': cr.get('digest'),
            'photo': f'/photo/item/{idx}',
            'taste_score': round(float(cr.get('frozen_combo', 0.0)), 4),
            'frozen_siglip': float(cr.get('frozen_siglip', 0.0)),
            'frozen_moda': float(cr.get('frozen_moda', 0.0)),
            'frozen_combo': float(cr.get('frozen_combo', 0.0)),
            'past_vote': None,
            'in_size_ok': bool(cr.get('in_size_ok', True)),
            'reject_reason': cr.get('reject_reason'),
            'expert': None,
            'auth': self.auth_map.get(lk),
            'photo_quality': float(self.photo_quality.get(lk, 0.78)),
        }

    def _load_inspiration(self) -> str:
        self.inspo = []
        board_url = os.environ.get('LEMON_PINTEREST_BOARD', '').strip()
        board_cache = None
        if board_url:
            self.inspo, board = _board_inspiration(board_url)
            board_cache = board / f'inspo_{self.embedding_mode}.npz'
        elif INSPO_DIR.is_dir():
            for p in sorted(INSPO_DIR.glob('*.jpg')):
                if p.name.startswith('._') or 'hat_crop' in p.name:
                    continue
                self.inspo.append({
                    'id': p.stem, 'label': p.stem.replace('_', ' '),
                    'photo': f'/photo/inspo/{p.name}', 'path': str(p),
                })

        self.liked_brands = {
            (it['brand'] or '').strip().lower()
            for it in self.items
            if it.get('past_vote') == 1 and (it.get('brand') or '').strip()
        }
        self.inspo_by_id = {ins['id']: ins for ins in self.inspo}
        self.inspo_affinity = np.zeros(len(self.items), dtype=np.float32)
        if self.inspo:
            try:
                from lemon_app.lens import load_or_encode_inspo

                self.inspo_vecs = load_or_encode_inspo(
                    self.inspo, strip_bg=self.embedding_mode == 'nobg', cache_path=board_cache,
                )
                if self.inspo_vecs:
                    anchor_mat = np.vstack([self.inspo_vecs[ins['id']] for ins in self.inspo if ins['id'] in self.inspo_vecs])
                    raw_aff = multi_interest_scores(self.vectors, anchor_mat, top_m=3)
                    compat = np.array([it.get('embedding_mode') == self.embedding_mode for it in self.items], dtype=bool)
                    self.inspo_affinity = np.where(compat, raw_aff, 0.0).astype(np.float32)
            except Exception:
                if board_url:
                    raise
                self.inspo_vecs = None
        return board_url

    def _fit_weights(self, history: History, board_url: str) -> None:
        y = history.labels
        taste_x = history.training_vectors
        # Fit unclipped Explore blending weights via shared 5-fold OOF meta-ranker.
        n_arch = len(history.rows)
        deals_a = np.array([
            self.items[i]['deal']['boost'] if self.items[i].get('deal') else 0.0
            for i in range(n_arch)
        ], dtype=np.float64)
        self.rank_weights = fit_meta_ranker(taste_x, self.inspo_affinity[:n_arch], deals_a, y, fit)

        if board_url and (len(y) < 40 or len(np.unique(y)) < 2):
            # Without enough votes to learn a blend, use the selected board directly.
            self.rank_weights.update(taste=0.0, inspo=1.0, deal=0.0)

    def _load_closet(self) -> None:
        self.closet = []
        for c in self.style_cfg.get('closet') or []:
            p = CLOSET_DIR / c['file']
            if p.is_file():
                self.closet.append({**c, 'photo': f'/photo/closet/{c["file"]}', 'path': str(p)})
        self.closet_by_id = {c['id']: c for c in self.closet}

    def _load_synthetic_demo(self):
        """Build a reproducible offline demo catalog with synthetic swatch photos (no external drives needed)."""
        from PIL import Image

        img_dir = self.demo_dir or (ROOT / '.cache/demo_images')
        img_dir.mkdir(parents=True, exist_ok=True)

        fixtures = [
            ('demo:1', 'Barbour', 'Olive Waxed Anorak Jacket', 'XL', 110.0, 'outerwear', (48, 62, 46), [0.9, 0.2, 0.1, 0.0]),
            ('demo:2', 'Pendleton', 'Wide Dark Wool Pleated Pants 34x34', 'W34 L34', 42.0, 'pants', (34, 34, 38), [0.1, 0.9, 0.2, 0.0]),
            ('demo:3', 'Woolrich', 'Charcoal Heavyweight Wool Sweater', 'L', 36.0, 'knits', (55, 55, 58), [0.2, 0.8, 0.4, 0.1]),
            ('demo:4', 'Carhartt', 'Faded Tan Canvas Work Jacket', 'XL', 68.0, 'outerwear', (145, 118, 88), [0.8, 0.1, 0.5, 0.0]),
            ('demo:5', 'L.L. Bean', 'Dark Plaid Flannel Overshirt', 'L Tall', 28.0, 'tops', (62, 42, 46), [0.3, 0.4, 0.8, 0.2]),
            ('demo:6', 'Engineered Garments', 'Black Technical Cargo Trousers 34x34', '34x34', 88.0, 'pants', (28, 30, 32), [0.7, 0.7, 0.1, 0.1]),
            ('demo:7', 'Barbour', 'Wool Tartan Plaid Scarf', 'OS', 34.0, 'accessories', (42, 54, 44), [0.5, 0.5, 0.5, 0.5]),
            ('demo:8', 'Carhartt', 'Washed Indigo Denim Pants 34x34', '34x34', 45.0, 'pants', (45, 65, 95), [0.2, 0.3, 0.1, 0.9]),
        ]
        self.embedding_mode = 'demo'
        self.brand_med = {'barbour': (175.0, 10), 'carhartt': (95.0, 15), 'pendleton': (65.0, 8), 'woolrich': (55.0, 6)}
        self.auth_map = {}
        self.items, self.by_id, self.by_key, vecs = [], {}, {}, []
        for idx, (lk, brand, title, size_raw, price, cat, rgb, raw_v) in enumerate(fixtures):
            p = img_dir / f'demo_{idx}.jpg'
            if not p.is_file():
                Image.new('RGB', (240, 300), rgb).save(p, format='JPEG')
            sz = normalize_size(size_raw)['canonical'] or size_raw
            item = {
                'id': idx, 'listing_key': lk, 'source': 'demo', 'cohort': 'demo', 'embedding_mode': 'demo', 'is_fresh': True,
                'is_training_item': False,
                'title': title, 'brand': brand, 'size': sz, 'price': price, 'category': cat,
                'deal': compute_deal_signal(price, brand, self.brand_med),
                'url': f'https://example.com/{lk}', 'path': str(p), 'photo': f'/photo/item/{idx}',
                'taste_score': round(1.2 - idx * 0.1, 4), 'frozen_siglip': 0.5, 'frozen_moda': 0.6, 'frozen_combo': 0.55,
                'past_vote': None, 'in_size_ok': True, 'reject_reason': None, 'expert': None, 'auth': None,
                'photo_quality': 0.55 if idx == 3 else 0.82,
            }
            self.items.append(item)
            self.by_id[idx] = item
            self.by_key[lk] = item
            vecs.append(raw_v)

        # Include archived training rows so tests enforce that live Explore never leaks training votes.
        train_fixtures = [
            ('demo:train1', 'Barbour', 'Archived Training Waxed Jacket', 'XL', 95.0, 'outerwear', (44, 56, 42), [0.95, 0.15, 0.05, 0.0], 1),
            ('demo:train2', 'Woolrich', 'Archived Training Wool Knit', 'L', 40.0, 'knits', (52, 52, 56), [0.15, 0.85, 0.35, 0.1], 0),
        ]
        for lk, brand, title, size_raw, price, cat, rgb, raw_v, vote in train_fixtures:
            idx = len(self.items)
            p = img_dir / f'demo_{idx}.jpg'
            if not p.is_file():
                Image.new('RGB', (240, 300), rgb).save(p, format='JPEG')
            item = {
                'id': idx, 'listing_key': lk, 'source': 'demo', 'cohort': 'archive', 'embedding_mode': 'demo', 'is_fresh': False,
                'is_training_item': True,
                'title': title, 'brand': brand, 'size': size_raw, 'price': price, 'category': cat,
                'deal': compute_deal_signal(price, brand, self.brand_med),
                'url': f'https://example.com/{lk}', 'path': str(p), 'photo': f'/photo/item/{idx}',
                'taste_score': 2.5 if vote else -1.5, 'frozen_siglip': 0.0, 'frozen_moda': 0.0, 'frozen_combo': 0.0,
                'past_vote': vote, 'in_size_ok': True, 'reject_reason': None, 'expert': None, 'auth': None,
                'photo_quality': 0.88,
            }
            self.items.append(item)
            self.by_id[idx] = item
            self.by_key[lk] = item
            vecs.append(raw_v)

        self.vectors = normalize(np.array(vecs, dtype=np.float32))
        self.cohorts = [{'cohort_id': 'demo', 'count': len(self.items), 'in_size_ok': len(self.items), 'frozen_at': 'demo'}]
        self.liked_brands = {'barbour', 'pendleton', 'woolrich', 'carhartt'}
        self.inspo = [{'id': 'demo_dark', 'label': 'Dark Wool Coat', 'photo': '/photo/item/0', 'path': self.items[0]['path']}]
        self.inspo_by_id = {'demo_dark': self.inspo[0]}
        self.inspo_vecs = {'demo_dark': self.vectors[0]}
        self.inspo_affinity = multi_interest_scores(self.vectors, self.vectors[:2], top_m=2)
        self.closet = [
            {'id': 'tech_black_pants', 'name': 'Black Tech Pants', 'slot': 'bottom', 'photo': '/photo/item/5', 'path': self.items[5]['path'], 'desc': 'wide black pants'},
            {'id': 'charcoal_snap', 'name': 'Charcoal Snap Fleece', 'slot': 'mid', 'photo': '/photo/item/2', 'path': self.items[2]['path'], 'desc': 'charcoal fleece'},
        ]
        self.closet_by_id = {c['id']: c for c in self.closet}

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
        self.auth_map[listing_key] = {'label': 'REAL_SECONDHAND', 'confidence': 100, 'reason': 'manually restored'}
        if listing_key in self.by_key:
            self.by_key[listing_key]['auth'] = self.auth_map[listing_key]
        if not self.demo:
            (self.cache_dir / 'photo_authenticity.json').write_text(json.dumps(self.auth_map, indent=2))
