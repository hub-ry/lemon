"""Explore feed ranking, Lemon Lens visual retrieval, blind cohort queue, and closet profile."""
import base64
import hashlib
import threading
from dataclasses import replace
from typing import Any

import numpy as np

from lemon_app.big_brother import fit_advice
from lemon_app.boards import DiscoverBoards
from lemon_app.catalog import CatalogIndex
from lemon_app.config import DEFAULT_STYLE_CONFIG, LENS_CROP_DIR
from lemon_app.discovery_ops import (
    CATEGORY_PRICE_CAPS,
    combine_rank_score,
    discover_brands_for_scores,
    diversify_feed,
    effective_max_price,
    parse_nudge,
)
from lemon_app.feed import (
    Eligibility,
    FeedFilters,
    Match,
    Search,
    SessionSignals,
    VisualSeed,
    is_gem,
    listing_card,
)
from lemon_app.storage import Click, Prospect, ProspectStore

Card = dict[str, Any]
Candidates = list[tuple[float, Card]]
Prospects = dict[str, Prospect]
Response = dict[str, Any]

CLICK_DECAY = 0.78
CLICK_WEIGHT = 0.45
UNSAVED_WEIGHT = 0.15
PROSPECT_WEIGHT = 0.65
SEARCH_EXACT_WEIGHT = 1.6


class FeedEngine:
    def __init__(self, catalog: CatalogIndex, store: ProspectStore, style_cfg: dict[str, Any]) -> None:
        self.catalog = catalog
        self.store = store
        self.style_cfg = style_cfg
        self.lens_queries: dict[str, dict[str, Any]] = {}
        self._lens_lock = threading.Lock()
        self.boards = DiscoverBoards(catalog, store)

    def _get_inspo_vec(self, inspo_id: str) -> tuple[np.ndarray | None, str | None]:
        if inspo_id in self.boards.photos:
            return self.boards.vectors[inspo_id], self.boards.photos[inspo_id]['label']
        if inspo_id not in self.catalog.inspo_by_id:
            return None, None
        if self.catalog.inspo_vecs is None:
            from lemon_app.lens import load_or_encode_inspo

            self.catalog.inspo_vecs = load_or_encode_inspo(
                self.catalog.inspo, strip_bg=(getattr(self.catalog, 'embedding_mode', 'raw') == 'nobg'),
            )
        vec = self.catalog.inspo_vecs.get(inspo_id)
        return vec, self.catalog.inspo_by_id[inspo_id]['label']

    def register_lens_upload(self, data_url: str, label: str = 'Uploaded photo', slot: str = 'auto') -> Response:
        """Segment garment and encode an uploaded photo for visual search + dynamic brand discovery."""
        from lemon_app.lens import encode_lens_views

        raw_b64 = data_url.split(',', 1)[1] if ',' in data_url else data_url
        if len(raw_b64) > 16 * 1024 * 1024:
            raise ValueError('Use a photo under 12 MB.')
        raw_bytes = base64.b64decode(raw_b64, validate=True)
        views, cutout_im, seg_meta = encode_lens_views(raw_bytes, slot)
        vec = views[0]
        lid = hashlib.sha256(raw_bytes + slot.encode()).hexdigest()[:12]
        crop_url = None
        if cutout_im is not None:
            crop_path = LENS_CROP_DIR / f'{lid}.png'
            cutout_im.save(crop_path, format='PNG')
            crop_url = f'/photo/lens/{lid}.png'
        entry = {
            'views': views,
            'requested_slot': slot,
            'vec': vec,
            'label': (label or 'Uploaded photo')[:48],
            'crop_url': crop_url,
            'seg': seg_meta,
        }
        with self._lens_lock:
            self.lens_queries.pop(lid, None)
            self.lens_queries[lid] = entry
            if len(self.lens_queries) > 32:
                del self.lens_queries[next(iter(self.lens_queries))]
        discovered = self._brands(vec, self.store.get_prospects_map())
        return {
            'ok': True,
            'lens_id': lid,
            'label': entry['label'],
            'crop_url': crop_url,
            'seg': seg_meta,
            'discovered_brands': discovered,
        }

    def _resolve_seed(self, lens_id: str = '', inspo_id: str = '', seed_id: int | None = None) -> VisualSeed:
        """Resolve an optional visual search seed from a Lens upload, Inspo photo, or catalog item."""
        with self._lens_lock:
            q_entry = self.lens_queries.get(lens_id)
        if q_entry is not None:
            slot = q_entry.get('seg', {}).get('slot')
            slot_txt = f' ({slot})' if slot else ''
            return VisualSeed(q_entry['vec'], f"Lens{slot_txt}: {q_entry['label']}", True,
                              q_entry['crop_url'], q_entry['requested_slot'], q_entry['views'])
        if inspo_id:
            iv, ilbl = self._get_inspo_vec(inspo_id)
            if iv is not None:
                return VisualSeed(iv, f'Inspo Lens: {ilbl}', lens_mode=True)
        if seed_id is not None and seed_id in self.catalog.by_id:
            item = self.catalog.by_id[seed_id]
            return VisualSeed(self.catalog.vectors[seed_id], item['title'], embedding_mode=item.get('embedding_mode'))
        return VisualSeed()

    def _brands(
        self, vector: np.ndarray | None, prospects: Prospects,
        mode: str | None = None, limit: int = 8,
    ) -> list[dict[str, Any]]:
        if vector is None:
            return []
        seen = set(self.catalog.liked_brands) | {
            (self.catalog.by_key[lk]['brand'] or '').strip().lower()
            for lk in prospects if lk in self.catalog.by_key
        }
        sims = self.catalog.vectors @ vector
        if mode:
            compat = [it.get('embedding_mode', mode) == mode for it in self.catalog.items]
            sims = np.where(compat, sims, -1.0)
        return discover_brands_for_scores(self.catalog.items, sims, self.catalog.brand_med,
                                          seen_brands=seen, max_brands=limit)

    @staticmethod
    def _unsaved_penalties(recent_clicks: list[Click], prospects: Prospects) -> dict[str, float]:
        # A pass is ambiguous. Only demote that listing and never stack repeat views.
        return {ev['listing_key']: UNSAVED_WEIGHT * CLICK_DECAY ** rank
                for rank, ev in reversed(list(enumerate(recent_clicks)))
                if ev.get('unsaved') and ev['listing_key'] not in prospects}

    def _build_session_signals(self, prospects: Prospects, recent_clicks: list[Click]) -> SessionSignals:
        """Build decaying click-session vectors and category-scoped prospect matrices."""
        click_vecs, click_weights, click_modes = [], [], []
        for rank, ev in enumerate(recent_clicks):
            it_c = self.catalog.by_key.get(ev['listing_key'])
            if it_c is not None:
                click_vecs.append(self.catalog.vectors[it_c['id']])
                click_weights.append(CLICK_DECAY ** rank)
                click_modes.append(it_c.get('embedding_mode', 'raw'))
        click_mat = np.vstack(click_vecs) if click_vecs else None
        click_w = np.array(click_weights, dtype=np.float32) if click_weights else None

        # Scope saved-prospect boost per (category, embedding_mode) so spaces and categories never cross.
        prospect_by_cat: dict[tuple[str, str], list[np.ndarray]] = {}
        for lk in prospects:
            it_p = self.catalog.by_key.get(lk)
            if it_p is not None:
                key = (it_p['category'], it_p.get('embedding_mode', 'raw'))
                prospect_by_cat.setdefault(key, []).append(self.catalog.vectors[it_p['id']])
        prospect_mats = {key: np.vstack(vs) for key, vs in prospect_by_cat.items()}
        return SessionSignals(click_mat, click_w, prospect_mats, np.array(click_modes) if click_modes else None)

    def _score_candidate(self, item: Card, seed: VisualSeed, signals: SessionSignals, match: Match) -> float:
        idx = item['id']
        vec = self.catalog.vectors[idx]
        taste = item['taste_score']
        if seed.views is not None:
            similarities = seed.views @ vec
            if seed.crop_url:
                similarities[-1] -= 0.05
            return 12 * float(similarities.max()) + 0.04 * taste
        if seed.vec is not None:
            compatible = not seed.embedding_mode or item.get('embedding_mode') == seed.embedding_mode
            similarity = float(vec @ seed.vec) if compatible else 0.0
            return similarity * 4.0 + 0.15 * taste + match.boost(0.9)

        affinity = self.catalog.inspo_affinity
        inspo = float(affinity[idx]) if not self.boards.legacy and idx < len(affinity) else 0.0
        # Price belongs in purchase advice, never in the learned taste weights.
        score = combine_rank_score(taste, inspo, 0.0, self.catalog.rank_weights)
        score += float(self.boards.bias[idx])
        mode = item.get('embedding_mode', 'raw')
        if signals.clicks is not None:
            assert signals.modes is not None and signals.weights is not None
            mask = signals.modes == mode
            if mask.any():
                score += CLICK_WEIGHT * float(((signals.clicks[mask] @ vec) * signals.weights[mask]).max())
        saved = signals.prospects.get((item['category'], mode))
        if saved is not None:
            score += PROSPECT_WEIGHT * float((saved @ vec).max())
        return score + match.boost(SEARCH_EXACT_WEIGHT)

    def _candidates(
        self, filters: FeedFilters, signals: SessionSignals,
        prospects: Prospects, penalties: dict[str, float],
    ) -> tuple[Candidates, Candidates]:
        primary: Candidates = []
        alternatives: Candidates = []
        for item in self.catalog.items:
            key = item['listing_key']
            prospect = prospects.get(key)
            match = filters.match(item, prospect)
            if match is None:
                continue
            advice = filters.eligibility.review(item)
            if advice is None:
                continue
            score = self._score_candidate(item, filters.seed, signals, match)
            score += advice.adjustment * (0.15 if filters.seed.views is not None else 1.0)
            if match.similar:
                score += match.hits
            target = alternatives if match.similar else primary
            target.append((score - penalties.get(key, 0), listing_card(item, advice, prospect)))
        return primary, alternatives

    def query_feed(
        self, q: str = '', category: str = '', max_price: float | None = None,
        price_mode: str = 'bands', strict_fit: bool = True,
        seed_id: int | None = None, inspo_id: str = '', lens_id: str = '', board: str = '', cohort: str = 'all',
        gems_only: bool = False, hide_pants_default: bool = True, limit: int = 80, request: dict[str, Any] | None = None,
    ) -> Response:
        prospects = self.store.get_prospects_map()
        dismissed = self.store.get_dismissed_set()
        sold_keys = self.store.get_sold_keys()
        recent_clicks = self.store.get_recent_clicks(limit=10)
        penalties = self._unsaved_penalties(recent_clicks, prospects)
        positive = [ev for ev in recent_clicks if not ev.get('unsaved') and ev['listing_key'] not in penalties]
        signals = self._build_session_signals(prospects, positive)
        seed = self._resolve_seed(lens_id=lens_id, inspo_id=inspo_id, seed_id=seed_id)
        q = request['query'] if request else q
        nudge = parse_nudge(q)
        category = nudge['category'] or category or ('pants' if seed.slot == 'pants' else '')
        search = Search.from_nudge(nudge, category, request)
        maximum = min((p for p in (nudge['max_price'], max_price) if p is not None), default=None)
        # The Gems badge follows its own tab's price and fit settings.
        base = Eligibility(dismissed | sold_keys, strict_fit, price_mode, max_price)
        gems_count = sum(1 for it in self.catalog.items if is_gem(it) and base.review(it) is not None)
        eligibility = replace(base, maximum=maximum, minimum=nudge['min_price'],
                              archive=cohort == 'archive', saved=bool(board))
        plain = seed.vec is None and not category and not board
        hide_pants = hide_pants_default and plain and not (q or request or gems_only)
        filters = FeedFilters(eligibility, search, seed, cohort, board, gems_only, hide_pants)
        candidates, similar_candidates = self._candidates(filters, signals, prospects, penalties)
        if plain:
            ranked_items = diversify_feed(
                candidates, limit=limit, max_cat_run=1, max_brand_run=1, vectors=self.catalog.vectors,
            )
        else:
            candidates.sort(key=lambda pair: -pair[0])
            ranked_items = [c[1] for c in candidates[:limit]]

        return {
            'total': len(candidates),
            'items': ranked_items,
            'request': request,
            'similar': [row for _, row in sorted(similar_candidates, key=lambda x: -x[0])[:20]],
            'seed': seed.label,
            'lens_mode': seed.lens_mode,
            'lens_crop_url': seed.crop_url,
            'discovered_brands': self._brands(seed.vec, prospects),
            'parsed_nudge': nudge,
            'category_caps': CATEGORY_PRICE_CAPS,
            'prospect_count': len(prospects),
            'flagged_count': len(self.catalog.get_flagged_items()),
            'cohorts': self.catalog.cohorts,
            'fresh_count': sum(1 for it in self.catalog.items if it.get('is_fresh')),
            'gems_count': gems_count,
            'session_clicks': len(recent_clicks),
            'sold_hidden': len(sold_keys),
        }

    def get_similar_board(
        self, item_id: int, limit: int = 24, max_price: float | None = None,
        price_mode: str = 'bands', strict_fit: bool = True,
    ) -> Response:
        """Return a Pinterest-style 'More Like This' board and discovered brands for any clicked listing."""
        if item_id not in self.catalog.by_id:
            return {'items': [], 'discovered_brands': [], 'total': 0}
        seed_it = self.catalog.by_id[item_id]
        seed_vec = self.catalog.vectors[item_id]
        seed_mode = seed_it.get('embedding_mode')
        prospects = self.store.get_prospects_map()
        dismissed = self.store.get_dismissed_set()
        sold_keys = self.store.get_sold_keys()
        penalties = self._unsaved_penalties(self.store.get_recent_clicks(limit=10), prospects)
        eligibility = Eligibility(dismissed | sold_keys, strict_fit, price_mode, max_price)
        candidates = []
        for it in self.catalog.items:
            if it['id'] == item_id or (seed_mode and it.get('embedding_mode', seed_mode) != seed_mode):
                continue
            advice = eligibility.review(it)
            if advice is None:
                continue
            lk = it['listing_key']
            sim = float(self.catalog.vectors[it['id']] @ seed_vec)
            bonus = 0.12 if it['category'] == seed_it['category'] else 0.0
            score = advice.adjustment + sim * 4.0 + bonus + 0.15 * it['taste_score']
            card = listing_card(it, advice, prospects.get(lk), similarity=sim)
            candidates.append((score - penalties.get(lk, 0), card))

        # Apply Visual MMR without forcing cross-category balance so the board stays visually tight.
        candidates.sort(key=lambda pair: -pair[0])
        picked: list[Card] = []
        picked_vecs: list[np.ndarray] = []
        for _, item in candidates[:max(limit * 4, 80)]:
            v = self.catalog.vectors[item['id']]
            if picked_vecs and max(float(v @ pv) for pv in picked_vecs[-8:]) > 0.90:
                continue
            picked.append(item)
            picked_vecs.append(v)
            if len(picked) >= limit:
                break

        discovered = self._brands(seed_vec, prospects, mode=seed_mode, limit=6)
        return {
            'seed_id': item_id,
            'seed_title': seed_it['title'],
            'total': len(candidates),
            'items': picked,
            'discovered_brands': discovered,
        }

    def get_blind_queue(
        self, cohort_id: str = '', max_price: float | None = None, limit: int = 60, mode: str = 'uniform',
    ) -> Response:
        """Serve unrated fresh items blindly. Defaults to uniform-random order to avoid rank-fatigue bias."""
        if not self.catalog.cohorts:
            return {'cohort_id': '', 'cohorts': [], 'rated': 0, 'remaining': 0, 'mode': mode, 'items': []}
        cid = cohort_id or self.catalog.cohorts[-1]['cohort_id']
        voted = self.store.get_cohort_votes_map(cid)
        pool = [
            it for it in self.catalog.items
            if it.get('cohort') == cid
            and it['listing_key'] not in voted
            and it['in_size_ok']
            and not (it.get('auth') and it['auth'].get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'))
            and (it['price'] is not None and it['price'] <= effective_max_price(it.get('category'), max_price=max_price))
        ]
        seed = int.from_bytes(hashlib.sha256(cid.encode('utf-8')).digest()[:4], 'little')
        rng = np.random.default_rng(seed)
        rand_pool = sorted(pool, key=lambda x: x['listing_key'])
        rng.shuffle(rand_pool)

        picked = []
        if mode == 'uniform':
            for idx, it in enumerate(rand_pool[:limit]):
                picked.append({
                    'id': it['id'], 'listing_key': it['listing_key'], 'cohort_id': cid,
                    'arm': 'uniform', 'presented_idx': len(voted) + idx,
                    'source': it['source'], 'title': it['title'],
                    'brand': it['brand'], 'size': it['size'], 'price': it['price'],
                    'category': it['category'], 'url': it['url'], 'photo': it['photo'],
                })
        else:
            by_sig = sorted(pool, key=lambda x: -x.get('frozen_siglip', 0.0))
            by_mod = sorted(pool, key=lambda x: -x.get('frozen_moda', 0.0))
            by_cmb = sorted(pool, key=lambda x: -x.get('frozen_combo', 0.0))
            arms = [('siglip', by_sig), ('moda', by_mod), ('combo', by_cmb), ('random', rand_pool)]
            ptrs = {name: 0 for name, _ in arms}
            picked_keys = set()
            while len(picked) < min(limit, len(pool)):
                progressed = False
                round_arms = list(arms)
                rng.shuffle(round_arms)
                for name, arr in round_arms:
                    while ptrs[name] < len(arr) and arr[ptrs[name]]['listing_key'] in picked_keys:
                        ptrs[name] += 1
                    if ptrs[name] < len(arr):
                        it = arr[ptrs[name]]
                        ptrs[name] += 1
                        picked_keys.add(it['listing_key'])
                        picked.append({
                            'id': it['id'], 'listing_key': it['listing_key'], 'cohort_id': cid,
                            'arm': name, 'presented_idx': len(voted) + len(picked),
                            'source': it['source'], 'title': it['title'],
                            'brand': it['brand'], 'size': it['size'], 'price': it['price'],
                            'category': it['category'], 'url': it['url'], 'photo': it['photo'],
                        })
                        progressed = True
                        if len(picked) >= min(limit, len(pool)):
                            break
                if not progressed:
                    break

        return {
            'cohort_id': cid, 'cohorts': self.catalog.cohorts, 'mode': mode,
            'rated': len(voted), 'remaining': len(pool), 'items': picked,
        }

    def get_cohort_metrics(self, cohort_id: str = '') -> Response:
        if not self.catalog.cohorts:
            return {'cohort_id': '', 'status': 'no_cohorts'}
        from lemon_app.cohort_metrics import evaluate_cohort

        cid = cohort_id or self.catalog.cohorts[-1]['cohort_id']
        return evaluate_cohort(cid, db_path=self.store.db_path)

    def get_closet_and_profile(self) -> Response:
        prospects = self.store.get_prospects_map()
        prospected_items = []
        all_boards = [t['name'] for t in self.store.get_threads()]
        by_board: dict[str, list[Card]] = {b: [] for b in all_boards}
        for lk, info in sorted(prospects.items(), key=lambda kv: kv[1]['saved_at'], reverse=True):
            it = self.catalog.by_key.get(lk)
            if not it:
                continue
            row = {
                'id': it['id'], 'listing_key': lk, 'title': it['title'], 'brand': it['brand'],
                'price': it['price'], 'size': it['size'], 'category': it['category'],
                'fit_check': fit_advice(it).fit_check,
                'photo': it['photo'], 'url': it['url'], 'board': info['board'], 'saved_at': info['saved_at'],
            }
            prospected_items.append(row)
            by_board.setdefault(info['board'], []).append(row)
        return {
            'closet': self.catalog.closet,
            'prospects': prospected_items,
            'by_board': by_board,
            'boards': list(by_board.keys()),
            'threads': self.store.get_threads(),
            'inspo': self.catalog.inspo,
            'recent_sessions': self.store.get_recent_sessions(),
            'taste_profile': {
                'archetype': self.style_cfg.get('archetype', DEFAULT_STYLE_CONFIG['archetype']),
                'what_it_says': self.style_cfg.get('what_it_says', DEFAULT_STYLE_CONFIG['what_it_says']),
                'body_rules': self.style_cfg.get('body_rules', DEFAULT_STYLE_CONFIG['body_rules']),
                'gaps': self.style_cfg.get('gaps', []),
                'signals': {
                    'past_votes': sum(item.get('past_vote') is not None for item in self.catalog.items),
                    'closet_photos': len(self.catalog.closet),
                    'inspo_photos': len(self.catalog.inspo),
                    'active_prospects': len(prospected_items),
                },
            },
        }
