"""Explore feed ranking, Lemon Lens visual retrieval, blind cohort queue, and closet profile."""
import base64
import hashlib
import threading

import numpy as np

from lemon_app.big_brother import fit_advice, purchase_advice, within_budget
from lemon_app.boards import DiscoverBoards
from lemon_app.config import DEFAULT_STYLE_CONFIG, LENS_CROP_DIR
from lemon_app.discovery_ops import (
    CATEGORY_PRICE_CAPS,
    combine_rank_score,
    discover_brands_for_scores,
    diversify_feed,
    effective_max_price,
    parse_nudge,
    search_patterns,
)
from lemon_app.requests_queue import same_link

PHOTO_QUALITY_CUTOFF = 0.68
CLICK_DECAY = 0.78
CLICK_WEIGHT = 0.45
UNSAVED_WEIGHT = 0.15
PROSPECT_WEIGHT = 0.65
SEARCH_EXACT_WEIGHT = 1.6
SEARCH_EXPANDED_WEIGHT = 0.35


class FeedEngine:
    def __init__(self, catalog, store, style_cfg):
        self.catalog = catalog
        self.store = store
        self.style_cfg = style_cfg
        self.lens_queries = {}
        self._lens_lock = threading.Lock()
        self.boards = DiscoverBoards(catalog, store)

    def _get_inspo_vec(self, inspo_id):
        if inspo_id in self.boards.photos:
            return self.boards.vectors[inspo_id], self.boards.photos[inspo_id]['label']
        if inspo_id not in self.catalog.inspo_by_id:
            return None, None
        if self.catalog.inspo_vecs is None:
            from discovery_lab.lens import load_or_encode_inspo

            self.catalog.inspo_vecs = load_or_encode_inspo(
                self.catalog.inspo, strip_bg=(getattr(self.catalog, 'embedding_mode', 'raw') == 'nobg'),
            )
        vec = self.catalog.inspo_vecs.get(inspo_id)
        return vec, self.catalog.inspo_by_id[inspo_id]['label']

    def register_lens_upload(self, data_url, label='Uploaded photo', slot='auto'):
        """Segment garment and encode an uploaded photo for visual search + dynamic brand discovery."""
        from discovery_lab.lens import encode_lens_views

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
        prospects = self.store.get_prospects_map()
        seen_brands = set(self.catalog.liked_brands) | {
            (self.catalog.by_key[lk]['brand'] or '').strip().lower()
            for lk in prospects if lk in self.catalog.by_key
        }
        sims = self.catalog.vectors @ vec
        discovered = discover_brands_for_scores(
            self.catalog.items, sims, self.catalog.brand_med, seen_brands=seen_brands,
        )
        return {
            'ok': True,
            'lens_id': lid,
            'label': entry['label'],
            'crop_url': crop_url,
            'seg': seg_meta,
            'discovered_brands': discovered,
        }

    def _resolve_seed(self, lens_id='', inspo_id='', seed_id=None):
        """Resolve an optional visual search seed from a Lens upload, Inspo photo, or catalog item."""
        with self._lens_lock:
            q_entry = self.lens_queries.get(lens_id)
        if q_entry is not None:
            slot = q_entry.get('seg', {}).get('slot')
            slot_txt = f' ({slot})' if slot else ''
            return {
                'vec': q_entry['vec'],
                'label': f"Lens{slot_txt}: {q_entry['label']}",
                'lens_mode': True,
                'crop_url': q_entry.get('crop_url'),
                'slot': q_entry['requested_slot'],
                'views': q_entry['views'],
                'has_crop': bool(q_entry.get('crop_url')),
            }
        if inspo_id:
            iv, ilbl = self._get_inspo_vec(inspo_id)
            if iv is not None:
                return {'vec': iv, 'label': f'Inspo Lens: {ilbl}', 'lens_mode': True, 'crop_url': None, 'slot': None}
        if seed_id is not None and seed_id in self.catalog.by_id:
            return {
                'vec': self.catalog.vectors[seed_id],
                'label': self.catalog.by_id[seed_id]['title'],
                'lens_mode': False,
                'crop_url': None,
                'slot': None,
                'embedding_mode': self.catalog.by_id[seed_id].get('embedding_mode'),
            }
        return {'vec': None, 'label': None, 'lens_mode': False, 'crop_url': None, 'slot': None, 'embedding_mode': None}

    @staticmethod
    def _unsaved_penalties(recent_clicks, prospects):
        # A pass is ambiguous. Only demote that listing and never stack repeat views.
        return {ev['listing_key']: UNSAVED_WEIGHT * CLICK_DECAY ** rank
                for rank, ev in reversed(list(enumerate(recent_clicks)))
                if ev.get('unsaved') and ev['listing_key'] not in prospects}

    def _build_session_signals(self, prospects, recent_clicks):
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
        prospect_by_cat = {}
        for lk in prospects:
            it_p = self.catalog.by_key.get(lk)
            if it_p is not None:
                key = (it_p['category'], it_p.get('embedding_mode', 'raw'))
                prospect_by_cat.setdefault(key, []).append(self.catalog.vectors[it_p['id']])
        prospect_mats = {key: np.vstack(vs) for key, vs in prospect_by_cat.items()}
        return click_mat, click_w, prospect_mats, np.array(click_modes) if click_modes else None

    @staticmethod
    def _passes_feed_filters(it, ctx):
        """Apply deterministic availability, quality, cohort, price, and text-nudge gates."""
        lk = it['listing_key']
        if lk in ctx['dismissed'] or lk in ctx['sold_keys']:
            return False, None
        auth = it.get('auth')
        if auth and auth.get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
            return False, None
        if ctx['strict_fit'] and not it['in_size_ok']:
            return False, None
        pq = float(it.get('photo_quality', 0.78))
        is_low_q = pq < PHOTO_QUALITY_CUTOFF
        if ctx['gems_only'] and (not is_low_q or it['taste_score'] <= 0):
            return False, None
        if not ctx['gems_only'] and ctx['seed_vec'] is None and not ctx['board'] and not ctx['request'] and is_low_q:
            return False, None
        if ctx['hide_pants'] and it['category'] == 'pants':
            return False, None
        # Never mix already-voted training archive items into default live Explore.
        cohort = ctx['cohort']
        if it.get('is_training_item') and cohort != 'archive' and not ctx['board']:
            return False, None
        if cohort == 'fresh' and not it.get('is_fresh'):
            return False, None
        if cohort == 'archive' and it.get('is_fresh'):
            return False, None
        if cohort not in ('', 'all', 'fresh', 'archive') and it.get('cohort') != cohort:
            return False, None
        direct = ctx['link'] and same_link(it.get('url'), ctx['link'])
        if not direct and ctx['eff_category'] and it['category'] != ctx['eff_category']:
            return False, None
        cap = effective_max_price(it['category']) if ctx['use_bands'] else ctx['eff_max_price']
        if not within_budget(it, cap):
            return False, None
        if ctx['eff_min_price'] is not None and (it['price'] is None or it['price'] < ctx['eff_min_price']):
            return False, None
        if ctx['board'] and (lk not in ctx['prospects'] or ctx['prospects'][lk]['board'] != ctx['board']):
            return False, None

        hay = f"{it['title']} {it['brand']} {it['category']} {it['size']}".lower()
        if ctx['exclude_terms'] and any(ex in hay for ex in ctx['exclude_terms']):
            return False, None
        exact_hits = sum(1 for w in ctx['include_terms'] if w in hay)
        exp_hits = sum(1 for w in ctx['expanded_terms'] if w in hay)
        patterns = ctx['search_patterns']
        hits = sum(bool(pattern.search(hay)) for pattern in patterns)
        similar = False
        if ctx['link']:
            similar = not direct
        elif hits < len(patterns):
            if not ctx['request']:
                return False, None
            similar = True
        elif ctx['request'] and not patterns and not ctx['has_constraints']:
            return False, None
        if similar and not hits and not ctx['eff_category']:
            return False, None
        return True, (pq, exact_hits, exp_hits, similar, hits)

    def _score_candidate(self, it, ctx, exact_hits, exp_hits):
        """Score a single surviving listing using shared OOF weights or visual-seed similarity."""
        vec = self.catalog.vectors[it['id']]
        include_terms = ctx['include_terms']

        if ctx['seed_vec'] is not None:
            if ctx['views'] is not None:
                similarities = ctx['views'] @ vec
                if ctx['has_crop']:
                    similarities[-1] -= 0.05
                return 12 * float(similarities.max()) + 0.04 * it['taste_score']
            seed_mode = ctx.get('seed_mode')
            sim_val = float(vec @ ctx['seed_vec']) if (not seed_mode or it.get('embedding_mode') == seed_mode) else 0.0
            score = sim_val * 4.0 + 0.15 * it['taste_score']
            if include_terms:
                score += 0.9 * (exact_hits / len(include_terms)) + SEARCH_EXPANDED_WEIGHT * min(exp_hits, 3)
            return score

        mode = it.get('embedding_mode', 'raw')
        inspo_sim = float(self.catalog.inspo_affinity[it['id']]) if it['id'] < len(self.catalog.inspo_affinity) else 0.0
        # The vote model learned to reward higher prices. Apply value only in purchase_advice.
        if self.boards.legacy:
            inspo_sim = 0.0
        score = combine_rank_score(it['taste_score'], inspo_sim, 0.0, self.catalog.rank_weights)
        score += float(self.boards.bias[it['id']])
        if ctx['click_mat'] is not None:
            click_modes = ctx.get('click_modes')
            if click_modes is None:
                score += CLICK_WEIGHT * float(((ctx['click_mat'] @ vec) * ctx['click_w']).max())
            else:
                same_mode = click_modes == mode
                if same_mode.any():
                    score += CLICK_WEIGHT * float(((ctx['click_mat'][same_mode] @ vec) * ctx['click_w'][same_mode]).max())
        cat_p_mat = ctx['prospect_mats'].get((it['category'], mode))
        if cat_p_mat is not None:
            score += PROSPECT_WEIGHT * float((cat_p_mat @ vec).max())
        if include_terms:
            score += SEARCH_EXACT_WEIGHT * (exact_hits / len(include_terms)) + SEARCH_EXPANDED_WEIGHT * min(exp_hits, 3)
        return score

    def query_feed(
        self, q='', category='', max_price=None, price_mode='bands', strict_fit=True,
        seed_id=None, inspo_id='', lens_id='', board='', cohort='all',
        gems_only=False, hide_pants_default=True, limit=80, request=None,
    ):
        prospects = self.store.get_prospects_map()
        dismissed = self.store.get_dismissed_set()
        sold_keys = self.store.get_sold_keys()
        recent_clicks = self.store.get_recent_clicks(limit=10)
        penalties = self._unsaved_penalties(recent_clicks, prospects)
        positive = [ev for ev in recent_clicks if not ev.get('unsaved') and ev['listing_key'] not in penalties]
        click_mat, click_w, prospect_mats, click_modes = self._build_session_signals(prospects, positive)

        seed = self._resolve_seed(lens_id=lens_id, inspo_id=inspo_id, seed_id=seed_id)
        if request:
            q = request['query']
        nudge = parse_nudge(q)
        slot_cat = 'pants' if seed['slot'] == 'pants' else ''
        eff_category = nudge['category'] or category or slot_cat
        eff_max_price = min((p for p in (nudge['max_price'], max_price) if p is not None), default=None)
        ctx = {
            'request': request,
            'link': request['text'] if request and request['kind'] == 'link' else '',
            'has_constraints': any(nudge[k] for k in ('exclude', 'category', 'min_price', 'max_price')),
            'prospects': prospects,
            'dismissed': dismissed,
            'sold_keys': sold_keys,
            'strict_fit': strict_fit,
            'gems_only': gems_only,
            'seed_vec': seed['vec'],
            'views': seed.get('views'),
            'has_crop': seed.get('has_crop'),
            'seed_mode': seed.get('embedding_mode'),
            'board': board,
            'cohort': cohort,
            'eff_category': eff_category,
            'eff_max_price': eff_max_price,
            'eff_min_price': nudge['min_price'],
            'use_bands': eff_max_price is None and price_mode == 'bands',
            'hide_pants': hide_pants_default and not eff_category and not q and not request and not board and not gems_only and seed['vec'] is None,
            'include_terms': nudge['include'],
            'search_patterns': search_patterns(nudge['include']),
            'expanded_terms': nudge['expanded'],
            'exclude_terms': nudge['exclude'],
            'click_mat': click_mat,
            'click_w': click_w,
            'click_modes': click_modes,
            'prospect_mats': prospect_mats,
        }

        # The tools badge follows the Gems tab's own price and fit controls.
        gems_ctx = dict(ctx, gems_only=True, request=None, link='', board='', seed_vec=None, cohort='all',
                        hide_pants=False, eff_category='', eff_min_price=None,
                        eff_max_price=max_price, use_bands=max_price is None and price_mode == 'bands',
                        include_terms=[], expanded_terms=[], search_patterns=[], exclude_terms=[])
        similar_candidates = []
        gems_count = 0
        candidates = []
        for it in self.catalog.items:
            if self._passes_feed_filters(it, gems_ctx)[0] and not (strict_fit and purchase_advice(it).misfit):
                gems_count += 1
            ok, match = self._passes_feed_filters(it, ctx)
            if not ok:
                continue
            pq, exact_hits, exp_hits, similar, hits = match
            advice = purchase_advice(it)
            if strict_fit and advice.misfit and not board and cohort != 'archive':
                continue
            rank_score = self._score_candidate(it, ctx, exact_hits, exp_hits)
            rank_score += advice.adjustment * (0.15 if ctx['views'] is not None else 1.0)
            lk = it['listing_key']
            p_info = prospects.get(lk)
            target = similar_candidates if similar else candidates
            if similar:
                rank_score += hits
            target.append((rank_score - penalties.get(lk, 0), {
                'id': it['id'], 'listing_key': lk, 'source': it['source'],
                'title': it['title'], 'brand': it['brand'], 'size': it['size'],
                'price': it['price'], 'category': it['category'], 'deal': it.get('deal'),
                'url': it['url'], 'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else 'Dark',
                'taste_score': it['taste_score'],
                'embedding_mode': it.get('embedding_mode', 'raw'),
                'photo_quality': pq,
                'fit_check': advice.fit_check, 'purchase_adjustment': advice.adjustment, 'quip': advice.quip(it),
                'expert_verdict': it['expert']['verdict'] if it['expert'] else None,
            }))

        if seed['vec'] is None and not eff_category and not board:
            ranked_items = diversify_feed(
                candidates, limit=limit, max_cat_run=1, max_brand_run=1, vectors=self.catalog.vectors,
            )
        else:
            candidates.sort(key=lambda pair: -pair[0])
            ranked_items = [c[1] for c in candidates[:limit]]

        discovered_brands = []
        if seed['vec'] is not None:
            seen_brands = set(self.catalog.liked_brands) | {
                (self.catalog.by_key[lk]['brand'] or '').strip().lower()
                for lk in prospects if lk in self.catalog.by_key
            }
            discovered_brands = discover_brands_for_scores(
                self.catalog.items, self.catalog.vectors @ seed['vec'], self.catalog.brand_med, seen_brands=seen_brands,
            )

        return {
            'total': len(candidates),
            'items': ranked_items,
            'request': request,
            'similar': [row for _, row in sorted(similar_candidates, key=lambda x: -x[0])[:20]],
            'seed': seed['label'],
            'lens_mode': seed['lens_mode'],
            'lens_crop_url': seed['crop_url'],
            'discovered_brands': discovered_brands,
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

    def get_similar_board(self, item_id, limit=24, max_price=None, price_mode='bands', strict_fit=True):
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
        use_bands = (max_price is None and price_mode == 'bands')

        candidates = []
        for it in self.catalog.items:
            if it['id'] == item_id or it.get('is_training_item'):
                continue
            if seed_mode and it.get('embedding_mode') and it['embedding_mode'] != seed_mode:
                continue
            lk = it['listing_key']
            if lk in dismissed or lk in sold_keys:
                continue
            auth = it.get('auth')
            if auth and auth.get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
                continue
            if strict_fit and not it['in_size_ok']:
                continue
            cap = effective_max_price(it['category']) if use_bands else max_price
            if not within_budget(it, cap):
                continue

            advice = purchase_advice(it)
            if strict_fit and advice.misfit:
                continue
            vec = self.catalog.vectors[it['id']]
            sim = float(vec @ seed_vec)
            same_cat_bonus = 0.12 if it['category'] == seed_it['category'] else 0.0
            score = advice.adjustment + sim * 4.0 + same_cat_bonus + 0.15 * it['taste_score']
            p_info = prospects.get(lk)
            candidates.append((score - penalties.get(lk, 0), {
                'id': it['id'], 'listing_key': lk, 'source': it['source'],
                'title': it['title'], 'brand': it['brand'], 'size': it['size'],
                'price': it['price'], 'category': it['category'], 'deal': it.get('deal'),
                'url': it['url'], 'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else 'Saved',
                'fit_check': advice.fit_check, 'purchase_adjustment': advice.adjustment, 'quip': advice.quip(it),
                'similarity': round(sim, 3),
            }))

        # Apply Visual MMR without forcing cross-category balance so the board stays visually tight.
        candidates.sort(key=lambda pair: -pair[0])
        picked, picked_vecs = [], []
        for _, item in candidates[:max(limit * 4, 80)]:
            v = self.catalog.vectors[item['id']]
            if picked_vecs and max(float(v @ pv) for pv in picked_vecs[-8:]) > 0.90:
                continue
            picked.append(item)
            picked_vecs.append(v)
            if len(picked) >= limit:
                break

        seen_brands = set(self.catalog.liked_brands) | {
            (self.catalog.by_key[lk]['brand'] or '').strip().lower()
            for lk in prospects if lk in self.catalog.by_key
        }
        sims = self.catalog.vectors @ seed_vec
        if seed_mode:
            compat = np.array([it.get('embedding_mode', seed_mode) == seed_mode for it in self.catalog.items], dtype=bool)
            sims = np.where(compat, sims, -1.0)
        discovered = discover_brands_for_scores(
            self.catalog.items, sims, self.catalog.brand_med, seen_brands=seen_brands, max_brands=6,
        )
        return {
            'seed_id': item_id,
            'seed_title': seed_it['title'],
            'total': len(candidates),
            'items': picked,
            'discovered_brands': discovered,
        }

    def get_blind_queue(self, cohort_id='', max_price=None, limit=60, mode='uniform'):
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

    def get_cohort_metrics(self, cohort_id=''):
        if not self.catalog.cohorts:
            return {'cohort_id': '', 'status': 'no_cohorts'}
        from discovery_lab.ingest_cohort import evaluate_cohort

        cid = cohort_id or self.catalog.cohorts[-1]['cohort_id']
        return evaluate_cohort(cid, db_path=self.store.db_path)

    def get_closet_and_profile(self):
        prospects = self.store.get_prospects_map()
        prospected_items = []
        all_boards = [t['name'] for t in self.store.get_threads()]
        by_board = {b: [] for b in all_boards}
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
                    'past_votes': len(self.catalog.items),
                    'closet_photos': len(self.catalog.closet),
                    'inspo_photos': len(self.catalog.inspo),
                    'active_prospects': len(prospected_items),
                },
            },
        }
