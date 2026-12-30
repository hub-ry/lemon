"""Explore feed ranking, Lemon Lens visual retrieval, blind cohort queue, and closet profile."""
import base64
import hashlib
import re

import numpy as np
from sklearn.preprocessing import normalize

from discovery_ops import (
    CATEGORY_PRICE_CAPS,
    build_big_brother_quip,
    combine_rank_score,
    discover_brands_for_scores,
    diversify_feed,
    effective_max_price,
    parse_nudge,
)

from lemon_app.config import DEFAULT_STYLE_CONFIG, LENS_CROP_DIR


class FeedEngine:
    def __init__(self, catalog, store, style_cfg):
        self.catalog = catalog
        self.store = store
        self.style_cfg = style_cfg
        self.lens_queries = {}

    def _get_inspo_vec(self, inspo_id):
        if inspo_id not in self.catalog.inspo_by_id:
            return None, None
        if self.catalog.inspo_vecs is None:
            from lens import load_or_encode_inspo

            self.catalog.inspo_vecs = load_or_encode_inspo(self.catalog.inspo)
        vec = self.catalog.inspo_vecs.get(inspo_id)
        return vec, self.catalog.inspo_by_id[inspo_id]['label']

    def register_lens_upload(self, data_url, label='Uploaded photo', slot='auto'):
        """Segment garment and encode an uploaded photo for visual search + dynamic brand discovery."""
        from lens import encode_image_bytes

        raw_b64 = data_url.split(',', 1)[1] if ',' in data_url else data_url
        raw_bytes = base64.b64decode(raw_b64)
        vec, cutout_im, seg_meta = encode_image_bytes(raw_bytes, segment=True, slot=slot)
        lid = hashlib.sha256(raw_bytes + slot.encode()).hexdigest()[:12]
        crop_url = None
        if cutout_im is not None:
            crop_path = LENS_CROP_DIR / f'{lid}.png'
            cutout_im.save(crop_path, format='PNG')
            crop_url = f'/photo/lens/{lid}.png'
        self.lens_queries[lid] = {
            'vec': vec,
            'label': (label or 'Uploaded photo')[:48],
            'crop_url': crop_url,
            'seg': seg_meta,
        }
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
            'label': self.lens_queries[lid]['label'],
            'crop_url': crop_url,
            'seg': seg_meta,
            'discovered_brands': discovered,
        }

    def query_feed(
        self, q='', category='', max_price=None, price_mode='bands', strict_fit=True,
        seed_id=None, inspo_id='', lens_id='', board='', thread='', cohort='all',
        gems_only=False, hide_pants_default=True, limit=80,
    ):
        prospects = self.store.get_prospects_map()
        dismissed = self.store.get_dismissed_set()
        sold_keys = self.store.get_sold_keys()
        threads = self.store.get_threads()
        active_thread = next((t for t in threads if t['slug'] == thread), None) if thread and thread != 'all' else None

        # Decaying live click-session vectors provide immediate feedback without overriding enduring taste.
        recent_clicks = self.store.get_recent_clicks(limit=10)
        click_vecs = []
        click_weights = []
        for rank, ev in enumerate(recent_clicks):
            it_c = self.catalog.by_key.get(ev['listing_key'])
            if it_c is not None:
                click_vecs.append(self.catalog.vectors[it_c['id']])
                click_weights.append(0.78 ** rank)
        click_mat = np.vstack(click_vecs) if click_vecs else None
        click_w = np.array(click_weights, dtype=np.float32) if click_weights else None

        # Scope saved-prospect boost per category so one jacket cannot hijack All.
        prospect_by_cat = {}
        for lk, info in prospects.items():
            if lk not in self.catalog.by_key:
                continue
            if active_thread and info['board'] != active_thread['name']:
                continue
            it_p = self.catalog.by_key[lk]
            prospect_by_cat.setdefault(it_p['category'], []).append(self.catalog.vectors[it_p['id']])
        prospect_mats = {cat: np.vstack(vs) for cat, vs in prospect_by_cat.items()}

        thread_words = [
            w for w in re.split(r'[\s,]+', (active_thread['keywords'] if active_thread else '').lower())
            if len(w) >= 3
        ]
        thread_anchor = None
        if thread_words:
            anchor_idxs = [
                it['id'] for it in self.catalog.items
                if sum(1 for w in thread_words if w in f"{it['title']} {it['brand']}".lower()) >= 1
            ]
            if anchor_idxs:
                thread_anchor = normalize(self.catalog.vectors[anchor_idxs].mean(axis=0, keepdims=True))[0]

        seed_vec, seed_label, lens_mode, lens_crop_url, lens_slot = None, None, False, None, None
        if lens_id and lens_id in self.lens_queries:
            q_entry = self.lens_queries[lens_id]
            seed_vec = q_entry['vec']
            lens_slot = q_entry.get('seg', {}).get('slot')
            slot_txt = f' ({lens_slot})' if lens_slot else ''
            seed_label = f"Lens{slot_txt}: {q_entry['label']}"
            lens_crop_url = q_entry.get('crop_url')
            lens_mode = True
        elif inspo_id:
            iv, ilbl = self._get_inspo_vec(inspo_id)
            if iv is not None:
                seed_vec = iv
                seed_label = f'Inspo Lens: {ilbl}'
                lens_mode = True
        elif seed_id is not None and seed_id in self.catalog.by_id:
            seed_vec = self.catalog.vectors[seed_id]
            seed_label = self.catalog.by_id[seed_id]['title']

        nudge = parse_nudge(q)
        # Auto-scope to pants when Lens explicitly isolates pants and no category filter is set.
        slot_cat = 'pants' if lens_slot == 'pants' else ''
        eff_category = category or nudge['category'] or slot_cat
        eff_max_price = nudge['max_price'] if nudge['max_price'] is not None else max_price
        eff_min_price = nudge['min_price']
        use_bands = (eff_max_price is None and price_mode == 'bands')

        include_terms = nudge['include']
        expanded_terms = nudge['expanded']
        exclude_terms = nudge['exclude']

        default_thread_name = active_thread['name'] if active_thread else (threads[0]['name'] if threads else 'Dark')
        pq_cut = 0.68
        gems_count = 0
        candidates = []
        for it in self.catalog.items:
            lk = it['listing_key']
            if lk in dismissed or lk in sold_keys:
                continue
            auth = it.get('auth')
            if auth and auth.get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
                continue
            if strict_fit and not it['in_size_ok']:
                continue
            pq = float(it.get('photo_quality', 0.78))
            is_low_q = pq < pq_cut
            if is_low_q and it['taste_score'] > 0.0:
                gems_count += 1
            if gems_only and not is_low_q:
                continue
            if not gems_only and seed_vec is None and not board and is_low_q:
                continue
            # Keep secondhand pants opt-in via category chip or search (5.1% blind like rate vs 21.6% outerwear).
            if hide_pants_default and not eff_category and not q and not board and not gems_only and seed_vec is None and it['category'] == 'pants':
                continue
            # Never mix already-voted training archive items into default live Explore.
            if it.get('is_training_item') and cohort != 'archive' and not board and seed_vec is None:
                continue
            if cohort == 'fresh' and not it.get('is_fresh'):
                continue
            if cohort == 'archive' and it.get('is_fresh'):
                continue
            if cohort not in ('', 'all', 'fresh', 'archive') and it.get('cohort') != cohort:
                continue
            if eff_category and it['category'] != eff_category:
                continue
            if eff_max_price is not None and (it['price'] is None or it['price'] > eff_max_price):
                continue
            if use_bands and (it['price'] is None or it['price'] > effective_max_price(it['category'])):
                continue
            if eff_min_price is not None and (it['price'] is None or it['price'] < eff_min_price):
                continue
            if board and (lk not in prospects or prospects[lk]['board'] != board):
                continue

            hay = f"{it['title']} {it['brand']} {it['category']} {it['size']}".lower()
            if exclude_terms and any(ex in hay for ex in exclude_terms):
                continue

            exact_hits = sum(1 for w in include_terms if w in hay)
            exp_hits = sum(1 for w in expanded_terms if w in hay)
            if include_terms and exp_hits == 0 and seed_vec is None:
                continue

            vec = self.catalog.vectors[it['id']]
            deal_boost = it['deal']['boost'] if it.get('deal') else 0.0
            inspo_sim = float(self.catalog.inspo_affinity[it['id']]) if it['id'] < len(self.catalog.inspo_affinity) else 0.0
            cat_p_mat = prospect_mats.get(it['category'])
            p_boost = float((cat_p_mat @ vec).max()) if cat_p_mat is not None else 0.0

            if seed_vec is not None:
                rank_score = float(vec @ seed_vec) * 4.0 + 0.15 * it['taste_score'] + 0.5 * deal_boost
                if include_terms:
                    rank_score += 0.9 * (exact_hits / len(include_terms)) + 0.35 * min(exp_hits, 3)
            else:
                click_boost = 0.0
                if click_mat is not None:
                    click_boost = 0.45 * float(((click_mat @ vec) * click_w).max())
                rank_score = combine_rank_score(it['taste_score'], inspo_sim, deal_boost, self.catalog.rank_weights) + click_boost
                if active_thread:
                    t_hits = sum(1 for w in thread_words if w in hay)
                    rank_score = 0.50 * rank_score + 1.15 * min(t_hits, 3)
                    if thread_anchor is not None:
                        rank_score += 2.0 * float(vec @ thread_anchor)
                    if p_boost:
                        rank_score += 1.4 * p_boost
                elif p_boost:
                    rank_score += 0.65 * p_boost
                if include_terms:
                    rank_score += 1.6 * (exact_hits / len(include_terms)) + 0.35 * min(exp_hits, 3)

            p_info = prospects.get(lk)
            candidates.append((rank_score, {
                'id': it['id'], 'listing_key': lk, 'source': it['source'],
                'title': it['title'], 'brand': it['brand'], 'size': it['size'],
                'price': it['price'], 'category': it['category'], 'deal': it.get('deal'),
                'url': it['url'], 'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else default_thread_name,
                'taste_score': it['taste_score'],
                'photo_quality': pq,
                'quip': build_big_brother_quip(it),
                'expert_verdict': it['expert']['verdict'] if it['expert'] else None,
            }))

        if seed_vec is None and not eff_category and not board:
            ranked_items = diversify_feed(
                candidates, limit=limit, max_cat_run=1, max_brand_run=1, vectors=self.catalog.vectors,
            )
        else:
            candidates.sort(key=lambda pair: -pair[0])
            ranked_items = [c[1] for c in candidates[:limit]]

        discovered_brands = []
        if seed_vec is not None:
            seen_brands = set(self.catalog.liked_brands) | {
                (self.catalog.by_key[lk]['brand'] or '').strip().lower()
                for lk in prospects if lk in self.catalog.by_key
            }
            sims = self.catalog.vectors @ seed_vec
            discovered_brands = discover_brands_for_scores(
                self.catalog.items, sims, self.catalog.brand_med, seen_brands=seen_brands,
            )

        return {
            'total': len(candidates),
            'items': ranked_items,
            'seed': seed_label,
            'lens_mode': lens_mode,
            'lens_crop_url': lens_crop_url,
            'discovered_brands': discovered_brands,
            'parsed_nudge': nudge,
            'category_caps': CATEGORY_PRICE_CAPS,
            'active_thread': active_thread,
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
        prospects = self.store.get_prospects_map()
        dismissed = self.store.get_dismissed_set()
        sold_keys = self.store.get_sold_keys()
        use_bands = (max_price is None and price_mode == 'bands')

        candidates = []
        for it in self.catalog.items:
            if it['id'] == item_id:
                continue
            lk = it['listing_key']
            if lk in dismissed or lk in sold_keys:
                continue
            auth = it.get('auth')
            if auth and auth.get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
                continue
            if strict_fit and not it['in_size_ok']:
                continue
            if max_price is not None and (it['price'] is None or it['price'] > max_price):
                continue
            if use_bands and (it['price'] is None or it['price'] > effective_max_price(it['category'])):
                continue

            vec = self.catalog.vectors[it['id']]
            sim = float(vec @ seed_vec)
            same_cat_bonus = 0.12 if it['category'] == seed_it['category'] else 0.0
            deal_boost = it['deal']['boost'] if it.get('deal') else 0.0
            score = sim * 4.0 + same_cat_bonus + 0.15 * it['taste_score'] + 0.3 * deal_boost
            p_info = prospects.get(lk)
            candidates.append((score, {
                'id': it['id'], 'listing_key': lk, 'source': it['source'],
                'title': it['title'], 'brand': it['brand'], 'size': it['size'],
                'price': it['price'], 'category': it['category'], 'deal': it.get('deal'),
                'url': it['url'], 'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else 'Saved',
                'quip': build_big_brother_quip(it),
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

    def get_blind_queue(self, cohort_id='', max_price=None, limit=60):
        """Interleave unrated fresh items across siglip / moda / combo / random arms blindly."""
        if not self.catalog.cohorts:
            return {'cohort_id': '', 'cohorts': [], 'rated': 0, 'remaining': 0, 'items': []}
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
        if not pool:
            pool = [it for it in self.catalog.items if it.get('cohort') == cid and it['listing_key'] not in voted and it['in_size_ok']]

        by_sig = sorted(pool, key=lambda x: -x.get('frozen_siglip', 0.0))
        by_mod = sorted(pool, key=lambda x: -x.get('frozen_moda', 0.0))
        by_cmb = sorted(pool, key=lambda x: -x.get('frozen_combo', 0.0))
        seed = int.from_bytes(hashlib.sha256(cid.encode('utf-8')).digest()[:4], 'little')
        rng = np.random.default_rng(seed)
        rand_pool = list(pool)
        rng.shuffle(rand_pool)

        # Team Draft Interleaving: shuffle arm draft order every round to avoid first-arm allocation bias.
        arms = [('siglip', by_sig), ('moda', by_mod), ('combo', by_cmb), ('random', rand_pool)]
        ptrs = {name: 0 for name, _ in arms}
        picked, picked_keys = [], set()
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
                        'arm': name, 'source': it['source'], 'title': it['title'],
                        'brand': it['brand'], 'size': it['size'], 'price': it['price'],
                        'category': it['category'], 'url': it['url'], 'photo': it['photo'],
                    })
                    progressed = True
                    if len(picked) >= min(limit, len(pool)):
                        break
            if not progressed:
                break

        return {
            'cohort_id': cid, 'cohorts': self.catalog.cohorts,
            'rated': len(voted), 'remaining': len(pool), 'items': picked,
        }

    def get_cohort_metrics(self, cohort_id=''):
        if not self.catalog.cohorts:
            return {'cohort_id': '', 'status': 'no_cohorts'}
        from ingest_cohort import evaluate_cohort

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
