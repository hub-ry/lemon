"""External inference providers (Gemini 4-pillar critic, BFL FLUX.2, Gemini mannequin try-on)."""
import base64
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from discovery_ops import suggest_outfit_recipes
from expert import SYSTEM_PROMPT

from lemon_app.config import (
    BASES_DIR,
    BFL_ENDPOINTS,
    DEFAULT_STYLE_CONFIG,
    IMAGE_MODEL_FAST,
    IMAGE_MODEL_PRO,
    MANNEQUIN_CACHE,
    PREBAKED_BASES,
    SNAPSHOT_CACHE,
    SSL_CTX,
    TEXT_MODEL,
)
from lemon_app.liveness import check_listing_url


class VisionProviders:
    def __init__(self, catalog, store, style_cfg, api_key='', bfl_key='', bible='', snapshot_cache=SNAPSHOT_CACHE, mannequin_cache=MANNEQUIN_CACHE):
        self.catalog = catalog
        self.store = store
        self.style_cfg = style_cfg
        self.api_key = api_key
        self.bfl_key = bfl_key
        self.bible = bible
        self.snapshot_cache = Path(snapshot_cache)
        self.mannequin_cache = Path(mannequin_cache)
        self.snapshot_cache.mkdir(parents=True, exist_ok=True)
        self.mannequin_cache.mkdir(parents=True, exist_ok=True)

    def suggest_closet_pairings(self, item):
        cat = item['category']
        title_l = (item['title'] or '').lower()
        is_olive = any(w in title_l for w in ('olive', 'green', 'moss', 'sage', 'khaki'))
        if cat == 'pants':
            return ['charcoal_snap'] if 'charcoal_snap' in self.catalog.closet_by_id else ['duluth_henley']
        if cat in ('outerwear', 'knits', 'tops'):
            return ['tech_black_pants' if is_olive else 'tech_olive_pants']
        return ['tech_black_pants']

    def mannequin_cache_key(self, listing_key, closet_ids, backend='gemini', shoe_style='black leather lug-sole derbies'):
        raw = f"v7|{backend}|{listing_key or 'closet_only'}|{'+'.join(sorted(closet_ids))}|{shoe_style}"
        return hashlib.sha256(raw.encode()).hexdigest()[:18]

    def check_item_liveness(self, item, ttl_hours=6):
        """Return cached or freshly checked availability status ('active' | 'sold' | 'unknown')."""
        lk = item['listing_key']
        cached = self.store.get_listing_status(lk)
        if cached and cached.get('checked_at'):
            try:
                ts = datetime.fromisoformat(cached['checked_at'].replace('Z', '+00:00'))
                age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
                if age_h < ttl_hours:
                    return cached
            except ValueError:
                pass
        if self.catalog.demo or not item.get('url'):
            return {'status': 'unknown', 'detail': 'demo_or_no_url', 'checked_at': ''}
        status, detail = check_listing_url(item['url'])
        self.store.set_listing_status(lk, status, detail)
        return self.store.get_listing_status(lk) or {'status': status, 'detail': detail, 'checked_at': ''}

    def sweep_liveness(self, listing_keys, max_items=15):
        """Lightweight liveness check on saved prospects or top active cards."""
        results = {}
        for lk in list(listing_keys)[:max_items]:
            it = self.catalog.by_key.get(lk)
            if not it:
                continue
            results[lk] = self.check_item_liveness(it)
        return {'checked': len(results), 'sold': sum(1 for v in results.values() if v.get('status') == 'sold'), 'results': results}

    def get_or_build_snapshot(self, item_id, check_live=True):
        it = self.catalog.by_id[item_id]
        lk = it['listing_key']
        availability = self.check_item_liveness(it) if check_live else (self.store.get_listing_status(lk) or {'status': 'unknown', 'detail': ''})
        cache_file = self.snapshot_cache / f'{hashlib.sha256(lk.encode()).hexdigest()[:16]}.json'

        verdict = it.get('expert')
        if not verdict and cache_file.exists():
            verdict = json.loads(cache_file.read_text())
        if not verdict:
            verdict = self._call_critic(it)
            # Never cache the offline placeholder, or adding a key later would never reach the critic.
            if verdict.get('score', -1) >= 0 and not verdict.get('offline'):
                cache_file.write_text(json.dumps(verdict, indent=2))
                it['expert'] = verdict

        pair_ids = self.suggest_closet_pairings(it)
        paired = [self.catalog.closet_by_id[cid] for cid in pair_ids if cid in self.catalog.closet_by_id]
        outfit_recipes = suggest_outfit_recipes(it, self.catalog.closet_by_id)
        pro_key = self.mannequin_cache_key(lk, pair_ids, backend='nb_pro')
        fast_backend = 'flux_2_bfl_4b' if self.bfl_key else 'gemini_31_lite'
        fast_key = self.mannequin_cache_key(lk, pair_ids, backend=fast_backend)
        if (self.mannequin_cache / f'{pro_key}.png').is_file():
            m_url, m_backend = f'/photo/mannequin/{pro_key}.png', 'nb_pro'
        elif (self.mannequin_cache / f'{fast_key}.png').is_file():
            m_url, m_backend = f'/photo/mannequin/{fast_key}.png', fast_backend
        else:
            m_url, m_backend = None, None

        prospects = self.store.get_prospects_map()
        p_info = prospects.get(lk)
        threads = self.store.get_threads()
        default_board = threads[0]['name'] if threads else 'Dark'
        return {
            'item': {
                'id': it['id'], 'listing_key': lk, 'source': it['source'],
                'title': it['title'], 'brand': it['brand'], 'size': it['size'],
                'price': it['price'], 'category': it['category'], 'deal': it.get('deal'),
                'url': it['url'], 'photo': it['photo'],
                'prospected': p_info is not None,
                'board': p_info['board'] if p_info else default_board,
            },
            'verdict': verdict,
            'availability': availability,
            'paired_closet': paired,
            'outfit_recipes': outfit_recipes,
            'all_closet': self.catalog.closet,
            'mannequin_url': m_url,
            'mannequin_backend': m_backend,
            'has_bfl': bool(self.bfl_key),
        }

    def _call_critic(self, item):
        if not self.api_key:
            return {
                'offline': True,
                'verdict': 'MAYBE', 'score': 65, 'brand_read': item.get('brand') or 'Demo listing',
                'price_verdict': 'FAIR', 'price_note': 'Offline demo mode (no GEMINI_API_KEY configured).',
                'fit_note': f"Listed size {item.get('size') or '?'}.",
                'archetype_note': 'Matches demo catalog filter.',
                'one_liner': 'Offline demo snapshot - add GEMINI_API_KEY to .env for live 4-pillar critic.',
            }
        img_b64 = base64.b64encode(Path(item['path']).read_bytes()).decode('ascii')
        b_low = (item.get('brand') or '').strip().lower()
        comp_str = 'no local brand comps'
        if b_low in self.catalog.brand_med:
            med, cnt = self.catalog.brand_med[b_low]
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

    def _call_bfl(self, prompt, img_b64_list, width=768, height=1152, endpoint='https://api.bfl.ai/v1/flux-2-klein-4b'):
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
            time.sleep(0.25)
            preq = urllib.request.Request(poll_url, headers={'x-key': self.bfl_key})
            with urllib.request.urlopen(preq, timeout=30, context=SSL_CTX) as presp:
                st = json.loads(presp.read().decode('utf-8'))
            if st.get('status') == 'Ready':
                with urllib.request.urlopen(st['result']['sample'], timeout=30, context=SSL_CTX) as sresp:
                    return sresp.read()
            if st.get('status') in ('Error', 'Failed', 'Request Moderated', 'Content Moderated'):
                raise RuntimeError(f'BFL error: {st}')
        raise TimeoutError('BFL polling timed out')

    def generate_mannequin(self, item_id=None, closet_ids=None, shoe_style='black leather lug-sole derbies', backend=''):
        t0 = time.perf_counter()
        closet_ids = [cid for cid in (closet_ids or []) if cid in self.catalog.closet_by_id]
        it = self.catalog.by_id.get(item_id) if item_id is not None else None
        if not closet_ids and it is not None:
            closet_ids = self.suggest_closet_pairings(it)

        if not backend:
            if it is None:
                backend = 'nb_pro'
            elif self.bfl_key:
                backend = 'bfl_4b'
            else:
                backend = 'gemini_31_lite'

        use_bfl = backend in BFL_ENDPOINTS and bool(self.bfl_key)
        active_backend = f'flux_2_{backend}' if use_bfl else ('nb_pro' if backend == 'nb_pro' else 'gemini_31_lite')

        lk = it['listing_key'] if it else 'studio_closet'
        m_key = self.mannequin_cache_key(lk, closet_ids, backend=active_backend, shoe_style=shoe_style)
        out_path = self.mannequin_cache / f'{m_key}.png'
        if out_path.is_file():
            return {'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': True, 'closet_ids': closet_ids, 'backend': active_backend, 'seconds': 0.0}
        if use_bfl:
            # A past BFL failure may have left a Gemini render; reuse it instead of paying twice.
            fb_key = self.mannequin_cache_key(lk, closet_ids, backend='gemini_31_lite', shoe_style=shoe_style)
            if (self.mannequin_cache / f'{fb_key}.png').is_file():
                return {'ok': True, 'mannequin_url': f'/photo/mannequin/{fb_key}.png', 'cached': True, 'closet_ids': closet_ids, 'backend': 'gemini_31_lite', 'seconds': 0.0}
        if not self.api_key and not use_bfl:
            return {'ok': False, 'error': 'Offline demo mode: set GEMINI_API_KEY or BFL_API_KEY in .env to render try-on.'}

        base_path = None
        if it is not None and len(closet_ids) == 1 and backend != 'bfl_2x2':
            base_name = PREBAKED_BASES.get((it.get('category'), closet_ids[0]))
            if base_name and (BASES_DIR / base_name).is_file():
                base_path = BASES_DIR / base_name

        parts, bfl_imgs = [], []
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
            parts.extend([
                {'inlineData': {'mimeType': 'image/png', 'data': base_b64}},
                {'inlineData': {'mimeType': 'image/jpeg', 'data': item_b64}},
            ])
            bfl_imgs = [base_b64, item_b64]
            prompt = (
                f"Edit Image 1 by replacing {slot_phrase} on the mannequin with the EXACT garment photographed in Image 2. "
                f"Keep Image 1's {keep_phrase} completely identical from head to shoes (do not crop the head or shoes). "
                "Reproduce Image 2's exact color, solid/faded wash, fabric weave, pocket layout, buttons/zippers, and seam structure literally - "
                "preserve smooth plain panels if Image 2 has smooth plain panels; do not invent extra seams, knee patches, or distressing."
            )
        else:
            descriptions, idx = [], 1
            if it is not None:
                slot_lbl = {'pants': 'BOTTOMS ONLY', 'outerwear': 'OUTERWEAR ONLY', 'knits': 'TOP ONLY', 'tops': 'TOP ONLY', 'accessories': 'ACCESSORY ONLY'}.get(it.get('category'), 'FEATURED GARMENT')
                item_b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
                parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': item_b64}})
                bfl_imgs.append(item_b64)
                descriptions.append(f"Image {idx} ({slot_lbl}): reproduce the exact garment photographed in Image {idx} - exact color, wash, pockets, and seam lines.")
                idx += 1
            for cid in closet_ids:
                c = self.catalog.closet_by_id[cid]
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
                    + '\n'.join(f'- {d}' for d in descriptions)
                    + f'\n- Footwear: clean {shoe_style}.'
                    + '\nKeep garments faithful and consistent across all 4 panels, clean catalog lighting, zero text or watermarks.'
                )
            else:
                prompt = (
                    f"Generate ONE vertical 2:3 portrait full-body editorial studio fashion lookbook photograph of a {figure_desc} "
                    "standing naturally head-to-toe against a minimal warm light-stone studio backdrop (#ebe9e4). "
                    "Dress the figure accurately in ALL of the following real garments (no cutouts, realistic fabric drape and shadows):\n"
                    + '\n'.join(f'- {d}' for d in descriptions)
                    + f'\n- Footwear: clean {shoe_style}.'
                    + '\nEach reference image controls ONLY its own garment slot - keep each piece\'s exact color, pattern, and seam construction independent. '
                    + 'If an outer jacket or zip hoodie is open with no base tee specified, layer a plain heavyweight white tee underneath. '
                    + 'Keep trousers relaxed and loose with clean break over the shoes. Full body head-to-shoes, zero text or watermarks.'
                )

        try:
            if use_bfl:
                w, h = (1408, 1408) if backend == 'bfl_2x2' else (768, 1152)
                try:
                    raw_img = self._call_bfl(prompt, bfl_imgs, width=w, height=h, endpoint=BFL_ENDPOINTS[backend])
                except Exception:
                    active_backend = 'gemini_31_lite'
                    m_key = self.mannequin_cache_key(lk, closet_ids, backend=active_backend, shoe_style=shoe_style)
                    out_path = self.mannequin_cache / f'{m_key}.png'
                    use_bfl = False
            if not use_bfl:
                gemini_model = IMAGE_MODEL_PRO if active_backend == 'nb_pro' else IMAGE_MODEL_FAST
                parts.append({'text': prompt})
                payload = {
                    'contents': [{'role': 'user', 'parts': parts}],
                    'generationConfig': {'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '2:3'}},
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
                'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': False,
                'closet_ids': closet_ids, 'backend': active_backend,
                'prebaked': base_path is not None, 'seconds': round(time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def generate_multi_item_mannequin(
        self, item_ids, closet_ids=None, shoe_style='black leather lug-sole derbies', backend='nb_pro',
    ):
        """Render a multi-garment Peak Outfit (1-3 catalog listings + 0-2 closet pieces) on the mannequin."""
        t0 = time.perf_counter()
        items = [self.catalog.by_id[i] for i in (item_ids or []) if i in self.catalog.by_id][:3]
        cids = [cid for cid in (closet_ids or []) if cid in self.catalog.closet_by_id][:2]
        if not items and not cids:
            return {'ok': False, 'error': 'No valid garments selected'}

        use_bfl = backend in BFL_ENDPOINTS and bool(self.bfl_key)
        active_backend = f'flux_2_{backend}' if use_bfl else ('nb_pro' if backend == 'nb_pro' else 'gemini_31_lite')
        key_src = '+'.join(sorted(it['listing_key'] for it in items)) or 'closet_only'
        m_key = self.mannequin_cache_key(f'peak:{key_src}', cids, backend=active_backend, shoe_style=shoe_style)
        out_path = self.mannequin_cache / f'{m_key}.png'
        if out_path.is_file():
            return {'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': True, 'backend': active_backend, 'seconds': 0.0}
        if not self.api_key and not use_bfl:
            return {'ok': False, 'error': 'Offline demo mode: set GEMINI_API_KEY in .env to render mannequin.'}

        parts, bfl_imgs, descs = [], [], []
        idx = 1
        slot_map = {
            'pants': 'BOTTOMS ONLY', 'outerwear': 'OUTERWEAR ONLY',
            'knits': 'TOP / KNIT ONLY', 'tops': 'SHIRT / TOP ONLY', 'accessories': 'ACCESSORY ONLY',
        }
        for it in items:
            b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
            parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': b64}})
            bfl_imgs.append(b64)
            lbl = slot_map.get(it.get('category'), 'FEATURED GARMENT')
            descs.append(f"Image {idx} ({lbl}): reproduce exact garment in Image {idx} ({it['brand']} {it['title'][:40]}).")
            idx += 1
        for cid in cids:
            c = self.catalog.closet_by_id[cid]
            b64 = base64.b64encode(Path(c['path']).read_bytes()).decode('ascii')
            parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': b64}})
            bfl_imgs.append(b64)
            c_slot = {'bottom': 'BOTTOMS ONLY', 'top': 'BASE TOP ONLY', 'mid': 'TOP ONLY', 'outer': 'OUTERWEAR ONLY'}.get(c.get('slot'), 'CLOSET PIECE')
            descs.append(f"Image {idx} ({c_slot}): reproduce exact garment in Image {idx} ({c['desc']}).")
            idx += 1

        figure_desc = self.style_cfg.get('mannequin_figure') or DEFAULT_STYLE_CONFIG['mannequin_figure']
        prompt = (
            f"Generate ONE vertical 2:3 portrait full-body editorial studio fashion lookbook photograph of a {figure_desc} "
            "standing naturally head-to-toe against a minimal warm light-stone studio backdrop (#ebe9e4). "
            "Dress the figure accurately in ALL of the following real garments (no cutouts, realistic fabric drape and shadows):\n"
            + '\n'.join(f'- {d}' for d in descs)
            + f'\n- Footwear: clean {shoe_style}.'
            + '\nKeep each garment\'s exact color, pattern, and construction independent. '
            + 'Keep trousers relaxed with clean break over shoes. Full body head-to-shoes visible, zero text or watermarks.'
        )
        try:
            if use_bfl:
                raw_img = self._call_bfl(prompt, bfl_imgs, width=768, height=1152, endpoint=BFL_ENDPOINTS[backend])
            else:
                gemini_model = IMAGE_MODEL_PRO if active_backend == 'nb_pro' else IMAGE_MODEL_FAST
                parts.append({'text': prompt})
                payload = {
                    'contents': [{'role': 'user', 'parts': parts}],
                    'generationConfig': {'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '2:3'}},
                }
                url = f'https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={self.api_key}'
                req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(req, timeout=120, context=SSL_CTX) as resp:
                    body = json.loads(resp.read().decode('utf-8'))
                img_part = next((p for p in body['candidates'][0]['content']['parts'] if 'inlineData' in p), None)
                if not img_part:
                    return {'ok': False, 'error': 'Model returned no image'}
                raw_img = base64.b64decode(img_part['inlineData']['data'])
            out_path.write_bytes(raw_img)
            return {
                'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png',
                'cached': False, 'backend': active_backend, 'seconds': round(time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def _enforce_outfit_slots(self, listing_ids, closet_ids, cand_by_id):
        """Prevent LLM planner from stacking duplicate outerwear, pants, or midlayers."""
        cat_to_slot = {'outerwear': 'outer', 'pants': 'bottom', 'knits': 'mid', 'tops': 'top', 'accessories': 'acc'}
        seen_slots, kept_lids, kept_cids = set(), [], []
        for lid in listing_ids:
            if lid in kept_lids or lid not in cand_by_id:
                continue
            slot = cat_to_slot.get(cand_by_id[lid].get('category'), f'other:{lid}')
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            kept_lids.append(lid)
            if len(kept_lids) >= 3:
                break
        for cid in closet_ids:
            if cid in kept_cids or cid not in self.catalog.closet_by_id:
                continue
            slot = self.catalog.closet_by_id[cid].get('slot') or f'closet:{cid}'
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            kept_cids.append(cid)
            if len(kept_cids) >= 2:
                break
        return kept_lids, kept_cids

    def _plan_peak_outfits_fallback(self, pool_items, max_outfits=3):
        """Deterministic offline planner used in --demo mode or when Gemini planning is unavailable."""
        by_cat = {}
        for it in pool_items:
            by_cat.setdefault(it['category'], []).append(it)
        outers = by_cat.get('outerwear', []) + by_cat.get('knits', [])
        tops = by_cat.get('tops', []) + by_cat.get('knits', [])
        pants = by_cat.get('pants', [])
        accs = by_cat.get('accessories', [])
        closet_bottoms = [c['id'] for c in self.catalog.closet if c.get('slot') == 'bottom']

        plans = []
        if outers:
            lids = [outers[0]['id']] + ([accs[0]['id']] if accs else [])
            cids = closet_bottoms[:1]
            plans.append({
                'title': f"{outers[0]['brand'] or 'Standout'} + Closet",
                'note': 'Pairs a top standout outer layer with owned relaxed bottoms.',
                'listing_ids': lids,
                'closet_ids': cids,
                'shoes': 'black leather lug-sole derbies',
            })
        if len(outers) >= 2 and pants:
            plans.append({
                'title': 'All-Catalog Silhouette',
                'note': '100% catalog combination - zero closet pieces needed.',
                'listing_ids': [outers[1]['id'], pants[0]['id']],
                'closet_ids': [],
                'shoes': 'dark brown suede clogs (Birkenstock Boston style)',
            })
        if tops:
            cids = closet_bottoms[-1:] if closet_bottoms else []
            lids = [tops[0]['id']]
            if len(outers) >= 3 and outers[2]['id'] not in lids:
                lids.insert(0, outers[2]['id'])
            plans.append({
                'title': 'Layered Texture Fit',
                'note': 'Balanced tonal layering across top standout picks.',
                'listing_ids': lids[:2],
                'closet_ids': cids,
                'shoes': 'stealth black technical trail sneakers',
            })
        return plans[:max_outfits]

    def generate_peak_outfits(self, pool_items, max_outfits=3, render=True, backend='nb_pro'):
        """Compose the best full-body outfits from current Explore items + closet and render on mannequin."""
        import concurrent.futures

        pool = [self.catalog.by_id[it['id']] for it in pool_items if it['id'] in self.catalog.by_id][:24]
        if not pool:
            return {'ok': False, 'error': 'No items available to style', 'outfits': []}

        # Include top in-size catalog pants so all-catalog (0 closet piece) outfits can pair bottoms cleanly.
        pool_ids = {it['id'] for it in pool}
        extra_pants = sorted(
            (it for it in self.catalog.items if it['category'] == 'pants' and it['in_size_ok'] and it['id'] not in pool_ids),
            key=lambda x: -x['taste_score'],
        )[:5]
        candidates = pool + extra_pants
        cand_by_id = {it['id']: it for it in candidates}

        plans = None
        if self.api_key:
            cat_lines = [
                f"- id={it['id']} | {it['category']} | ${it['price'] or '?'} | {it['brand'] or 'Vintage'} | {it['title'][:58]}"
                for it in candidates
            ]
            closet_lines = [
                f"- closet_id={c['id']} | slot={c.get('slot', '')} | {c['name']} ({c.get('desc', '')[:60]})"
                for c in self.catalog.closet
            ]
            prompt = (
                f"You are styling {max_outfits} PEAK full-body outfits from the active catalog candidates and user's closet below.\n"
                "Rules:\n"
                "1. Every outfit MUST be a complete wearable look (upper body + bottoms, optionally scarf/beanie).\n"
                "2. At least ONE outfit should combine catalog pieces with owned closet pieces, and at least ONE outfit should be an ALL-CATALOG dream outfit (closet_ids: []) using 0 closet pieces.\n"
                "3. Never stack two outerwear jackets or put a pullover over a heavyweight hoodie. Keep proportions cohesive.\n"
                "4. Use ONLY exact integer `listing_ids` and exact string `closet_ids` from the lists below.\n\n"
                "CATALOG CANDIDATES:\n" + '\n'.join(cat_lines) + "\n\n"
                "OWNED CLOSET:\n" + ('\n'.join(closet_lines) if closet_lines else '(none)')
            )
            payload = {
                'systemInstruction': {'parts': [{'text': 'Return ONLY valid JSON matching the schema.'}]},
                'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
                'generationConfig': {
                    'responseMimeType': 'application/json',
                    'responseSchema': {
                        'type': 'OBJECT',
                        'properties': {
                            'outfits': {
                                'type': 'ARRAY',
                                'items': {
                                    'type': 'OBJECT',
                                    'properties': {
                                        'title': {'type': 'STRING'},
                                        'note': {'type': 'STRING'},
                                        'listing_ids': {'type': 'ARRAY', 'items': {'type': 'INTEGER'}},
                                        'closet_ids': {'type': 'ARRAY', 'items': {'type': 'STRING'}},
                                        'shoes': {'type': 'STRING'},
                                    },
                                    'required': ['title', 'note', 'listing_ids', 'closet_ids', 'shoes'],
                                },
                            },
                        },
                        'required': ['outfits'],
                    },
                    'temperature': 0.35,
                },
            }
            url = f'https://generativelanguage.googleapis.com/v1beta/models/{TEXT_MODEL}:generateContent?key={self.api_key}'
            req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(req, timeout=45, context=SSL_CTX) as resp:
                    body = json.loads(resp.read().decode('utf-8'))
                raw_plans = json.loads(body['candidates'][0]['content']['parts'][0]['text']).get('outfits') or []
                cleaned = []
                for p in raw_plans[:max_outfits]:
                    lids, cids = self._enforce_outfit_slots(
                        [int(x) for x in (p.get('listing_ids') or []) if int(x) in cand_by_id],
                        [c for c in (p.get('closet_ids') or []) if c in self.catalog.closet_by_id],
                        cand_by_id,
                    )
                    # Guarantee bottoms so every full-body Peak Outfit is wearable head-to-toe.
                    has_bottom = any(cand_by_id[i].get('category') == 'pants' for i in lids) or any(
                        self.catalog.closet_by_id[c].get('slot') == 'bottom' for c in cids
                    )
                    if not has_bottom:
                        if not cids and extra_pants:
                            lids = (lids[:2] + [extra_pants[0]['id']])[:3]
                        elif self.catalog.closet:
                            b_id = next((c['id'] for c in self.catalog.closet if c.get('slot') == 'bottom'), None)
                            if b_id:
                                cids = (cids[:1] + [b_id])[:2]
                    if lids:
                        cleaned.append({
                            'title': p.get('title') or 'Peak Outfit',
                            'note': p.get('note') or '',
                            'listing_ids': lids,
                            'closet_ids': cids,
                            'shoes': p.get('shoes') or 'black leather lug-sole derbies',
                        })
                if cleaned:
                    plans = cleaned
            except Exception:
                plans = None

        if not plans:
            plans = self._plan_peak_outfits_fallback(candidates, max_outfits=max_outfits)

        def build_card(p):
            items_meta = []
            total_price = 0.0
            for lid in p['listing_ids']:
                it = cand_by_id[lid]
                if it.get('price') is not None:
                    total_price += float(it['price'])
                items_meta.append({
                    'id': it['id'], 'listing_key': it['listing_key'], 'title': it['title'],
                    'brand': it['brand'], 'price': it['price'], 'size': it['size'],
                    'photo': it['photo'], 'url': it['url'], 'kind': 'listing',
                })
            closet_meta = []
            for cid in p['closet_ids']:
                c = self.catalog.closet_by_id[cid]
                closet_meta.append({'id': c['id'], 'name': c['name'], 'photo': c['photo'], 'kind': 'closet'})

            render_res = {'ok': False, 'mannequin_url': None, 'backend': backend}
            if render:
                render_res = self.generate_multi_item_mannequin(
                    p['listing_ids'], closet_ids=p['closet_ids'], shoe_style=p['shoes'], backend=backend,
                )
            return {
                'title': p['title'],
                'note': p['note'],
                'shoes': p['shoes'],
                'uses_closet': bool(closet_meta),
                'total_price': round(total_price, 2),
                'items': items_meta,
                'closet_items': closet_meta,
                'mannequin_url': render_res.get('mannequin_url'),
                'mannequin_backend': render_res.get('backend'),
                'render_error': None if render_res.get('ok') else render_res.get('error'),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(plans))) as pool_exec:
            outfits = list(pool_exec.map(build_card, plans))
        return {'ok': True, 'outfits': outfits}

