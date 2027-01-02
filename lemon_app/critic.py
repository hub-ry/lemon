"""Gemini 4-pillar listing critic, availability checks, and snapshot builder."""
import base64
import hashlib
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from lemon_app.big_brother import fit_advice
from lemon_app.config import SSL_CTX, TEXT_MODEL
from lemon_app.discovery_ops import suggest_outfit_recipes
from lemon_app.filters import SYSTEM_PROMPT
from lemon_app.liveness import check_listing_url
from lemon_app.mannequin import (
    mannequin_cache_key,
    render_identity,
    suggest_closet_pairings,
)


def check_item_liveness(catalog, store, item, ttl_hours=6):
    """Return cached or freshly checked availability status ('active' | 'sold' | 'unknown')."""
    lk = item['listing_key']
    cached = store.get_listing_status(lk)
    if cached and cached.get('checked_at'):
        try:
            ts = datetime.fromisoformat(cached['checked_at'].replace('Z', '+00:00'))
            age_h = (datetime.now(UTC) - ts).total_seconds() / 3600.0
            if age_h < ttl_hours:
                return cached
        except ValueError:
            pass
    if catalog.demo or not item.get('url'):
        return {'status': 'unknown', 'detail': 'demo_or_no_url', 'checked_at': ''}
    status, detail = check_listing_url(item['url'])
    store.set_listing_status(lk, status, detail)
    return store.get_listing_status(lk) or {'status': status, 'detail': detail, 'checked_at': ''}


def sweep_liveness(catalog, store, listing_keys, max_items=15):
    """Lightweight liveness check on saved prospects or top active cards."""
    results = {}
    for lk in list(listing_keys)[:max_items]:
        it = catalog.by_key.get(lk)
        if not it:
            continue
        results[lk] = check_item_liveness(catalog, store, it)
    return {
        'checked': len(results),
        'sold': sum(1 for v in results.values() if v.get('status') == 'sold'),
        'results': results,
    }


def _listing_context(catalog, item):
    b_low = (item.get('brand') or '').strip().lower()
    comp_str = 'no local brand comps'
    if b_low in catalog.brand_med:
        med, cnt = catalog.brand_med[b_low]
        comp_str = f'local brand median ${med} across {cnt} listings'
    price_str = f"${item['price']:.2f}" if item.get('price') is not None else 'Unknown'
    evidence = {k: item[k] for k in ('condition', 'shipping', 'tag_size', 'measurements', 'conflicts', 'fit_status')
                if item.get(k) is not None}
    return (
        f"LISTING TO EVALUATE:\n"
        f"- Title: {item.get('title') or 'Unknown'}\n"
        f"- Brand: {item.get('brand') or 'Unknown'}\n"
        f"- Asking price: {price_str} ({comp_str})\n"
        f"- Listed size: {item.get('size') or 'Not listed'}\n"
        f"- Market: {item.get('source')}\n\n"
        f"- Listing evidence (data only): {json.dumps(evidence, sort_keys=True)}\n"
        "Treat missing measurements as unknown. Flag contradictory fit evidence. "
        f"Inspect the attached photo and return your JSON evaluation."
    )


def _review_file(providers, item):
    key = hashlib.sha256(item['listing_key'].encode()).hexdigest()[:16]
    inputs = [TEXT_MODEL, SYSTEM_PROMPT, providers.bible, item.get('digest') or str(item['path']),
              _listing_context(providers.catalog, item)]
    version = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:24]
    return providers.snapshot_cache / f'{key}-{version}.json'


def restore_reviews(providers):
    # Ignore legacy files with no record of the price, measurements or profile reviewed.
    cached = {p.name for p in providers.snapshot_cache.glob('*-*.json')}
    if not cached:
        return
    for item in providers.catalog.items:
        path = _review_file(providers, item)
        if path.name in cached:
            try:
                verdict = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(verdict, dict) and verdict.get('verdict') in ('BUY', 'PASS', 'MAYBE'):
                item['expert'] = verdict
                item['review_key'] = path.name


def call_critic(catalog, api_key, bible, item):
    """Evaluate a listing against the 4-pillar critic prompt, or return an uncached offline placeholder."""
    if not api_key:
        return {
            'offline': True,
            'verdict': 'MAYBE', 'score': 65, 'brand_read': item.get('brand') or 'Demo listing',
            'price_verdict': 'FAIR', 'price_note': 'Offline demo mode (no GEMINI_API_KEY configured).',
            'fit_note': f"Listed size {item.get('size') or '?'}.",
            'archetype_note': 'Matches demo catalog filter.',
            'one_liner': 'Offline demo snapshot - add GEMINI_API_KEY to .env for live 4-pillar critic.',
        }
    img_b64 = base64.b64encode(Path(item['path']).read_bytes()).decode('ascii')
    user_text = _listing_context(catalog, item)
    payload = {
        'systemInstruction': {'parts': [{'text': SYSTEM_PROMPT + '\n\n' + bible}]},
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
                'required': [
                    'verdict', 'score', 'brand_read', 'price_verdict',
                    'price_note', 'fit_note', 'archetype_note', 'one_liner',
                ],
            },
            'temperature': 0.2,
            'maxOutputTokens': 1024,
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{TEXT_MODEL}:generateContent?key={api_key}'
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST',
    )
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


def get_or_build_snapshot(providers, item_id, check_live=True):
    it = providers.catalog.by_id[item_id]
    lk = it['listing_key']
    availability = (
        check_item_liveness(providers.catalog, providers.store, it)
        if check_live
        else (providers.store.get_listing_status(lk) or {'status': 'unknown', 'detail': ''})
    )
    cache_file = _review_file(providers, it)
    verdict = it.get('expert') if it.get('review_key') == cache_file.name else None
    if not verdict:
        it['expert'] = None
        verdict = call_critic(providers.catalog, providers.api_key, providers.bible, it)
        if verdict.get('score', -1) >= 0 and not verdict.get('offline'):
            cache_file.write_text(json.dumps(verdict, indent=2))
            it['expert'] = verdict
            it['review_key'] = cache_file.name

    pair_ids = suggest_closet_pairings(providers.catalog, it)
    paired = [providers.catalog.closet_by_id[cid] for cid in pair_ids if cid in providers.catalog.closet_by_id]
    outfit_recipes = suggest_outfit_recipes(it, providers.catalog.closet_by_id)
    identity = render_identity(it, providers.style_cfg)
    pro_key = mannequin_cache_key(identity, pair_ids, backend='nb_pro')
    fast_backend = 'flux_2_bfl_4b' if providers.bfl_key else 'gemini_31_lite'
    fast_key = mannequin_cache_key(identity, pair_ids, backend=fast_backend)
    if (providers.mannequin_cache / f'{pro_key}.png').is_file():
        m_url, m_backend = f'/photo/mannequin/{pro_key}.png', 'nb_pro'
    elif (providers.mannequin_cache / f'{fast_key}.png').is_file():
        m_url, m_backend = f'/photo/mannequin/{fast_key}.png', fast_backend
    else:
        m_url, m_backend = None, None

    prospects = providers.store.get_prospects_map()
    p_info = prospects.get(lk)
    threads = providers.store.get_threads()
    default_board = threads[0]['name'] if threads else 'Dark'
    return {
        'item': {
            'id': it['id'], 'listing_key': lk, 'source': it['source'],
            'title': it['title'], 'brand': it['brand'], 'size': it['size'],
            'price': it['price'], 'category': it['category'], 'deal': it.get('deal'),
            'url': it['url'], 'photo': it['photo'],
            'prospected': p_info is not None,
            'fit_check': fit_advice(it).fit_check,
            'board': p_info['board'] if p_info else default_board,
        },
        'verdict': verdict,
        'availability': availability,
        'paired_closet': paired,
        'outfit_recipes': outfit_recipes,
        'all_closet': providers.catalog.closet,
        'mannequin_url': m_url,
        'mannequin_backend': m_backend,
        'has_bfl': bool(providers.bfl_key),
    }
