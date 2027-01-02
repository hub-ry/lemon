"""Peak Outfit planning, slot enforcement, and fallback outfit composition."""
import concurrent.futures
import json
import urllib.request

from lemon_app.big_brother import fit_advice, within_budget
from lemon_app.discovery_ops import effective_max_price
from lemon_app.peak_feedback import PeakPreferences
from lemon_app.ranking import FeedEngine
from lemon_app.config import SSL_CTX, TEXT_MODEL
from lemon_app.mannequin import generate_multi_item_mannequin


def enforce_outfit_slots(catalog, listing_ids, closet_ids, cand_by_id):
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
        if cid in kept_cids or cid not in catalog.closet_by_id:
            continue
        slot = catalog.closet_by_id[cid].get('slot') or f'closet:{cid}'
        if slot in seen_slots:
            continue
        seen_slots.add(slot)
        kept_cids.append(cid)
        if len(kept_cids) >= 2:
            break
    return kept_lids, kept_cids


def plan_peak_outfits_fallback(catalog, pool_items, max_outfits=3):
    """Deterministic offline planner used in --demo mode or when Gemini planning is unavailable."""
    by_cat = {}
    for it in pool_items:
        by_cat.setdefault(it['category'], []).append(it)
    leads = by_cat.get('outerwear', []) + by_cat.get('knits', []) + by_cat.get('tops', [])
    pants = by_cat.get('pants', [])
    bottoms = [c for c in catalog.closet if c.get('slot') == 'bottom']
    shoes = ['black leather lug-sole derbies', 'dark brown suede clogs', 'black trail sneakers']
    plans = []
    for index, lead in enumerate(leads[:max_outfits]):
        lids, cids = [lead['id']], []
        if bottoms and (index % 2 == 0 or not pants):
            bottom = bottoms[(index // 2) % len(bottoms)]
            cids.append(bottom['id'])
            name = bottom['name']
        elif pants:
            bottom = pants[(index // 2) % len(pants)]
            lids.append(bottom['id'])
            name = bottom['title']
        else:
            break
        plans.append({
            'title': lead['title'], 'note': f"With {name}",
            'listing_ids': lids, 'closet_ids': cids, 'shoes': shoes[index % len(shoes)],
        })
    return plans


def _lead_key(plan, catalog):
    for category, slot in [('outerwear', 'outer'), ('knits', 'mid'), ('tops', 'top')]:
        for lid in plan['listing_ids']:
            item = catalog.by_id[lid]
            if item['category'] == category:
                return item['listing_key']
        for cid in plan['closet_ids']:
            if catalog.closet_by_id[cid].get('slot') == slot:
                return f'owned:{cid}'
    return None


def generate_peak_outfits(providers, pool_items, max_outfits=3, render=True, backend='nb_pro'):
    """Compose the best full-body outfits from current Explore items + closet and render on mannequin."""
    catalog = providers.catalog
    hidden = providers.store.get_dismissed_set() | providers.store.get_sold_keys()
    # Prefer unused layers from the whole page before repeating the oldest ones.
    history = providers.store.peak_leads()
    recency = {key: index for index, key in enumerate(history)}
    pool = []
    for card in pool_items:
        item = catalog.by_id.get(card['id'])
        if not item or item['listing_key'] in hidden or item.get('is_training_item'):
            continue
        if (item.get('auth') or {}).get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
            continue
        if fit_advice(item).misfit or not within_budget(item, effective_max_price(item['category'])):
            continue
        pool.append(item)
    pool.sort(key=lambda it: recency.get(it['listing_key'], -1))
    pool = pool[:24]
    if not pool:
        return {'ok': False, 'error': 'No items available to style', 'outfits': []}

    pool_ids = {it['id'] for it in pool}
    feed = FeedEngine(catalog, providers.store, providers.style_cfg)
    pants = feed.query_feed(category='pants', limit=len(pool_ids) + 5)['items']
    extra_pants = [catalog.by_id[it['id']] for it in pants if it['id'] not in pool_ids][:5]
    candidates = pool + extra_pants
    cand_by_id = {it['id']: it for it in candidates}

    plans = None
    if providers.api_key:
        cat_lines = [
            f"- id={it['id']} | {it['category']} | ${it['price'] or '?'} | {it['brand'] or 'Vintage'} | {it['title'][:58]}"
            for it in candidates
        ]
        closet_lines = [
            f"- closet_id={c['id']} | slot={c.get('slot', '')} | {c['name']} ({c.get('desc', '')[:60]})"
            for c in catalog.closet if f"owned:{c['id']}" not in recency
        ]
        prompt = (
            f"You are styling {max_outfits} PEAK full-body outfits from the active catalog candidates and user's closet below.\n"
            "Rules:\n"
            "1. Every outfit MUST be a complete wearable look (upper body + bottoms, optionally scarf/beanie).\n"
            "2. At least ONE outfit should combine catalog pieces with owned closet pieces, and at least ONE outfit should be an ALL-CATALOG dream outfit (closet_ids: []) using 0 closet pieces.\n"
            "3. Never stack two outerwear jackets or put a pullover over a heavyweight hoodie. Keep proportions cohesive.\n"
            "4. Use a different outermost layer in every look. Prefer earlier candidates.\n"
            "5. Use ONLY exact integer `listing_ids` and exact string `closet_ids` from the lists below.\n\n"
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
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{TEXT_MODEL}:generateContent?key={providers.api_key}'
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=45, context=SSL_CTX) as resp:
                body = json.loads(resp.read().decode('utf-8'))
            raw_plans = json.loads(body['candidates'][0]['content']['parts'][0]['text']).get('outfits') or []
            cleaned = []
            for p in raw_plans[:max_outfits]:
                lids, cids = enforce_outfit_slots(
                    catalog,
                    [int(x) for x in (p.get('listing_ids') or []) if int(x) in cand_by_id],
                    [c for c in (p.get('closet_ids') or []) if c in catalog.closet_by_id],
                    cand_by_id,
                )
                # Guarantee bottoms so every full-body Peak Outfit is wearable head-to-toe.
                has_bottom = any(cand_by_id[i].get('category') == 'pants' for i in lids) or any(
                    catalog.closet_by_id[c].get('slot') == 'bottom' for c in cids
                )
                if not has_bottom:
                    if not cids and extra_pants:
                        lids = (lids[:2] + [extra_pants[0]['id']])[:3]
                    elif catalog.closet:
                        b_id = next((c['id'] for c in catalog.closet if c.get('slot') == 'bottom'), None)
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

    # A planner can repeat a jacket even when asked for varied looks.
    fallback = plan_peak_outfits_fallback(catalog, candidates, max_outfits=len(candidates))
    preferences = PeakPreferences(catalog, providers.store.peak_examples())
    choices = {}
    for plan in (plans or []) + fallback:
        key = _lead_key(plan, catalog)
        if not key or key in choices:
            continue
        penalty = preferences.penalty(plan, key)
        if penalty is not None:
            choices[key] = (penalty, plan)
    # Keep a liked jacket usable with different bottoms after a rejection.
    if preferences.blocked and len(choices) < max_outfits:
        for plan in fallback:
            key = _lead_key(plan, catalog)
            if key in choices:
                continue
            for pants_item in pants:
                alternative = dict(plan, listing_ids=[plan['listing_ids'][0], pants_item['id']],
                                   closet_ids=[], note=f"With {pants_item['title']}")
                penalty = preferences.penalty(alternative, key)
                if penalty is not None:
                    choices[key] = (penalty, alternative)
                    break
    keys = sorted(choices, key=lambda key: (key in recency, choices[key][0], recency.get(key, -1)))[:max_outfits]
    if not keys:
        return {'ok': False, 'error': 'Try including tops or jackets in Explore.', 'outfits': []}
    plans = [choices[key][1] for key in keys]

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
            c = catalog.closet_by_id[cid]
            closet_meta.append({'id': c['id'], 'name': c['name'], 'photo': c['photo'], 'kind': 'closet'})

        render_res = {'ok': False, 'mannequin_url': None, 'backend': backend}
        if render:
            render_res = generate_multi_item_mannequin(
                providers, p['listing_ids'], closet_ids=p['closet_ids'], shoe_style=p['shoes'], backend=backend,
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
    return {'ok': True, 'outfits': providers.store.save_peak_run(keys, outfits)}
