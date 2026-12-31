"""Batch scanner to flag AI-generated photos and dropship stock images in Lemon's active pool."""
import base64
import concurrent.futures
import json
import sqlite3
import ssl
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import certifi
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lemon_app.config import OUT, load_optional_env  # noqa: E402
from lemon_app.filters import deterministic_reject_reason, fit  # noqa: E402


def load_api_key():
    key = load_optional_env('GEMINI_API_KEY')
    if not key:
        raise RuntimeError('GEMINI_API_KEY not found in .env')
    return key

CACHE_PATH = OUT / 'photo_authenticity.json'
MODEL = 'gemini-2.5-flash'
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

PROMPT = """Classify this secondhand clothing listing photo strictly into ONE of 3 categories:

1. REAL_SECONDHAND: A genuine photo taken by a real seller (on a bed, floor, hanger, rack, mirror selfie, outdoor wear, or normal amateur indoor lighting). Even messy or well-lit real photos are REAL_SECONDHAND.
2. AI_GENERATED: Synthetic AI-generated model or flat-lay photo (uncanny hyper-smooth skin/fabric lighting, plastic sheen, warped buttons/zippers/text/hands, synthetic "studio vintage" look, or AI-inpainted background).
3. STOCK_DROPSHIP: Commercial e-commerce / AliExpress / Shein / Temu / Amazon / retail studio stock cutout or catalog model shot (pure white cutout or mass-market dropship studio banner, not an actual photo of the specific used garment in hand).

Be careful not to false-positive clean real seller photos! Only mark AI_GENERATED or STOCK_DROPSHIP when clear visual cues are present.
Return ONLY valid JSON matching the schema."""


def classify_one(item, api_key):
    img_b64 = base64.b64encode(Path(item['path']).read_bytes()).decode('ascii')
    payload = {
        'contents': [{
            'role': 'user',
            'parts': [
                {'inlineData': {'mimeType': 'image/jpeg', 'data': img_b64}},
                {'text': f"{PROMPT}\n\nListing title: {item.get('title','')}\nBrand: {item.get('brand','')}\nMarket: {item.get('source','')}"},
            ],
        }],
        'generationConfig': {
            'responseMimeType': 'application/json',
            'responseSchema': {
                'type': 'OBJECT',
                'properties': {
                    'label': {'type': 'STRING', 'enum': ['REAL_SECONDHAND', 'AI_GENERATED', 'STOCK_DROPSHIP']},
                    'confidence': {'type': 'INTEGER'},
                    'reason': {'type': 'STRING'},
                },
                'required': ['label', 'confidence', 'reason'],
            },
            'temperature': 0.1,
            'maxOutputTokens': 256,
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={api_key}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=40, context=SSL_CTX) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        parsed = json.loads(body['candidates'][0]['content']['parts'][0]['text'])
        parsed['confidence'] = int(parsed.get('confidence', 0))
        return item['listing_key'], parsed
    except Exception as exc:
        return item['listing_key'], {'label': 'REAL_SECONDHAND', 'confidence': 0, 'reason': f'error: {exc}', 'error': True}


def main(limit=80, max_price=40.0):
    api_key = load_api_key()
    data = np.load(OUT / 'photos.npz')
    rows = json.loads(str(data['rows']))
    siglip = normalize(np.load(OUT / 'siglip.npz')['x'])
    moda = normalize(np.load(OUT / 'moda.npz')['x'])
    combo = normalize(np.hstack([siglip, moda]))
    y = np.array([int(r['label'] == 1) for r in rows])
    with threadpool_limits(limits=1):
        scores = fit(combo, y).decision_function(combo)

    sizes = {}
    with sqlite3.connect(f'file:{ROOT}/personal_finder.sqlite?mode=ro', uri=True) as db:
        for lk, sz in db.execute('SELECT listing_key, size FROM personal_votes'):
            sizes[lk] = sz or ''

    # Rank active in-size <= max_price items first (the exact ones shown at top of Explore)
    pool_items = []
    for i, r in enumerate(rows):
        lk = r['listing_key']
        it = dict(r, size=sizes.get(lk, ''), source='depop' if lk.startswith('depop:') else 'vinted', score=float(scores[i]))
        if deterministic_reject_reason(it, max_price=max_price) is None:
            pool_items.append(it)
    pool_items.sort(key=lambda x: -x['score'])
    target = pool_items[:limit]

    cached = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    todo = [it for it in target if it['listing_key'] not in cached or cached[it['listing_key']].get('error')]
    print(f'Scanning top {len(target)} active <=${max_price:.0f} in-size items ({len(todo)} uncached)...', flush=True)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(classify_one, it, api_key) for it in todo]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                lk, res = fut.result()
                cached[lk] = res
                if k % 20 == 0 or k == len(todo):
                    print(f'  Scanned {k}/{len(todo)}', flush=True)
        CACHE_PATH.write_text(json.dumps(cached, indent=2))

    counts = Counter(cached[it['listing_key']]['label'] for it in target if it['listing_key'] in cached)
    print('\n=== Photo Authenticity Audit ===')
    print(dict(counts))
    flagged = [it for it in target if cached.get(it['listing_key'], {}).get('label') != 'REAL_SECONDHAND']
    print(f'\nFlagged {len(flagged)} items:')
    for it in flagged[:15]:
        res = cached[it['listing_key']]
        print(f"  [{res['label']:14} {res['confidence']:2d}%] ${it['price']:.0f} {it['brand']} - {it['title'][:40]} | {res['reason']}")


if __name__ == '__main__':
    main()
