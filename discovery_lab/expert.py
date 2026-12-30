"""4-pillar VLM clothing critic with deterministic Stage-0 filtering."""
import base64
import concurrent.futures
import json
import re
import sqlite3
import ssl
import statistics
import urllib.request
from collections import Counter
from pathlib import Path

import certifi
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from extract import OUT, ROOT
from policy import fit

CACHE_OUT = OUT / 'expert_40_v2.json'
BIBLE_PATH = ROOT / 'taste_bible.md'
MODEL = 'gemini-2.5-flash'
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

# Deterministic Stage-0 hard blocks (zero VLM calls wasted on obvious misses)
JUNK_BRANDS = {
    'hollister', 'hollister co.', 'old navy', 'j.crew', 'j crew', 'pacsun',
    'zara', 'shein', 'no boundaries', 'chaps', 'chaps ralph lauren',
    'van heusen', 'fashion nova', 'boohoo', 'primark', 'forever 21',
}
WOMENS_RE = re.compile(r"\b(women'?s?|womens|ladies|female|girls)\b", re.I)
BAD_TOP_SIZE_RE = re.compile(r"^(xxs|xs|s|small|m|med|medium|3xl|4xl|xxxl|xxxxl)$", re.I)
TITLE_SMALL_RE = re.compile(r"\b(mens?\s+)?(xxs|xs|size\s+s|size\s+m|mens?\s+s|mens?\s+m)\b", re.I)
WAIST_RE = re.compile(r"\bw?\s*(2[4-9]|3[0-9]|4[0-8])\s*(?:x\s*(2[6-9]|3[0-8])|\"|\bin\b)?", re.I)


def deterministic_reject_reason(item, max_price=40.0):
    """Return a short reason string if item fails deterministic gates, else None."""
    price = item.get('price')
    if price is None or float(price) > max_price:
        return 'over_budget'

    brand = (item.get('brand') or '').strip().lower()
    if brand in JUNK_BRANDS:
        return 'junk_brand'

    title = item.get('title') or ''
    size = (item.get('size') or '').strip()

    if WOMENS_RE.search(title) or WOMENS_RE.search(size):
        return 'womens'

    # Reject obvious wrong letter sizes (XS/S/M/3XL+)
    norm_size = re.sub(r'\s+', '', size).split('/')[0]
    if norm_size and BAD_TOP_SIZE_RE.match(norm_size):
        return 'wrong_size'
    if not norm_size and TITLE_SMALL_RE.search(title):
        return 'wrong_size'

    # Parse waist & inseam from BOTH size and title so bare "W34" doesn't hide "34 x 30" in title
    m_size = re.match(r'^\s*W?\s*(\d{2})(?:\s*x\s*(\d{2}))?\s*"?\s*$', size, re.I)
    m_title_pair = re.search(r'\b(\d{2})\s*x\s*(\d{2})\b', title, re.I)
    m_title_w = re.search(r'\bW\s*(\d{2})\b', title, re.I)
    m_title_l = re.search(r'\b(?:L|inseam)\s*[:=]?\s*(\d{2})\b', title, re.I)

    w = None
    inseam = None
    if m_size:
        w = int(m_size.group(1))
        if m_size.group(2):
            inseam = int(m_size.group(2))
    if m_title_pair:
        if w is None:
            w = int(m_title_pair.group(1))
        if inseam is None:
            inseam = int(m_title_pair.group(2))
    if w is None and m_title_w:
        w = int(m_title_w.group(1))
    if inseam is None and m_title_l:
        inseam = int(m_title_l.group(1))

    if w is not None and (w < 33 or w > 36):
        return 'wrong_waist'
    if inseam is not None and inseam < 32:
        return 'short_inseam'

    return None


def load_api_key():
    for line in (ROOT / '.env').read_text().splitlines():
        if line.startswith('GEMINI_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise RuntimeError('GEMINI_API_KEY not found in .env')


def load_metadata_and_comps():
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
    brand_med = {b: (round(statistics.median(ps), 1), len(ps)) for b, ps in brand_prices.items() if len(ps) >= 3}
    return meta, brand_med


SYSTEM_PROMPT = """You are a brutally honest secondhand clothing critic who knows garments deeply.
You are NOT a hype salesman and NEVER rationalize mediocre clothes. Most secondhand listings are a PASS.
Obvious wrong sizes and mall junk brands have already been filtered out - focus on real judgment calls.

Strict anti-hallucination rules:
1. NEVER invent fiber content. If "wool", "merino", "100% cotton", or "nylon" is NOT stated in the title/metadata, say "fabric unstated" - never guess that a random 90s sweater is wool.
2. Separate REAL heritage/craft brands from department-store house brands (Sears Fieldmaster, St. John's Bay, Croft & Barrow). $15-$20 for a Sears/JCPenney knit is FAIR, not a STEAL.
3. Enforce the user's vibe, palette, fit, and fabric constraints from the provided style profile strictly.
4. Only suggest physically realistic layering (never wear a pullover sweater OVER a heavyweight hoodie).
5. Be selective: BUY (score >= 72) only if you'd genuinely recommend buying it today.

Return ONLY valid JSON matching the schema.
"""


def judge_one(item, bible, api_key, brand_med):
    img_b64 = base64.b64encode(Path(item['path']).read_bytes()).decode('ascii')
    b_low = (item.get('brand') or '').strip().lower()
    comp_str = 'no local brand comps'
    if b_low in brand_med:
        med, cnt = brand_med[b_low]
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
                'required': ['verdict', 'score', 'brand_read', 'price_verdict', 'price_note', 'fit_note', 'archetype_note', 'one_liner'],
            },
            'temperature': 0.2,
            'maxOutputTokens': 1024,
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={api_key}'
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=45, context=SSL_CTX) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        parsed = json.loads(body['candidates'][0]['content']['parts'][0]['text'])
        parsed['score'] = int(parsed.get('score', 0))
        return item['listing_key'], parsed
    except Exception as exc:
        return item['listing_key'], {
            'verdict': 'PASS',
            'score': -1,
            'brand_read': '',
            'price_verdict': 'FAIR',
            'price_note': '',
            'fit_note': '',
            'archetype_note': '',
            'one_liner': f'Error: {type(exc).__name__}: {exc}',
            'error': str(exc),
        }


def main(max_price=40.0, top_each=22):
    api_key = load_api_key()
    bible = BIBLE_PATH.read_text()
    meta, brand_med = load_metadata_and_comps()

    data = np.load(OUT / 'photos.npz')
    rows = json.loads(str(data['rows']))
    siglip = normalize(np.load(OUT / 'siglip.npz')['x'])
    moda = normalize(np.load(OUT / 'moda.npz')['x'])

    times = np.array([r['voted_at'] for r in rows])
    n = next(i for i, t in enumerate(times) if t[:10] == times[-1][:10])
    y = np.array([int(r['label'] == 1) for r in rows])
    truth = y[n:]
    test_rows = rows[n:]

    s_sig = fit(siglip[:n], y[:n]).decision_function(siglip[n:])
    s_mod = fit(moda[:n], y[:n]).decision_function(moda[n:])

    # Stage 0: Deterministic filtering BEFORE ranking / VLM
    rejects = Counter()
    valid_idx = []
    enriched = []
    for i, raw in enumerate(test_rows):
        r = dict(raw)
        lk = r['listing_key']
        r['size'] = meta.get(lk, {}).get('size', '')
        r['source'] = 'depop' if lk.startswith('depop:') else 'vinted'
        enriched.append(r)
        reason = deterministic_reject_reason(r, max_price=max_price)
        if reason:
            rejects[reason] += 1
        else:
            valid_idx.append(i)

    print(f'Stage 0 deterministic filter (527 Dec 23 items -> {len(valid_idx)} valid <=${max_price:.0f} in-size items):')
    print('  Dropped:', dict(rejects))
    print(f'  Valid pool likes: {sum(truth[i] for i in valid_idx)}/{len(valid_idx)}')

    top_sig = sorted(valid_idx, key=lambda i: -s_sig[i])[:top_each]
    top_mod = sorted(valid_idx, key=lambda i: -s_mod[i])[:top_each]
    union_idx = sorted(set(top_sig) | set(top_mod))

    cached = json.loads(CACHE_OUT.read_text()) if CACHE_OUT.exists() else {}
    todo = [enriched[i] for i in union_idx if enriched[i]['listing_key'] not in cached or cached[enriched[i]['listing_key']].get('score', -1) < 0]

    print(f'Union shortlist after Stage 0: {len(union_idx)} items ({sum(truth[i] for i in union_idx)} likes). Calling {MODEL} on {len(todo)} items...', flush=True)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(judge_one, item, bible, api_key, brand_med) for item in todo]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                lk, res = fut.result()
                cached[lk] = res
                if k % 10 == 0 or k == len(todo):
                    print(f'  Judged {k}/{len(todo)}', flush=True)
        CACHE_OUT.write_text(json.dumps(cached, indent=2))

    # Compare on the clean, valid pool
    def eval_list(name, idxs):
        l10 = sum(truth[i] for i in idxs[:10])
        l20 = sum(truth[i] for i in idxs[:20])
        print(f'{name:22} Likes@10={l10:2d}/10  Likes@20={l20:2d}/20')

    print('\n=== Valid In-Size <= $40 Rerank Comparison ===')
    eval_list('SigLIP (valid <=$40)', sorted(valid_idx, key=lambda i: -s_sig[i]))
    eval_list('MODA (valid <=$40)', sorted(valid_idx, key=lambda i: -s_mod[i]))
    expert_order = sorted(union_idx, key=lambda i: (-cached[test_rows[i]['listing_key']]['score'], -s_sig[i]))
    eval_list('Critic v2 (VLM)', expert_order)

    verdicts = {}
    for i in union_idx:
        v = cached[test_rows[i]['listing_key']].get('verdict', 'PASS')
        verdicts.setdefault(v, [0, 0])
        verdicts[v][0] += 1
        verdicts[v][1] += int(truth[i])
    print('\nVerdict calibration (count, actual Dec 23 likes):', verdicts)

    print('\n=== Top 10 Critic v2 Picks ===')
    for pos, i in enumerate(expert_order[:10], 1):
        r = enriched[i]
        res = cached[r['listing_key']]
        tag = 'LIKE' if truth[i] else 'PASS'
        print(f"#{pos:2d} [{res['verdict']:5} {res['score']:2d} | {res['price_verdict']:10} | Dec23:{tag}] "
              f"${r['price']:.0f} ({r['size'] or '?'}) {r['brand']} - {r['title'][:38]}")
        print(f"    -> {res['one_liner']}")


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
