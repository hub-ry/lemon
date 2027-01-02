"""Pricing bands, size normalization, conversational nudge parsing, and closet recipes."""
import re

CATEGORY_RULES = [
    ('pants', re.compile(r'\b(pants?|trousers?|cargos?|jeans?|denim|slacks|chinos?|joggers?|shorts?)\b', re.I)),
    ('outerwear', re.compile(r'\b(jacket|coat|parka|anorak|bomber|trench|blazer|overcoat|vest|windbreaker|shell|fleece|shearling|sherpa)\b', re.I)),
    ('knits', re.compile(r'\b(sweater|knit|jumper|cardigan|pullover|hoodie|sweatshirt|crewneck|turtleneck|zip[- ]?up)\b', re.I)),
    ('tops', re.compile(r'\b(shirt|tee|t-shirt|flannel|polo|henley|button|overshirt|top|tank)s?\b', re.I)),
    ('accessories', re.compile(r'\b(scarf|hat|beanie|cap|bag|belt|gloves?|shoes?|boots?|loafers?|derby|sneakers?|clogs?)\b', re.I)),
]

# Category-aware ceilings replace a flat $40 cap that drops most real outerwear and denim.
CATEGORY_PRICE_CAPS = {
    'tops': 55.0,
    'knits': 75.0,
    'pants': 95.0,
    'outerwear': 180.0,
    'accessories': 65.0,
    'other': 85.0,
}

EU_TO_LETTER = {44: 'XS', 46: 'S', 48: 'M', 50: 'L', 52: 'XL', 54: 'XXL', 56: 'XXXL'}

_LETTER_ALIASES = {
    'xxs': 'XXS', 'xs': 'XS', 'xsmall': 'XS',
    's': 'S', 'small': 'S', 'sm': 'S',
    'm': 'M', 'med': 'M', 'medium': 'M',
    'l': 'L', 'large': 'L', 'lg': 'L',
    'xl': 'XL', 'xlarge': 'XL', '1x': 'XL',
    'xxl': 'XXL', '2xl': 'XXL', '2x': 'XXL',
    'xxxl': '3XL', '3xl': '3XL', '4xl': '4XL', 'xxxxl': '4XL',
    'os': 'OS', 'onesize': 'OS', 'one size': 'OS', 'free': 'OS',
}

_STYLE_SYNONYMS = {
    'shirt': ['shirt', 'shirts', 'overshirt', 'tee', 'henley', 'polo', 'flannel'],
    'shirts': ['shirt', 'shirts', 'overshirt', 'tee', 'henley', 'polo', 'flannel'],
    'grey': ['gray'], 'gray': ['grey'],
    'boxy': ['boxy', 'cropped', 'wide', 'relaxed', 'oversized'],
    'baggy': ['baggy', 'wide', 'loose', 'relaxed', 'pleated'],
    'wide': ['wide', 'baggy', 'loose', 'pleated', 'relaxed'],
    'dark': ['black', 'charcoal', 'dark', 'espresso', 'navy', 'anthracite'],
    'darker': ['black', 'charcoal', 'dark', 'espresso', 'slate'],
    'earth': ['olive', 'brown', 'tan', 'camel', 'sage', 'moss', 'khaki'],
    'gorp': ['nylon', 'tech', 'technical', 'anorak', 'shell', 'parka', 'fleece', 'sherpa', 'cargo'],
    'vintage': ['vintage', '90s', '80s', 'y2k', 'faded', 'washed'],
    'heavy': ['heavy', 'heavyweight', 'wool', 'canvas', 'thick', 'chunky'],
    'heritage': ['woolrich', 'pendleton', 'llbean', 'carhartt', 'barbour', 'eddie bauer', 'filson'],
    'stealth': ['black', 'charcoal', 'nylon', 'matte', 'technical'],
}

_STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'for', 'with', 'in', 'on', 'of', 'to', 'me', 'my',
    'some', 'something', 'more', 'less', 'like', 'but', 'that', 'this', 'make', 'it',
    'show', 'find', 'want', 'need', 'looking', 'same', 'cut', 'fit', 'wash', 'style',
    'price', 'budget', 'dollars', 'bucks', 'usd',
}


def infer_category(title):
    for cat, pat in CATEGORY_RULES:
        if pat.search(title or ''):
            return cat
    return 'other'


def effective_max_price(category, max_price=None):
    if max_price is not None:
        return float(max_price)
    return CATEGORY_PRICE_CAPS.get(category or 'other', CATEGORY_PRICE_CAPS['other'])


def compute_deal_signal(price, brand, brand_med):
    """Compare asking price against local brand median comps (Phia-style context)."""
    if price is None or price <= 0:
        return None
    b = (brand or '').strip().lower()
    if not b or b not in brand_med:
        return None
    median, count = brand_med[b]
    if not median or median <= 0:
        return None
    ratio = float(price) / float(median)
    pct_diff = int(round((ratio - 1.0) * 100))
    if ratio <= 0.65:
        badge, boost = 'STEAL', 0.35
    elif ratio <= 0.90:
        badge, boost = 'GOOD', 0.15
    elif ratio <= 1.25:
        badge, boost = 'FAIR', 0.0
    else:
        badge, boost = 'HIGH', -0.20
    return {
        'badge': badge,
        'ratio': round(ratio, 2),
        'pct_diff': pct_diff,
        'median': float(median),
        'count': int(count),
        'boost': boost,
    }


def normalize_size(size_str, title=''):
    """Normalize heterogeneous Depop/Vinted/eBay/Grailed size tags."""
    raw = (size_str or '').strip()
    t = title or ''
    is_tall = bool(re.search(r'\b(tall|lt|xlt)\b', f'{raw} {t}', re.I))

    waist, inseam = None, None
    m_size = re.match(r'^\s*(?:US\s*)?W?\s*(\d{2})(?:\s*[xX/]\s*L?\s*(\d{2}))?\s*"?\s*$', raw, re.I)
    m_wl = re.search(r'\bW\s*(\d{2})\s*L\s*(\d{2})\b', f'{raw} {t}', re.I)
    m_title_pair = re.search(r'\b(2[6-9]|3[0-9]|4[0-8])\s*[xX]\s*(2[6-9]|3[0-8])\b', t)
    m_title_w = re.search(r'\bW\s*(2[6-9]|3[0-9]|4[0-8])\b', t, re.I)
    m_title_l = re.search(r'\b(?:L|inseam)\s*[:=]?\s*(2[6-9]|3[0-8])\b', t, re.I)

    if m_wl:
        waist, inseam = int(m_wl.group(1)), int(m_wl.group(2))
    elif m_size:
        val = int(m_size.group(1))
        if 24 <= val <= 48:
            waist = val
        if m_size.group(2):
            inseam = int(m_size.group(2))
    if m_title_pair:
        waist = waist if waist is not None else int(m_title_pair.group(1))
        inseam = inseam if inseam is not None else int(m_title_pair.group(2))
    if waist is None and m_title_w:
        waist = int(m_title_w.group(1))
    if inseam is None and m_title_l:
        inseam = int(m_title_l.group(1))

    letter = None
    cleaned = re.sub(r"\b(men'?s?|mens|us|uk)\b", '', raw, flags=re.I).strip()
    first_tok = re.split(r'[\s/|,()-]+', cleaned)[0].lower() if cleaned else ''
    if first_tok in ('lt', 'xlt'):
        letter = 'L' if first_tok == 'lt' else 'XL'
        is_tall = True
    elif first_tok in _LETTER_ALIASES:
        letter = _LETTER_ALIASES[first_tok]
    elif re.search(r'\bone\s*size\b', raw, re.I):
        letter = 'OS'
    else:
        m_eu = re.search(r'\b(?:EU|IT)\s*(44|46|48|50|52|54|56)\b', raw, re.I)
        if m_eu:
            letter = EU_TO_LETTER.get(int(m_eu.group(1)))

    if waist is not None and inseam is not None:
        canonical = f'{waist}x{inseam}'
    elif waist is not None:
        canonical = f'W{waist}'
    elif letter:
        canonical = f'{letter} Tall' if (is_tall and letter in ('L', 'XL')) else letter
    else:
        canonical = raw

    return {
        'canonical': canonical,
        'letter': letter,
        'waist': waist,
        'inseam': inseam,
        'tall': is_tall,
    }


def search_patterns(terms):
    """Each search term must match, allowing its own alternatives."""
    return [
        re.compile(r'\b(?:' + '|'.join(re.escape(word) for word in (term, *_STYLE_SYNONYMS.get(term, ()))) + r')s?\b')
        for term in terms
    ]


def parse_nudge(text):
    """Parse conversational shopping nudges ('wide dark wool pants under $120 no denim')."""
    raw = (text or '').strip()
    if not raw:
        return {
            'raw': '', 'max_price': None, 'min_price': None, 'category': None,
            'include': [], 'expanded': [], 'exclude': [], 'chips': [],
        }

    work = raw.lower()
    max_price = None
    min_price = None

    m_max = re.search(r'\b(?:under|below|max|less than|<=|up to)\s*\$?\s*(\d+(?:\.\d+)?)\b', work)
    if not m_max:
        m_max = re.search(r'<=\s*\$?\s*(\d+(?:\.\d+)?)', work)
    if m_max:
        max_price = float(m_max.group(1))
        work = work[:m_max.start()] + ' ' + work[m_max.end():]

    m_min = re.search(r'\b(?:over|above|min|at least|>=)\s*\$?\s*(\d+(?:\.\d+)?)\b', work)
    if not m_min:
        m_min = re.search(r'>=\s*\$?\s*(\d+(?:\.\d+)?)', work)
    if m_min:
        min_price = float(m_min.group(1))
        work = work[:m_min.start()] + ' ' + work[m_min.end():]

    exclude = []
    for m in list(re.finditer(r'(?:\b(?:no|not|without|except)\s+|(?<!\w)-)([a-z0-9][a-z0-9-]{1,20})\b', work)):
        term = m.group(1)
        if term not in _STOPWORDS:
            exclude.append(term)
    work = re.sub(r'(?:\b(?:no|not|without|except)\s+|(?<!\w)-)[a-z0-9][a-z0-9-]{1,20}\b', ' ', work)

    category = None
    for cat, pat in CATEGORY_RULES:
        if pat.search(work):
            category = cat
            break

    tokens = [
        tok for tok in re.findall(r'[a-z0-9]+', work)
        if len(tok) >= 2 and tok not in _STOPWORDS and not tok.isdigit()
    ]
    include = list(dict.fromkeys(tokens))
    expanded = []
    for tok in include:
        expanded.append(tok)
        for syn in _STYLE_SYNONYMS.get(tok, ()):
            expanded.append(syn)
    expanded = list(dict.fromkeys(expanded))

    chips = []
    if max_price is not None:
        chips.append({'kind': 'max_price', 'label': f'<= ${int(max_price) if max_price.is_integer() else max_price}', 'value': max_price})
    if min_price is not None:
        chips.append({'kind': 'min_price', 'label': f'>= ${int(min_price) if min_price.is_integer() else min_price}', 'value': min_price})
    if category:
        chips.append({'kind': 'category', 'label': category, 'value': category})
    for ex in dict.fromkeys(exclude):
        chips.append({'kind': 'exclude', 'label': f'no {ex}', 'value': ex})
    cat_words = {category} if category else set()
    for tok in include[:5]:
        if tok not in cat_words:
            chips.append({'kind': 'term', 'label': tok, 'value': tok})

    return {
        'raw': raw,
        'max_price': max_price,
        'min_price': min_price,
        'category': category,
        'include': include,
        'expanded': expanded,
        'exclude': list(dict.fromkeys(exclude)),
        'chips': chips,
    }


def suggest_outfit_recipes(item, closet_by_id):
    """Build up to 3 named closet styling recipes for a listing (Alta-style wardrobe pairing)."""
    cat = item.get('category') or infer_category(item.get('title', ''))
    title_l = (item.get('title') or '').lower()
    is_olive = any(w in title_l for w in ('olive', 'green', 'moss', 'sage', 'khaki'))

    def pick(*ids):
        return [cid for cid in ids if cid in closet_by_id]

    recipes = []
    if cat == 'pants':
        candidates = [
            ('Clean Charcoal', 'Pre-baked dark fleece base', pick('charcoal_snap'), 'black leather lug-sole derbies', True),
            ('Boxy Street', 'Heavy double-layer zip hoodie', pick('yzy_zipup'), 'stealth black technical trail sneakers', False),
            ('Textured Gorp', 'Sage sherpa 1/4-zip layer', pick('oakley_fleece'), 'dark brown suede clogs (Birkenstock Boston style)', False),
        ]
    elif cat in ('outerwear', 'knits', 'tops'):
        primary_pant = 'tech_black_pants' if is_olive else 'tech_olive_pants'
        alt_pant = 'tech_olive_pants' if is_olive else 'tech_black_pants'
        primary_lbl = 'Stealth Black Base' if primary_pant == 'tech_black_pants' else 'Olive Drape Base'
        alt_lbl = 'Olive Tech Swap' if alt_pant == 'tech_olive_pants' else 'Black Tech Swap'
        layer_piece = 'duluth_henley' if cat == 'outerwear' else 'yzy_zipup'
        candidates = [
            (primary_lbl, 'Pre-baked single-swap mannequin', pick(primary_pant), 'black leather lug-sole derbies', True),
            (alt_lbl, 'Pre-baked alternate trouser tone', pick(alt_pant), 'dark brown suede clogs (Birkenstock Boston style)', True),
            ('Layered Closet Fit', 'Full multi-piece wardrobe stack', pick(layer_piece, primary_pant), 'stealth black technical trail sneakers', False),
        ]
    else:
        candidates = [
            ('Dark Monochrome', 'Charcoal fleece + wide black pants', pick('charcoal_snap', 'tech_black_pants'), 'black leather lug-sole derbies', False),
            ('Dark Gorp', 'Sage sherpa + wide olive pants', pick('oakley_fleece', 'tech_olive_pants'), 'stealth black technical trail sneakers', False),
            ('Relaxed Indie', 'Olive henley + wide black pants', pick('duluth_henley', 'tech_black_pants'), 'dark brown suede clogs (Birkenstock Boston style)', False),
        ]

    for name, tagline, cids, shoes, prebaked in candidates:
        if cids:
            recipes.append({
                'name': name,
                'tagline': tagline,
                'closet_ids': cids,
                'shoes': shoes,
                'prebaked': prebaked,
            })
    return recipes


def discover_brands_for_scores(items, scores, brand_med, seen_brands=None, skip_brands=None, top_k=60, max_brands=8):
    """Surface brands clustering in top visual matches, highlighting ones not yet liked/prospected."""
    seen = {b.strip().lower() for b in (seen_brands or ()) if b}
    skip = {b.strip().lower() for b in (skip_brands or ()) if b} | {
        'unknown', 'unbranded', 'other', 'vintage', 'n/a', 'none', 'h&m', 'zara', 'shein', 'pacsun', 'old navy', 'hollister',
    }
    order = sorted(range(len(items)), key=lambda i: -float(scores[i]))[:top_k]
    buckets = {}
    for rank, idx in enumerate(order):
        it = items[idx]
        brand = (it.get('brand') or '').strip()
        b_low = brand.lower()
        if not brand or b_low in skip:
            continue
        sim = float(scores[idx])
        b = buckets.setdefault(b_low, {'brand': brand, 'sims': [], 'count': 0, 'sample_id': it.get('id')})
        b['sims'].append(sim)
        b['count'] += 1

    ranked = []
    for b_low, info in buckets.items():
        avg_sim = sum(info['sims']) / len(info['sims'])
        max_sim = max(info['sims'])
        is_new = b_low not in seen
        med_info = brand_med.get(b_low)
        # Weight top visual similarity, repeat hits, and a novelty bonus for unexplored brands.
        score = max_sim + 0.08 * min(info['count'] - 1, 4) + (0.04 if is_new else 0.0)
        ranked.append((score, {
            'brand': info['brand'],
            'matches': info['count'],
            'similarity': round(avg_sim, 3),
            'best_similarity': round(max_sim, 3),
            'is_new': is_new,
            'median_price': med_info[0] if med_info else None,
            'comp_count': med_info[1] if med_info else 0,
            'sample_id': info['sample_id'],
        }))
    ranked.sort(key=lambda pair: -pair[0])
    return [row for _, row in ranked[:max_brands]]


def multi_interest_scores(item_vecs, anchor_vecs, top_m=3):
    """Score each item by mean cosine similarity to its top-m closest inspo anchors."""
    import numpy as np

    if len(item_vecs) == 0 or len(anchor_vecs) == 0:
        return np.zeros(len(item_vecs), dtype=np.float32)
    sims = item_vecs @ anchor_vecs.T
    m = min(top_m, sims.shape[1])
    if m == 1:
        return sims.max(axis=1)
    top_vals = np.partition(sims, sims.shape[1] - m, axis=1)[:, -m:]
    return top_vals.mean(axis=1)


def fit_meta_ranker(taste_x, inspo_scores, deal_boosts, y, base_fit_fn):
    """Learn unclipped Explore stacking weights via 5-fold OOF logits (shared by prod and benchmark)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    n = len(y)
    if n < 40 or len(np.unique(y)) < 2:
        return {'taste': 1.0, 'inspo': 0.0, 'deal': 0.0, 'std_coefs': [1.0, 0.0, 0.0]}

    with threadpool_limits(limits=1):
        oof = np.zeros(n, dtype=np.float64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
        for tr, va in skf.split(taste_x, y):
            oof[va] = base_fit_fn(taste_x[tr], y[tr]).decision_function(taste_x[va])
        X = np.column_stack([oof, inspo_scores, deal_boosts])
        scaler = StandardScaler().fit(X)
        meta = LogisticRegression(C=0.5, max_iter=1000).fit(scaler.transform(X), y)
        raw_w = meta.coef_[0] / np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
        std_w = meta.coef_[0]

    return {
        'taste': round(float(raw_w[0]), 6),
        'inspo': round(float(raw_w[1]), 6),
        'deal': round(float(raw_w[2]), 6),
        'std_coefs': [round(float(v), 4) for v in std_w],
    }


def presentation_audit(votes, min_votes=8):
    """Check whether queue position is tangled with model score, likes, or rating speed.

    votes: (presented_idx, elapsed_ms, label, frozen_score) tuples. Under a uniform
    queue the score/position correlation should sit near zero.
    """
    import numpy as np

    from scipy.stats import spearmanr

    rows = sorted((v for v in votes if v[0] is not None), key=lambda v: v[0])
    if len(rows) < max(4, min_votes):
        return None
    pos = np.array([r[0] for r in rows], dtype=float)
    score = np.array([r[3] for r in rows], dtype=float)
    rho = None
    if np.ptp(pos) and np.ptp(score):
        rho = round(float(spearmanr(pos, score).statistic), 4)
    quarters = []
    for chunk in np.array_split(np.arange(len(rows)), 4):
        ms = [rows[i][1] for i in chunk if rows[i][1] is not None]
        quarters.append({
            'n': int(len(chunk)),
            'like_rate': round(float(np.mean([rows[i][2] == 1 for i in chunk])), 4),
            'median_ms': float(np.median(ms)) if ms else None,
        })
    return {'n': len(rows), 'score_position_spearman': rho, 'quarters': quarters}


def combine_rank_score(taste_score, inspo_sim, deal_boost, weights):
    """Apply learned stacking weights identically in production ranking and offline benchmarks."""
    return (
        weights['taste'] * taste_score
        + weights['inspo'] * inspo_sim
        + weights['deal'] * deal_boost
    )


def diversify_feed(scored_items, limit=80, max_cat_run=1, max_brand_run=1, vectors=None, mmr_threshold=0.84):
    """Per-category z-score normalization + greedy category, brand, and visual MMR interleaving."""
    import math

    if not scored_items:
        return []

    by_cat = {}
    all_scores = [s for s, _ in scored_items]
    g_mean = sum(all_scores) / len(all_scores)
    g_std = math.sqrt(sum((s - g_mean) ** 2 for s in all_scores) / len(all_scores)) or 1.0

    for idx, (s, item) in enumerate(scored_items):
        by_cat.setdefault(item.get('category') or 'other', []).append((idx, s))

    # Normalize within each category so pants compete with pants, not outerwear logits.
    cat_stats = {}
    for cat, pairs in by_cat.items():
        vals = [s for _, s in pairs]
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)) or 1.0
        cat_stats[cat] = (mean, std, len(vals))

    pool = []
    for s, item in scored_items:
        cat = item.get('category') or 'other'
        c_mean, c_std, c_n = cat_stats[cat]
        z_global = max(-3.0, min(3.0, (s - g_mean) / g_std))
        if c_n >= 4:
            z_cat = max(-3.0, min(3.0, (s - c_mean) / c_std))
            norm_s = 0.85 * z_cat + 0.15 * z_global
        else:
            norm_s = z_global - 0.15
        pool.append((norm_s, item))
    pool.sort(key=lambda pair: -pair[0])

    # Keep candidate scan bounded for fast greedy selection while preserving every category.
    per_cat_buckets = {}
    for norm_s, item in pool:
        cat = item.get('category') or 'other'
        b = per_cat_buckets.setdefault(cat, [])
        if len(b) < max(limit, 40):
            b.append((norm_s, item))
    shortlist = [p for b in per_cat_buckets.values() for p in b]
    shortlist.sort(key=lambda pair: -pair[0])

    import numpy as np

    selected = []
    used = np.zeros(len(shortlist), dtype=bool)
    cat_counts = {}
    recent_cats = []
    recent_brands = []
    soft_share = {'outerwear': 0.24, 'knits': 0.28, 'tops': 0.24, 'accessories': 0.24, 'pants': 0.20, 'other': 0.08}

    short_vecs = None
    short_modes = None
    max_recent_sims = None
    if vectors is not None and len(shortlist):
        vids = [it.get('id') for _, it in shortlist]
        if all(vid is not None and vid < len(vectors) for vid in vids):
            short_vecs = np.asarray(vectors[vids], dtype=np.float32)
            modes = [it.get('embedding_mode') for _, it in shortlist]
            if any(m is not None for m in modes):
                short_modes = np.array([m or '' for m in modes])
            # Track rolling max cosine similarity against the last 10 selected cards via vectorized matvec.
            sim_ring = np.full((10, len(shortlist)), -1.0, dtype=np.float32)
            max_recent_sims = np.full(len(shortlist), -1.0, dtype=np.float32)

    target_n = min(limit, len(shortlist))
    for step in range(target_n):
        best_i = None
        best_val = -1e9
        n_so_far = max(len(selected), 1)
        last_cat = recent_cats[-1] if (recent_cats and len(recent_cats) >= max_cat_run and all(c == recent_cats[-1] for c in recent_cats[-max_cat_run:])) else None
        last_brand = recent_brands[-1] if (recent_brands and len(recent_brands) >= max_brand_run and recent_brands[-1] and all(b == recent_brands[-1] for b in recent_brands[-max_brand_run:])) else None
        inv_denom = 3.5 / (1.0 - mmr_threshold)

        for i, (norm_s, item) in enumerate(shortlist):
            if used[i]:
                continue
            cat = item.get('category') or 'other'
            brand = (item.get('brand') or '').strip().lower()
            penalty = 0.0
            if last_cat is not None and cat == last_cat:
                penalty += 2.2
            if last_brand is not None and brand == last_brand:
                penalty += 0.65
            if step >= 2:
                share = cat_counts.get(cat, 0) / n_so_far
                cap = soft_share.get(cat, 0.18)
                if share > cap:
                    penalty += 8.0 * (share - cap)
            if max_recent_sims is not None:
                ms = float(max_recent_sims[i])
                if ms > mmr_threshold:
                    penalty += inv_denom * (ms - mmr_threshold)
            val = norm_s - penalty
            if val > best_val:
                best_val = val
                best_i = i
        if best_i is None:
            break
        used[best_i] = True
        _, chosen = shortlist[best_i]
        selected.append(chosen)
        if short_vecs is not None:
            row_sims = short_vecs @ short_vecs[best_i]
            if short_modes is not None:
                row_sims = np.where(short_modes == short_modes[best_i], row_sims, -1.0)
            sim_ring[step % 10] = row_sims
            max_recent_sims = sim_ring.max(axis=0)
        cat = chosen.get('category') or 'other'
        brand = (chosen.get('brand') or '').strip().lower()
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        recent_cats.append(cat)
        recent_brands.append(brand)

    return selected


def score_photo_quality(image_path):
    """Fast local photo-quality score in [0, 1] from sharpness, exposure, contrast, and resolution."""
    import numpy as np
    from PIL import Image, ImageOps

    try:
        im = ImageOps.exif_transpose(Image.open(image_path)).convert('RGB')
    except Exception:
        return 0.5
    w, h = im.size
    res_score = min(1.0, min(w, h) / 480.0)

    small = im.resize((160, 160), Image.Resampling.BILINEAR)
    gray = np.asarray(small.convert('L'), dtype=np.float32) / 255.0

    # Gradient magnitude proxy for sharpness/focus (no OpenCV required in lightweight CI).
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharp_raw = float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))
    sharp_score = min(1.0, sharp_raw / 0.11)

    # Penalize very dark bedroom lighting (<0.22) or blown-out flash (>0.88).
    mean_lum = float(gray.mean())
    if mean_lum < 0.22:
        exp_score = max(0.0, mean_lum / 0.22)
    elif mean_lum > 0.88:
        exp_score = max(0.0, (1.0 - mean_lum) / 0.12)
    else:
        exp_score = 1.0

    contrast_score = min(1.0, float(gray.std()) / 0.22)
    score = 0.35 * sharp_score + 0.25 * exp_score + 0.25 * contrast_score + 0.15 * res_score
    return round(max(0.0, min(1.0, score)), 3)


def build_big_brother_quip(item):
    """Return a concise prioritized hover quip (fit blocker > cached critic > price vs. comps > photo)."""
    rej = item.get('reject_reason')
    if rej:
        sz = item.get('size') or '?'
        msgs = {
            'short_inseam': f'Pass - inseam too short for 6\'3" ({sz}).',
            'wrong_waist': f'Pass - waist {sz} outside 33-36 range.',
            'wrong_size': f'Pass - listed {sz}, won\'t fit L Tall / XL.',
            'womens': 'Pass - women\'s cut, skip.',
            'junk_brand': f"Skip - {item.get('brand') or 'mall'} house brand.",
        }
        return {'tone': 'warn', 'text': msgs.get(rej, f'Heads up - {rej.replace("_", " ")}.')}

    exp = item.get('expert')
    if exp and exp.get('one_liner'):
        v = exp.get('verdict') or 'MAYBE'
        tone = 'buy' if v == 'BUY' else ('warn' if v == 'PASS' else 'info')
        return {'tone': tone, 'text': f'{v}: {exp["one_liner"][:92]}'}

    deal = item.get('deal')
    if deal:
        brand = item.get('brand') or 'brand'
        if deal['badge'] == 'HIGH':
            return {'tone': 'warn', 'text': f"Overpriced - +{deal['pct_diff']}% over {brand} median (~${int(round(deal['median']))})."}
        if deal['badge'] == 'STEAL':
            return {'tone': 'buy', 'text': f"Steal - {abs(deal['pct_diff'])}% under {brand} median (~${int(round(deal['median']))})."}

    pq = item.get('photo_quality')
    if pq is not None and pq < 0.68:
        return {'tone': 'info', 'text': 'Rough photo, promising piece - check details closely.'}

    return None




