"""Shared deterministic listing filters, critic system prompt, and taste-model fit helper."""
import re

from sklearn.linear_model import LogisticRegression

from lemon_app.discovery_ops import effective_max_price, infer_category, normalize_size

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

SYSTEM_PROMPT = """You are a brutally honest secondhand clothing critic who knows garments deeply.
You are NOT a hype salesman and NEVER rationalize mediocre clothes. Most secondhand listings are a PASS.
Obvious wrong sizes and mall junk brands have already been filtered out - focus on real judgment calls.

Strict anti-hallucination rules:
1. NEVER invent fiber content. If "wool", "merino", "100% cotton", or "nylon" is NOT stated in the title/metadata, say "fabric unstated" - never guess that a random 90s sweater is wool.
2. Separate REAL heritage/craft brands from department-store house brands (Sears Fieldmaster, St. John's Bay, Croft & Barrow). $15-$20 for a Sears/JCPenney knit is FAIR, not a STEAL.
3. Enforce the user's vibe, palette, fit, and fabric constraints from the provided style profile strictly.
4. Only suggest physically realistic layering (never wear a pullover sweater OVER a heavyweight hoodie).
5. Penalize knitwear/sweaters visibly stretched out on thin hangers (shoulder bumps, warped collar/drape -> PASS or downgrade even if the brand is good).
6. Be selective: BUY (score >= 72) only if you'd genuinely recommend buying it today.

Return ONLY valid JSON matching the schema.
"""


def fit(x, y):
    return LogisticRegression(C=4, max_iter=500).fit(x, y)


def deterministic_reject_reason(item, max_price=None):
    """Return a short reason string if item fails deterministic gates, else None."""
    title = item.get('title') or ''
    category = item.get('category') or infer_category(title)
    cap = effective_max_price(category, max_price=max_price)
    price = item.get('price')
    if price is None or float(price) > cap:
        return 'over_budget'

    brand = (item.get('brand') or '').strip().lower()
    if brand in JUNK_BRANDS:
        return 'junk_brand'

    size = (item.get('size') or '').strip()

    if WOMENS_RE.search(title) or WOMENS_RE.search(size):
        return 'womens'

    norm = normalize_size(size, title)
    if norm['letter'] in ('XXS', 'XS', 'S', 'M', '3XL', '4XL'):
        return 'wrong_size'
    norm_size = re.sub(r'\s+', '', size).split('/')[0]
    if norm_size and BAD_TOP_SIZE_RE.match(norm_size):
        return 'wrong_size'
    if not norm_size and not norm['letter'] and TITLE_SMALL_RE.search(title):
        return 'wrong_size'

    w = norm['waist']
    inseam = norm['inseam']
    if w is not None and (w < 33 or w > 36):
        return 'wrong_waist'
    if inseam is not None and inseam < 32:
        return 'short_inseam'

    return None
