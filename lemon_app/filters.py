"""Shared deterministic listing filters, critic system prompt, and taste-model fit helper."""
import re

from sklearn.linear_model import LogisticRegression

from lemon_app.config import EXCLUDED_SIZES, MIN_INSEAM, WAIST_MAX, WAIST_MIN
from lemon_app.discovery_ops import effective_max_price, infer_category, normalize_size

# Deterministic Stage-0 hard blocks (zero VLM calls wasted on obvious misses)
JUNK_BRANDS = {
    'hollister', 'hollister co.', 'old navy', 'j.crew', 'j crew', 'pacsun',
    'zara', 'shein', 'no boundaries', 'chaps', 'chaps ralph lauren',
    'van heusen', 'fashion nova', 'boohoo', 'primark', 'forever 21',
}
WOMENS_RE = re.compile(r"\b(women'?s?|womens|ladies|female|girls)\b", re.I)
SIZE_ALIASES = {'SMALL': 'S', 'MED': 'M', 'MEDIUM': 'M', 'XXXL': '3XL', 'XXXXL': '4XL'}
TITLE_SMALL_RE = re.compile(r"\b(mens?\s+)?(xxs|xs|size\s+s|size\s+m|mens?\s+s|mens?\s+m)\b", re.I)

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
    if norm['letter'] in EXCLUDED_SIZES:
        return 'wrong_size'
    norm_size = re.sub(r'\s+', '', size).split('/')[0].upper()
    if SIZE_ALIASES.get(norm_size, norm_size) in EXCLUDED_SIZES:
        return 'wrong_size'
    if not norm_size and not norm['letter'] and any(
        match[2].split()[-1].upper() in EXCLUDED_SIZES for match in TITLE_SMALL_RE.finditer(title)
    ):
        return 'wrong_size'

    w = norm['waist']
    inseam = norm['inseam']
    if w is not None and (w < WAIST_MIN or w > WAIST_MAX):
        return 'wrong_waist'
    if inseam is not None and inseam < MIN_INSEAM:
        return 'short_inseam'

    return None
