from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
import mimetypes
import re
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SLOTS: tuple[str, ...] = ("outerwear", "top", "bottom", "accessory")
CORE_SLOTS: tuple[str, ...] = ("outerwear", "top", "bottom")

MAX_STATEMENTS_PER_FIT = 1
REUSE_PENALTY = {"outerwear": 0.10, "top": 0.12, "bottom": 0.16, "accessory": 0.04}
FAMILY_REUSE_PENALTY = 0.035
MAX_KIND_SHARE = 0.6

from .data import MUTED_TERMS, is_muted_card

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
DEFAULT_MODEL_ID = "typesafe/jev-1.16"


_ACCESSORY_RE = re.compile(
    r"\b(socks?|beanie|hat|cap|scarf|scarves|bag|tote|backpack|"
    r"belt|chain|necklace|rings?|bracelets?|watch(?:es)?|sunglasses|eyewear|"
    r"gloves|mittens|wallet|trainers?|sneakers?|shoes?|"
    r"boots?|loafers?|sandals?)\b",
    re.I,
)
_BOTTOM_RE = re.compile(
    r"\b(jeans?|trousers?|pants?|cargos?|chinos?|slacks|shorts|jorts|sweatpants|"
    r"joggers?|sarouel|overalls)\b",
    re.I,
)
_OUTER_RE = re.compile(
    r"\b(jacket|jackets|coat|bomber|parka|anorak|windbreaker|blazer|puffer|gilet|vest|"
    r"shell|trench|chore|detroit|liner|outerwear)\b",
    re.I,
)
_TOP_RE = re.compile(
    r"\b(shirt|shirts|t[- ]?shirt|tee|tees|polo|flannel|overshirt|cpo|sweater|jumper|"
    r"knit|knitwear|cardigan|hoodie|sweatshirt|pullover|pull[- ]?over|henley|"
    r"turtleneck|crewneck|longsleeve|long sleeve|thermal)\b",
    re.I,
)
_SHIRT_JACKET_RE = re.compile(r"\b(shirt jacket|shirt-jacket|shacket|overshirt|cpo)\b", re.I)
_HOODIE_RE = re.compile(r"\b(hoodie|sweatshirt|crewneck)\b", re.I)


def classify_slot(title: str, brand: str = "", garment_type: str = "", source_query: str = "") -> str:
    t = (title or "").strip()
    gt = (garment_type or "").lower()

    if _ACCESSORY_RE.search(t) and not _OUTER_RE.search(t) and not _BOTTOM_RE.search(t) and not _TOP_RE.search(t):
        return "accessory"
    if _BOTTOM_RE.search(t) and not _OUTER_RE.search(t):
        return "bottom"
    if _SHIRT_JACKET_RE.search(t):
        return "outerwear" if re.search(r"\b(quilted|waxed|jacket|lined)\b", t, re.I) else "top"
    if _HOODIE_RE.search(t) and not re.search(r"\b(jacket|coat)\b", t, re.I):
        return "top"
    if _OUTER_RE.search(t):
        return "outerwear"
    if _TOP_RE.search(t):
        return "top"
    if _BOTTOM_RE.search(t):
        return "bottom"

    if gt in {"jacket", "work jacket", "bomber jacket", "waxed jacket", "vest"}:
        return "outerwear"
    if gt in {"jeans", "cargo pants", "pants", "shorts"}:
        return "bottom"
    if gt in {"shirt", "sweater", "hoodie"}:
        return "top"
    q = (source_query or "").lower()
    if re.search(r"jacket|coat|parka|liner|bomber", q):
        return "outerwear"
    if re.search(r"pants|jeans|denim|cargo|trouser", q):
        return "bottom"
    return "top"



LAYER_WEIGHT = {"base": 1, "mid": 2, "outer": 3}
LAYER_LABEL = {"base": "Base", "mid": "Mid", "outer": "Outer", "bottom": "Bottom", "accessory": "Accessory"}

_HOODIE_WORD_RE = re.compile(r"hoodie|hooded sweatshirt", re.I)
_HEAVY_LAYER_RE = re.compile(r"\b(thermal|sherpa|fleece|lined|lining|quilted|heavyweight|padded|insulated|pile)\b", re.I)
_ZIP_RE = re.compile(r"\bzip", re.I)
_JACKET_WORD_RE = re.compile(r"\b(jacket|coat|parka|bomber|windbreaker)\b", re.I)
_MID_RE = re.compile(
    r"hoodie|sweatshirt|sweater|jumper|knit|pullover|pull ?over|cardigan|flannel|overshirt|cpo|crewneck|vest", re.I
)


def _layer_text(item: dict[str, Any]) -> str:
    return " ".join(
        str(item.get(k) or "") for k in ("title", "listing_key", "url", "garment_type")
    ).lower().replace("-", " ")


def layer_tier(item: dict[str, Any], slot: str | None = None) -> str:
    if slot in ("bottom", "accessory"):
        return slot
    text = _layer_text(item)
    title = (item.get("title") or "").lower()
    if _HOODIE_WORD_RE.search(text) and (_ZIP_RE.search(text) or _HEAVY_LAYER_RE.search(text)):
        return "outer"
    if slot == "outerwear" or _JACKET_WORD_RE.search(title):
        return "outer"
    if _MID_RE.search(text):
        return "mid"
    return "base"


def composer_slot(card: dict[str, Any]) -> str:
    slot = classify_slot(
        card.get("title", ""), card.get("brand", ""), card.get("garment_type", ""), card.get("source_query", "")
    )
    if slot == "top" and layer_tier(card, "top") == "outer":
        return "outerwear"
    return slot


_LETTER_RANK = {
    "xxxs": 1, "xxs": 1, "xs": 1, "s": 2, "small": 2, "m": 3, "medium": 3, "med": 3,
    "l": 4, "large": 4, "xl": 5, "x-large": 5, "extra large": 5, "xlarge": 5,
    "xxl": 6, "2xl": 6, "xxxl": 7, "3xl": 7, "xxxxl": 8, "4xl": 8,
}


WEARER_TARGET_TOP_RANKS = (4, 5)
WEARER_TARGET_BOTTOM_RANKS = (4,)


def _waist_rank(w: int) -> int:
    if w <= 28:
        return 1
    if w <= 30:
        return 2
    if w <= 32:
        return 3
    if w <= 35:
        return 4
    if w <= 40:
        return 5
    if w <= 43:
        return 6
    return 7


_WAIST_PATTERNS = (
    re.compile(r"^w?\s*(\d{2})\s*(?:\"|in|w)?$"),
    re.compile(r"\bw\s*(\d{2})\b"),
    re.compile(r"\b(\d{2})\s*[x×/]\s*\d{2}\b"),
)
_PREFIXED_LETTER_RE = re.compile(
    r"(?:^|[\s/(\-])(?:(?:us|uk|eu|men'?s?|mens|size)\s+)*"
    r"(xxxxl|4xl|xxxl|3xl|xxl|2xl|x-large|extra large|xlarge|xl|xxxs|xxs|xs|small|medium|med|large|s|m|l)"
    r"(?:$|[\s/)\-,])"
)


def parse_size_rank(size: str, slot: str = "") -> int | None:
    if slot == "accessory":
        return None
    s = (size or "").strip().lower()
    if not s:
        return None
    if s in _LETTER_RANK:
        return _LETTER_RANK[s]
    if slot == "bottom":
        for pat in _WAIST_PATTERNS:
            m = pat.search(s)
            if m:
                w = int(m.group(1))
                if 24 <= w <= 54:
                    return _waist_rank(w)
    elif slot == "":
        m_let = _PREFIXED_LETTER_RE.search(s)
        if m_let and m_let.group(1) in _LETTER_RANK:
            return _LETTER_RANK[m_let.group(1)]
        for pat in _WAIST_PATTERNS:
            m = pat.search(s)
            if m:
                w = int(m.group(1))
                if 24 <= w <= 54:
                    return _waist_rank(w)
        return None
    m = _PREFIXED_LETTER_RE.search(s)
    if m:
        tok = m.group(1)
        if tok in _LETTER_RANK:
            return _LETTER_RANK[tok]
    return None


def score_wearer_fit(pieces: dict[str, dict[str, Any]]) -> dict[str, Any]:
    adj = 0.0
    notes: list[str] = []
    for slot in ("top", "outerwear"):
        it = pieces.get(slot)
        if not it:
            continue
        r = int(it["size_rank"]) if it.get("size_rank") is not None else parse_size_rank(it.get("size", ""), slot)
        if r is None:
            continue
        if r in WEARER_TARGET_TOP_RANKS:
            continue
        if r == 3:
            adj -= 0.04
            notes.append(f"{slot} size {it.get('size')} runs smaller than L/XL target")
        elif r == 6:
            adj -= 0.01 if slot == "outerwear" else 0.03
        elif r <= 2:
            adj -= 0.14
            notes.append(f"{slot} size {it.get('size')} is too small for L/XL wearer")
        else:
            adj -= 0.06
            notes.append(f"{slot} size {it.get('size')} is oversized beyond target")
    b = pieces.get("bottom")
    if b:
        rb = int(b["size_rank"]) if b.get("size_rank") is not None else parse_size_rank(b.get("size", ""), "bottom")
        if rb is not None and rb not in WEARER_TARGET_BOTTOM_RANKS:
            if rb in (3, 5):
                adj -= 0.04
                notes.append(f"bottom size {b.get('size')} is slightly off 34in waist")
            elif rb <= 2:
                adj -= 0.14
                notes.append(f"bottom size {b.get('size')} is too small for 34in waist")
            else:
                adj -= 0.08
                notes.append(f"bottom size {b.get('size')} is far above 34in waist")
    return {"wearer_size_score": round(adj, 4), "wearer_size_notes": notes}


def assess_wearability(pieces: dict[str, dict[str, Any]]) -> dict[str, Any]:
    o, t, b = pieces.get("outerwear"), pieces.get("top"), pieces.get("bottom")
    reasons: list[str] = []
    layer_violation = False
    if o and t:
        tt = layer_tier(t, "top")
        ot = layer_tier(o, "outerwear")
        if LAYER_WEIGHT[tt] > LAYER_WEIGHT[ot]:
            layer_violation = True
            reasons.append(f"top is a heavier {tt} layer than the {ot} outerwear")
        elif tt == "outer":
            layer_violation = True
            reasons.append("an outer-tier top (heavy zip / thermal-lined hoodie) is stacked under outerwear")

    def rank(it: dict[str, Any] | None, slot: str) -> int | None:
        if not it:
            return None
        if it.get("size_rank") is not None:
            return int(it["size_rank"])
        return parse_size_rank(it.get("size", ""), slot)

    ro, rt, rb = rank(o, "outerwear"), rank(t, "top"), rank(b, "bottom")
    top_gt_outer = rt is not None and ro is not None and rt > ro
    gaps = [abs(r - rb) for r in (rt, ro) if r is not None and rb is not None]
    gap = max(gaps) if gaps else None
    gap_flag = gap is not None and gap > 2
    if top_gt_outer:
        reasons.append(f"top size ({t.get('size')}) is larger than outerwear size ({o.get('size')})")
    if gap_flag:
        reasons.append(f"upper and lower sizes are {gap} steps apart")
    size_mismatch = bool(top_gt_outer or gap_flag)
    return {
        "valid_wearable": not layer_violation and not size_mismatch,
        "layer_order_violation": layer_violation,
        "size_mismatch": size_mismatch,
        "top_larger_than_outerwear": bool(top_gt_outer),
        "upper_lower_gap": gap,
        "reasons": reasons,
    }


def layer_order(pieces: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for slot in ("top", "outerwear"):
        it = pieces.get(slot)
        if not it:
            continue
        tier = layer_tier(it, slot)
        out.append(
            {
                "slot": slot,
                "tier": tier,
                "label": LAYER_LABEL[tier],
                "listing_key": it.get("listing_key"),
                "size": it.get("size") or "",
                "size_rank": parse_size_rank(it.get("size", ""), slot),
            }
        )
    out.sort(key=lambda x: (LAYER_WEIGHT[x["tier"]], 0 if x["slot"] == "top" else 1))
    return out



_STATEMENT_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = tuple(
    (label, re.compile(pat, re.I))
    for label, pat in (
        ("boro", r"\bboro\b"),
        ("patchwork", r"patch ?work"),
        ("crochet", r"crochet"),
        ("embroidered", r"embroider"),
        ("sashiko", r"sashiko"),
        ("bandana", r"bandana"),
        ("camo", r"\bcamo|camouflage"),
        ("houndstooth", r"houndstooth|hound tooth"),
        ("madras", r"\bmadras\b"),
        ("plaid/check", r"\bplaid|\bcheck(ed|s)?\b|gingham|tartan"),
        ("striped", r"\bstripe[sd]?\b"),
        ("patterned/print", r"pattern|printed|\bprint\b|graphic|aztec|southwest|floral|paisley|leopard|animal"),
        ("jacquard", r"jacquard"),
        ("tie-dye", r"tie[- ]?dye"),
        ("statement hardware", r"\bgoggle|\blens\b|armou?red|\bmesh\b|motorcycle|moto jacket"),
        ("colorblock", r"colou?r[- ]?block"),
        ("multi-color", r"multi[- ]?(colou?r|colored|coloured)|\brainbow\b"),
        ("sarouel/drop-crotch", r"sarouel|drop[- ]?crotch|\bharem\b"),
        ("craft detail", r"\bkountry\b|hand[- ]?(dyed|knit|stitched)|reworked"),
    )
)
_BRIGHT_COLOR_RE = re.compile(
    r"\b(red|orange|yellow|pink|purple|violet|lilac|neon|bright|fuchsia|magenta|lime|turquoise|teal)\b", re.I
)
_CRAFT_BRANDS = {"kapital", "story mfg."}
_NEUTRAL_COLOR_WORDS = {
    "black", "navy", "olive", "charcoal", "grey", "gray", "brown", "tan", "cream", "khaki", "beige",
    "white", "ecru", "ivory", "natural", "stone", "sand", "camel", "chocolate", "tobacco", "moss",
    "forest", "sage", "indigo", "dark", "washed", "faded", "green", "blue",
}
_MEMO_MAX = 4096


def _memo_set(memo: dict, key: Any, val: Any) -> None:
    if len(memo) >= _MEMO_MAX:
        memo.clear()
    memo[key] = val


_ROLE_MEMO: dict[tuple[str, str, str, str, str], tuple[str, tuple[str, ...]]] = {}


def classify_visual_role(item: dict[str, Any]) -> dict[str, Any]:
    key = (
        item.get("title", "") or "",
        item.get("brand", "") or item.get("brand_raw", "") or "",
        item.get("listing_key", "") or "",
        item.get("source_query", "") or "",
        item.get("url", "") or "",
    )
    cached = _ROLE_MEMO.get(key)
    if cached is None:
        title = key[0].lower().replace("_", " ")
        slug = " ".join(str(item.get(k) or "") for k in ("listing_key", "url")).lower().replace("-", " ").replace("_", " ")
        text = f"{title} {slug}"
        brand = _norm_brand(key[1])
        signals: list[str] = []
        for label, pat in _STATEMENT_PATTERNS:
            if pat.search(text):
                signals.append(label)
        bright = _BRIGHT_COLOR_RE.search(title)
        if bright:
            signals.append(f"bright color ({bright.group(1).lower()})")
        craft_query = bool(re.search(r"boro|patchwork|sashiko", key[3], re.I))
        if craft_query and "boro" not in signals and "patchwork" not in signals:
            signals.append("boro/patchwork search")
        if brand in _CRAFT_BRANDS and signals:
            signals.append(f"{_DISPLAY_BRAND.get(brand, brand)} craft piece")
        role = "statement" if signals else "anchor"
        cached = (role, tuple(signals))
        _memo_set(_ROLE_MEMO, key, cached)
    return {"role": cached[0], "statement_signals": list(cached[1])}


def _item_role(item: dict[str, Any]) -> str:
    r = item.get("visual_role")
    if r in ("statement", "anchor"):
        return r
    return classify_visual_role(item)["role"]


BALANCE_LABELS = {0: "All-anchor tonal", 1: "1 hero + anchors"}


def statement_balance(pieces: dict[str, dict[str, Any]]) -> dict[str, Any]:
    stmt = [s for s in SLOTS if pieces.get(s) and _item_role(pieces[s]) == "statement"]
    n = len(stmt)
    return {
        "statement_count": n,
        "hero_slot": stmt[0] if n == 1 else None,
        "statement_slots": stmt,
        "statement_clash": n >= 2,
        "balance_label": BALANCE_LABELS.get(n, f"⚠ {n} statement pieces clash"),
    }



_COLORS: dict[str, tuple[str, ...]] = {
    "black": ("black",),
    "grey": ("grey", "gray", "charcoal", "silver"),
    "white": ("white",),
    "cream": ("cream", "ecru", "ivory", "off-white", "natural", "bone"),
    "navy": ("navy",),
    "blue": ("blue", "indigo"),
    "green": ("green", "olive", "sage", "moss", "forest"),
    "khaki": ("khaki",),
    "tan": ("tan", "beige", "sand", "camel", "stone"),
    "brown": ("brown", "chocolate", "tobacco", "rust"),
    "red": ("red", "burgundy", "maroon", "redwood", "rose"),
    "purple": ("purple",),
    "yellow": ("yellow", "orange", "mustard", "gold"),
    "multi": ("multi colour", "multicolor", "multi-colour", "patchwork", "colorblock", "colourblock"),
}
NEUTRALS = {"black", "grey", "white", "cream", "navy", "khaki", "tan", "brown", "green"}
EARTH = {"green", "khaki", "tan", "brown", "cream"}


def extract_colors(text: str) -> list[str]:
    cached = _COLOR_MEMO.get(text or "")
    if cached is not None:
        return list(cached)
    result = _extract_colors_uncached(text)
    _memo_set(_COLOR_MEMO, text or "", tuple(result))
    return result


_COLOR_MEMO: dict[str, tuple[str, ...]] = {}
_TAG_MEMO: dict[tuple[str, str, str], frozenset[str]] = {}


def _extract_colors_uncached(text: str) -> list[str]:
    t = (text or "").lower()
    found: list[str] = []
    for name, words in _COLORS.items():
        if any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words):
            found.append(name)
    return found


def _norm_brand(brand: str) -> str:
    b = re.sub(r"[^a-z0-9]+", " ", (brand or "").lower()).strip()
    aliases = {
        "cp company": "c.p. company",
        "c p company": "c.p. company",
        "story mfg": "story mfg.",
        "kapital k": "kapital",
    }
    b = aliases.get(b, b)
    if b in {"", "other", "unknown", "unbranded", "vintage", "us", "none"}:
        return ""
    if len(b.split()) > 3 or re.search(r"\b(jeans|jacket|pants|shirt|vintage y2k)\b", b):
        return ""
    return b


FAMILY_PREFERENCE = ("japanese", "military", "tech", "heritage", "workwear", "street", "casual")


_DISPLAY_BRAND = {"kapital": "Kapital", "story mfg.": "Story mfg.", "c.p. company": "C.P. Company"}


def display_brand(brand: str) -> str:
    raw = (brand or "").strip()
    nb = _norm_brand(raw)
    if nb in _DISPLAY_BRAND:
        return _DISPLAY_BRAND[nb]
    return raw


def aesthetic_tags(item: dict[str, Any]) -> set[str]:
    memo_key = (item.get("title", "") or "", item.get("brand", "") or "", item.get("source_query", "") or "")
    cached = _TAG_MEMO.get(memo_key)
    if cached is not None:
        return set(cached)
    text = f"{memo_key[0]} {memo_key[1]} {memo_key[2]}".lower()
    brand = _norm_brand(memo_key[1])
    tags: set[str] = set()
    if brand in {"carhartt", "dickies", "wrangler", "flint and tinder", "todd snyder", "wallace barnes", "l l bean"} or re.search(
        r"carhartt|detroit|chore|work ?wear|duck|canvas|work pants|utility", text
    ):
        tags.add("workwear")
    if brand == "barbour" or re.search(r"barbour|waxed|quilted|country", text):
        tags.add("heritage")
    if brand in {"kapital", "engineered garments", "story mfg."} or re.search(
        r"kapital|engineered garments|story mfg|boro|japan|sashiko|crochet|patchwork", text
    ):
        tags.add("japanese")
    if re.search(r"military|army|usaf|m-?65|m-?43|field jacket|feild jacket|liner|alpha industries|vietnam", text):
        tags.add("military")
    if brand in {"c.p. company", "the north face"} or re.search(
        r"techwear|gorpcore|cp company|c\.p\. company|windbreaker", text
    ):
        tags.add("tech")
    if re.search(r"y2k|y2_k|baggy|skater|grunge|wide leg|streetwear", text):
        tags.add("street")
    if not tags:
        tags.add("casual")
    _memo_set(_TAG_MEMO, memo_key, frozenset(tags))
    return tags


def primary_family(item: dict[str, Any]) -> str:
    tags = aesthetic_tags(item)
    for f in FAMILY_PREFERENCE:
        if f in tags:
            return f
    return "casual"


FAMILY_LABELS = {
    "workwear": "Rugged Workwear",
    "heritage": "Heritage Country",
    "japanese": "Japanese Artisan",
    "military": "Military Surplus",
    "tech": "Tech-Utilitarian",
    "street": "Y2K Street",
    "casual": "Easy Everyday",
}

FAMILY_AFFINITY: dict[frozenset[str], float] = {
    frozenset({"workwear", "heritage"}): 0.8,
    frozenset({"workwear", "military"}): 0.75,
    frozenset({"military", "heritage"}): 0.6,
    frozenset({"japanese", "workwear"}): 0.55,
    frozenset({"japanese", "military"}): 0.5,
    frozenset({"tech", "military"}): 0.6,
    frozenset({"tech", "street"}): 0.5,
    frozenset({"street", "workwear"}): 0.5,
    frozenset({"street", "japanese"}): 0.45,
    frozenset({"heritage", "japanese"}): 0.35,
}


def _family_affinity(a: set[str], b: set[str]) -> float:
    best = 0.0
    for x in a:
        for y in b:
            if x == y:
                best = max(best, 1.0)
            else:
                best = max(best, FAMILY_AFFINITY.get(frozenset({x, y}), 0.15))
    return best


def _palette_score(items: list[dict[str, Any]]) -> tuple[float, str]:
    cols = [set(extract_colors(i.get("title", ""))) for i in items]
    known = [c for c in cols if c]
    if len(known) < 2:
        return 0.5, "the palette reads neutral from the listing text"
    shared = set.intersection(*known) - {"multi"}
    allc = set.union(*known)
    if shared:
        return 1.0, "shared " + "/".join(sorted(shared)) + " tones tie the pieces together"
    if allc <= NEUTRALS | {"blue"}:
        return 0.85, "an all-neutral palette keeps the layers calm"
    if len(allc & EARTH) >= 2 and "multi" not in allc:
        return 0.8, "earthy tones run across the layers"
    loud = allc - NEUTRALS - {"blue"}
    if len(loud) >= 2:
        return 0.25, "several loud colours compete"
    return 0.55, "mixed but workable colours"


def _price_balance(items: list[dict[str, Any]]) -> float:
    prices = [float(i["price"]) for i in items if i.get("price")]
    if len(prices) < 2:
        return 0.5
    ratio = max(prices) / max(min(prices), 1.0)
    if ratio <= 4:
        return 1.0
    if ratio <= 8:
        return 0.75
    if ratio <= 15:
        return 0.45
    return 0.2


def _brand_variety(items: list[dict[str, Any]]) -> float:
    named = [b for b in (_norm_brand(i.get("brand", "")) for i in items) if b]
    if len(named) < 2:
        return 0.7
    return 1.0 if len(set(named)) == len(named) else 0.6


def _taste_score(items: list[dict[str, Any]]) -> float:
    vals = [
        float(i["jev"]["taste_prob"])
        for i in items
        if i.get("jev") and i["jev"].get("taste_prob") is not None
    ]
    return sum(vals) / len(vals) if vals else 0.5


def _bottom_is_relaxed(item: dict[str, Any]) -> bool:
    return bool(re.search(r"baggy|wide|loose|relaxed|cargo|sarouel|skater|utility", item.get("title", ""), re.I))



PROPORTION_BONUS_TWO_PIECE = 0.10
PROPORTION_BONUS_THREE_PIECE = 0.08
PROPORTION_BONUS_RULE_OF_THIRDS = 0.05
PROPORTION_PENALTY_BAGGY_ON_BAGGY = -0.12
PROPORTION_PENALTY_BULKY_OUTER = -0.06
PROPORTION_PENALTY_BULKY_OUTER_LITTLE_TOP = -0.04

TAG_BIG_PANTS_LITTLE_SHIRT = "Big pants, little shirt"
TAG_RULE_OF_THIRDS = "Rule of Thirds"
TAG_BAGGY_ON_BAGGY = "\u26a0 Baggy top + wide trousers"

_SIL_MEMO: dict[tuple[str, str, str, str], str] = {}

_TOP_LITTLE_RE = re.compile(
    r"\b(fitted|slim|slim fit|baby tee|tight|muscle fit|muscle|rib|ribbed|cropped|crop|boxy cropped|"
    r"tank|polo|compression|athletic fit|custom fit|tailored)\b"
)
_TOP_OVERSIZED_RE = re.compile(
    r"\b(oversized|oversize|over sized|baggy|boxy|huge|sloppy|relaxed|loose fit|drop shoulder|dropped shoulder)\b"
)
_TOP_TEE_RE = re.compile(r"\b(t ?shirts?|tees?|henley|longsleeve|long sleeve)\b")
_TOP_BULKY_KNIT_RE = re.compile(r"\b(hoodie|sweatshirt|crewneck|sweater|jumper|pullover|pull over|knit|cardigan|fleece)\b")
_XXL_RE = re.compile(r"\b(xxl|2xl|xxxl|3xl)\b")

_BOTTOM_WIDE_RE = re.compile(
    r"\b(wide|wide leg|baggy|loose|pleated|trousers?|slacks|carpenter|double knee|parachute|fatigue|relaxed|"
    r"barrel|balloon|jnco|sarouel|drop crotch|skate|skater|stacy adams|cargos?|utility|easy fit)\b"
)
_BOTTOM_SLIM_RE = re.compile(r"\b(slim|skinny|tapered|super skinny)\b")
_BOTTOM_STRAIGHT_RE = re.compile(r"\bstraight\b")

_OUTER_CROPPED_RE = re.compile(
    r"\b(cropped|crop|bomber|harrington|work jacket|detroit|active jacket|trucker|jean jacket|denim jacket|"
    r"leather jacket|zip jacket|zip up|varsity|blouson|track jacket|chore|flight|ma 1|gilet|vest)\b"
)
_OUTER_LONG_RE = re.compile(
    r"\b(trench|overcoat|long coat|longline|long line|parka|puffer|down jacket|oversized coat|duster|"
    r"fishtail|knee length|car coat|topcoat)\b"
)
_OUTER_BULKY_RE = re.compile(r"\b(oversized|baggy|xxl|3xl|xxxl|padded|heavyweight)\b")


def _silhouette_text(item: dict[str, Any]) -> str:
    raw = " ".join(
        str(item.get(k) or "") for k in ("title", "listing_key", "url", "garment_type")
    ).lower().replace("-", " ").replace("_", " ")
    return _POLO_BRAND_RE.sub(" ", raw)


def classify_silhouette(card: dict[str, Any], slot: str | None = None) -> str:
    slot = slot or card.get("slot") or composer_slot(card)
    key = (slot, card.get("title", "") or "", card.get("listing_key", "") or "", card.get("size", "") or "")
    cached = _SIL_MEMO.get(key)
    if cached is not None:
        return cached
    text = _silhouette_text(card)
    size = (card.get("size") or "").lower()
    if slot == "bottom":
        if _BOTTOM_SLIM_RE.search(text):
            result = "slim_or_straight"
        elif _BOTTOM_WIDE_RE.search(text):
            result = "wide_or_baggy"
        elif _BOTTOM_STRAIGHT_RE.search(text):
            result = "slim_or_straight"
        else:
            result = "regular"
    elif slot == "outerwear":
        if _OUTER_LONG_RE.search(text):
            result = "long_or_bulky"
        elif _OUTER_CROPPED_RE.search(text):
            result = "cropped_or_boxy"
        elif _OUTER_BULKY_RE.search(text) or _XXL_RE.search(size):
            result = "long_or_bulky"
        else:
            result = "regular"
    else:
        little = bool(_TOP_LITTLE_RE.search(text))
        over = bool(_TOP_OVERSIZED_RE.search(text))
        if "boxy cropped" in text or "cropped" in text or "crop" in text.split():
            result = "fitted_or_cropped"
        elif over:
            result = "oversized_baggy"
        elif little:
            result = "fitted_or_cropped"
        elif _TOP_BULKY_KNIT_RE.search(text):
            result = "oversized_baggy" if _XXL_RE.search(size) else "regular"
        elif _TOP_TEE_RE.search(text) or re.search(r"\b(button down|oxford|shirt)\b", text):
            top_rank = parse_size_rank(size, "top")
            if top_rank is not None and top_rank >= 5:
                result = "regular"
            else:
                result = "fitted_or_cropped"
        else:
            result = "regular"
    _memo_set(_SIL_MEMO, key, result)
    return result


def score_proportion_contrast(
    top: dict[str, Any] | None,
    bottom: dict[str, Any] | None,
    outerwear: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tv = classify_silhouette(top, "top") if top else "regular"
    bv = classify_silhouette(bottom, "bottom") if bottom else "regular"
    ov = classify_silhouette(outerwear, "outerwear") if outerwear else None
    two_piece = outerwear is None
    adj = 0.0
    tag = ""
    note = ""
    if top and bottom and bv == "wide_or_baggy":
        if tv == "fitted_or_cropped":
            if two_piece:
                adj += PROPORTION_BONUS_TWO_PIECE
                tag = TAG_BIG_PANTS_LITTLE_SHIRT
                note = "clean fitted / standard top over wide trousers in a 2-piece fit (1:2 proportion)"
            else:
                if ov == "long_or_bulky":
                    adj += PROPORTION_PENALTY_BULKY_OUTER
                    tag = ""
                    note = "long / bulky outerwear weighs down a clean fitted-top + wide-trouser pair"
                else:
                    adj += PROPORTION_BONUS_THREE_PIECE
                    tag = TAG_BIG_PANTS_LITTLE_SHIRT
                    note = "fitted / standard top over wide trousers"
                    if ov == "cropped_or_boxy":
                        adj += PROPORTION_BONUS_RULE_OF_THIRDS
                        tag = TAG_RULE_OF_THIRDS
                        note = "cropped / boxy outerwear over a fitted top and wide trousers keeps the 1/3 : 2/3 ratio"
        elif tv == "oversized_baggy":
            if ov == "cropped_or_boxy":
                note = "roomy top, but cropped outerwear adds structure"
            else:
                adj += PROPORTION_PENALTY_BAGGY_ON_BAGGY
                tag = TAG_BAGGY_ON_BAGGY
                note = "baggy top with wide trousers can look like sizes that are too big"
        elif not two_piece and ov == "cropped_or_boxy":
            adj += PROPORTION_BONUS_RULE_OF_THIRDS
            tag = TAG_RULE_OF_THIRDS
            note = "cropped / boxy outerwear over wide trousers keeps the 1/3 : 2/3 ratio"
    elif top and bottom and not two_piece and ov == "long_or_bulky" and tv == "fitted_or_cropped":
        adj += PROPORTION_PENALTY_BULKY_OUTER_LITTLE_TOP
    return {
        "proportion_score": round(adj, 4),
        "proportion_tag": tag,
        "proportion_note": note,
        "top_volume": tv,
        "bottom_volume": bv,
        "outerwear_proportion": ov,
    }


def _dominant_family(tags: dict[str, set[str]]) -> str:
    counts: dict[str, float] = {}
    for s, ts in tags.items():
        for t in ts:
            counts[t] = counts.get(t, 0.0) + (1.0 if s in CORE_SLOTS else 0.3)
    if not counts:
        return "casual"
    return sorted(counts.items(), key=lambda kv: (-kv[1], FAMILY_PREFERENCE.index(kv[0]) if kv[0] in FAMILY_PREFERENCE else 9))[0][0]



REGISTER_PENALTY_OFFICE_DRIFT = -0.17
REGISTER_BONUS_HIGH_LOW = 0.05
REGISTER_BONUS_CASUAL_TEE_DRESSY_BOTTOM = 0.07
REGISTER_PENALTY_MALL_PREPPY = -0.08

TAG_OFFICE_DRIFT = "⚠ Drifts dressy / office"
TAG_HIGH_LOW = "High-low casual"
TAG_MALL_PREPPY = "⚠ Mall-preppy"

_COLLARED_TOP_RE = re.compile(
    r"\b(button down|button up|dress shirt|oxford|polo|poplin|broadcloth|collared|spread collar|"
    r"point collar|chambray shirt|flannel shirt)\b"
)
_DRESSY_BOTTOM_RE = re.compile(
    r"\b(pleated|slacks|dress pants|dress trousers|trouser|trousers|stacy adams|canali|claiborne|"
    r"dockers|wool trousers|cuffed)\b"
)
_CASUAL_BOTTOM_RE = re.compile(
    r"\b(jeans?|denim|cargo|cargos|carpenter|double knee|painter|skater|skate|baggy|work pants|"
    r"fatigues?|parachute|corduroy|sweatpants|joggers?)\b"
)
_CASUAL_TEE_RE = re.compile(
    r"\b(t ?shirts?|tees?|henley|tank|longsleeve tee|graphic|knit|sweater|jumper|crewneck|pullover|"
    r"thermal|sweatshirt|hoodie)\b"
)
_WORKWEAR_VINTAGE_OUTER_RE = re.compile(
    r"\b(carhartt|detroit|chore|work jacket|workwear|duck|canvas|trucker|denim jacket|jean jacket|"
    r"bomber|harrington|vintage|vtg|faded|thrashed|repaired|military|liner|flight|barn|field jacket|"
    r"kaptal|kapital|engineered garments|story mfg)\b"
)
_MALL_PREPPY_BRANDS = {
    "tommy hilfiger", "dockers", "polo ralph lauren", "ralph lauren", "izod", "gap", "j crew",
    "jcrew", "banana republic", "chaps", "arrow", "nautica", "van heusen", "croft barrow",
    "roundtree yorke", "lands end", "old navy", "american eagle",
}
_CHARACTER_RE = re.compile(
    r"\b(workwear|work wear|carhartt|detroit|chore|duck|canvas|double knee|carpenter|vintage|vtg|"
    r"archive|kapital|story mfg|engineered garments|3sixteen|boro|sashiko|patchwork|crochet|"
    r"embroidered|reworked|repaired|selvedge|military|surplus|liner|thrashed|faded|distressed|"
    r"japanese|made in japan|artisan|hand)\b"
)
_CHARACTER_BRANDS = {
    "carhartt", "kapital", "story mfg.", "engineered garments", "3sixteen", "barbour", "dickies",
    "wrangler", "alpha industries", "c.p. company", "schott", "lee",
}


def _register_text(item: dict[str, Any]) -> str:
    return " ".join(
        str(item.get(k) or "") for k in ("title", "brand", "listing_key", "url", "garment_type")
    ).lower().replace("-", " ").replace("_", " ")


_POLO_BRAND_RE = re.compile(r"\bpolo\s+(?:(?:by\s+)?ralph\s+lauren|sport)\b", re.I)


def _top_garment_text(item: dict[str, Any]) -> str:
    raw = " ".join(
        str(item.get(k) or "") for k in ("title", "listing_key", "url", "garment_type")
    ).lower().replace("-", " ").replace("_", " ")
    return _POLO_BRAND_RE.sub(" ", raw)


def is_collared_top(item: dict[str, Any] | None) -> bool:
    if not item:
        return False
    text = _top_garment_text(item)
    if re.search(r"\b(t ?shirts?|tees?|henley|sweatshirt|hoodie)\b", text) and not re.search(r"\bpolo\b", text):
        return False
    return bool(_COLLARED_TOP_RE.search(text))


def is_dressy_bottom(item: dict[str, Any] | None) -> bool:
    if not item:
        return False
    text = _register_text(item)
    if _CASUAL_BOTTOM_RE.search(text) and not re.search(r"\b(pleated|slacks|dress)\b", text):
        return False
    return bool(_DRESSY_BOTTOM_RE.search(text))


def is_casual_top(item: dict[str, Any] | None) -> bool:
    if not item or is_collared_top(item):
        return False
    return bool(_CASUAL_TEE_RE.search(_register_text(item)))


def is_grounding_outerwear(item: dict[str, Any] | None) -> bool:
    if not item:
        return False
    return bool(_WORKWEAR_VINTAGE_OUTER_RE.search(_register_text(item))) or (
        classify_silhouette(item, "outerwear") == "cropped_or_boxy"
    )


def _is_mall_preppy(item: dict[str, Any]) -> bool:
    b = _norm_brand(item.get("brand", "") or item.get("brand_raw", ""))
    if b in _MALL_PREPPY_BRANDS:
        return True
    return bool(re.search(r"\b(tommy hilfiger|dockers|izod|j crew|banana republic|chaps|nautica)\b", _register_text(item)))


def has_character(item: dict[str, Any]) -> bool:
    brand = _norm_brand(item.get("brand", "") or "")
    if brand in _CHARACTER_BRANDS:
        return True
    text = (str(item.get('title', '') or '') + ' ' + str(item.get('brand', '') or '')).lower().replace('-', ' ').replace('_', ' ')
    if brand in _MALL_PREPPY_BRANDS:
        return bool(re.search(r"\b(workwear|carpenter|double knee|boro|sashiko|patchwork|crochet|reworked)\b", text))
    if _CHARACTER_RE.search(text):
        return True
    return classify_visual_role(item)["role"] == "statement" and bool(
        set(classify_visual_role(item)["statement_signals"]) & {"boro", "patchwork", "crochet", "sashiko", "craft detail", "boro/patchwork search"}
    )


def score_casual_register(pieces: dict[str, dict[str, Any]]) -> dict[str, Any]:
    top, bottom, outer = pieces.get("top"), pieces.get("bottom"), pieces.get("outerwear")
    two_piece = outer is None
    adj = 0.0
    tags: list[str] = []
    notes: list[str] = []
    office = False
    high_low = False
    mall = False
    wide = bool(bottom) and classify_silhouette(bottom, "bottom") == "wide_or_baggy"
    dressy_bottom = is_dressy_bottom(bottom)
    if top and bottom and is_collared_top(top) and dressy_bottom:
        if two_piece or not is_grounding_outerwear(outer):
            office = True
            adj += REGISTER_PENALTY_OFFICE_DRIFT
            tags.append(TAG_OFFICE_DRIFT)
            notes.append("a collared button-down with pleated / dress trousers drifts dressy and office-like")
    if top and bottom and (wide or dressy_bottom):
        if two_piece and is_casual_top(top):
            high_low = True
        elif not two_piece and (dressy_bottom or wide) and is_grounding_outerwear(outer) and not is_collared_top(top):
            high_low = True
    if high_low:
        adj += REGISTER_BONUS_HIGH_LOW
        tags.append(TAG_HIGH_LOW)
        notes.append("casual pieces keep the tailored / wide trousers grounded and relaxed")
    core = [pieces[s] for s in CORE_SLOTS if pieces.get(s)]
    if core and statement_balance(pieces)["statement_count"] == 0:
        preppy = [p for p in core if _is_mall_preppy(p)]
        if len(preppy) >= 1 and len(preppy) >= (len(core) + 1) // 2 and not any(has_character(p) for p in core):
            mall = True
            adj += REGISTER_PENALTY_MALL_PREPPY
            tags.append(TAG_MALL_PREPPY)
            notes.append("plain mall-preppy basics with no workwear, archive, craft or vintage character")
    if two_piece and high_low and dressy_bottom and is_casual_top(top) and not mall:
        adj += REGISTER_BONUS_CASUAL_TEE_DRESSY_BOTTOM
    return {
        "register_score": round(adj, 4),
        "register_tags": tags,
        "register_note": "; ".join(notes),
        "office_drift": office,
        "high_low_casual": high_low,
        "mall_preppy": mall,
    }




SANDWICH_PENALTY = -0.10
SANDWICH_PENALTY_MIDDLE = -0.15
TAG_SANDWICH = "\u26a0 Sandwich fit"

_TONE_WORDS = {
    "tan": "tan", "beige": "tan", "sand": "tan", "camel": "tan", "stone": "tan", "khaki": "tan",
    "brown": "tan", "chocolate": "tan", "tobacco": "tan", "caramel": "tan", "taupe": "tan",
    "cream": "tan", "ecru": "tan", "ivory": "tan", "natural": "tan", "bone": "tan", "oatmeal": "tan",
    "black": "black",
    "navy": "navy",
    "grey": "grey", "gray": "grey", "charcoal": "grey", "silver": "grey",
    "white": "white",
    "olive": "olive", "green": "olive", "sage": "olive", "moss": "olive", "forest": "olive",
    "blue": "blue", "indigo": "blue",
    "burgundy": "red", "maroon": "red", "red": "red",
    "purple": "purple", "plum": "purple",
    "yellow": "yellow", "mustard": "yellow", "orange": "yellow",
    "pink": "pink",
}
_TONE_LABEL = {"tan": "tan / brown / khaki", "black": "black", "navy": "navy", "grey": "grey",
               "white": "white", "olive": "olive / green", "blue": "blue", "red": "burgundy",
               "purple": "purple", "yellow": "yellow", "pink": "pink"}
_TONE_RE = re.compile(r"\b(" + "|".join(sorted(_TONE_WORDS, key=len, reverse=True)) + r")\b")


def piece_tones(item):
    if not item:
        return set()
    parts = [str(item.get(k) or "") for k in ("title", "listing_key", "url", "color", "colour")]
    cols = item.get("colors") or item.get("colours") or []
    if isinstance(cols, (list, tuple, set)):
        parts.extend(str(c) for c in cols)
    else:
        parts.append(str(cols))
    text = " ".join(parts).lower().replace("-", " ").replace("_", " ").replace("/", " ")
    return {_TONE_WORDS[w] for w in _TONE_RE.findall(text)}


def _tones_close(a, b):
    if a == b:
        return True
    return {a, b} == {"navy", "blue"}


def score_sandwich(pieces):
    outer, top, bottom = pieces.get("outerwear"), pieces.get("top"), pieces.get("bottom")
    res = {"sandwich_score": 0.0, "sandwich_fit": False, "sandwich_tones": []}
    if not outer or not bottom:
        return res
    ot, bt = piece_tones(outer), piece_tones(bottom)
    shared = sorted({a for a in ot for b in bt if _tones_close(a, b)})
    if not shared:
        return res
    middle = False
    if top:
        tt = piece_tones(top)
        middle = any(_tones_close(t, s) for t in tt for s in shared)
    res["sandwich_fit"] = True
    res["sandwich_middle"] = middle
    res["sandwich_tones"] = shared
    res["sandwich_score"] = SANDWICH_PENALTY_MIDDLE if middle else SANDWICH_PENALTY
    label = " / ".join(_TONE_LABEL.get(s, s) for s in shared)
    res["sandwich_note"] = (
        "jacket and trousers are both " + label + (" and the top sits in the same tone" if middle else "")
        + ", so the fit reads as a sandwich"
    )
    return res


def score_outfit(pieces: dict[str, dict[str, Any]]) -> dict[str, Any]:
    items = [pieces[s] for s in SLOTS if pieces.get(s)]
    tags = {s: aesthetic_tags(pieces[s]) for s in SLOTS if pieces.get(s)}
    pair_scores = [
        _family_affinity(tags[a], tags[b])
        for a, b in itertools.combinations(CORE_SLOTS, 2)
        if a in tags and b in tags
    ]
    cohesion = sum(pair_scores) / len(pair_scores) if pair_scores else 0.5
    palette, palette_note = _palette_score(items)
    price = _price_balance(items)
    variety = _brand_variety(items)
    taste = _taste_score(items)
    relaxed = 1.0 if pieces.get("bottom") and _bottom_is_relaxed(pieces["bottom"]) else 0.5
    total = 0.40 * cohesion + 0.20 * palette + 0.12 * price + 0.08 * variety + 0.12 * taste + 0.08 * relaxed
    reg = score_casual_register(pieces)
    prop = score_proportion_contrast(pieces.get("top"), pieces.get("bottom"), pieces.get("outerwear"))
    if reg["office_drift"] and prop["proportion_score"] > 0 and prop["proportion_tag"] == TAG_BIG_PANTS_LITTLE_SHIRT:
        prop = dict(prop)
        prop["proportion_score"] = 0.0
        prop["proportion_tag"] = ""
    base_score = total
    total = total + prop["proportion_score"]
    total = total + reg["register_score"]
    sw = score_sandwich(pieces)
    total = total + sw["sandwich_score"]
    if sw["sandwich_fit"]:
        reg = dict(reg)
        reg["register_tags"] = list(reg["register_tags"]) + [TAG_SANDWICH]
    wfit = score_wearer_fit(pieces)
    total = total + wfit["wearer_size_score"]
    return {
        "score": round(total, 4),
        "base_score": round(base_score, 4),
        "cohesion": round(cohesion, 3),
        "palette": round(palette, 3),
        "palette_note": palette_note,
        "price_balance": round(price, 3),
        "brand_variety": round(variety, 3),
        "dominant_family": _dominant_family(tags),
        "family_tags": {s: sorted(t) for s, t in tags.items()},
        **prop,
        **reg,
        **sw,
        **wfit,
        **statement_balance(pieces),
    }


def _short_name(item: dict[str, Any], slot: str) -> str:
    brand = display_brand(item.get("brand") or "")
    nb = _norm_brand(brand)
    title = (item.get("title") or "").strip()
    text = _register_text(item)
    if slot == "bottom":
        if re.search(r"\bjeans?\b|denim", text):
            kind = "jeans"
        elif re.search(r"\bcargo", text):
            kind = "cargo pants"
        elif re.search(r"sarouel", text):
            kind = "sarouel pants"
        elif re.search(r"pleated|slacks", text):
            kind = "pleated trousers"
        elif re.search(r"trousers?|pants", text):
            kind = "trousers"
        else:
            kind = "pants"
    elif slot == "outerwear":
        if re.search(r"detroit", text):
            kind = "Detroit jacket"
        elif re.search(r"bomber", text):
            kind = "bomber"
        elif re.search(r"hoodie", text):
            kind = "hoodie"
        elif re.search(r"chore", text):
            kind = "chore coat"
        elif re.search(r"coat", text):
            kind = "coat"
        else:
            kind = "jacket"
    else:
        if is_collared_top(item):
            kind = "polo" if re.search(r"\bpolo\b", _top_garment_text(item)) else "button-down shirt"
        elif re.search(r"\b(t ?shirts?|tees?)\b", text):
            kind = "tee"
        elif re.search(r"\b(sweater|jumper|crewneck|knit|pullover)\b", text):
            kind = "knit"
        elif re.search(r"hoodie|sweatshirt", text):
            kind = "sweatshirt"
        elif re.search(r"cpo|overshirt", text):
            kind = "overshirt"
        else:
            kind = "top"
    if nb and nb not in {"other", "vintage"} and brand.lower() not in kind.lower():
        return f"{brand} {kind}"
    return kind


def _explicit_fitted_top(item):
    if not item:
        return False
    text = _silhouette_text(item)
    return bool(re.search(r"\b(fitted|slim|slim fit|muscle fit|muscle|cropped|crop|baby tee|tight|compression|athletic fit|ribbed)\b", text))


def _tone_phrase(item):
    if not item:
        return ""
    parts = [str(item.get(k) or "") for k in ("title", "listing_key", "url", "color", "colour")]
    cols = item.get("colors") or []
    if isinstance(cols, (list, tuple, set)):
        parts.extend(str(c) for c in cols)
    text = " ".join(parts).lower().replace("-", " ").replace("_", " ").replace("/", " ")
    words = []
    for w in _TONE_RE.findall(text):
        w = {"gray": "grey"}.get(w, w)
        if w not in words:
            words.append(w)
    return "/".join(words[:2])


def build_outfit_justification(
    pieces: dict[str, dict[str, Any]],
    metrics: dict[str, Any] | None = None,
    wear: dict[str, Any] | None = None,
) -> str:
    m = metrics if metrics is not None else score_outfit(pieces)
    top, bottom, outer = pieces.get("top"), pieces.get("bottom"), pieces.get("outerwear")
    two_piece = outer is None
    tn = _short_name(top, "top") if top else "top"
    bn = _short_name(bottom, "bottom") if bottom else "bottom"
    on = _short_name(outer, "outerwear") if outer else ""
    tc, bc, oc = (_tone_phrase(x) if x else "" for x in (top, bottom, outer))
    if tc:
        tn = tc + " " + tn
    if bc:
        bn = bc + " " + bn
    if oc:
        on = oc + " " + on
    tv, bv, ov = m.get("top_volume"), m.get("bottom_volume"), m.get("outerwear_proportion")
    tag = m.get("proportion_tag") or ""
    fitted = _explicit_fitted_top(top)

    if bv == "wide_or_baggy" and tv == "fitted_or_cropped" and fitted:
        s1 = f"The closer-cut {tn} over the wide {bn} gives a clean big-pants, little-shirt proportion"
    elif bv == "wide_or_baggy" and tv == "fitted_or_cropped" and is_collared_top(top):
        s1 = f"The {tn} over the wide {bn} keeps the one-third / two-thirds proportion, though the collar reads dressier"
    elif bv == "wide_or_baggy" and tv == "fitted_or_cropped":
        s1 = f"The regular-cut {tn} over the wide {bn} still reads big-pants, little-shirt because the bottom carries the volume"
    elif bv == "wide_or_baggy" and tv == "oversized_baggy":
        s1 = f"The roomy {tn} with the wide {bn} stacks volume on volume"
    elif bv == "wide_or_baggy":
        s1 = f"The {tn} over the wide {bn} keeps an easy, relaxed line"
    else:
        s1 = f"The {tn} and {bn} sit in a straighter, more even proportion"
    if not two_piece:
        if ov == "cropped_or_boxy" and bv == "wide_or_baggy":
            s1 += f", and the boxy {on} on top holds the Rule-of-Thirds shape"
        elif ov == "long_or_bulky":
            s1 += f", though the long {on} adds weight up top"
        else:
            s1 += f", with the {on} layered over it"
    else:
        s1 += ", with no outerwear needed"
    s1 += "."

    bal = statement_balance(pieces)
    parts: list[str] = []
    if bal["statement_count"] == 1 and bal["hero_slot"]:
        hero = pieces[bal["hero_slot"]]
        hn = _short_name(hero, bal["hero_slot"])
        hn_core = hn.split()[-1] if hn else ""
        plural = hn_core in {"jeans", "trousers", "pants", "cargo pants", "socks"} or hn.endswith("jeans") or hn.endswith("trousers") or hn.endswith("pants")
        parts.append(f"The {hn} {'are' if plural else 'is'} the one statement piece, and the other pieces stay quiet anchors")
    elif bal["statement_count"] >= 2:
        parts.append(f"{bal['statement_count']} loud pieces compete, which breaks the one-hero rule")
    else:
        parts.append("Every piece is a quiet anchor, so the fit reads tonal rather than loud")
    cols = []
    for x in (outer, top, bottom):
        if x:
            cols.extend(w for w in _tone_phrase(x).split("/") if w)
    uniq = []
    for col in cols:
        if col not in uniq:
            uniq.append(col)
    if len(uniq) == 1:
        parts.append(f"the palette stays in {uniq[0]} tones")
    elif uniq:
        parts.append("the colours run " + ", ".join(uniq[:-1]) + " and " + uniq[-1])
    if m.get("office_drift"):
        parts.append("but the collared shirt with dress trousers drifts toward office wear")
    elif m.get("mall_preppy"):
        parts.append("though the pieces are plain mall-preppy basics")
    elif m.get("high_low_casual"):
        parts.append("and the casual pieces keep it in a relaxed register")
    else:
        chars = [s for s in CORE_SLOTS if pieces.get(s) and has_character(pieces[s])]
        if chars:
            parts.append("with workwear or vintage character keeping it casual")
    s2 = parts[0]
    if len(parts) > 1:
        s2 += "; " + "; ".join(parts[1:])
    s2 += "."

    btxt = _register_text(bottom) if bottom else ""
    if re.search(r"\b(jeans?|denim)\b", btxt):
        bkind = "jeans"
    elif re.search(r"cargo", btxt):
        bkind = "cargo pants"
    elif is_dressy_bottom(bottom):
        bkind = "pleated trousers"
    else:
        bkind = "trousers"
    tee_word = "tee" if (top and re.search(r"\b(t ?shirts?|tees?)\b", _register_text(top))) else "top"

    def _waist(item):
        m_ = re.search(r"\b(?:w)?(\d{2})\b", str((item or {}).get("size") or "").lower())
        return int(m_.group(1)) if m_ else None

    small_notes = []
    bw = _waist(bottom)
    if bottom and bw is not None and bw <= 31:
        small_notes.append(f"the {bn} are listed as {bottom.get('size')}, small for a 34 waist")
    for x, nm in ((outer, on), (top, tn)):
        if x and str(x.get("size") or "").strip().upper() in {"S", "XS", "SMALL"}:
            small_notes.append(f"the {nm} is listed as size {x.get('size')}")

    if m.get("sandwich_fit"):
        cav = "Caveat: " + (m.get("sandwich_note") or f"the {on} and the {bn} are too close in tone") + "."
    elif m.get("office_drift"):
        cav = f"Caveat: the collared {tn} with the {bn} reads more professional than casual, so it needs a relaxed shoe or an open collar to loosen up."
    elif m.get("mall_preppy"):
        cav = f"Caveat: the {tn} and {bn} are plain mall-preppy basics, without the craft, archive or workwear edge that makes a fit feel personal."
    elif tag.startswith("\u26a0"):
        cav = f"Caveat: the {tn} is roomy for the wide {bn}, so the silhouette can look like sizes that are too big."
    elif wear and not wear.get("valid_wearable", True) and wear.get("reasons"):
        cav = "Caveat: " + wear["reasons"][0] + "."
    elif small_notes:
        cav = "Caveat: " + "; ".join(small_notes) + ", so check the measurements before buying."
    elif not two_piece and ov == "long_or_bulky":
        cav = f"Caveat: the {on} is long or bulky, which can hide the waist and shorten the legs."
    elif bal["statement_count"] == 0 and two_piece:
        cav = (f"Caveat: with only the {tn} and the {bn}, the fit depends on the {tee_word} sitting close "
               f"through the chest and the {bkind} staying wide and long enough to stack.")
    elif bal["statement_count"] == 0:
        cav = (f"Caveat: the {on}, {tn} and {bn} are all quiet basics, so the worn-in texture of the "
               f"{on} and the drape of the {bkind} have to do the work.")
    elif two_piece:
        hero = pieces.get(bal.get("hero_slot") or "") or top
        hn = _short_name(hero, bal.get("hero_slot") or "top")
        cav = f"Caveat: without a jacket, the {hn} has to carry the whole look on its own next to the {bn}."
    elif m.get("high_low_casual") and is_dressy_bottom(bottom):
        cav = f"Caveat: the {bn} are {bkind}, so keep the {tn} and {on} relaxed and skip dress shoes, or the fit tips dressy."
    elif m.get("high_low_casual"):
        cav = f"Caveat: keep the {on} open so the {tn} shows, otherwise the layers can hide the {tee_word} and flatten the proportions over the {bkind}."
    else:
        cav = f"Caveat: the {on} sets the tone, so swapping it would change the whole outfit."
    return s1 + " " + s2 + " " + cav


def wildcard_contrast(pieces: dict[str, dict[str, Any]]) -> float:
    core = [s for s in CORE_SLOTS if pieces.get(s)]
    if len(core) < 2:
        return 0.0
    prim = [primary_family(pieces[s]) for s in core]
    distinct = len(set(prim))
    affs = [
        _family_affinity(aesthetic_tags(pieces[a]), aesthetic_tags(pieces[b]))
        for a, b in itertools.combinations(core, 2)
    ]
    brands = {_norm_brand(pieces[s].get("brand", "")) for s in core} - {""}
    return (distinct - 1) * 0.5 + (1.0 - min(affs)) * 0.6 + 0.05 * len(brands)




def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _public_item(card: dict[str, Any], slot: str) -> dict[str, Any]:
    _role = classify_visual_role(card)
    return {
        "listing_key": card["listing_key"],
        "slot": slot,
        "title": card.get("title") or "",
        "brand": display_brand(card.get("brand") or ""),
        "brand_raw": card.get("brand") or "",
        "size": card.get("size") or "",
        "size_rank": parse_size_rank(card.get("size") or "", slot),
        "layer_tier": layer_tier(card, slot),
        "condition": card.get("condition") or "",
        "price": card.get("price"),
        "price_display": card.get("price_display") or "",
        "source": card.get("source") or "",
        "url": card.get("url") or "",
        "image_endpoint": card.get("image_endpoint") or "",
        "has_local_image": bool(card.get("has_local_image")),
        "garment_type": card.get("garment_type") or "",
        "source_query": card.get("source_query") or "",
        "colors": extract_colors(card.get("title") or ""),
        "aesthetics": sorted(aesthetic_tags(card)),
        "jev_taste_prob": (card.get("jev") or {}).get("taste_prob"),
        "is_wildcard_card": bool(card.get("is_wildcard")),
        "visual_role": _role["role"],
        "statement_signals": _role["statement_signals"],
    }


def _with_role(item: dict[str, Any]) -> dict[str, Any]:
    if item.get("visual_role") in ("statement", "anchor"):
        return item
    out = dict(item)
    role = classify_visual_role(item)
    out["visual_role"] = role["role"]
    out["statement_signals"] = role["statement_signals"]
    return out


def _is_muted(card: dict[str, Any]) -> bool:
    return is_muted_card(card)


class OutfitComposer:
    def __init__(self, store: Any, db_path: Path | str | None = None) -> None:
        self.store = store
        self.db_path = (
            Path(db_path) if db_path else Path(__file__).resolve().parent / "swipe_deck_outfits.sqlite"
        ).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_table()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=30000")
        except Exception:
            conn.close()
            raise
        return conn

    def _ensure_table(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_outfits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL DEFAULT '',
                    vibe TEXT NOT NULL DEFAULT '',
                    rationale TEXT NOT NULL DEFAULT '',
                    is_wildcard INTEGER NOT NULL DEFAULT 0,
                    total_price REAL,
                    items_json TEXT NOT NULL,
                    score_json TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def list_saved(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM saved_outfits ORDER BY id DESC").fetchall()
        finally:
            conn.close()
        out = []
        for r in rows:
            try:
                items = json.loads(r["items_json"])
            except json.JSONDecodeError:
                items = {}
            score = None
            if r["score_json"]:
                try:
                    score = json.loads(r["score_json"])
                except json.JSONDecodeError:
                    score = None
            if isinstance(items, dict):
                items = {s: (_with_role(it) if isinstance(it, dict) else it) for s, it in items.items()}
            out.append(
                {
                    "id": int(r["id"]),
                    "title": r["title"],
                    "vibe": r["vibe"],
                    "rationale": r["rationale"],
                    "is_wildcard": bool(r["is_wildcard"]),
                    "total_price": r["total_price"],
                    "items": items,
                    "jev_score": score,
                    "created_at": r["created_at"],
                }
            )
        return out

    def _lookup_all(self) -> dict[str, dict[str, Any]]:
        slots = self.get_slots(include_muted=True)["slots"]
        return {it["listing_key"]: it for s in SLOTS for it in slots[s]}

    def save_outfit(self, payload: dict[str, Any]) -> dict[str, Any]:
        items = payload.get("items")
        if not isinstance(items, dict) or not items:
            raise ValueError("items must be an object keyed by slot")
        by_key = self._lookup_all()
        clean: dict[str, Any] = {}
        seen_keys: set[str] = set()
        for slot, val in items.items():
            if slot not in SLOTS or not val:
                continue
            raw_key = val.get("listing_key") if isinstance(val, dict) else val
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(f"listing_key for {slot} must be a non-empty string")
            key = raw_key.strip()
            if key in seen_keys:
                raise ValueError(f"duplicate listing_key across slots: {key}")
            item = by_key.get(key)
            if item is None:
                raise ValueError(f"unknown listing_key for {slot}: {key}")
            seen_keys.add(key)
            clean[slot] = item
        if not clean:
            raise ValueError("outfit has no valid items")
        total = round(sum(float(v.get("price") or 0) for v in clean.values()), 2)
        jev = payload.get("jev_score")
        jev_clean = jev if isinstance(jev, dict) and jev else None
        title_str = str(payload.get("title") or "Saved fit")[:200]
        vibe_str = str(payload.get("vibe") or "")[:120]
        rationale_str = str(payload.get("rationale") or "")[:1000]
        is_wild = bool(payload.get("is_wildcard"))
        created_at = _utc_now_iso()
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO saved_outfits (title, vibe, rationale, is_wildcard, total_price, items_json, score_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title_str,
                    vibe_str,
                    rationale_str,
                    1 if is_wild else 0,
                    total,
                    json.dumps(clean, ensure_ascii=False),
                    json.dumps(jev_clean, ensure_ascii=False) if jev_clean else "",
                    created_at,
                ),
            )
            conn.commit()
            new_id = int(cur.lastrowid or 0)
        finally:
            conn.close()
        return {
            "id": new_id,
            "title": title_str,
            "vibe": vibe_str,
            "rationale": rationale_str,
            "is_wildcard": is_wild,
            "total_price": total,
            "items": {s: _with_role(it) for s, it in clean.items()},
            "jev_score": jev_clean,
            "created_at": created_at,
        }

    def delete_outfit(self, outfit_id: int) -> bool:
        conn = self._connect()
        try:
            cur = conn.execute("DELETE FROM saved_outfits WHERE id = ?", (int(outfit_id),))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def get_slots(
        self,
        include_muted: bool = False,
        *,
        liked_cards: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        liked = liked_cards if liked_cards is not None else self.store.get_cards(source="all", filter_mode="liked")
        slots: dict[str, list[dict[str, Any]]] = {s: [] for s in SLOTS}
        muted: list[dict[str, Any]] = []
        raw_counts = {s: 0 for s in SLOTS}
        for card in liked:
            slot = composer_slot(card)
            item = _public_item(card, slot)
            raw_counts[slot] += 1
            if _is_muted(card):
                item["muted"] = True
                muted.append(item)
                if not include_muted:
                    continue
            slots[slot].append(item)
        for s in SLOTS:
            slots[s].sort(key=lambda i: (-(i.get("jev_taste_prob") or 0), i["listing_key"]))
        counts = {s: len(slots[s]) for s in SLOTS}
        return {
            "ok": True,
            "liked_total": len(liked),
            "slots": slots,
            "counts": counts,
            "counts_including_muted": raw_counts,
            "muted_excluded": [] if include_muted else muted,
            "muted_excluded_count": 0 if include_muted else len(muted),
            "muted_terms": list(MUTED_TERMS),
            "composer_total": sum(counts.values()),
        }

    def generate(
        self,
        count: int = 6,
        seed: int = 0,
        locks: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        count = max(1, min(int(count or 6), 60))
        raw_locks = {k: str(v) for k, v in (locks or {}).items() if k in SLOTS and v}
        liked_list = self.store.get_cards(source="all", filter_mode="liked")
        data = self.get_slots(liked_cards=liked_list)
        by_key = {it["listing_key"]: it for s in SLOTS for it in data["slots"][s]}
        liked_cards = {c["listing_key"]: c for c in liked_list}

        warnings: list[str] = []
        valid_locks: dict[str, str] = {}
        locked_keys: set[str] = set()
        for s, key in raw_locks.items():
            item = by_key.get(key)
            if item is None:
                warnings.append(f"locked {s} piece {key} not found or muted; ignoring lock")
                continue
            if item.get("slot") != s:
                warnings.append(f"locked {s} piece {key} belongs to {item.get('slot')}; ignoring lock")
                continue
            if key in locked_keys:
                warnings.append(f"duplicate lock for {key} in {s}; ignoring lock")
                continue
            valid_locks[s] = key
            locked_keys.add(key)
        locks = valid_locks

        pool = {
            s: [it for it in list(data["slots"][s])[:18] if it["listing_key"] not in locked_keys or locks.get(s) == it["listing_key"]]
            for s in SLOTS
        }
        for s in ("top", "bottom"):
            if not pool[s] and s not in locks:
                warnings.append(f"no liked {s} pieces available")

        def options(slot: str) -> list[dict[str, Any] | None]:
            if slot in locks:
                return [by_key[locks[slot]]]
            if slot == "accessory":
                return [None] + pool[slot]
            if slot == "outerwear":
                return [None] + pool[slot]
            return pool[slot] or [None]

        acc_opts = options("accessory")
        combos: list[dict[str, Any]] = []
        for o, t, b in itertools.product(
            options("outerwear"), options("top"), options("bottom")
        ):
            if t is None or b is None:
                continue
            best_for_core: dict[str, Any] | None = None
            core_sig = "|".join(
                it["listing_key"] for it in (o, t, b) if it is not None
            )
            for a in acc_opts:
                pieces = {k: v for k, v in (("outerwear", o), ("top", t), ("bottom", b), ("accessory", a)) if v}
                scored_pieces = {}
                for s, it in pieces.items():
                    c = dict(it)
                    c["jev"] = (liked_cards.get(it["listing_key"]) or {}).get("jev")
                    scored_pieces[s] = c
                sc = score_outfit(scored_pieces)
                wear = assess_wearability(pieces)
                entry = {
                    "wear": wear,
                    "pieces": pieces,
                    "metrics": sc,
                    "contrast": wildcard_contrast(scored_pieces),
                    "sig": "|".join(pieces[s]["listing_key"] for s in SLOTS if s in pieces),
                    "core_sig": core_sig,
                }
                if best_for_core is None or (
                    entry["wear"]["valid_wearable"],
                    entry["metrics"]["statement_count"] <= MAX_STATEMENTS_PER_FIT,
                    entry["metrics"]["score"],
                ) > (
                    best_for_core["wear"]["valid_wearable"],
                    best_for_core["metrics"]["statement_count"] <= MAX_STATEMENTS_PER_FIT,
                    best_for_core["metrics"]["score"],
                ):
                    best_for_core = entry
            if best_for_core is not None:
                combos.append(best_for_core)

        def jitter(sig: str, salt: str) -> float:
            h = hashlib.sha256(f"{seed}:{salt}:{sig}".encode()).hexdigest()
            return int(h[:8], 16) / 0xFFFFFFFF

        n_wild = 0 if count < 3 else (1 if count < 5 else 2)
        n_curated = count - n_wild

        wearable = [c for c in combos if c["wear"]["valid_wearable"]]
        filtered_out = len(combos) - len(wearable)
        if wearable:
            combos = wearable
        elif combos:
            warnings.append("no layer/size-compatible fits available; showing best-effort fits")

        for c in combos:
            c["stmt"] = statement_balance(c["pieces"])["statement_count"]
        balanced = [c for c in combos if c["stmt"] <= MAX_STATEMENTS_PER_FIT]
        statement_filtered = len(combos) - len(balanced)
        if balanced:
            combos = balanced
        elif combos:
            warnings.append("every compatible fit has 2+ statement pieces; showing best-effort fits")

        curated_sorted = sorted(
            combos, key=lambda c: (-(c["metrics"]["score"] + 0.05 * jitter(c["sig"], "c")), c["sig"])
        )
        wild_sorted = sorted(
            [c for c in combos if c["contrast"] >= 0.6],
            key=lambda c: (
                -(0.5 * c["contrast"] + 0.6 * c["metrics"]["score"] + 0.08 * jitter(c["sig"], "w")),
                c["sig"],
            ),
        )

        chosen: list[dict[str, Any]] = []
        chosen_sigs: set[str] = set()
        use: dict[str, dict[str, int]] = {s: {} for s in SLOTS}
        fam_use: dict[str, int] = {}

        def base_value(c: dict[str, Any], wildcard: bool) -> float:
            if wildcard:
                v = 0.5 * c["contrast"] + 0.6 * c["metrics"]["score"] + 0.08 * jitter(c["sig"], "w")
                v += 0.30 if c["stmt"] == 1 else -0.05
            else:
                v = c["metrics"]["score"] + 0.05 * jitter(c["sig"], "c")
                v += 0.03 if c["stmt"] == 1 else 0.0
            return v

        def reuse_penalty(c: dict[str, Any]) -> float:
            p = c["pieces"]
            pen = 0.0
            for s in SLOTS:
                if s in p and s not in locks:
                    n = use[s].get(p[s]["listing_key"], 0)
                    if n:
                        pen += REUSE_PENALTY[s] * n
                        if n >= 2:
                            pen += REUSE_PENALTY[s] * (n - 1)
            pen += FAMILY_REUSE_PENALTY * fam_use.get(c["metrics"]["dominant_family"], 0)
            return pen

        chosen_core_sigs: set[str] = set()

        def record(c: dict[str, Any], wildcard: bool) -> None:
            chosen.append({**c, "is_wildcard": wildcard})
            chosen_sigs.add(c["sig"])
            chosen_core_sigs.add(c["core_sig"])
            for s in SLOTS:
                if s in c["pieces"]:
                    k = c["pieces"][s]["listing_key"]
                    use[s][k] = use[s].get(k, 0) + 1
            fam = c["metrics"]["dominant_family"]
            fam_use[fam] = fam_use.get(fam, 0) + 1

        kind_cap = max(1, math.ceil(count * MAX_KIND_SHARE))
        kind_use = {"two_piece": 0, "three_piece": 0}

        def fit_kind(c: dict[str, Any]) -> str:
            return "three_piece" if "outerwear" in c["pieces"] else "two_piece"

        def kind_blocked(c: dict[str, Any], active_cands: list[dict[str, Any]]) -> bool:
            k = fit_kind(c)
            other = "three_piece" if k == "two_piece" else "two_piece"
            if kind_use[k] < kind_cap or kind_use[other] >= kind_cap:
                return False
            if other == "two_piece" and "outerwear" in locks:
                return False
            other_avail = any(
                x["sig"] not in chosen_sigs
                and x["core_sig"] not in chosen_core_sigs
                and fit_kind(x) == other
                for x in active_cands
            )
            if not other_avail:
                return False
            for slot in ("bottom", "top", "outerwear"):
                p_it = c["pieces"].get(slot)
                if p_it and not use[slot].get(p_it["listing_key"]):
                    return False
            return True

        def pick(cands: list[dict[str, Any]], target_total: int, wildcard: bool, respect_kind_cap: bool = True) -> None:
            while len(chosen) < target_total:
                best = None
                best_v = float("-inf")
                for c in cands:
                    if c["sig"] in chosen_sigs or c["core_sig"] in chosen_core_sigs:
                        continue
                    if respect_kind_cap and kind_blocked(c, cands):
                        continue
                    v = base_value(c, wildcard) - reuse_penalty(c)
                    if v > best_v:
                        best_v, best = v, c
                if best is None:
                    return
                for slot in ("bottom", "top", "outerwear"):
                    if slot in locks:
                        continue
                    bp = best["pieces"].get(slot)
                    if bp and use[slot].get(bp["listing_key"]):
                        fresh = None
                        fresh_v = float("-inf")
                        for c in cands:
                            if c["sig"] in chosen_sigs or c["core_sig"] in chosen_core_sigs:
                                continue
                            cp = c["pieces"].get(slot)
                            if not cp or use[slot].get(cp["listing_key"]):
                                continue
                            v = base_value(c, wildcard) - reuse_penalty(c)
                            if v > fresh_v:
                                fresh_v, fresh = v, c
                        if fresh is not None:
                            best = fresh
                            break
                record(best, wildcard)
                kind_use[fit_kind(best)] += 1

        pick(curated_sorted, n_curated, False)
        if n_wild and wild_sorted:
            pick(wild_sorted, len(chosen) + n_wild, True)
        if len(chosen) < count:
            pick(curated_sorted, count, False)
        if len(chosen) < count:
            pick(curated_sorted, count, False, respect_kind_cap=False)

        chosen.sort(key=lambda c: (c["is_wildcard"], -c["metrics"]["score"]))
        outfits = [self._format_outfit(c, idx) for idx, c in enumerate(chosen[:count])]
        return {
            "ok": True,
            "count": len(outfits),
            "seed": seed,
            "locks": locks,
            "wildcard_count": sum(1 for o in outfits if o["is_wildcard"]),
            "slot_counts": data["counts"],
            "warnings": warnings,
            "compatibility_filtered_combos": filtered_out,
            "statement_filtered_combos": statement_filtered,
            "max_statements_per_fit": MAX_STATEMENTS_PER_FIT,
            "two_piece_count": sum(1 for o in outfits if o["fit_kind"] == "two_piece"),
            "three_piece_count": sum(1 for o in outfits if o["fit_kind"] == "three_piece"),
            "outfits": outfits,
        }

    def _format_outfit(self, c: dict[str, Any], idx: int) -> dict[str, Any]:
        pieces = c["pieces"]
        m = c["metrics"]
        fam = m["dominant_family"]
        brands: list[str] = []
        for s in CORE_SLOTS:
            if s in pieces:
                b = pieces[s].get("brand") or ""
                nb = _norm_brand(b)
                if nb and nb not in [_norm_brand(x) for x in brands]:
                    brands.append(b)
        if c["is_wildcard"]:
            fams: list[str] = []
            for s in CORE_SLOTS:
                if s in pieces:
                    f = FAMILY_LABELS.get(primary_family(pieces[s]), "")
                    if f and f not in fams:
                        fams.append(f)
            vibe = "Wildcard · " + " × ".join(fams[:3]) if len(fams) > 1 else "Wildcard Mix"
            title = "Off-Pattern Fit" + (" · " + " × ".join(brands[:3]) if brands else "")
            rationale = (
                "Off-pattern pairing across "
                + (" and ".join(fams) if fams else "different aesthetics")
                + ", kept balanced by silhouette; "
                + m["palette_note"]
                + "."
            )
        else:
            vibe = FAMILY_LABELS.get(fam, "Curated Fit")
            title = vibe + (" · " + " + ".join(brands[:3]) if brands else "")
            relaxed = pieces.get("bottom") and _bottom_is_relaxed(pieces["bottom"])
            rationale = (
                f"{vibe} layers that share a through-line; {m['palette_note']}"
                + ("; the relaxed bottom keeps proportions easy" if relaxed else "")
                + "."
            )
        total = round(sum(float(p.get("price") or 0) for p in pieces.values()), 2)
        order = layer_order(pieces)
        has_outer = "outerwear" in pieces
        if m.get("proportion_note") and not c["is_wildcard"] and rationale.endswith("."):
            rationale = rationale[:-1] + "; " + m["proportion_note"] + "."
        wear = c.get("wear") or assess_wearability(pieces)
        return {
            "outfit_id": hashlib.sha256(c["sig"].encode()).hexdigest()[:12],
            "index": idx,
            "title": title,
            "vibe": vibe,
            "rationale": rationale,
            "is_wildcard": bool(c["is_wildcard"]),
            "total_price": total,
            "total_price_display": "$" + (str(int(round(total))) if abs(total - round(total)) < 0.005 else f"{total:.2f}"),
            "items": {s: pieces[s] for s in SLOTS if s in pieces},
            "outerwear": pieces.get("outerwear"),
            "has_outerwear": has_outer,
            "fit_kind": "three_piece" if has_outer else "two_piece",
            "fit_badge": "3-Piece · Layered" if has_outer else "2-Piece · No Outerwear",
            "piece_count": len(pieces),
            "proportion_tag": m.get("proportion_tag", ""),
            "proportion_score": m.get("proportion_score", 0.0),
            "proportion_note": m.get("proportion_note", ""),
            "register_score": m.get("register_score", 0.0),
            "register_tags": m.get("register_tags", []),
            "office_drift": bool(m.get("office_drift")),
            "high_low_casual": bool(m.get("high_low_casual")),
            "mall_preppy": bool(m.get("mall_preppy")),
"sandwich_fit": bool(m.get("sandwich_fit")),
"sandwich_score": m.get("sandwich_score", 0.0),
            "justification": build_outfit_justification(pieces, m, wear),
            "metrics": {k: v for k, v in m.items() if k != "family_tags"},
            "layer_order": order,
            "layer_order_summary": " → ".join(x["label"] for x in order),
            "wearability": wear,
            **statement_balance(pieces),
        }

    def score_with_jev(
        self,
        items: dict[str, Any],
        *,
        api_key: str | None,
        model_id: str = DEFAULT_MODEL_ID,
        decisions_url: str = OPENROUTER_DECISIONS_URL,
        urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
        timeout: float = 45.0,
    ) -> dict[str, Any]:
        if not isinstance(items, dict) or not items:
            return {"ok": False, "error": "items must be an object keyed by slot"}
        if not api_key:
            return {"ok": False, "error": "OPENROUTER_API_KEY not configured (set it in the environment or .env)"}

        by_key = self._lookup_all()
        pieces: list[tuple[str, dict[str, Any]]] = []
        for s in SLOTS:
            v = items.get(s)
            if not v:
                continue
            raw_key = v.get("listing_key") if isinstance(v, dict) else v
            if not isinstance(raw_key, str) or not raw_key.strip():
                return {"ok": False, "error": f"listing_key for {s} must be a non-empty string"}
            key = raw_key.strip()
            it = by_key.get(key) or (v if isinstance(v, dict) else {"listing_key": key, "title": key})
            pieces.append((s, it))
        if not pieces:
            return {"ok": False, "error": "no outfit items to score"}

        head: dict[str, Any] = {
            "task": "Rate this composed outfit built from secondhand pieces Ryan liked.",
            "ryan_style": (
                "Heavyweight, enzyme-washed, lined workwear and indie archive-adjacent pieces "
                "(Kapital, Story mfg., Engineered Garments, 3sixteen, Barbour, Carhartt), boxy cropped "
                "outerwear, wide-leg/baggy bottoms, balanced proportions."
            ),
            "outfit": [
                {
                    "slot": s,
                    "title": it.get("title", ""),
                    "brand": it.get("brand", ""),
                    "price": it.get("price_display", ""),
                    "size": it.get("size", ""),
                }
                for s, it in pieces
            ],
            "photos_attached_in_order": [],
        }
        state: list[Any] = [head]
        images_used = 0
        for s, it in pieces:
            key = it.get("listing_key")
            if not key:
                continue
            try:
                local_path, _remote = self.store.get_image_target(key)
            except Exception:
                local_path = None
            if not local_path:
                continue
            try:
                rawb = Path(local_path).read_bytes()
            except OSError:
                continue
            mime = mimetypes.guess_type(local_path)[0] or "image/jpeg"
            try:
                from personal_finder.image_cache import resize_to_jpeg

                rawb = resize_to_jpeg(rawb, max_pixels=512 * 512)[0]
                mime = "image/jpeg"
            except Exception:
                pass
            state.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(rawb).decode("ascii")}}
            )
            head["photos_attached_in_order"].append(s)
            images_used += 1

        questions = {
            "silhouette_coherence": {
                "type": "noul",
                "instructions": (
                    "Looking at the outfit pieces (outerwear, top, bottom, optional accessory) and their photos, "
                    "do the silhouettes and proportions work together as one coherent outfit — e.g. a boxy or "
                    "cropped outer layer balanced by a relaxed or wide bottom, with no clashing volumes?"
                ),
            },
            "overall_fit": {
                "type": "noul",
                "instructions": (
                    "Overall, is this a strong outfit Ryan would actually wear, considering aesthetic cohesion, "
                    "palette, texture, and his taste for heavyweight workwear, artisan Japanese pieces, and "
                    "wide-leg silhouettes?"
                ),
            },
            "palette_harmony": {
                "type": "noul",
                "instructions": "Do the colours and textures of these pieces harmonise rather than clash?",
            },
        }
        payload = {"model": model_id, "state": state, "questions": questions}
        req = urllib.request.Request(
            decisions_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urlopen_fn(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            finally:
                exc.close()
            return {"ok": False, "error": f"OpenRouter HTTP {exc.code}: {detail}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(body, dict):
            return {"ok": False, "error": "Jev response was not a JSON object"}
        answers = body.get("answers")
        if not isinstance(answers, dict):
            answers = {}
        subs: dict[str, float] = {}
        for q in questions:
            entry = answers.get(q)
            if not isinstance(entry, dict):
                continue
            v = entry.get("noul")
            if v is not None and not isinstance(v, bool):
                try:
                    subs[q] = round(float(v), 4)
                except (TypeError, ValueError):
                    continue
        if not subs:
            return {"ok": False, "error": "Jev response had no answers"}
        parts = list(subs.values())
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return {
            "ok": True,
            "model": body.get("model") or model_id,
            "silhouette_coherence": subs.get("silhouette_coherence"),
            "overall_fit": subs.get("overall_fit"),
            "palette_harmony": subs.get("palette_harmony"),
            "fit_score": round(sum(parts) / len(parts), 4),
            "images_used": images_used,
            "cost_usd": usage.get("cost"),
            "latency_s": round(time.perf_counter() - t0, 3),
            "scored_at": _utc_now_iso(),
        }
