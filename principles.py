"""A handful of stylist principles used as drop-only filters.

These catch clear misses only: two bold patterns, a strong warm/cool
clash, a formality spread of 3+ levels (or a much dressier outer layer),
and a broken silhouette. Borderline fits are left for Ryan to vote on.
Navy + brown and forest + burgundy are harmonious earth palettes.
"""

from __future__ import annotations

import re

from slots import garment_kind, listing_text
from layers import classify

# --- patterns --------------------------------------------------------------

BOLD_PATTERNS = (
    r"\bplaid\b", r"\bcheck(?:er)?ed\b|\bchecks?\b|\bcheckered\b", r"\btartan\b", r"\bhoundstooth\b",
    r"\bfloral\b", r"\bgraphic\b", r"\bcamo(?:uflage)?\b", r"\bpaisley\b",
    r"\bargyle\b", r"\bstripe[sd]?\b", r"\bpolka\b", r"\bleopard\b",
    r"\bprint(?:ed)?\b",
)
SUBTLE_PATTERNS = (
    r"\bpinstripe\b", r"\bherringbone\b", r"\btweed\b", r"\bwindowpane\b",
)


def _title(item: dict) -> str:
    return (item.get("title") or "").lower()


def bold_patterns(item: dict) -> list[str]:
    text = _title(item)
    found = []
    for pat in BOLD_PATTERNS:
        if re.search(pat, text):
            if pat == r"\bstripe[sd]?\b" and re.search(r"pinstripe", text):
                continue
            found.append(re.sub(r"\\b|\\|\(|\)|\?|:|\[sd\]", "", pat)[:20])
    return found


# --- color temperature -----------------------------------------------------

EARTH_WORDS = (
    "brown", "tan", "camel", "cream", "beige", "khaki", "burgundy", "wine",
    "rust", "chocolate", "cognac", "oxblood", "copper", "amber", "oatmeal",
    "sand", "terracotta", "maroon", "navy", "forest", "olive", "sage",
)
STRONG_WARM = ("orange", "red", "gold", "yellow", "mustard", "coral", "fuchsia")
STRONG_COOL = ("teal", "turquoise", "violet", "lilac", "mint", "ice",
               "cobalt", "royal", "lime", "aqua", "cyan")
MID_COOL = ("blue", "green", "purple", "emerald")
NEUTRAL_WORDS = (
    "black", "white", "ivory", "denim", "stone", "ecru", "grey", "gray",
    "charcoal", "silver", "slate",
)


def _hits(text: str, words: tuple[str, ...]) -> list[str]:
    return [w for w in words if w in text]


def temperature_clash(pieces: dict) -> str | None:
    strong_w, strong_c, earth, mid_c = [], [], [], []
    for slot, item in pieces.items():
        text = _title(item)
        for w in _hits(text, STRONG_WARM):
            strong_w.append(f"{slot}:{w}")
        for w in _hits(text, STRONG_COOL):
            strong_c.append(f"{slot}:{w}")
        for w in _hits(text, EARTH_WORDS):
            earth.append(f"{slot}:{w}")
        for w in _hits(text, MID_COOL):
            mid_c.append(f"{slot}:{w}")
    if strong_w and strong_c:
        return f"strong warm vs strong cool: {strong_w} vs {strong_c}"
    if strong_w and mid_c and not earth:
        return f"strong warm vs mid-cool with no earth bridge: {strong_w} vs {mid_c}"
    if strong_c and earth:
        return f"ice/neon cool against an earth palette: {strong_c} vs {earth}"
    return None


# --- formality -------------------------------------------------------------

def formality_of(item: dict) -> int:
    """1 (graphic tee / sneaker) to 5 (suit / tuxedo). Title only."""
    text = _title(item)
    kind = classify(item) or garment_kind(item)
    if kind in {"blazer", "long_coat", "dress_shirt"}:
        return 4
    if kind == "knit" or kind == "polo":
        return 3
    if kind in {"overshirt", "open_jacket"}:
        return 2
    if kind in {"closed_outer", "tee"}:
        return 1
    if kind in {"loafer", "oxford", "brogue", "derby"}:
        return 4
    if kind == "boot":
        return 2
    if kind == "sneaker":
        return 1
    if kind in {"cargo", "jogger", "short"}:
        return 1
    if kind == "jean":
        return 2
    if kind == "chino":
        return 3
    if kind == "trouser":
        if re.search(r"pleated|\bwool\b|tailored|dress", text):
            return 4
        return 3
    if re.search(r"tuxedo|dinner jacket|\bsuit\b", text):
        return 5
    slot = item.get("slot")
    if slot == "shoes" and re.search(r"loafer|oxford|brogue|derby", text):
        return 4
    if slot == "shoes" and re.search(r"sneaker|trainer|dunk", text):
        return 1
    if re.search(r"\bshirt\b", text) and not re.search(r"dress|oxford|button", text):
        return 2
    return 3


def formality_clash(pieces: dict) -> str | None:
    forms = {slot: formality_of(item) for slot, item in pieces.items()}
    if not forms:
        return None
    # Visible register ignores an inner tee under a jacket (smart-street
    # high-low is allowed). A very casual *outer* top with dress shoes
    # is the clear miss (tee + loafers).
    outer = forms.get("layer") or forms.get("top")
    shoes = forms.get("shoes")
    if outer is not None and shoes is not None and shoes - outer >= 3:
        return "dress shoes with a very casual top"
    if "layer" in forms and "top" in forms and forms["layer"] - forms["top"] >= 2:
        inner_kind = classify(pieces["top"]) or ""
        if inner_kind != "tee":
            return "outer is much dressier than the inner layer"
    return None


# --- silhouette ------------------------------------------------------------

VOLUME = [
    ("skinny", r"skinny|super slim|spray[- ]on"),
    ("oversized", r"oversized|os fit|boxy|nuptse"),
    ("baggy", r"baggy|wide|cargo|palazzo|roomy"),
    ("slim", r"\bslim\b|fitted|tailored"),
    ("relaxed", r"relaxed|easy"),
    ("regular", r"straight|regular|classic"),
]


def silhouette_of(item: dict) -> str:
    text = listing_text(item).lower() + " " + _title(item)
    for name, pat in VOLUME:
        if re.search(pat, text):
            return name
    kind = garment_kind(item)
    if kind == "closed_outer" and re.search(r"puffer|nuptse|down", _title(item)):
        return "oversized"
    if kind == "cargo":
        return "baggy"
    return "regular"


def silhouette_clash(pieces: dict) -> str | None:
    silhs = {slot: silhouette_of(item) for slot, item in pieces.items()}
    if any(s == "skinny" for s in silhs.values()):
        return "skinny silhouette"
    top_s = silhs.get("layer") or silhs.get("top")
    bot_s = silhs.get("bottom")
    if top_s in {"slim"} and bot_s in {"baggy", "oversized"}:
        return "slim/tailored top over baggy bottom"
    if top_s == "oversized" and bot_s == "skinny":
        return "oversized top with skinny bottom"
    return None


# --- price warning (not a filter) -----------------------------------------

def parse_price(price: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)", price or "")
    return float(match.group(1)) if match else 0.0


def total_amount(pieces: dict) -> float:
    return sum(parse_price(item.get("price") or "") for item in pieces.values())


def price_warning(pieces: dict, size_status: dict | None = None) -> str:
    """A human warning, or empty if prices look ordinary."""
    notes = []
    total = total_amount(pieces)
    if total >= 150:
        notes.append(f"total ${total:.0f} is high for an unvalidated suggestion")
    size_status = size_status or {}
    for slot, item in pieces.items():
        amount = parse_price(item.get("price") or "")
        if amount >= 80 and size_status.get(slot) in {"soft", "drop"}:
            notes.append(
                f"{slot} is ${amount:.0f} and likely the wrong size"
            )
    return " · ".join(notes)


# --- feature snapshot (stored with votes; no learner yet) -----------------

def item_features(slot: str, item: dict) -> dict:
    return {
        "slot": slot,
        "title": item.get("title") or "",
        "brand": item.get("brand") or "",
        "size": item.get("size") or "",
        "price": item.get("price") or "",
        "url": item.get("url") or "",
        "kind": garment_kind(item),
        "formality": formality_of(item),
        "silhouette": silhouette_of(item),
        "bold_patterns": bold_patterns(item),
        "colors": {
            "earth": _hits(_title(item), EARTH_WORDS),
            "strong_warm": _hits(_title(item), STRONG_WARM),
            "strong_cool": _hits(_title(item), STRONG_COOL),
            "neutral": _hits(_title(item), NEUTRAL_WORDS),
        },
    }


def outfit_features(pieces: dict, *, formula: str = "", styles: list[str] | None = None) -> dict:
    return {
        "formula": formula,
        "styles": list(styles or []),
        "items": [item_features(slot, item) for slot, item in pieces.items()],
        "formality": {slot: formality_of(item) for slot, item in pieces.items()},
        "silhouettes": {slot: silhouette_of(item) for slot, item in pieces.items()},
        "total_price": total_amount(pieces),
        "price_warning": price_warning(pieces),
        "principles": drop_reasons(pieces),
    }


# --- the drop-only gate ----------------------------------------------------

def drop_reasons(pieces: dict) -> list[str]:
    """Principle ids that this outfit clearly violates. Empty = keep."""
    reasons = []
    bold = {slot: bold_patterns(item) for slot, item in pieces.items() if bold_patterns(item)}
    if len(bold) >= 2:
        reasons.append("patterns")
        families = []
        for pats in bold.values():
            if any("graphic" in p or "print" in p or "logo" in p for p in pats):
                families.append("graphic")
            elif any(p in ("plaid", "check", "tartan", "houndstooth") or "check" in p for p in pats):
                families.append("plaid")
            elif any("stripe" in p for p in pats):
                families.append("stripe")
            else:
                families.append("other")
        if len(set(families)) == 1:
            reasons.append("pattern_scale")
    if temperature_clash(pieces):
        reasons.append("temperature")
    if formality_clash(pieces):
        reasons.append("formality")
    if silhouette_clash(pieces):
        reasons.append("silhouette")
    return reasons


def passes(pieces: dict) -> bool:
    return not drop_reasons(pieces)
