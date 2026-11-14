"""A handful of stylist principles used as drop-only filters.

These catch clear misses only. The original five: two bold patterns,
pattern-scale clash, a strong warm/cool clash, a formality spread, and a
broken silhouette. Plus four named rules encoded from Ryan's Gallery
votes and comments (2026-11-14):

- statement: at most one statement piece; if one exists, the rest must
  be solid and quiet. "Too many patterns going on, if something like
  the pants has such an interesting color plus pattern, the rest of the
  fit should be more boring."
- tailoring: a blazer/suit coat/sport coat/tailored coat must be layered
  over a long-sleeve dress shirt (button-up, oxford, poplin; not
  boho/indie/tee/polo); never shown alone. "I don't like to see folded
  pants, then the suit coat has nothing under it, i expect to basically
  only see a long sleeve dress shirt."
- sandwiching: shoes must not match the top/outer's dominant color when
  the bottoms differ. "Avoid sandwiching, when the shoes match the top
  of your outfit, it is an outdated style trend."
- sheer_pants: no sheer/thin white or cream lightweight pants.
  "sheer white pants like this are not a style and will never be."

Folded-pant photos are also dropped (or deprioritized) via the cutout
quality score; that is the other half of the tailoring comment.

Later Gallery feedback (2026-11-14, after 23:20 UTC):

- undershirt: any sweater vest, sleeveless knit/top, or jacket /
  overshirt / cardigan / coat must have an under layer (beachwear /
  tank / swim excepted). "we need an undershirt with any vest or
  sleeveless thing that isn't like beachwear." Formulas pick the
  inner layer rather than just rejecting.
- all_black_brown_shoes: an all-black (or near-black) top+bottom+layer
  must not get brown, tan, or burgundy shoes. "if a fit is all black
  don't choose brown shoes."
Borderline fits are left for Ryan to vote on.
Navy + brown and forest + burgundy are harmonious earth palettes.
"""

from __future__ import annotations

import re

from slots import garment_kind, listing_signals, listing_text
from layers import classify, needs_undershirt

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
    text = listing_signals(item).lower()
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


# --- Ryan's Gallery feedback (named drop-only rules) ----------------------

# Quiet / neutral colors that can sit next to one statement piece.
QUIET_COLORS = (
    "black", "white", "ivory", "ecru", "grey", "gray", "charcoal", "silver",
    "slate", "stone", "navy", "brown", "tan", "camel", "beige", "khaki",
    "cream", "sand", "oatmeal", "olive", "forest", "burgundy", "oxblood",
    "cognac", "chocolate", "maroon",
)
LOUD_COLOR_RE = re.compile(
    r"\b(reds?|oranges?|yellows?|golds?|mustard|coral|fuchsia|pinks?|"
    r"lime|neons?|purples?|violets?|teals?|turquoise|"
    r"multi[- ]colou?rs?|rainbow)\b",
    re.I,
)
STATEMENT_STYLE = re.compile(
    r"\b(boho|embroidered|sequin|metallic|neon|colorblock|"
    r"colourblock|tie[- ]dye|hawaiian|aloha)\b",
    re.I,
)
TAILORED_RE = re.compile(
    r"\bblazer\b|sport ?coat|suit ?coat|suit ?jacket|tailored jacket|"
    r"tailored jackets|tailored coat|\bdinner jacket\b|\btuxedo\b|"
    r"(?<!rain)(?<!duffle)(?<!duffel)(?<!trench)(?<!pea)(?<!over)"
    r"(?<!top)(?<!car)(?<!lab)(?<!track)(?<!coach)\bcoats?\b",
    re.I,
)
CASUAL_COAT_RE = re.compile(
    r"puffer|parka|anorak|raincoat|rain coat|duffle|duffel|trench|"
    r"peacoat|pea coat|overcoat|topcoat|top coat|car coat|hoodie|"
    r"windbreaker|bomber|varsity|fleece|gilet",
    re.I,
)
NOT_DRESS_SHIRT_RE = re.compile(
    r"\b(boho|indie|tee|tees|t-shirt|tshirt|polo|polos)\b",
    re.I,
)
DRESS_SHIRT_RE = re.compile(
    r"dress shirt|oxford cloth|oxford shirt|button[- ]?down|button[- ]?up|poplin",
    re.I,
)
SHEER_COLOR_RE = re.compile(
    r"\b(white|off[- ]white|cream|ivory|ecru)\b",
    re.I,
)
SHEER_FABRIC_RE = re.compile(
    r"\b(linen|sheer|lightweight|light[- ]weight|thin|gauze|see[- ]through|"
    r"semi[- ]sheer)\b",
    re.I,
)
FLANNEL_PATTERN_RE = re.compile(r"\b(flannel|plaid|tartan|check(?:er)?ed|checks?)\b", re.I)

DISPLAY_SLOT = {
    "Top": "top", "Bottoms": "bottom", "Shoes": "shoes", "Layer": "layer",
    "top": "top", "bottom": "bottom", "shoes": "shoes", "layer": "layer",
}


def pieces_from_items(items: list[dict] | None) -> dict:
    """Rebuild a pieces dict from gallery/viewer item records."""
    pieces = {}
    for item in items or []:
        slot = DISPLAY_SLOT.get(item.get("slot") or "", item.get("slot") or "")
        if slot:
            pieces[slot] = item
    return pieces


def _signals(item: dict) -> str:
    return listing_signals(item).lower()


def _look(item: dict, slot: str) -> dict | None:
    cached = item.get("_look")
    if cached is not None:
        return cached
    try:
        from cutout import item_cutout_look
        return item_cutout_look(item, slot)
    except Exception:
        return None


def is_statement_piece(item: dict, slot: str = "") -> bool:
    """Bold/unusual color and/or a visible pattern.

    Ryan, on the tartan Brooks Brothers trousers under a bland-looking
    rest-of-fit that actually wasn't: "Too many patterns going on, if
    something like the pants has such an interesting color plus pattern,
    the rest of the fit should be more boring."

    Color and 'boho' cues come from the title only (URL slugs include
    seller names like pink4il0s and words like 'tailored'). Pattern
    words may also come from the listing URL slug (tartan, flannel).
    """
    title = _title(item)
    signals = _signals(item)
    if bold_patterns(item) or FLANNEL_PATTERN_RE.search(signals):
        return True
    # 'indie' is a ubiquitous Depop tag (even on loafers); boho/embroidery
    # on a top or layer is a real statement cue.
    if slot in {"top", "layer", ""} and STATEMENT_STYLE.search(title):
        return True
    if slot == "shoes":
        return False
    if LOUD_COLOR_RE.search(title):
        return True
    return False


def is_quiet_solid(item: dict, slot: str = "") -> bool:
    """Solid (no bold pattern) and a quiet/neutral color."""
    return not is_statement_piece(item, slot)


def statement_clash(pieces: dict) -> str | None:
    """At most one statement piece; every other piece must be quiet and solid."""
    flags = {slot: is_statement_piece(item, slot) for slot, item in pieces.items()}
    statements = [slot for slot, flag in flags.items() if flag]
    if len(statements) >= 2:
        return f"too many statement pieces: {statements}"
    if len(statements) == 1:
        noisy = [
            slot for slot, item in pieces.items()
            if slot != statements[0] and not is_quiet_solid(item, slot)
        ]
        if noisy:
            return f"statement {statements[0]} needs quieter {noisy}"
    return None


def is_tailored_coat(item: dict) -> bool:
    text = _signals(item)
    if CASUAL_COAT_RE.search(text) and not re.search(
        r"blazer|sport ?coat|suit ?coat|suit ?jacket|tailored", text
    ):
        return False
    kind = classify(item) or garment_kind(item)
    if kind == "blazer":
        return True
    return bool(TAILORED_RE.search(text))


def is_long_sleeve_dress_shirt(item: dict) -> bool:
    """Button-up / oxford / poplin dress shirt; not boho, indie, tee, or polo."""
    text = _signals(item)
    if NOT_DRESS_SHIRT_RE.search(text):
        return False
    kind = classify(item) or garment_kind(item)
    if kind == "dress_shirt":
        return True
    return bool(DRESS_SHIRT_RE.search(text))


def tailoring_clash(pieces: dict) -> str | None:
    """A tailored coat must sit over a long-sleeve dress shirt, never alone.

    Ryan: "the suit coat has nothing under it, i expect to basically
    only see a long sleeve dress shirt."
    """
    coat_slot = None
    coat = None
    for slot, item in pieces.items():
        if slot in {"layer", "top"} and is_tailored_coat(item):
            # Prefer the outer piece when both could match.
            if coat_slot != "layer":
                coat_slot, coat = slot, item
    if coat is None:
        return None
    if coat_slot == "top" and "layer" not in pieces:
        return "tailored coat shown alone"
    inner = pieces.get("top") if coat_slot == "layer" else None
    if inner is None or not is_long_sleeve_dress_shirt(inner):
        return "tailored coat without a long-sleeve dress shirt"
    return None


def rgb_family(rgb: list[int] | tuple[int, ...] | None) -> str | None:
    if not rgb:
        return None
    r, g, b = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    mx, mn = max(r, g, b), min(r, g, b)
    sat = mx - mn
    if mx <= 45 or (mx <= 60 and sat <= 18):
        return "black"
    if mn >= 200 and sat <= 35:
        return "white"
    if sat <= 22:
        if mx < 90:
            return "black"
        if mn >= 160:
            return "white"
        return "grey"
    if b >= r + 12 and b >= g - 5:
        return "navy" if mx <= 130 else "blue"
    if g >= r + 10 and g >= b:
        return "green"
    if r >= g + 15 and r >= b + 15:
        if g >= 70 and b <= g:
            return "brown" if mx < 160 else "tan"
        return "red" if (mx > 100 and g < 60) else "burgundy"
    if r > 80 and g > 50 and b < r - 10 and abs(r - g) < 40:
        return "brown" if mx < 140 else "tan"
    if r > 150 and g > 140 and b < 130:
        return "cream"
    return "other"


TITLE_COLOR_FAMILIES = {
    "black": ("black",),
    "navy": ("navy",),
    "blue": ("blue", "cobalt", "royal"),
    "brown": ("brown", "chocolate", "cognac", "camel"),
    "tan": ("tan", "beige", "khaki", "sand"),
    "white": ("white", "ivory", "off-white", "off white"),
    "cream": ("cream", "ecru", "oatmeal"),
    "grey": ("grey", "gray", "charcoal", "slate", "silver"),
    "green": ("green", "olive", "forest", "sage"),
    "burgundy": ("burgundy", "oxblood", "maroon", "wine"),
    "red": ("red", "rust"),
}


def title_families(item: dict) -> set[str]:
    text = _title(item)
    found = set()
    for family, words in TITLE_COLOR_FAMILIES.items():
        if any(w in text for w in words):
            found.add(family)
    return found


def _piece_family(item: dict, slot: str) -> tuple[str, str] | None:
    """('image'|'title', family) or None."""
    look = _look(item, slot)
    if look and look.get("dominant"):
        family = rgb_family(look["dominant"])
        if family:
            return "image", family
    families = title_families(item)
    if not families:
        return None
    # Prefer a specific chromatic word over black when both appear? Keep all
    # by returning the first stable one joined only if single; if multiple,
    # pick a non-generic if present.
    preferred = [f for f in ("navy", "blue", "brown", "green", "burgundy",
                             "red", "cream", "tan", "white", "grey", "black")
                 if f in families]
    return "title", preferred[0] if preferred else next(iter(families))


def sandwiching_clash(pieces: dict) -> str | None:
    """Shoes matching the top/outer while bottoms differ.

    Ryan, on the navy puffer + black pants + navy-looking (title: black)
    trainers: "Avoid sandwiching, when the shoes match the top of your
    outfit, it is an outdated style trend."
    """
    outer_slot = "layer" if "layer" in pieces else "top"
    outer, bottom, shoes = pieces.get(outer_slot), pieces.get("bottom"), pieces.get("shoes")
    if not (outer and bottom and shoes):
        return None
    top_c = _piece_family(outer, outer_slot)
    bot_c = _piece_family(bottom, "bottom")
    shoe_c = _piece_family(shoes, "shoes")
    if not (top_c and bot_c and shoe_c):
        return None
    top_f, bot_f, shoe_f = top_c[1], bot_c[1], shoe_c[1]
    # Navy/blue are close enough to "match" as a top-and-shoes pair.
    def same(a, b):
        if a == b:
            return True
        return {a, b} <= {"navy", "blue"}
    if same(top_f, shoe_f) and not same(bot_f, top_f):
        return f"shoes {shoe_f} match {outer_slot} {top_f} around {bot_f} bottoms"
    return None


def folded_level(item: dict) -> float:
    """0..1 folded score from the cached pants cutout, else 0."""
    look = _look(item, "bottom")
    if look and look.get("folded"):
        return float(look["folded"])
    # Fall back to a stored quality score if the look helper missed it.
    score = item.get("quality") or item.get("score") or {}
    try:
        return float(score.get("folded") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def sheer_pants_clash(pieces: dict) -> str | None:
    """No sheer / thin white or cream lightweight pants.

    Ryan, on otherwise 'very solid' flannel fit: "sheer white pants like
    this are not a style and will never be."
    """
    bottom = pieces.get("bottom")
    if not bottom:
        return None
    text = _signals(bottom)
    title_hit = bool(SHEER_COLOR_RE.search(text) and SHEER_FABRIC_RE.search(text))
    look = _look(bottom, "bottom")
    image_hit = bool(look and look.get("sheer", 0) >= 0.7)
    # Very light, low-texture cutout plus a pale color word is enough
    # even without 'linen/sheer' in the title.
    pale = bool(SHEER_COLOR_RE.search(text) or "tan" in _title(bottom))
    if look and look.get("sheer", 0) >= 0.7 and pale:
        image_hit = True
    if title_hit or image_hit:
        return "sheer or thin white/cream pants"
    return None


def folded_pants_clash(pieces: dict) -> str | None:
    """Clear folded-pant photos are dropped; milder ones are deprioritized
    in the picker. Ryan: "I don't like to see folded pants."
    """
    bottom = pieces.get("bottom")
    if not bottom:
        return None
    try:
        from cutout import FOLDED_EXCLUDE
        limit = FOLDED_EXCLUDE
    except Exception:
        limit = 0.75
    if folded_level(bottom) >= limit:
        return "folded pants photo"
    return None


def undershirt_clash(pieces: dict) -> str | None:
    """A vest, sleeveless knit, jacket, overshirt, cardigan, or coat
    must have an under layer.

    Ryan: "we need an undershirt with any vest or sleeveless thing that
    isn't like beachwear"; "need undershirt for sleeveless item";
    "need undershirt" (on a corduroy jacket and on knit vests).
    """
    if "layer" in pieces and "top" in pieces:
        return None
    top = pieces.get("top") or pieces.get("layer")
    if top and needs_undershirt(top):
        return "outer needs an undershirt"
    return None



def _near_black_family(item: dict, slot: str, family: str) -> str:
    """Very dark navy on a garment photo reads as black.

    Banana Republic trousers titled 'black' came back as navy from a
    [16, 16, 48] cutout; Ryan still called that fit all black. Mid or
    titled navy stays navy so a navy knit + brown shoes is allowed.
    """
    if family != "navy":
        return family
    look = _look(item, slot)
    rgb = (look or {}).get("dominant") or []
    if len(rgb) >= 3 and max(int(rgb[0]), int(rgb[1]), int(rgb[2])) <= 60:
        return "black"
    titles = title_families(item)
    if titles == {"black"}:
        return "black"
    return family


def all_black_brown_shoes_clash(pieces: dict) -> str | None:
    """If the clothes are all black / near-black, don't pick brown shoes.

    Ryan: "if a fit is all black don't choose brown shoes."
    """
    shoe = pieces.get("shoes")
    if not shoe:
        return None
    clothing_slots = [slot for slot in ("top", "layer", "bottom") if slot in pieces]
    if len(clothing_slots) < 2:
        return None
    families = []
    for slot in clothing_slots:
        info = _piece_family(pieces[slot], slot)
        if not info:
            return None
        families.append(_near_black_family(pieces[slot], slot, info[1]))
    if not all(family == "black" for family in families):
        return None
    shoe_info = _piece_family(shoe, "shoes")
    if shoe_info and shoe_info[1] in {"brown", "tan", "burgundy", "red"}:
        return f"all-black fit with {shoe_info[1]} shoes"
    return None


def comment_sentiment(text: str) -> dict:
    """Lightweight themes from a Gallery comment for a later learner.

    Positive notes such as a 'really unique top piece' with basics
    reinforce the statement rule and are stored as-is (raw text plus
    themes). No extra picker code is driven off this.
    """
    raw = text or ""
    lower = raw.lower()
    # Don't treat "don't like" / "i don't like" as positive.
    positive = bool(
        re.search(r"\b(i like|i love|really unique|stands out|very solid|decent outfit)\b", lower)
        and not re.search(r"\b(don't like|do not like|hate)\b", lower)
    )
    themes = []
    if re.search(r"unique|stands out", lower):
        themes.append("unique_piece")
    if re.search(r"keep .{0,10}rest basic|rest of the fit should be more boring", lower):
        themes.append("keep_rest_basic")
    if re.search(r"undershirt|sleeveless|vest", lower):
        themes.append("undershirt")
    if re.search(r"all black|brown shoes", lower):
        themes.append("all_black_brown_shoes")
    return {"positive": positive, "themes": themes, "raw": raw}


def item_features(slot: str, item: dict) -> dict:
    look = _look(item, slot)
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
        "statement": is_statement_piece(item, slot),
        "quiet_solid": is_quiet_solid(item, slot),
        "colors": {
            "earth": _hits(_title(item), EARTH_WORDS),
            "strong_warm": _hits(_title(item), STRONG_WARM),
            "strong_cool": _hits(_title(item), STRONG_COOL),
            "neutral": _hits(_title(item), NEUTRAL_WORDS),
            "family": (_piece_family(item, slot) or (None, None))[1],
        },
        "look": {
            "folded": (look or {}).get("folded"),
            "sheer": (look or {}).get("sheer"),
            "dominant": (look or {}).get("dominant"),
        } if look else {},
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
        "statement": statement_clash(pieces),
        "tailoring": tailoring_clash(pieces),
        "sandwiching": sandwiching_clash(pieces),
        "sheer_pants": sheer_pants_clash(pieces),
        "folded_pants": folded_pants_clash(pieces),
        "undershirt": undershirt_clash(pieces),
        "all_black_brown_shoes": all_black_brown_shoes_clash(pieces),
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
    if statement_clash(pieces):
        reasons.append("statement")
    if tailoring_clash(pieces):
        reasons.append("tailoring")
    if sandwiching_clash(pieces):
        reasons.append("sandwiching")
    if sheer_pants_clash(pieces):
        reasons.append("sheer_pants")
    if folded_pants_clash(pieces):
        reasons.append("folded_pants")
    if undershirt_clash(pieces):
        reasons.append("undershirt")
    if all_black_brown_shoes_clash(pieces):
        reasons.append("all_black_brown_shoes")
    return reasons


def passes(pieces: dict) -> bool:
    return not drop_reasons(pieces)
