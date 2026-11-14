"""Which tops can be layered, and how.

Every top is classified into a garment kind from its title, its Depop
category, the search query that found it, and the vision reason when
one exists. Only pairs people actually wear are allowed:

- blazer / suit jacket over a dress shirt
- long coat (overcoat, topcoat, trench) over a blazer, dress shirt or knit
- open overshirt (flannel, camp, denim shirt) over a plain tee
- open jacket (denim / chore / trucker) over a plain tee

Closed outerwear (puffers, hoodies, fleeces, parkas...) never gets an
inner layer, and a garment we cannot classify is never layered.
"""

import re

# Checked in order; the first kind with a matching pattern wins, so the
# specific outerwear words come before the generic ones.
KIND_PATTERNS: list[tuple[str, str]] = [
    ("closed_outer", r"puffer|nuptse|down jacket|parka|anorak|windbreaker|"
                     r"fleece|hoodie|hooded|sweatshirt|crewneck sweatshirt|"
                     r"quarter[- ]zip|1/4 zip|zip[- ]up|track ?jacket|"
                     r"bomber|varsity|rain ?jacket|shell jacket|softshell|"
                     r"gilet|puffy|insulated|ski jacket|coach(es)? jacket"),
    ("long_coat", r"overcoat|over coat|topcoat|top coat|trench|car coat|"
                  r"chesterfield|duster|long coat|longline coat|wool coat|"
                  r"camel coat|mac coat|maxi coat"),
    ("blazer", r"blazer|sport ?coat|suit jacket|tailored jacket|"
               r"(?<!track)(?<!swim)(?<!jump)(?<!tracksuit )\bsuit\b|tuxedo|"
               r"dinner jacket"),
    ("overshirt", r"flannel|plaid|tartan|check(ed)? shirt|camp collar|"
                  r"camp shirt|bowling|hawaiian|aloha|denim shirt|chambray|"
                  r"western shirt|overshirt|shacket|shirt jacket|work shirt|"
                  r"cuban collar"),
    ("open_jacket", r"denim jacket|jean jacket|trucker|chore|work jacket|"
                    r"barn jacket|harrington|leather jacket|suede jacket"),
    ("knit", r"sweater|jumper|cardigan|knit|turtleneck|roll ?neck|"
             r"mock ?neck|pullover"),
    ("dress_shirt", r"dress shirt|oxford|button[- ]?down|button[- ]?up|"
                    r"formal shirt|poplin|pinstripe|french cuff"),
    ("tee", r"t-shirt|tshirt|\btee\b|tees\b"),
]
_COMPILED = [(kind, re.compile(pattern)) for kind, pattern in KIND_PATTERNS]

# Depop's aria-label titles are often generic ("men's multi colour
# shirt" can be a camo raglan tee), so a bare "shirt" counts only as a
# dress shirt, and only when it is a plain white or light-blue one.
PLAIN_SHIRT_RE = re.compile(r"\bshirt\b")
DRESSY_RE = re.compile(r"^[^,]*\b(white|light blue|blue and white)\b(?: and \w+)? shirt\b")
# Anything that is not a top at all never layers (e.g. "Nike Blazer Low").
NOT_A_TOP_RE = re.compile(r"sneaker|trainer|shoe|boot|loafer|\blow\b|\bmid\b|"
                          r"jeans|trousers|pants|shorts|skirt|\bbag\b|hat|cap\b")
PLAIN_TEE_RE = re.compile(r"plain|blank|basic|white|black|grey|gray|"
                          r"cream|navy|essential|pocket")
GRAPHIC_RE = re.compile(r"graphic|band|tour|print|logo|vintage tee")

# outer kind -> inner kinds it can be worn over
PAIRS: dict[str, tuple[str, ...]] = {
    "blazer": ("dress_shirt",),
    "long_coat": ("blazer", "dress_shirt", "knit"),
    "overshirt": ("tee",),
    "open_jacket": ("tee",),
}
OUTER_KINDS = set(PAIRS)
INNER_KINDS = {inner for inners in PAIRS.values() for inner in inners}

# How far each outer garment opens over its inner layer when composited.
OPEN_STYLE = {
    "blazer": "v",         # narrow V from the lapels, shirt at collar
    "long_coat": "open",   # coat hangs open, inner shows down the front
    "overshirt": "open",
    "open_jacket": "open",
}


def _text(item: dict) -> str:
    parts = (item.get("title"), item.get("category"), item.get("query"),
             item.get("vision_reason"))
    return " ".join(p for p in parts if p).lower()


def classify(item: dict) -> str | None:
    """Garment kind for a top, or None when it can't be told."""
    title = (item.get("title") or "").lower()
    text = _text(item)
    if NOT_A_TOP_RE.search(title):
        return None
    # The listing's own words beat the query that found it.
    for source in (title, text):
        for kind, pattern in _COMPILED:
            if pattern.search(source):
                return kind
    if PLAIN_SHIRT_RE.search(title) and DRESSY_RE.search(title):
        return "dress_shirt"
    return None


def is_plain_tee(item: dict) -> bool:
    title = (item.get("title") or "").lower()
    return not GRAPHIC_RE.search(title) and bool(PLAIN_TEE_RE.search(title))


def can_layer(outer: dict, inner: dict) -> bool:
    outer_kind, inner_kind = classify(outer), classify(inner)
    if outer_kind not in PAIRS or inner_kind not in PAIRS[outer_kind]:
        return False
    if inner_kind == "tee" and not is_plain_tee(inner):
        return False
    return True


def open_style(outer: dict) -> str:
    return OPEN_STYLE.get(classify(outer) or "", "open")


def assign_layers(outfits: list[dict], top_pool: list[dict], used: set[str]) -> None:
    """Add a realistic layer to outfits that can take one. A top that is
    an outer kind gets an inner piece under it; an inner-kind top gets an
    outer piece over it. Only unused real listings from the pool are
    used, and they join `used`. Everything else is left alone."""
    for outfit in outfits:
        pieces = outfit["outfit"]
        top = pieces.get("top")
        if not top or "layer" in pieces:
            continue
        kind = classify(top)
        match = None
        for candidate in top_pool:
            url = candidate.get("url")
            if url in used or url == top.get("url"):
                continue
            if kind in OUTER_KINDS and can_layer(top, candidate):
                match, outer, inner = candidate, top, candidate
                break
            if kind in INNER_KINDS and can_layer(candidate, top):
                match, outer, inner = candidate, candidate, top
                break
        if match is None:
            continue
        used.add(match["url"])
        rebuilt = {"top": inner, "layer": outer}
        rebuilt.update({k: v for k, v in pieces.items() if k != "top"})
        outfit["outfit"] = rebuilt
