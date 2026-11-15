"""Which tops can be layered, and how.

Classification uses the listing title, Depop category, and listing-URL
slug — never the search query. A title of "jumper" whose slug says
"sweater-vest" is a vest. Sleeveless knits are also detected from the
cutout (armhole width profile).

Pairs people actually wear:

- blazer / suit jacket over a long-sleeve dress shirt
- long coat (overcoat, topcoat, trench) over a blazer, dress shirt or knit
- sweater vest / sleeveless knit over a dress shirt (Dark Academia) or
  a plain tee / long-sleeve tee (street). Ryan: "we need an undershirt
  with any vest or sleeveless thing that isn't like beachwear."
- cardigan, overshirt, or open jacket over a plain tee, henley, or
  button-up, per formality
- vest/jacket/coat outers must be built with that undershirt so the
  Gallery hover slide-aside can show it

Closed outerwear (puffers, hoodies, fleeces, parkas...) does not
require a visible undershirt. Beachwear, tanks, and swim are exempt.
"""

import re

from slots import TOP_KINDS, classify_slot, garment_kind, listing_signals

# outer kind -> inner kinds it can be worn over
PAIRS: dict[str, tuple[str, ...]] = {
    "blazer": ("dress_shirt",),
    "long_coat": ("blazer", "dress_shirt", "knit"),
    "overshirt": ("tee", "henley", "dress_shirt"),
    "open_jacket": ("tee", "henley", "dress_shirt"),
    "vest": ("dress_shirt", "tee", "henley"),
    "cardigan": ("dress_shirt", "tee", "henley"),
}
OUTER_KINDS = set(PAIRS)
INNER_KINDS = {inner for inners in PAIRS.values() for inner in inners}

# How far each outer garment opens over its inner layer when composited.
OPEN_STYLE = {
    "blazer": "v",         # narrow V from the lapels, shirt at collar
    "long_coat": "open",   # coat hangs open, inner shows down the front
    "overshirt": "open",
    "open_jacket": "open",
    "vest": "v",
    "cardigan": "open",
}

VEST_RE = re.compile(
    r"sweater[- ]?vest|jumper vest|knit vest|sleeveless|(?<![a-z])vests?(?![a-z])",
    re.I,
)
BEACHWEAR_RE = re.compile(
    r"\b(beach|swim|swimming|swimwear|bathing|tank tops?|tanktop|"
    r"rash ?guard|boardshorts?)\b",
    re.I,
)
# Jackets/coats that still need a visible undershirt when the kind is
# unknown (e.g. "tan corduroy jacket"). Closed puffers/hoodies are out.
OUTER_WORD_RE = re.compile(
    r"\b(jackets?|coats?|overshirts?|cardigans?|blazers?|sport ?coats?)\b",
    re.I,
)
CLOSED_OUTER_RE = re.compile(
    r"puffer|nuptse|parka|hoodie|fleece|anorak|windbreaker|down jacket",
    re.I,
)


def _signals(item: dict) -> str:
    return listing_signals(item)


def is_beachwear(item: dict) -> bool:
    return bool(BEACHWEAR_RE.search(_signals(item)))


def is_vest(item: dict) -> bool:
    """Sweater vest or sleeveless knit, from title/URL or the cutout."""
    if is_beachwear(item):
        return False
    if VEST_RE.search(_signals(item)):
        return True
    if garment_kind(item) == "vest":
        return True
    # A titled t-shirt or button-up is not a vest just because the
    # cutout shows short sleeves or a cropped armhole. Cutout
    # sleeveless is for ambiguous titles like "jumper".
    if garment_kind(item) in {"tee", "dress_shirt", "polo", "henley"}:
        return False
    try:
        from cutout import item_cutout_look
        look = item_cutout_look(item, "top") or item_cutout_look(item, "layer")
    except Exception:
        look = None
    return bool(look and (look.get("sleeveless") or 0) >= 0.5)


def classify(item: dict) -> str | None:
    """Garment kind for a top, or None when it can't be told.

    Uses the listing title, category, and URL slug — never the search
    query or a vision caption. A boho shirt is not a dress shirt just
    because it was found by a "button up shirt" search. A "jumper"
    whose slug or cutout says vest is a vest.
    """
    slot = classify_slot(item)
    if slot is not None and slot != "top":
        return None
    if is_vest(item):
        return "vest"
    kind = garment_kind(item)
    if kind in TOP_KINDS:
        return kind
    return None


def resolved_kind(item: dict) -> str | None:
    """Like classify(), but also allowed for already-slotted tops."""
    if is_vest(item):
        return "vest"
    return classify(item) or garment_kind(item)


def needs_undershirt(item: dict) -> bool:
    """Ryan: any vest or sleeveless thing (except beachwear), and any
    jacket / overshirt / cardigan / coat, must have an under layer."""
    if is_beachwear(item):
        return False
    kind = resolved_kind(item)
    if kind == "closed_outer" or (kind and CLOSED_OUTER_RE.search(_signals(item))):
        return False
    if kind in OUTER_KINDS or is_vest(item):
        return True
    text = _signals(item)
    if OUTER_WORD_RE.search(text) and kind not in {
        "tee", "dress_shirt", "polo", "henley", "knit",
    }:
        return True
    return False


PLAIN_TEE_RE = re.compile(r"plain|blank|basic|white|black|grey|gray|"
                          r"cream|navy|essential|pocket")
GRAPHIC_RE = re.compile(r"graphic|band|tour|print|logo|vintage tee")


def is_plain_tee(item: dict) -> bool:
    title = (item.get("title") or "").lower()
    return not GRAPHIC_RE.search(title) and bool(PLAIN_TEE_RE.search(title))


def can_layer(outer: dict, inner: dict) -> bool:
    outer_kind = resolved_kind(outer)
    inner_kind = resolved_kind(inner)
    allowed = PAIRS.get(outer_kind or "")
    if not allowed:
        # Unclassified jacket/coat that still needs an undershirt.
        if needs_undershirt(outer):
            allowed = ("dress_shirt", "tee", "henley")
        else:
            return False
    # Tailored coats stay on a dress shirt (existing tailoring rule).
    if outer_kind == "blazer":
        allowed = ("dress_shirt",)
    if inner_kind not in allowed:
        return False
    if inner_kind == "tee" and not is_plain_tee(inner):
        return False
    return True


def open_style(outer: dict) -> str:
    return OPEN_STYLE.get(classify(outer) or resolved_kind(outer) or "", "open")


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
            if (kind in OUTER_KINDS or needs_undershirt(top)) and can_layer(top, candidate):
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
