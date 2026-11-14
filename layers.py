"""Which tops can be layered, and how.

Every top is classified into a garment kind from its title and Depop
category only — never the search query. Only pairs people actually
wear are allowed:

- blazer / suit jacket over a dress shirt
- long coat (overcoat, topcoat, trench) over a blazer, dress shirt or knit
- open overshirt (flannel, camp, denim shirt) over a plain tee
- open jacket (denim / chore / trucker) over a plain tee

Closed outerwear (puffers, hoodies, fleeces, parkas...) never gets an
inner layer, and a garment we cannot classify is never layered.
"""

import re

from slots import TOP_KINDS, classify_slot, garment_kind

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



def classify(item: dict) -> str | None:
    """Garment kind for a top, or None when it can't be told.

    Uses the listing title and Depop category only — never the search
    query or a vision caption. A boho shirt is not a dress shirt just
    because it was found by a "button up shirt" search.
    """
    slot = classify_slot(item)
    if slot is not None and slot != "top":
        return None
    kind = garment_kind(item)
    if kind in TOP_KINDS:
        return kind
    return None


PLAIN_TEE_RE = re.compile(r"plain|blank|basic|white|black|grey|gray|"
                          r"cream|navy|essential|pocket")
GRAPHIC_RE = re.compile(r"graphic|band|tour|print|logo|vintage tee")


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
