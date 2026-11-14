"""Style domain knowledge: brands, formulas, and a short vocabulary.

Formulas are used to *propose* outfits, not as hard style gates. The
five stylist filters still have to pass. To add a style, add an entry
here (brands, formulas, and optional palette notes).
"""

from __future__ import annotations

STYLE_DATA: dict[str, dict] = {
    "Dark Academia": {
        "brands": [
            "ralph lauren", "harris tweed", "barbour", "brooks brothers",
            "london fog", "j.crew", "banana republic", "charles tyrwhitt",
            "l.l. bean", "lands' end", "uniqlo", "bass", "florsheim",
            "clarks", "allen edmonds",
        ],
        "query_brands": [
            "ralph lauren", "harris tweed", "barbour",
            "brooks brothers", "london fog", "florsheim", "bass",
        ],
        "style_words": (
            "tweed, herringbone, houndstooth, corduroy, oxford cloth, "
            "flannel, cable knit, pleated wool trousers, elbow patches, "
            "muted earth tones in brown, burgundy, forest green, navy, charcoal"
        ),
        "formality": (3, 5),
        "formulas": [
            {
                "id": "da-blazer",
                "slots": {
                    "layer": {"kinds": ["blazer"]},
                    "top": {"kinds": ["dress_shirt"]},
                    "bottom": {"kinds": ["trouser", "chino"]},
                    "shoes": {"kinds": ["loafer", "oxford", "brogue", "derby"]},
                },
            },
            {
                "id": "da-vest",
                "slots": {
                    "layer": {"kinds": ["vest"]},
                    "top": {"kinds": ["dress_shirt"]},
                    "bottom": {"kinds": ["trouser", "chino"]},
                    "shoes": {"kinds": ["loafer", "oxford", "brogue", "derby"]},
                },
            },
            {
                "id": "da-cardigan",
                "slots": {
                    "layer": {"kinds": ["cardigan"]},
                    "top": {"kinds": ["dress_shirt"]},
                    "bottom": {"kinds": ["trouser", "chino"]},
                    "shoes": {"kinds": ["loafer", "oxford", "brogue", "derby"]},
                },
            },
            {
                "id": "da-knit",
                "slots": {
                    "top": {"kinds": ["knit"]},
                    "bottom": {"kinds": ["trouser", "chino"]},
                    "shoes": {"kinds": ["loafer", "oxford", "brogue", "derby", "boot"]},
                },
            },
            {
                "id": "da-coat",
                "slots": {
                    "layer": {"kinds": ["long_coat"]},
                    "top": {"kinds": ["blazer", "knit", "dress_shirt"]},
                    "bottom": {"kinds": ["trouser", "chino"]},
                    "shoes": {"kinds": ["loafer", "oxford", "brogue", "derby", "boot"]},
                },
            },
            {
                "id": "da-shirt",
                "slots": {
                    "top": {"kinds": ["dress_shirt", "polo"]},
                    "bottom": {"kinds": ["trouser", "chino"]},
                    "shoes": {"kinds": ["loafer", "oxford", "brogue", "derby"]},
                },
            },
        ],
    },
    "Streetwear": {
        "brands": [
            "the north face", "stüssy", "stussy", "new balance", "nike",
            "adidas", "carhartt", "dickies", "fear of god", "supreme",
            "champion", "converse",
        ],
        "query_brands": [
            "the north face", "stussy", "new balance", "carhartt", "dickies",
        ],
        "style_words": (
            "graphic tees, baggy cargos, work pants, puffers, hoodies, "
            "sneakers, oversized silhouettes, black, grey, earth tones "
            "with one accent"
        ),
        "formality": (1, 2),
        "formulas": [
            {
                "id": "sw-tee",
                "slots": {
                    "top": {"kinds": ["tee"]},
                    "bottom": {"kinds": ["jean", "cargo", "jogger"]},
                    "shoes": {"kinds": ["sneaker"]},
                },
            },
            {
                "id": "sw-vest",
                "slots": {
                    "layer": {"kinds": ["vest"]},
                    "top": {"kinds": ["tee"]},
                    "bottom": {"kinds": ["jean", "cargo"]},
                    "shoes": {"kinds": ["sneaker"]},
                },
            },
            {
                "id": "sw-flannel",
                "slots": {
                    "layer": {"kinds": ["overshirt"]},
                    "top": {"kinds": ["tee"]},
                    "bottom": {"kinds": ["jean", "cargo"]},
                    "shoes": {"kinds": ["sneaker", "boot"]},
                },
            },
            {
                "id": "sw-puffer",
                "slots": {
                    "top": {"kinds": ["closed_outer"]},
                    "bottom": {"kinds": ["jean", "cargo", "jogger"]},
                    "shoes": {"kinds": ["sneaker"]},
                },
            },
            {
                "id": "sw-overshirt",
                "slots": {
                    "layer": {"kinds": ["overshirt", "open_jacket"]},
                    "top": {"kinds": ["tee", "henley"]},
                    "bottom": {"kinds": ["jean", "cargo"]},
                    "shoes": {"kinds": ["sneaker", "boot"]},
                },
            },
        ],
    },
}

# When both of Ryan's styles are selected, prefer these intentional mixes
# before falling through to each style's own formulas.
COMBO_FORMULAS = [
    {
        "id": "combo-smart-street",
        "slots": {
            "layer": {"kinds": ["blazer"]},
            "top": {"kinds": ["tee"]},
            "bottom": {"kinds": ["trouser", "chino", "jean"]},
            "shoes": {"kinds": ["sneaker"]},
        },
    },
    {
        "id": "combo-vest-jean",
        "slots": {
            "layer": {"kinds": ["vest", "cardigan"]},
            "top": {"kinds": ["tee", "dress_shirt"]},
            "bottom": {"kinds": ["jean"]},
            "shoes": {"kinds": ["loafer", "boot", "sneaker"]},
        },
    },
    {
        "id": "combo-knit-jean",
        "slots": {
            "top": {"kinds": ["knit"]},
            "bottom": {"kinds": ["jean"]},
            "shoes": {"kinds": ["loafer", "boot", "sneaker"]},
        },
    },
    {
        "id": "combo-utility",
        "slots": {
            "layer": {"kinds": ["open_jacket", "long_coat"]},
            "top": {"kinds": ["tee", "dress_shirt", "henley"]},
            "bottom": {"kinds": ["trouser", "chino", "jean"]},
            "shoes": {"kinds": ["loafer", "boot", "sneaker"]},
        },
    },
]

# Last-resort formula: any classified top/bottom/shoes, still filtered.
GENERIC_FORMULA = {
    "id": "basic-3",
    "slots": {"top": {}, "bottom": {}, "shoes": {}},
}


def style_brands(style: str) -> list[str]:
    return STYLE_DATA.get(style, {}).get("query_brands", [])


def style_context(style: str) -> str:
    """One string of style knowledge to embed in vision prompts."""
    data = STYLE_DATA.get(style)
    if not data:
        return ""
    return (
        f"Style reference - brands: {', '.join(data['brands'])}. "
        f"Signature elements: {data['style_words']}."
    )


def formulas_for(styles: list[str] | None) -> list[dict]:
    """Formulas to try, most specific first, generic last.

    Combo formulas lead when both Dark Academia and Streetwear are
    selected. Unknown styles still get the generic 3-piece formula so
    a generate can return something, subject to the stylist filters.
    """
    styles = list(styles or [])
    found: list[dict] = []
    seen: set[str] = set()

    def add(formula: dict) -> None:
        ident = formula.get("id") or ""
        if ident in seen:
            return
        seen.add(ident)
        found.append(formula)

    named = {s.lower() for s in styles}
    if "dark academia" in named and "streetwear" in named:
        for formula in COMBO_FORMULAS:
            add(formula)
    for style in styles:
        for formula in STYLE_DATA.get(style, {}).get("formulas") or []:
            add(formula)
    add(GENERIC_FORMULA)
    return found
