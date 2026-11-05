"""Style domain knowledge: brands and vocabulary that define each style.

Populated from community sources (Reddit style guides and similar). The
vision prompts embed this text inline on every call, and retrieval adds
the brands as extra queries. To add a style, add an entry here.
"""

STYLE_DATA = {
    "Dark Academia": {
        "brands": [
            "ralph lauren", "harris tweed", "barbour", "brooks brothers",
            "london fog", "j.crew", "banana republic", "charles tyrwhitt",
            "l.l. bean", "lands' end", "uniqlo", "bass", "florsheim",
            "clarks", "allen edmonds",
        ],
        # Searched per generate, so keep this short; the rest of the
        # brand list still calibrates the vision prompts.
        "query_brands": [
            "ralph lauren", "harris tweed", "barbour",
            "brooks brothers", "london fog", "florsheim", "bass",
        ],
        "style_words": (
            "tweed, herringbone, houndstooth, corduroy, oxford cloth, "
            "flannel, cable knit, pleated wool trousers, elbow patches, "
            "muted earth tones in brown, burgundy, forest green, navy, charcoal"
        ),
    },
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
