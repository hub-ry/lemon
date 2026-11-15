"""Classify a listing into an outfit slot and a garment kind.

Sources are the listing's own title, Depop category, and brand name.
The search query that found the item is never consulted: a blazer that
appeared in a loafers search is still a top, and a boho shirt is not a
dress shirt just because the query said "button up."
"""

from __future__ import annotations

import re


def _words(*parts: str) -> tuple[str, ...]:
    return parts


# Footwear is checked first so "Polo Ralph Lauren loafers" and "Nike
# Blazer Low" never land in the top slot.
SHOE_WORDS = _words(
    "shoe", "shoes", "boot", "boots", "loafer", "loafers",
    "sneaker", "sneakers", "trainer", "trainers", "oxford", "oxfords",
    "brogue", "brogues", "derby", "derbies", "sandal", "sandals",
    "slipper", "slippers", "heel", "heels", "dunk", "dunks",
    "mule", "mules", "pump", "pumps", "yeezy", "yeezys",
    "cleat", "cleats", "wedge", "wedges", "espadrille", "espadrilles",
)
BOTTOM_WORDS = _words(
    "jean", "jeans", "trouser", "trousers", "pant", "pants",
    "chino", "chinos", "short", "shorts", "cargo", "cargos",
    "skirt", "skirts", "slack", "slacks", "jogger", "joggers",
    "sweatpant", "sweatpants", "legging", "leggings",
    "overall", "overalls", "tracksuit", "tracksuits",
)
TOP_WORDS = _words(
    "top", "tops", "shirt", "shirts", "tee", "tees", "t-shirt", "t-shirts",
    "tshirt", "tshirts", "blazer", "blazers", "jacket", "jackets",
    "sweater", "sweaters", "knit", "knits", "vest", "vests",
    "coat", "coats", "hoodie", "hoodies", "cardigan", "cardigans",
    "turtleneck", "turtlenecks", "polo", "polos", "fleece", "fleeces",
    "shell", "crewneck", "crewnecks", "jumper", "jumpers",
    "gilet", "gilets", "sweatshirt", "sweatshirts", "puffer", "puffers",
    "parka", "parkas", "flannel", "flannels", "overshirt", "overshirts",
    "shacket", "shackets", "anorak", "windbreaker", "windbreakers",
    "blouse", "blouses", "tank", "tanks", "camisole", "hoodie",
    "peacoat", "overcoat", "overcoats", "trench", "trenches",
)
ACCESSORY_WORDS = _words(
    "hat", "hats", "cap", "caps", "beanie", "beanies", "bag", "bags",
    "belt", "belts", "watch", "watches", "sunglasses", "necklace",
    "necklaces", "scarf", "scarves", "tie", "ties",
)

_SHOE_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in SHOE_WORDS) + r")\b", re.I)
_BOTTOM_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in BOTTOM_WORDS) + r")\b", re.I)
_TOP_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in TOP_WORDS) + r")\b", re.I)
_ACC_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in ACCESSORY_WORDS) + r")\b", re.I)
# Sneaker models that use "blazer" or "low"/"mid" without a shoe word.
_SNEAKER_MODEL_RE = re.compile(
    r"blazer\s*(low|mid|high)|nike\s+blazer|(?:air\s+)?jordan|\bdunks?\b",
    re.I,
)
# "oxford" is a shoe, but "oxford shirt" / "oxford button down" is a top.
_OXFORD_SHIRT_RE = re.compile(
    r"oxford\s+(cloth|shirt|button)|button[- ]?down|oxford cloth",
    re.I,
)


def listing_text(item: dict) -> str:
    """Title, category, and brand only — never the search query."""
    parts = (item.get("title"), item.get("category"), item.get("brand"))
    return " ".join(p for p in parts if p)


def listing_slug(item: dict) -> str:
    """Words from the listing URL path, never the search query string."""
    url = item.get("url") or ""
    path = url.split("?", 1)[0]
    # Depop slugs often carry words the title dropped (tartan, puffer, flannel).
    return re.sub(r"[/_-]+", " ", path).strip()


def listing_signals(item: dict) -> str:
    """Title, category, brand, and listing-URL slug — never the search query."""
    return " ".join(p for p in (listing_text(item), listing_slug(item)) if p)


def classify_slot(item: dict | str) -> str | None:
    """Return top, bottom, shoes, or accessory; None when unknown."""
    if isinstance(item, str):
        item = {"title": item}
    text = listing_text(item)
    if not text.strip():
        return None
    shoe_hit = _SHOE_RE.search(text) or _SNEAKER_MODEL_RE.search(text)
    # "Jordan puffer jacket" is a jacket, even though Jordan is also a
    # sneaker model. "Nike Blazer Low" stays a shoe via _SNEAKER_MODEL_RE
    # when there is no outerwear word (or only the blazer-model phrase).
    outer_not_sneaker = re.search(
        r"puffer|parka|hoodie|fleece|cardigan|sweater|jumper|"
        r"coat|overshirt|t-shirt|\btees?\b",
        text,
        re.I,
    ) or (
        re.search(r"\bjackets?\b", text, re.I)
        and not re.search(r"blazer\s*(low|mid|high)|nike\s+blazer", text, re.I)
    )
    if shoe_hit and not outer_not_sneaker and not (
        _OXFORD_SHIRT_RE.search(text)
        and not re.search(r"\boxfords\b|loafer|sneaker|trainer|boot|heel", text, re.I)
    ):
        return "shoes"
    if _BOTTOM_RE.search(text):
        return "bottom"
    if _TOP_RE.search(text):
        return "top"
    if _ACC_RE.search(text):
        return "accessory"
    return None


def classify_keyword(keyword: str) -> str:
    """Slot a search query belongs to. For planning jobs, not listings."""
    slot = classify_slot({"title": keyword})
    return slot if slot in {"top", "bottom", "shoes"} else "top"


# Kind patterns, specific first. Checked against title then category.
_KIND_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("closed_outer", re.compile(
        r"puffer|nuptse|down jacket|parka|anorak|windbreaker|"
        r"fleece|hoodie|hooded|sweatshirt|crewneck sweatshirt|"
        r"quarter[- ]zip|1/4 zip|zip[- ]up|track ?jacket|"
        r"bomber|varsity|rain ?jacket|shell jacket|softshell|"
        r"gilet|puffy|insulated|ski jacket|coach(es)? jacket",
        re.I,
    )),
    ("long_coat", re.compile(
        r"overcoat|over coat|topcoat|top coat|trench|car coat|"
        r"chesterfield|duster|long coat|longline coat|wool coat|"
        r"camel coat|mac coat|maxi coat|peacoat|pea coat",
        re.I,
    )),
    ("blazer", re.compile(
        r"blazer|sport ?coat|suit jacket|tailored jacket|"
        r"tailored jackets|(?<!track)(?<!swim)(?<!jump)(?<!tracksuit )\bsuits?\b|"
        r"tuxedo|dinner jacket",
        re.I,
    )),
    ("overshirt", re.compile(
        r"flannel|plaid|tartan|check(ed)? shirt|camp collar|"
        r"camp shirt|bowling|hawaiian|aloha|denim shirt|chambray|"
        r"western shirt|overshirt|shacket|shirt jacket|work shirt|"
        r"cuban collar",
        re.I,
    )),
    ("open_jacket", re.compile(
        r"denim jacket|jean jacket|trucker|chore|work jacket|"
        r"barn jacket|harrington|leather jacket|suede jacket",
        re.I,
    )),
    ("vest", re.compile(
        r"sweater[- ]?vest|jumper vest|knit vest|sleeveless|"
        r"(?<![a-z])vests?(?![a-z])",
        re.I,
    )),
    ("cardigan", re.compile(r"\bcardigans?\b", re.I)),
    ("knit", re.compile(
        r"sweater|jumper|knit|turtleneck|roll ?neck|"
        r"mock ?neck|pullover",
        re.I,
    )),
    ("dress_shirt", re.compile(
        r"dress shirt|oxford|button[- ]?down|button[- ]?up|"
        r"formal shirt|poplin|pinstripe|french cuff",
        re.I,
    )),
    ("polo", re.compile(r"\bpolos?\b", re.I)),
    ("henley", re.compile(r"\bhenleys?\b", re.I)),
    ("tee", re.compile(r"t-shirt|tshirt|\btee\b|tees\b|long[- ]sleeve tee", re.I)),
    ("cargo", re.compile(r"\bcargos?\b", re.I)),
    ("jogger", re.compile(r"jogger|sweatpant|tracksuit", re.I)),
    ("chino", re.compile(r"\bchinos?\b", re.I)),
    ("jean", re.compile(r"\bjeans?\b", re.I)),
    ("trouser", re.compile(r"trouser|slacks|\bpants?\b", re.I)),
    ("short", re.compile(r"\bshorts?\b", re.I)),
    ("loafer", re.compile(r"\bloafers?\b|weejun", re.I)),
    ("oxford", re.compile(r"\boxfords?\b", re.I)),
    ("brogue", re.compile(r"\bbrogues?\b", re.I)),
    ("derby", re.compile(r"\bderb(?:y|ies)\b", re.I)),
    ("boot", re.compile(r"\bboots?\b", re.I)),
    ("sneaker", re.compile(
        r"sneaker|trainer|dunk|yeezy|jordan|\bdunks?\b", re.I,
    )),
]

PLAIN_SHIRT_RE = re.compile(r"\bshirt\b", re.I)
DRESSY_SHIRT_RE = re.compile(
    r"^[^,]*\b(white|light blue|blue and white)\b(?: and \w+)? shirts?\b",
    re.I,
)

TOP_KINDS = {
    "closed_outer", "long_coat", "blazer", "overshirt", "open_jacket",
    "vest", "cardigan", "knit", "dress_shirt", "polo", "henley", "tee",
}
BOTTOM_KINDS = {"cargo", "jogger", "chino", "jean", "trouser", "short"}
SHOE_KINDS = {"loafer", "oxford", "brogue", "derby", "boot", "sneaker"}


def garment_kind(item: dict | str) -> str | None:
    """Fine-grained kind from title and category, never the query."""
    if isinstance(item, str):
        item = {"title": item}
    title = item.get("title") or ""
    category = item.get("category") or ""
    slot = classify_slot(item)
    allowed = None
    if slot == "shoes":
        allowed = SHOE_KINDS
    elif slot == "bottom":
        allowed = BOTTOM_KINDS
    elif slot == "top":
        allowed = TOP_KINDS
    # Specific kinds first (vest before jumper/knit), each checked in
    # the title, then category, then the listing URL slug. Never the
    # search query or a vision caption. This way a title of "jumper"
    # with a "sweater-vest" slug is a vest, not a knit.
    for kind, pattern in _KIND_PATTERNS:
        if allowed is not None and kind not in allowed:
            continue
        for source in (title, category, listing_slug(item)):
            if not source:
                continue
            if pattern.search(source):
                # "Nike Blazer Low" is a sneaker, not a blazer.
                if kind == "blazer" and (
                    _SHOE_RE.search(source) or _SNEAKER_MODEL_RE.search(source)
                ):
                    return "sneaker"
                return kind
    if PLAIN_SHIRT_RE.search(title) and DRESSY_SHIRT_RE.search(title):
        return "dress_shirt"
    return None
