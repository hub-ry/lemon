"""Assemble a three-piece outfit by picking the best-scoring listing from
each of three dynamically built Depop searches."""

import json
import random
import re
import time

from search import last_batch_stats, search_listings, search_listings_many, similar_items
from style_data import style_brands
from vision import (
    VISION_OUTFIT_BUDGET,
    VISION_RERANK_BUDGET,
    clear_vision_budget,
    rank_outfits,
    rerank_pool,
    start_vision_budget,
)

# Outfit slot -> garment word used in the search query.
GARMENTS = {
    "top": "top",
    "bottom": "jeans",
    "shoes": "shoes",
}

# Tier-2 fallback: the category with a generic vintage keyword.
VINTAGE_FALLBACKS = {
    "top": "vintage blazer",
    "jeans": "vintage trousers",
    "shoes": "vintage oxfords",
}

# Garment words used to route Pinterest keywords into outfit slots.
GARMENT_WORDS = {
    "top": ("top", "shirt", "tee", "blazer", "jacket", "sweater", "knit",
            "vest", "coat", "scarf", "hoodie", "cardigan", "sleeve", "mesh",
            "layer", "turtleneck", "polo", "fleece", "shell", "crewneck"),
    "bottom": ("jeans", "pants", "trousers", "skirt", "shorts", "cargo"),
    "shoes": ("shoes", "boots", "sneakers", "heels", "loafers", "slippers",
              "sandals", "trainers"),
}

# Garment word -> outfit slot, for tagging items from _slot_pool.
GARMENT_TO_SLOT = {garment: slot for slot, garment in GARMENTS.items()}


def _tag_items(
    items: list[dict], query: str, slot: str, style: str | None = None
) -> list[dict]:
    """Record the query that produced each item, so rules can rely on
    provenance instead of titles."""
    for item in items:
        item["query"] = query
        item["slot"] = slot
        if style:
            item["style"] = style
    return items


# Fallback queries per style. Every style carries at least two base-layer
# tops plus outerwear, a bottom, and shoes; queries are routed to slots by
# their garment words.
STYLE_MAP = {
    "Gorpcore": [
        "gorpcore graphic tee",
        "gorpcore mesh base layer",
        "gorpcore fleece jacket",
        "gorpcore cargo pants",
        "gorpcore trail sneakers",
    ],
    "Office Siren": [
        "office siren fitted turtleneck",
        "office siren camisole top",
        "office siren blazer",
        "office siren pencil skirt",
        "office siren kitten heels",
    ],
    "Dark Academia": [
        "dark academia button up shirt",
        "dark academia sweater vest",
        "dark academia blazer",
        "dark academia trousers",
        "dark academia loafers",
    ],
    "Y2K": [
        "y2k baby tee",
        "y2k graphic tee",
        "y2k puffer jacket",
        "y2k low rise jeans",
        "y2k sneakers",
    ],
    "Vintage": [
        "vintage graphic tee",
        "vintage flannel shirt",
        "vintage denim jacket",
        "vintage levi 501 jeans",
        "vintage leather boots",
    ],
    "Streetwear": [
        "streetwear graphic tee",
        "streetwear long sleeve shirt",
        "streetwear puffer jacket",
        "baggy cargo pants",
        "streetwear sneakers",
    ],
    "Minimalist": [
        "minimalist plain t-shirt",
        "minimalist long sleeve shirt",
        "minimalist wool overcoat",
        "minimalist straight leg trousers",
        "minimalist white sneakers",
    ],
    "Grunge": [
        "grunge band graphic tee",
        "grunge flannel shirt",
        "grunge denim jacket",
        "grunge ripped jeans",
        "grunge combat boots",
    ],
    "Preppy": [
        "preppy striped long sleeve shirt",
        "preppy polo shirt",
        "preppy cable knit sweater",
        "preppy chino trousers",
        "preppy loafers",
    ],
}

GENDER_TERMS = {
    "Men": "men's",
    "Women": "women's",
    "Unisex": "",
}

# Used when no styles are given, e.g. the CLI.
DEFAULT_STYLES = ["Vintage", "Y2K", "Grunge"]


def build_query(style: str, garment: str, gender: str) -> str:
    """Combine one style, a gender term, and a garment into a search query."""
    parts = [style.lower()]
    gender_term = GENDER_TERMS.get(gender, "")
    if gender_term:
        parts.append(gender_term)
    parts.append(garment)
    return " ".join(parts)


def pick_best(items: list[dict]) -> dict:
    """Highest-scoring item; ties keep the first in scrape order."""
    return max(items, key=lambda item: item["score"])


# Styling rules for pairing items into outfits.
PATTERN_WORDS = ("stripe", "plaid", "floral")
SOLID_WORDS = ("black", "white", "denim", "beige")
COHESION_STYLES = {
    "dark academia": ("dark", "academia"),
}


def _has_word(title: str, words: tuple[str, ...]) -> bool:
    lowered = title.lower()
    return any(word in lowered for word in words)


def rules_ok(top: dict, bottom: dict, shoes: dict, styles: list[str]) -> bool:
    """Apply color harmony and style cohesion rules to one combination."""
    # A loud top needs a solid bottom; two loud patterns clash.
    if _has_word(top["title"], PATTERN_WORDS) and not _has_word(
        bottom["title"], SOLID_WORDS
    ):
        return False
    # Some styles require every piece to carry the style's words. Provenance
    # (the query that fetched the item) counts alongside the title, so items
    # from a "dark academia blazer" search qualify even if their titles do
    # not mention the style.
    picked = {style.lower() for style in styles}
    for style, words in COHESION_STYLES.items():
        if any(style in pick for pick in picked):
            for item in (top, bottom, shoes):
                source = " ".join((item.get("query", ""), item["title"])).lower()
                if not _has_word(source, words):
                    return False
    return True


# Pool head to sample from when assembling outfits; Depop's relevance
# order puts the best items first, so keep the picks near the top.
PICK_WINDOW = 8

# Candidates assembled per requested outfit, so vision judging has a
# spread to choose from.
OUTFIT_CANDIDATE_MULTIPLE = 2

# Similar-items crawl: keep it helpful, never let it dominate generate time.
SIMILAR_CRAWL_BUDGET = 8.0
SIMILAR_LIMIT = 12


def _sample_outfits(
    unseen: dict,
    styles: list[str],
    seen_urls: set[str],
    count: int,
    max_attempts: int,
    use_rules: bool,
) -> list[dict]:
    """Sample outfits from the head of each pool until `count` or give up.

    With `use_rules`, a combination is kept only if `rules_ok` passes.
    Kept items leave their pools and enter `seen_urls`, so nothing
    repeats across calls.
    """
    outfits = []
    attempts = 0
    while len(outfits) < count and attempts < max_attempts:
        attempts += 1
        if any(not unseen[slot] for slot in unseen):
            break
        picks = {
            slot: random.choice(unseen[slot][:PICK_WINDOW])
            for slot in unseen
        }
        if use_rules and not rules_ok(
            picks["top"], picks["bottom"], picks["shoes"], styles
        ):
            continue
        outfits.append({"outfit": picks})
        for slot in unseen:
            unseen[slot].remove(picks[slot])
            seen_urls.add(picks[slot]["url"])
    return outfits


def build_styled_outfits(
    pool: dict,
    styles: list[str],
    seen_urls: set[str],
    count: int,
    max_attempts: int = 400,
) -> list[dict]:
    """Up to `count` outfits: assemble several candidates per requested
    outfit, vision-judge the full combos, and keep the best. Items in
    discarded candidates stay available for later generates."""
    slots = ("top", "bottom", "shoes")
    unseen = {
        slot: [item for item in pool[slot] if item["url"] not in seen_urls]
        for slot in slots
    }
    # Sample against a local copy so discarded candidates never burn the
    # app's seen set.
    local_seen = set(seen_urls)
    candidates = _sample_outfits(
        unseen,
        styles,
        local_seen,
        count * OUTFIT_CANDIDATE_MULTIPLE,
        max_attempts,
        True,
    )
    if not candidates:
        print("No rule-compliant outfits found; relaxing style rules.")
        candidates = _sample_outfits(
            unseen,
            styles,
            local_seen,
            count * OUTFIT_CANDIDATE_MULTIPLE,
            max_attempts,
            False,
        )
    start_vision_budget(VISION_OUTFIT_BUDGET)
    try:
        ranked = rank_outfits(candidates, ", ".join(styles) or "Default")
    finally:
        clear_vision_budget()
    kept = ranked[:count]
    for outfit in kept:
        for item in outfit["outfit"].values():
            seen_urls.add(item["url"])
    return kept


def _merge_pools(base: list[dict], extra: list[dict]) -> list[dict]:
    """Append `extra` items not already in `base`, keeping base order."""
    seen = {item["url"] for item in base}
    merged = list(base)
    for item in extra:
        if item["url"] not in seen:
            seen.add(item["url"])
            merged.append(item)
    return merged


def _interleave(pools: list[list[dict]]) -> list[dict]:
    """Round-robin across query pools, so no one query owns the head."""
    merged = []
    for index in range(max((len(pool) for pool in pools), default=0)):
        for pool in pools:
            if index < len(pool):
                merged.append(pool[index])
    return merged


# Word-boundary patterns so "women" never matches "men" in "women's".
GENDER_EXCLUSIONS = {"Men": r"\bwomen", "Women": r"\bmen"}


def _filter_wrong_gender(items: list[dict], gender: str) -> list[dict]:
    """Drop listings whose title says the other gender."""
    pattern = GENDER_EXCLUSIONS.get(gender)
    if not pattern:
        return items
    return [
        item for item in items
        if not re.search(pattern, item["title"].lower())
    ]


# Brands the product refuses to show. Curated taste table - edit freely.
DENY_BRANDS = (
    "shein", "cider", "romwe", "boohoo", "fashion nova",
    "prettylittlething", "zaful", "temu", "aliexpress", "zara",
    "express", "boohooman",
)
_DENY_RE = re.compile(r"\b(" + "|".join(DENY_BRANDS) + r")\b", re.IGNORECASE)


def _filter_denied(items: list[dict]) -> list[dict]:
    """Drop fast-fashion brands from the pool."""
    kept = [item for item in items if not _DENY_RE.search(item["title"])]
    if len(kept) != len(items):
        print(f"deny-list removed {len(items) - len(kept)} items")
    return kept


def _crawl_similar(
    pools: dict,
    gender: str,
    budget: float = SIMILAR_CRAWL_BUDGET,
    on_progress=None,
) -> dict:
    """Extend each pool with Depop's similar-items feed from its head
    item. The discovery graph feeds outfit candidates; vision can then
    promote sleepers that text search never ranked. Stops when `budget`
    seconds have elapsed so a hung product page cannot stall Generate.
    """
    deadline = time.monotonic() + budget
    slots = [slot for slot, items in pools.items() if items]
    for index, slot in enumerate(slots):
        remaining = deadline - time.monotonic()
        # A product-page fetch needs a couple of seconds; skip rather than
        # start a call we already know we cannot finish.
        if remaining < 1.5:
            print(
                f"similar-items crawl stopped after {index} slot(s) "
                f"(budget {budget:.0f}s)"
            )
            break
        if on_progress is not None:
            on_progress(f"Finding similar {_slot_label(slot)} {index + 1}/{len(slots)}")
        items = pools[slot]
        seed = items[0]
        try:
            crawled = similar_items(seed["url"], limit=SIMILAR_LIMIT)
        except Exception as exc:
            print(
                f"similar-items failed for {slot}: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        crawled = _filter_wrong_gender(crawled, gender)
        crawled = _filter_denied(crawled)
        style = seed.get("style") or "Default"
        for item in crawled:
            crawled_slot = _classify_title(item["title"])
            if crawled_slot is None:
                continue
            target = pools[crawled_slot]
            if any(existing["url"] == item["url"] for existing in target):
                continue
            item["query"] = "similar:" + seed["url"].rstrip("/").split("/")[-1]
            item["slot"] = crawled_slot
            item["style"] = style
            target.append(item)
    return pools


def _pad_slot(
    pool: list[dict],
    garment: str,
    gender: str,
    label: str,
) -> list[dict]:
    """Guarantee at least 3 items per slot with tiered fallbacks.

    Tier 2 searches the category with a generic vintage keyword; tier 3
    searches any item in that category for the picked gender. Each
    fallback prints a console warning naming the slot.
    """
    if len(pool) >= 3:
        return pool

    gender_term = GENDER_TERMS.get(gender, "")
    vintage_query = VINTAGE_FALLBACKS.get(garment)
    if vintage_query:
        print(
            f"Fallback triggered for {label}: strict search too thin, "
            f"trying '{vintage_query}'"
        )
        fallback_query = " ".join(
            part for part in (gender_term, vintage_query) if part
        )
        pool = _merge_pools(
            pool, search_listings(fallback_query, sort_by_score=False)
        )

    if len(pool) < 3:
        any_query = " ".join(part for part in (gender_term, garment) if part)
        print(
            f"Fallback triggered for {label}: still thin, "
            f"trying '{any_query}'"
        )
        pool = _merge_pools(pool, search_listings(any_query, sort_by_score=False))
    return pool


def _slot_pool(style: str, garment: str, gender: str) -> list[dict]:
    """Pool for one slot, built from the strict style+category search and
    padded by the tiered fallbacks."""
    query = build_query(style, garment, gender)
    pool = _tag_items(
        search_listings(query, sort_by_score=False), query, GARMENT_TO_SLOT[garment]
    )
    return _pad_slot(pool, garment, gender, f"{style} {garment.capitalize()}")


def _classify_keyword(keyword: str) -> str:
    """Route a keyword to the slot whose garment words it contains."""
    lowered = keyword.lower()
    for slot, words in GARMENT_WORDS.items():
        if any(word in lowered for word in words):
            return slot
    return "top"


def _classify_title(title: str) -> str | None:
    """Slot from a listing title's garment words; None when unknown."""
    lowered = title.lower()
    for slot, words in GARMENT_WORDS.items():
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                return slot
    return None




def _slot_label(slot: str) -> str:
    """Human slot name for progress text: 'tops', 'bottoms', 'shoes'."""
    if slot == "brand":
        return "brands"
    if slot.endswith("s"):
        return slot
    return f"{slot}s"


def planned_search_jobs(
    gender: str = "Unisex",
    styles: list[str] | None = None,
) -> list[dict]:
    """Every Depop search a style generate will issue, in order.

    Style queries are tagged with the slot their garment words imply;
    brand queries use slot "brand" because titles carry the slot signal.
    """
    styles = styles or []
    gender_term = GENDER_TERMS.get(gender, "")
    jobs: list[dict] = []
    for style in styles:
        for query in STYLE_MAP.get(style, []):
            slot = _classify_keyword(query)
            full_query = " ".join(
                part for part in (gender_term, query) if part
            )
            jobs.append({
                "query": full_query,
                "expand": True,
                "slot": slot,
                "style": style,
                "kind": "style",
            })
        for brand in style_brands(style):
            full_query = " ".join(
                part for part in (gender_term, brand) if part
            )
            jobs.append({
                "query": full_query,
                "expand": False,
                "slot": "brand",
                "style": style,
                "kind": "brand",
            })
    return jobs


def outfit_candidates_from_styles(
    gender: str = "Unisex",
    styles: list[str] | None = None,
    on_progress=None,
) -> dict:
    """Build slot pools from the STYLE_MAP queries of the picked styles.

    Each query is routed to a slot by its garment words, so base layers
    and outerwear both feed the top slot. Slots with no queries fall back
    to a vintage search for that garment. Independent searches run
    concurrently and read a six-hour disk cache first.
    """
    styles = styles or []

    def progress(message: str) -> None:
        print(f"[outfit] {message}")
        if on_progress is not None:
            on_progress(message)

    jobs = planned_search_jobs(gender, styles)
    progress(f"Planning {len(jobs)} Depop searches...")
    started = time.perf_counter()
    batches = search_listings_many(
        jobs, sort_by_score=False, on_progress=on_progress
    )
    print(
        f"[outfit] searches finished in {time.perf_counter() - started:.2f}s "
        f"({len(jobs)} queries)"
    )

    grouped: dict[str, list[list[dict]]] = {slot: [] for slot in GARMENTS}
    for job, items in zip(jobs, batches):
        style = job["style"]
        if job["kind"] == "style":
            # Route by the query's own words, never by item titles.
            grouped[job["slot"]].append(
                _tag_items(items, job["query"], job["slot"], style)
            )
            continue
        per_slot: dict[str, list[dict]] = {slot: [] for slot in GARMENTS}
        for item in items:
            # Brand queries name no garment, so titles carry the slot
            # signal; unknown garments are dropped, not guessed.
            slot = _classify_title(item["title"])
            if slot is None:
                continue
            item["query"] = job["query"]
            item["slot"] = slot
            item["style"] = style
            per_slot[slot].append(item)
        for slot in GARMENTS:
            if per_slot[slot]:
                grouped[slot].append(per_slot[slot])
    pools = {slot: _interleave(groups) for slot, groups in grouped.items()}
    pools = {
        slot: _filter_wrong_gender(items, gender)
        for slot, items in pools.items()
    }
    pools = {slot: _filter_denied(items) for slot, items in pools.items()}
    progress("Looking for similar items...")
    pools = _crawl_similar(pools, gender, on_progress=on_progress)
    style_label = ", ".join(styles) or "Default"
    for slot, garment in GARMENTS.items():
        pools[slot] = _pad_slot(
            pools[slot], garment, gender, f"{style_label} {slot.capitalize()}"
        )
    # A warm generate already has listing photos and (usually) vision
    # scores on disk. Do not spend the full 20s budget chasing the few
    # items the previous run did not get to; apply cached scores and move on.
    warm = last_batch_stats.get("misses", 1) == 0
    start_vision_budget(1.0 if warm else VISION_RERANK_BUDGET)
    try:
        for slot, items in pools.items():
            progress(f"Ranking {_slot_label(slot)} with vision...")
            for item in items:
                # Fallback items carry no provenance tag; score them against
                # the whole style selection.
                item.setdefault("style", style_label)
            pools[slot] = rerank_pool(items)
    finally:
        clear_vision_budget()
    return pools


def outfit_candidates_from_keywords(
    gender: str = "Unisex",
    keywords: list[str] | None = None,
    on_progress=None,
) -> dict:
    """Build slot pools directly from Pinterest-style search keywords.

    Each keyword becomes its own Depop query, routed to the slot matching
    its garment words. Slots without any keyword fall back to a vintage
    query for that garment.
    """
    keywords = keywords or ["vintage clothing"]
    jobs = [
        {
            "query": keyword,
            "expand": True,
            "slot": _classify_keyword(keyword),
        }
        for keyword in keywords
    ]
    batches = search_listings_many(
        jobs, sort_by_score=True, on_progress=on_progress
    )
    pools: dict[str, list[dict]] = {slot: [] for slot in GARMENTS}
    for keyword, job, items in zip(keywords, jobs, batches):
        slot = job["slot"]
        pools[slot] = _merge_pools(
            pools[slot], _tag_items(items, keyword, slot)
        )
    for slot, garment in GARMENTS.items():
        pools[slot] = _pad_slot(
            pools[slot], garment, gender, f"Pinterest {slot.capitalize()}"
        )
    pools = {slot: _filter_denied(items) for slot, items in pools.items()}
    return pools


def outfit_candidates(
    top_n: int | None = None,
    gender: str = "Unisex",
    styles: list[str] | None = None,
) -> dict:
    """Run one search per garment slot.

    Picked styles cycle across the slots, so one style styles all three
    pieces; extra styles beyond the three slots go unused. Set top_n to
    trim each slot's pool; by default the full pool is returned.
    """
    styles = styles or DEFAULT_STYLES
    results = {
        slot: _slot_pool(styles[i % len(styles)], garment, gender)
        for i, (slot, garment) in enumerate(GARMENTS.items())
    }
    if top_n is not None:
        results = {slot: items[:top_n] for slot, items in results.items()}
    return results


def main() -> None:
    candidates = outfit_candidates(gender="Unisex", styles=DEFAULT_STYLES)
    outfit = {
        category: pick_best(items)
        for category, items in candidates.items()
    }
    print(json.dumps({"outfit": outfit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
