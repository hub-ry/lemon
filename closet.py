"""Turn a Depop listing or an outfit photo into a closet of shoppable pieces.

A Depop link supplies one real listing; vision proposes pieces that complete
the look, and each piece becomes a Depop search. An image link is decomposed
into wearable pieces first, then each piece is matched to real listings.
"""

import json
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from playwright.sync_api import Error as PlaywrightError

from llm import get_vision_client
from search import (
    USER_AGENTS,
    _BROWSER_LOCK,
    get_healthy_browser,
    reset_browser,
    search_listings,
    similar_items,
)
from vision import image_data_url

DEPOP_HOSTS = {"depop.com", "www.depop.com"}
PRODUCT_PATH_RE = re.compile(r"^/products/([^/?#]+)/?$")

SLOT_ORDER = ("outerwear", "top", "dress", "bottom", "shoes", "bag", "accessory")

SLOT_LABELS = {
    "outerwear": "Outerwear",
    "top": "Tops",
    "dress": "Dresses",
    "bottom": "Bottoms",
    "shoes": "Shoes",
    "bag": "Bags",
    "accessory": "Accessories",
}

# Generic queries used when a specific search comes back thin.
SLOT_FALLBACK_QUERY = {
    "top": "vintage top",
    "bottom": "vintage jeans",
    "dress": "vintage dress",
    "shoes": "vintage shoes",
    "outerwear": "vintage jacket",
    "bag": "vintage bag",
    "accessory": "vintage accessories",
}

# What pairs with a seed piece when vision is unavailable.
COMPLEMENT_FALLBACK = {
    "top": [
        ("bottom", "Vintage jeans", "vintage jeans"),
        ("shoes", "Vintage sneakers", "vintage sneakers"),
        ("outerwear", "Vintage jacket", "vintage jacket"),
    ],
    "bottom": [
        ("top", "Vintage graphic tee", "vintage graphic tee"),
        ("shoes", "Vintage sneakers", "vintage sneakers"),
        ("outerwear", "Vintage jacket", "vintage jacket"),
    ],
    "outerwear": [
        ("top", "Vintage graphic tee", "vintage graphic tee"),
        ("bottom", "Vintage jeans", "vintage jeans"),
        ("shoes", "Vintage sneakers", "vintage sneakers"),
    ],
    "dress": [
        ("shoes", "Vintage heels", "vintage heels"),
        ("outerwear", "Vintage jacket", "vintage jacket"),
        ("bag", "Vintage shoulder bag", "vintage shoulder bag"),
    ],
    "shoes": [
        ("top", "Vintage graphic tee", "vintage graphic tee"),
        ("bottom", "Vintage jeans", "vintage jeans"),
        ("outerwear", "Vintage jacket", "vintage jacket"),
    ],
    "bag": [
        ("top", "Vintage top", "vintage top"),
        ("bottom", "Vintage jeans", "vintage jeans"),
        ("shoes", "Vintage shoes", "vintage shoes"),
    ],
    "accessory": [
        ("top", "Vintage top", "vintage top"),
        ("bottom", "Vintage jeans", "vintage jeans"),
        ("shoes", "Vintage shoes", "vintage shoes"),
    ],
}

DECOMPOSE_PROMPT = (
    "You are an expert fashion archivist. Break this outfit photo into the "
    "individual wearable pieces someone could buy to recreate it. For each "
    "piece return: slot (one of outerwear, top, bottom, dress, shoes, bag, "
    "accessory), name (2-6 words, specific, include color and material when "
    "visible), and query (3-6 words that work as a Depop search, generic "
    "descriptors only, no brand guesses). Also return a short title for the "
    "whole look. Reply with JSON only: "
    '{"title": "...", "pieces": [{"slot": "...", "name": "...", '
    '"query": "..."}]}. Include at most 6 pieces and skip anything you '
    "cannot see clearly. A photo of one item returns one piece."
)

COMPLEMENT_PROMPT = (
    "You are an expert fashion stylist. The image shows one Depop listing: "
    "{title} ({category}, {colours}), listed in the {gender} section. Suggest "
    "three pieces that pair with it and complete an outfit; every piece must "
    "suit that shopper. Use slot values from outerwear, top, bottom, "
    "dress, shoes, bag, accessory. Never suggest another {seed_slot} unless "
    "it is an outerwear layer. Each name should be 2-6 words with color and "
    "material when visible; each query should be 3-6 words that work as a "
    "Depop search with generic descriptors, no brand guesses. Reply with "
    'JSON only: {{"pieces": [{{"slot": "...", "name": "...", '
    '"query": "..."}}]}}.'
)

PRICE_SYMBOLS = {"USD": "$", "GBP": "£", "EUR": "€", "CAD": "CA$", "AUD": "A$"}


def parse_depop_url(url: str) -> str | None:
    """Return the product slug for a Depop listing URL, or None."""
    parsed = urlparse(url.strip())
    if parsed.netloc.lower() not in DEPOP_HOSTS:
        return None
    match = PRODUCT_PATH_RE.match(parsed.path)
    return match.group(1) if match else None


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        cleaned = line.strip().strip("\"")
        if cleaned and not cleaned.startswith("#"):
            return cleaned
    return ""


def _short_title(text: str, limit: int = 72) -> str:
    cleaned = " ".join((text or "").split()).rstrip(".")
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit].rsplit(" ", 1)[0] or cleaned[:limit]
    return cut + "..."


def _format_price(amount, currency: str) -> str:
    if amount in (None, ""):
        return ""
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return ""
    symbol = PRICE_SYMBOLS.get((currency or "USD").upper(), "")
    if symbol:
        return f"{symbol}{value:,.2f}"
    return f"{value:,.2f} {(currency or '').strip()}".strip()


def _slot_from_attributes(attributes: dict) -> str:
    """Map Depop's structured group/product type to a closet slot."""
    group = (attributes.get("group") or "").lower()
    product_type = (attributes.get("product_type") or "").lower()

    if product_type in {"bag", "bags"} or group == "bags":
        return "bag"
    if group == "coats-jackets" or product_type in {"jackets", "coats", "blazers"}:
        return "outerwear"
    if group == "footwear" or product_type in {
        "boots", "sneakers", "heels", "flats", "sandals", "loafers",
        "slippers", "shoes", "trainers",
    }:
        return "shoes"
    if group == "dresses" or product_type in {"dresses", "jumpsuits"}:
        return "dress"
    if group == "tops" or product_type in {
        "tshirts", "jumpers", "shirts", "sweatshirts", "hoodies", "polos",
        "camisoles", "bodysuits", "knitwear", "shirts-blouses",
    }:
        return "top"
    if group == "bottoms" or product_type in {
        "jeans", "trousers", "pants", "shorts", "skirts",
    }:
        return "bottom"
    if group == "accessories":
        return "accessory"

    words = f"{group} {product_type}"
    for slot, hints in (
        ("shoes", ("shoe", "boot", "sneaker", "heel", "sandal", "loafer")),
        ("outerwear", ("jacket", "coat", "blazer")),
        ("dress", ("dress", "jumpsuit")),
        ("bottom", ("jean", "trouser", "pant", "short", "skirt")),
        ("top", ("top", "shirt", "tee", "jumper", "sweater", "hoodie")),
        ("bag", ("bag",)),
    ):
        if any(hint in words for hint in hints):
            return slot
    return "top"


def _normalise_slot(value: str) -> str | None:
    slot = (value or "").strip().lower().replace("_", " ")
    aliases = {
        "tops": "top", "shirt": "top", "shirts": "top", "tee": "top",
        "jacket": "outerwear", "jackets": "outerwear", "coat": "outerwear",
        "coats": "outerwear", "bottoms": "bottom", "pants": "bottom",
        "trousers": "bottom", "jeans": "bottom", "skirt": "bottom",
        "shorts": "bottom", "footwear": "shoes", "sneakers": "shoes",
        "boots": "shoes", "heels": "shoes", "dresses": "dress",
        "bags": "bag", "accessories": "accessory", "jewelry": "accessory",
        "jewellery": "accessory",
    }
    slot = aliases.get(slot, slot)
    return slot if slot in SLOT_LABELS else None


def _parse_json_object(raw: str) -> dict | None:
    """First JSON object in a model reply, ignoring fences and prose."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw or ""):
        try:
            parsed, _ = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _normalise_pieces(payload: dict | None, limit: int = 6) -> list[dict]:
    """Valid {slot, name, query} pieces from a vision reply, deduped."""
    if not payload:
        return []
    raw_pieces = payload.get("pieces")
    if not isinstance(raw_pieces, list):
        return []
    pieces = []
    seen = set()
    for raw in raw_pieces:
        if not isinstance(raw, dict):
            continue
        slot = _normalise_slot(str(raw.get("slot") or ""))
        query = " ".join(str(raw.get("query") or "").split())
        name = " ".join(str(raw.get("name") or "").split())
        if slot is None or not (query or name):
            continue
        query = query or name
        name = name or query
        key = (slot, query.lower())
        if key in seen:
            continue
        seen.add(key)
        pieces.append({"slot": slot, "name": name[:60], "query": query[:80]})
        if len(pieces) == limit:
            break
    return pieces


def _vision_json(content: list[dict], max_tokens: int = 900) -> dict | None:
    client, model = get_vision_client()
    if client is None:
        print("[closet] no vision API key; skipping image analysis")
        return None
    # The vision provider intermittently returns empty replies; retry a
    # few times before giving up on the image.
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=max_tokens,
                timeout=120,
            )
        except Exception as exc:
            print(f"[closet] vision call failed: {type(exc).__name__}: {exc}")
            time.sleep(1.5)
            continue
        raw = response.choices[0].message.content or ""
        parsed = _parse_json_object(raw)
        if parsed is not None:
            return parsed
        state = "empty" if not raw.strip() else "unparseable"
        print(f"[closet] {state} vision reply (attempt {attempt + 1})")
        time.sleep(1.5)
    return None


def _read_depop_page(url: str, slug: str) -> dict:
    with _BROWSER_LOCK:
        browser = get_healthy_browser()
        page = browser.new_page(
            user_agent=USER_AGENTS[0],
            viewport={"width": 1440, "height": 900},
        )
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(2500)
            return page.evaluate(
                """
                async (slug) => {
                  const out = {ld: null, api: null};
                  for (const script of document.querySelectorAll(
                    'script[type="application/ld+json"]'
                  )) {
                    try {
                      const parsed = JSON.parse(script.textContent);
                      if (parsed['@type'] === 'Product') out.ld = parsed;
                    } catch (err) {}
                  }
                  try {
                    const response = await fetch(
                      "https://webapi.depop.com/presentation/api/v1/products/by-slug/"
                      + slug + "/"
                    );
                    if (response.ok) out.api = await response.json();
                  } catch (err) {}
                  return out;
                }
                """,
                slug,
            )
        finally:
            try:
                page.close()
            except Exception:
                pass


def fetch_depop_listing(url: str) -> dict:
    """Read one Depop listing's structured details from a live product page."""
    slug = parse_depop_url(url)
    if slug is None:
        raise ValueError("Not a Depop listing URL")

    try:
        data = _read_depop_page(url, slug)
    except PlaywrightError:
        reset_browser()
        data = _read_depop_page(url, slug)

    ld = data.get("ld") or {}
    api = data.get("api") or {}
    attributes = api.get("attributes") or {}
    description = (api.get("description") or ld.get("description") or "").strip()
    title = _first_line(description) or _short_title(
        (ld.get("name") or "").split("|")[0]
    )
    offers = ld.get("offers") or {}
    if isinstance(offers, list):
        offers = offers[0] if offers else {}
    images = ld.get("image") or []
    api_image = (
        ((api.get("pictures") or [{}])[0].get("formats") or {})
        .get("P0", {})
        .get("url")
    )
    colours = ", ".join(attributes.get("colour") or [])
    product_type = str(attributes.get("product_type") or "").replace("-", " ")
    image_url = api_image or (images[0] if images else "")
    if not title or not image_url:
        raise RuntimeError("Couldn't read that Depop listing")
    return {
        "url": url,
        "title": _short_title(title),
        "description": description,
        "brand": api.get("brand_name") or (ld.get("brand") or {}).get("name") or "",
        "price": _format_price(offers.get("price"), offers.get("priceCurrency")),
        "image_url": image_url,
        "slot": _slot_from_attributes(attributes),
        "category": product_type.title() or "Item",
        "colour": colours,
        "gender": (attributes.get("gender") or "").lower(),
        "seller": (api.get("seller") or {}).get("username") or "",
    }


def pieces_from_image(image_url: str) -> dict:
    """Decompose one outfit photo into pieces plus a short look title."""
    client, _model = get_vision_client()
    if client is None:
        raise ValueError(
            "Image analysis needs a DEEPSEEK_API_KEY or XAI_API_KEY "
            "in the repo .env."
        )
    data_url = image_data_url(image_url)
    payload = _vision_json(
        [
            {"type": "text", "text": DECOMPOSE_PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
        max_tokens=1000,
    )
    pieces = _normalise_pieces(payload)
    if not pieces:
        raise RuntimeError("Couldn't identify any pieces in that image")
    title = " ".join(str((payload or {}).get("title") or "").split())[:60]
    return {"title": title or "Closet from photo", "pieces": pieces}


def complement_pieces(seed: dict) -> list[dict]:
    """Three pieces that pair with a seed listing, vision first."""
    allowed = {
        piece_slot for piece_slot, _label, _query
        in COMPLEMENT_FALLBACK.get(seed["slot"], [])
    }
    gender_label = {"male": "men's", "female": "women's"}.get(
        seed.get("gender", ""), "unisex"
    )
    prompt = COMPLEMENT_PROMPT.format(
        title=seed["title"],
        category=seed["category"],
        colours=seed["colour"] or "unspecified",
        gender=gender_label,
        seed_slot=seed["slot"],
    )
    content: list[dict] = [{"type": "text", "text": prompt}]
    try:
        content.append(
            {"type": "image_url", "image_url": {"url": image_data_url(seed["image_url"])}}
        )
    except (requests.RequestException, KeyError):
        pass
    payload = _vision_json(content, max_tokens=700)
    pieces: list[dict] = []
    present: set[str] = set()
    for piece in _normalise_pieces(payload):
        if piece["slot"] not in allowed or piece["slot"] in present:
            continue
        pieces.append(piece)
        present.add(piece["slot"])
        if len(pieces) == 3:
            break
    # Vision sometimes returns two pieces; fill the missing slot so the
    # closet still reads as a complete look.
    for slot, name, query in COMPLEMENT_FALLBACK.get(seed["slot"], []):
        if len(pieces) == 3:
            break
        if slot in present:
            continue
        pieces.append({"slot": slot, "name": name, "query": query})
        present.add(slot)
    return pieces


def _clean_item(item: dict) -> dict:
    return {
        "title": _short_title(item.get("title") or ""),
        "price": item.get("price") or "",
        "url": item.get("url") or "",
        "image_url": item.get("image_url") or "",
        # Label metadata for the cards; empty when the source lacks it.
        "brand": item.get("brand") or "",
        "size": item.get("size") or "",
        "original_price": item.get("original_price") or "",
    }


WRONG_GENDER = {
    "male": r"\b(wom[ae]n|girls?)",
    "female": r"\b(men|boys?)",
}

# Filler words that say nothing about which listing matches a piece query.
QUERY_NOISE = {
    "vintage", "retro", "y2k", "preloved", "the", "and", "with",
    "men's", "women's", "mens", "womens", "unisex",
    "top", "shirt", "t-shirt", "tee", "jacket", "coat", "jeans", "pants",
    "trousers", "shorts", "skirt", "dress", "shoes", "sneakers", "boots",
    "bag", "accessories", "accessory",
}
WORD_RE = re.compile(r"[a-z0-9']+")
COLOR_WORDS = {
    "black", "white", "cream", "navy", "blue", "red", "green", "brown",
    "tan", "beige", "grey", "gray", "pink", "purple", "yellow", "orange",
    "burgundy", "olive", "khaki", "silver", "gold", "multi",
}


def _wrong_gender(title: str, gender: str) -> bool:
    pattern = WRONG_GENDER.get(gender)
    return bool(pattern and re.search(pattern, title.lower()))


def _rank_results(items: list[dict], query: str) -> list[dict]:
    """Prefer titles that repeat the query's color, material, and fit words."""
    terms = {
        word for word in WORD_RE.findall(query.lower())
        if word not in QUERY_NOISE and len(word) > 2
    }
    if not terms:
        return items
    return sorted(
        items,
        key=lambda item: -sum(
            # Color is the descriptor that most changes whether two
            # garments actually go together.
            2 if word in COLOR_WORDS else 1
            for word in terms
            & set(WORD_RE.findall((item.get("title") or "").lower()))
        ),
    )


def _search_piece(
    piece: dict, limit: int, gender: str = ""
) -> list[dict]:
    """Up to `limit` listings for one piece, broadening once if thin."""
    queries: list[str] = []
    for query in (piece["query"], SLOT_FALLBACK_QUERY.get(piece["slot"])):
        if not query:
            continue
        query = _with_gender(
            {"slot": piece["slot"], "query": query}, gender
        )["query"]
        if query.lower() not in {existing.lower() for existing in queries}:
            queries.append(query)
    items: list[dict] = []
    seen: set[str] = set()
    for query in queries:
        try:
            results = search_listings(query, sort_by_score=False, expand=False)
        except Exception as exc:
            print(f"[closet] search failed for {query!r}: {exc}")
            continue
        for item in _rank_results(results, query):
            if item["url"] in seen:
                continue
            if _wrong_gender(item["title"], gender):
                continue
            seen.add(item["url"])
            items.append(item)
            if len(items) >= limit:
                return items
    return items


GENDER_QUERY = {"male": "men's", "female": "women's"}


def _with_gender(piece: dict, gender: str) -> dict:
    """Scope a search to the seed listing's gender when Depop tags one."""
    term = GENDER_QUERY.get(gender)
    if not term or term in piece["query"].lower():
        return piece
    return {**piece, "query": f"{term} {piece['query']}"}


def _take_unique(
    items: list[dict], used: set[str], limit: int
) -> list[dict]:
    picked = []
    for item in items:
        url = item.get("url")
        if not url or url in used:
            continue
        used.add(url)
        picked.append(_clean_item(item))
        if len(picked) >= limit:
            break
    return picked


def closet_from_listing(seed: dict) -> dict:
    """Build the closet around one real Depop listing."""
    used = {seed["url"]}
    sections = []
    for piece in complement_pieces(seed):
        items = _take_unique(
            _search_piece(piece, limit=6, gender=seed.get("gender", "")),
            used,
            limit=3,
        )
        if not items:
            continue
        sections.append({
            "slot": piece["slot"],
            "label": SLOT_LABELS[piece["slot"]],
            "subtitle": piece["name"],
            "items": items,
        })

    try:
        similar_raw = similar_items(seed["url"], limit=24)
    except Exception as exc:
        # The seed and its complements are still a useful closet.
        print(f"[closet] similar feed failed: {type(exc).__name__}: {exc}")
        similar_raw = []
    similar = _take_unique(similar_raw, used, limit=6)
    if similar:
        sections.append({
            "slot": "similar",
            "label": "More like this",
            "subtitle": f"Alternatives to {seed['category'].lower()}",
            "items": similar,
        })

    sections.sort(key=lambda section: (
        SLOT_ORDER.index(section["slot"])
        if section["slot"] in SLOT_ORDER else len(SLOT_ORDER)
    ))
    return {
        "source_url": seed["url"],
        "source_type": "depop",
        "title": seed["title"],
        "image_url": seed["image_url"],
        "seed": seed,
        "sections": sections,
        "item_count": 1 + sum(len(section["items"]) for section in sections),
    }


def closet_from_image(source_url: str, image_url: str) -> dict:
    """Build the closet by matching every piece in a photo to Depop."""
    analysed = pieces_from_image(image_url)
    used: set[str] = set()
    sections = []
    for piece in analysed["pieces"]:
        items = _take_unique(_search_piece(piece, limit=6), used, limit=3)
        sections.append({
            "slot": piece["slot"],
            "label": SLOT_LABELS[piece["slot"]],
            "subtitle": piece["name"],
            "query": piece["query"],
            "items": items,
        })
    sections.sort(key=lambda section: SLOT_ORDER.index(section["slot"]))
    return {
        "source_url": source_url,
        "source_type": "image",
        "title": analysed["title"],
        "image_url": image_url,
        "seed": None,
        "sections": sections,
        "item_count": sum(len(section["items"]) for section in sections),
    }


def _og_image(page_html: str) -> str:
    soup = BeautifulSoup(page_html, "html.parser")
    for attrs in (
        {"property": "og:image"},
        {"name": "og:image"},
        {"property": "twitter:image"},
        {"name": "twitter:image"},
    ):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return tag["content"].strip()
    return ""


def resolve_image_url(url: str) -> str:
    """Resolve a direct image or a page with an og:image to an image URL."""
    try:
        response = requests.get(
            url,
            timeout=30,
            headers={"User-Agent": USER_AGENTS[0], "Accept": "image/*,*/*"},
        )
        if response.ok:
            content_type = (
                response.headers.get("Content-Type", "").split(";")[0].lower()
            )
            if content_type.startswith("image/"):
                return url
            if "html" in content_type:
                found = _og_image(response.text)
                if found:
                    return urljoin(url, found)
    except requests.RequestException:
        pass

    # Bot walls (Pinterest, Instagram) often only render for a real browser.
    with _BROWSER_LOCK:
        browser = get_healthy_browser()
        page = browser.new_page(
            user_agent=USER_AGENTS[0],
            viewport={"width": 1440, "height": 900},
        )
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(1500)
            found = page.evaluate(
                """
                () => {
                  const meta = document.querySelector(
                    'meta[property="og:image"], meta[name="og:image"], '
                    + 'meta[property="twitter:image"]'
                  );
                  return meta ? meta.content : '';
                }
                """
            )
        finally:
            page.close()
    if not found:
        raise ValueError("That link has no image to analyze")
    return urljoin(url, found)


def _build_closet(link: str) -> dict:
    if parse_depop_url(link):
        return closet_from_listing(fetch_depop_listing(link))
    if urlparse(link).netloc.lower() in DEPOP_HOSTS:
        raise ValueError(
            "That Depop link is not a product listing. Paste a product "
            "link or an image link."
        )
    image_url = resolve_image_url(link)
    return closet_from_image(link, image_url)


def build_closet(link: str) -> dict:
    """Route a Depop listing or image link through the closet pipeline."""
    link = (link or "").strip()
    if not link:
        raise ValueError("Paste a link first")
    try:
        return _build_closet(link)
    except PlaywrightError:
        # A dead cached browser gets one fresh attempt before surfacing.
        reset_browser()
        return _build_closet(link)
