"""Scrape Depop search listings, score them against the saved profile
preferences, and print the ranked results as a JSON array."""

import json
import random
import sys
import threading
import time
from urllib.parse import quote_plus

import streamlit as st
from bs4 import BeautifulSoup
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

from profile import load_profile, save_preference
from taste import generate_taste_profile

SEARCH_BASE = "https://www.depop.com/search/?q="
DEFAULT_QUERY = "vintage levis 501"
NUM_LISTINGS = 40
SPECIFIC_QUERY_MIN = 5
MAX_ATTEMPTS = 3
RETRY_DELAY_RANGE = (2.0, 5.0)
LIKE_SCORE = 2
DISLIKE_SCORE = -2
TASTE_SCORE = 1

# Depop's anonymous search shows only 24 items per query with no pagination,
# so extra descriptor words act as additional result pages.
QUERY_EXPANSIONS = ["", "vintage", "denim", "retro"]

# Seeded into user_profile.db when those keys are missing, so scoring has
# something to work against out of the box.
MOCK_PROFILE = {
    "likes": ["vintage", "blue"],
    "dislikes": ["skinny"],
}

# macOS Chrome user-agents. Major version 156 matches the bundled Chromium,
# so the UA, Sec-CH-UA headers and navigator.userAgentData stay consistent.
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6_1) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 15_3_2) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/156.0.8078.4 Safari/537.36",
]


# All real listing photos live on Depop's media CDN. Anything else (seller
# avatars, selfies on other domains) is not a valid product image.
PRODUCT_IMAGE_PREFIX = "https://media-photos.depop.com/"


def _node_text(node) -> str:
    """Stripped text of a BeautifulSoup node, or "" when it is missing."""
    return node.get_text(strip=True) if node is not None else ""


def parse_listings(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    listings = []
    for card in soup.select("li.B382Gq_listItem"):
        link = card.select_one('a[href*="/products/"]')
        if link is None:
            continue

        # The link's aria-label carries the descriptive listing name, which
        # includes color and style words; fall back to the visible brand/size.
        brand = _node_text(card.select_one(".DwMxCG_brandName"))
        size = _node_text(card.select_one(".DwMxCG_sizeAttributeText"))
        visible_title = " ".join(part for part in (brand, size) if part)
        title = link.get("aria-label", "").strip() or visible_title

        prices = [
            text for text in (_node_text(node) for node in card.select(".wP4UMW_price"))
            if text
        ]
        # The last price node is the sale price when an item is discounted;
        # the first is then the struck-through original.
        price = prices[-1] if prices else ""
        original_price = (
            prices[0] if len(prices) > 1 and prices[0] != price else ""
        )

        # Scope to the product link itself, so seller avatars or other images
        # elsewhere on the card can never leak into the listing.
        image = link.select_one("img._mainImage_e5j9l_11")
        image_url = image.get("src") if image is not None else None

        if not title:
            continue
        if not price.startswith("$"):
            continue
        if not image_url or not image_url.startswith(PRODUCT_IMAGE_PREFIX):
            continue

        listings.append({
            "title": title,
            "price": price,
            "url": "https://www.depop.com" + link["href"],
            "image_url": image_url,
            "brand": brand,
            "size": size,
            "original_price": original_price,
        })
    return listings


def score_listing(
    title: str,
    profile: dict,
    taste_words: list[str] | None = None,
) -> int:
    """+2 per liked term, -2 per disliked term, +1 per taste word found."""
    score = 0
    lowered = title.lower()
    for term in profile.get("likes", []):
        if term.lower() in lowered:
            score += LIKE_SCORE
    for term in profile.get("dislikes", []):
        if term.lower() in lowered:
            score += DISLIKE_SCORE
    for word in taste_words or []:
        if word.lower() in lowered:
            score += TASTE_SCORE
    return score


def ensure_mock_profile() -> None:
    """Fill in mock likes/dislikes for any keys missing from the profile."""
    existing = load_profile()
    for key, value in MOCK_PROFILE.items():
        if key not in existing:
            save_preference(key, value)


@st.cache_resource
def _playwright():
    """Persistent Playwright runtime with stealth hooks applied once."""
    pw = sync_playwright().start()
    stealth = Stealth(
        navigator_user_agent_override=random.choice(USER_AGENTS),
        navigator_platform_override="MacIntel",
        navigator_vendor_override="Google Inc.",
    )
    stealth.hook_playwright_context(pw)
    return pw


@st.cache_resource(validate=lambda browser: browser.is_connected())
def get_healthy_browser():
    """Persistent Chromium, revalidated on every access.

    A cached browser that has died is replaced with a fresh launch; a
    launch that never connects raises instead of being cached.
    """
    browser = _playwright().chromium.launch(headless=True)
    if not browser.is_connected():
        raise RuntimeError("Playwright browser failed to start")
    return browser


# Playwright's sync API is not thread-safe across Streamlit sessions.
_BROWSER_LOCK = threading.Lock()


def _close_browser(browser) -> None:
    """Close a browser without raising, so dead instances leave no zombies."""
    try:
        if browser.is_connected():
            browser.close()
    except Exception:
        pass


def reset_browser() -> None:
    """Drop the cached browser and Playwright runtime after a crash."""
    try:
        _close_browser(get_healthy_browser())
    except Exception:
        pass
    try:
        _playwright().stop()
    except Exception:
        pass
    st.cache_resource.clear()


def _scrape_with_browser(browser, query: str, expand: bool = True) -> list[dict]:
    """Scrape up to NUM_LISTINGS unique listings across expanded queries.

    Precise queries like brand names can pass expand=False to skip the
    expansion loop and scrape a single search page.
    """
    listings: list[dict] = []
    seen_urls: set[str] = set()
    page = browser.new_page(
        user_agent=random.choice(USER_AGENTS),
        viewport={"width": 1440, "height": 900},
    )
    try:
        for extra in (QUERY_EXPANSIONS if expand else [""]):
            if extra and extra in query.lower():
                continue
            expanded = " ".join(part for part in (query, extra) if part)
            response = page.goto(
                SEARCH_BASE + quote_plus(expanded),
                wait_until="domcontentloaded",
                timeout=60000,
            )
            if response is not None and response.status == 403:
                raise RuntimeError("HTTP 403")
            page.wait_for_selector("li.B382Gq_listItem", timeout=30000)
            if "Forbidden" in page.title():
                raise RuntimeError("HTTP 403")
            # Scroll a couple of times in case more items lazy-load.
            for _ in range(2):
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                page.wait_for_timeout(1200)
            html = page.content()
            parsed = parse_listings(html)
            print(
                f"[scrape] query={expanded!r} html_len={len(html)} "
                f"items={len(parsed)} title={page.title()!r}"
            )
            for item in parsed:
                if item["url"] in seen_urls:
                    continue
                seen_urls.add(item["url"])
                listings.append(item)
            if len(listings) >= NUM_LISTINGS:
                break
    finally:
        try:
            page.close()
        except Exception:
            # The page may already be gone; the scrape result matters more.
            pass

    if not listings:
        raise RuntimeError("no listings found")
    return listings


def _merge_listings(base: list[dict], extra: list[dict]) -> list[dict]:
    """Append `extra` items not already in `base`, keeping base order."""
    seen = {item["url"] for item in base}
    merged = list(base)
    for item in extra:
        if item["url"] not in seen:
            seen.add(item["url"])
            merged.append(item)
    return merged


def _scrape_query(browser, query: str, expand: bool = True) -> list[dict]:
    """Scrape one query, broadening it once when results are too thin."""
    listings = _scrape_with_browser(browser, query, expand)
    if len(listings) < SPECIFIC_QUERY_MIN:
        broader = " ".join(query.split()[:-1])
        if broader:
            listings = _merge_listings(
                listings, _scrape_with_browser(browser, broader, expand)
            )
    return listings


def scrape_once(query: str, expand: bool = True) -> list[dict]:
    """Scrape with the cached browser, self-healing on Playwright errors.

    A dead cached browser is closed, wiped via st.cache_resource.clear(),
    relaunched, and the scrape retried once.
    """
    with _BROWSER_LOCK:
        try:
            return _scrape_query(get_healthy_browser(), query, expand)
        except PlaywrightError:
            # Close the dead instance, wipe every cached Playwright
            # resource, and retry once with a brand new browser.
            reset_browser()
            return _scrape_query(get_healthy_browser(), query, expand)


def _similar_items(seed_url: str, limit: int) -> list[dict]:
    browser = get_healthy_browser()
    page = browser.new_page(
        user_agent=random.choice(USER_AGENTS),
        viewport={"width": 1440, "height": 900},
    )
    try:
        page.goto(seed_url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)
        slug = seed_url.rstrip("/").split("/")[-1]
        script = """
        async () => {
          const bySlug = "https://webapi.depop.com/presentation/api/v1/products/by-slug/__SLUG__/";
          const r1 = await fetch(bySlug);
          if (!r1.ok) return [];
          const j1 = await r1.json();
          const r2 = await fetch("https://webapi.depop.com/presentation/api/v1/products/" + j1.id + "/similar/?limit=__LIMIT__");
          if (!r2.ok) return [];
          const s = await r2.json();
          return (s.objects || []).map(o => ({
            slug: o.slug,
            brand: o.brand_name,
            description: o.description,
            category: o.category_name,
            price: (o.pricing || {}).display_price?.headline_price?.amount,
            image: (o.pictures || [])[0]?.formats?.P0?.url,
          })).filter(o => o.slug && o.image && o.slug !== "__SEED_SLUG__");
        }
        """
        script = (
            script.replace("__SLUG__", slug)
            .replace("__SEED_SLUG__", slug)
            .replace("__LIMIT__", str(limit))
        )
        raw = page.evaluate(script)
    finally:
        try:
            page.close()
        except Exception:
            pass

    items = []
    for obj in raw:
        title_line = (obj.get("description") or "").split("\n")[0].strip()
        title = f"{obj.get('brand') or ''} {title_line}".strip() or obj.get("slug", "")
        price = obj.get("price") or ""
        items.append({
            "title": title,
            "price": f"${price}" if price else "",
            "url": "https://www.depop.com/products/" + obj["slug"] + "/",
            "image_url": obj["image"],
            "category": obj.get("category") or "",
            "brand": obj.get("brand") or "",
        })
    return items


@st.cache_data(ttl=3600)
def similar_items(seed_url: str, limit: int = 24) -> list[dict]:
    """Depop's own 'more like this' feed for one listing, mapped to the
    standard listing dict. The API rejects out-of-browser callers, so the
    fetch runs inside a live product page."""
    try:
        return _similar_items(seed_url, limit)
    except PlaywrightError:
        # A dead cached browser should not poison the closet build.
        reset_browser()
        return _similar_items(seed_url, limit)


@st.cache_data(ttl=3600)
def search_listings(
    query: str, sort_by_score: bool = True, expand: bool = True
) -> list[dict]:
    """Scrape listings for a query. With `sort_by_score` (default), score
    and rank by profile terms; otherwise keep Depop's relevance order.
    `expand` controls the query-expansion loop for precise searches.

    Results are cached per query for 1 hour, so repeated outfit searches
    reuse the last scrape instead of launching Playwright again.
    """
    if sort_by_score:
        ensure_mock_profile()
        profile = load_profile()
        taste_words = generate_taste_profile()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            listings = scrape_once(query, expand)
        except Exception as exc:
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"Failed after {MAX_ATTEMPTS} attempts: {exc}") from exc
            delay = random.uniform(*RETRY_DELAY_RANGE)
            print(f"Attempt {attempt} failed ({exc}); retrying in {delay:.1f}s...", file=sys.stderr)
            time.sleep(delay)
            continue

        if sort_by_score:
            for listing in listings:
                listing["score"] = score_listing(
                    listing["title"], profile, taste_words
                )
            listings.sort(key=lambda item: item["score"], reverse=True)
        return listings


def main() -> None:
    listings = search_listings(DEFAULT_QUERY)
    print(json.dumps(listings, ensure_ascii=False, indent=2))
    print(f"Success: scraped {len(listings)} listings.", file=sys.stderr)


if __name__ == "__main__":
    main()
