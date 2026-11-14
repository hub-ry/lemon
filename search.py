"""Scrape Depop search listings, score them against the saved profile
preferences, and print the ranked results as a JSON array."""

import asyncio
import json
import random
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote_plus

import streamlit as st
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

from profile import load_profile, save_preference
from taste import generate_taste_profile

SEARCH_BASE = "https://www.depop.com/search/?q="
DEFAULT_QUERY = "vintage levis 501"
NUM_LISTINGS = 24
SPECIFIC_QUERY_MIN = 5
MAX_ATTEMPTS = 2
RETRY_DELAY_RANGE = (0.5, 1.5)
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

# Network and wait budgets. The old 60s/30s/1.2s/4s waits made a 17-query
# generate sit on a spinner for minutes even before vision ran.
GOTO_TIMEOUT_MS = 20_000
SELECTOR_TIMEOUT_MS = 12_000
SCROLL_WAIT_MS = 300
SCROLL_COUNT = 1
SIMILAR_WAIT_MS = 500
MAX_CONCURRENT_PAGES = 4

# Disk cache survives Streamlit restarts; st.cache_data does not.
SEARCH_TTL_SECONDS = 6 * 60 * 60
_CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "search.sqlite"
_CACHE_LOCK = threading.Lock()


def set_cache_path(path: str | Path) -> None:
    """Tests point the search cache at a temp file."""
    global _CACHE_PATH
    _CACHE_PATH = Path(path)


def cache_path() -> Path:
    return _CACHE_PATH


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


def _connect_cache() -> sqlite3.Connection:
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_CACHE_PATH), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS search_results ("
        "cache_key TEXT PRIMARY KEY, "
        "query TEXT NOT NULL, "
        "expand INTEGER NOT NULL, "
        "fetched_at REAL NOT NULL, "
        "listings_json TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS similar_results ("
        "cache_key TEXT PRIMARY KEY, "
        "seed_url TEXT NOT NULL, "
        "limit_n INTEGER NOT NULL, "
        "fetched_at REAL NOT NULL, "
        "listings_json TEXT NOT NULL)"
    )
    return conn


def _search_cache_key(query: str, expand: bool) -> str:
    return f"{query}\x1f{int(bool(expand))}"


def _similar_cache_key(seed_url: str, limit: int) -> str:
    return f"{seed_url}\x1f{int(limit)}"


def search_cache_get(query: str, expand: bool) -> list[dict] | None:
    """Raw listings for (query, expand) if they are still within the TTL."""
    key = _search_cache_key(query, expand)
    with _CACHE_LOCK:
        conn = None
        try:
            conn = _connect_cache()
            row = conn.execute(
                "SELECT fetched_at, listings_json FROM search_results "
                "WHERE cache_key = ?",
                (key,),
            ).fetchone()
        except sqlite3.Error as exc:
            print(f"[search] cache read failed: {exc}", file=sys.stderr)
            return None
        finally:
            if conn is not None:
                conn.close()
    if row is None:
        return None
    fetched_at, payload = row
    if time.time() - fetched_at > SEARCH_TTL_SECONDS:
        return None
    try:
        listings = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(listings, list):
        return None
    return listings


def search_cache_put(query: str, expand: bool, listings: list[dict]) -> None:
    """Store raw listings. Empty results are not cached, so a blocked
    scrape cannot poison the next generate."""
    if not listings:
        return
    key = _search_cache_key(query, expand)
    with _CACHE_LOCK:
        conn = None
        try:
            conn = _connect_cache()
            conn.execute(
                "INSERT INTO search_results "
                "(cache_key, query, expand, fetched_at, listings_json) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(cache_key) DO UPDATE SET "
                "fetched_at = excluded.fetched_at, "
                "listings_json = excluded.listings_json",
                (key, query, int(bool(expand)), time.time(),
                 json.dumps(listings)),
            )
            conn.commit()
        except sqlite3.Error as exc:
            print(f"[search] cache write failed: {exc}", file=sys.stderr)
        finally:
            if conn is not None:
                conn.close()


def similar_cache_get(seed_url: str, limit: int) -> list[dict] | None:
    key = _similar_cache_key(seed_url, limit)
    with _CACHE_LOCK:
        conn = None
        try:
            conn = _connect_cache()
            row = conn.execute(
                "SELECT fetched_at, listings_json FROM similar_results "
                "WHERE cache_key = ?",
                (key,),
            ).fetchone()
        except sqlite3.Error as exc:
            print(f"[search] similar cache read failed: {exc}", file=sys.stderr)
            return None
        finally:
            if conn is not None:
                conn.close()
    if row is None:
        return None
    fetched_at, payload = row
    if time.time() - fetched_at > SEARCH_TTL_SECONDS:
        return None
    try:
        listings = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(listings, list):
        return None
    return listings


def similar_cache_put(seed_url: str, limit: int, listings: list[dict]) -> None:
    if not listings:
        return
    key = _similar_cache_key(seed_url, limit)
    with _CACHE_LOCK:
        conn = None
        try:
            conn = _connect_cache()
            conn.execute(
                "INSERT INTO similar_results "
                "(cache_key, seed_url, limit_n, fetched_at, listings_json) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(cache_key) DO UPDATE SET "
                "fetched_at = excluded.fetched_at, "
                "listings_json = excluded.listings_json, "
                "limit_n = excluded.limit_n",
                (key, seed_url, int(limit), time.time(),
                 json.dumps(listings)),
            )
            conn.commit()
        except sqlite3.Error as exc:
            print(f"[search] similar cache write failed: {exc}", file=sys.stderr)
        finally:
            if conn is not None:
                conn.close()


def _new_stealth() -> Stealth:
    return Stealth(
        navigator_user_agent_override=random.choice(USER_AGENTS),
        navigator_platform_override="MacIntel",
        navigator_vendor_override="Google Inc.",
    )


@st.cache_resource
def _playwright():
    """Persistent Playwright runtime with stealth hooks applied once."""
    pw = sync_playwright().start()
    _new_stealth().hook_playwright_context(pw)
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


def _page_kwargs() -> dict:
    return {
        "user_agent": random.choice(USER_AGENTS),
        "viewport": {"width": 1440, "height": 900},
    }


def _merge_listings(base: list[dict], extra: list[dict]) -> list[dict]:
    """Append `extra` items not already in `base`, keeping base order."""
    seen = {item["url"] for item in base}
    merged = list(base)
    for item in extra:
        if item["url"] not in seen:
            seen.add(item["url"])
            merged.append(item)
    return merged


def _collect_from_html(html: str, listings: list[dict], seen_urls: set[str]) -> None:
    for item in parse_listings(html):
        if item["url"] in seen_urls:
            continue
        seen_urls.add(item["url"])
        listings.append(item)


def _scrape_with_browser(browser, query: str, expand: bool = True) -> list[dict]:
    """Scrape up to NUM_LISTINGS unique listings across expanded queries.

    Precise queries like brand names can pass expand=False to skip the
    expansion loop and scrape a single search page.
    """
    listings: list[dict] = []
    seen_urls: set[str] = set()
    page = browser.new_page(**_page_kwargs())
    try:
        for extra in (QUERY_EXPANSIONS if expand else [""]):
            if extra and extra in query.lower():
                continue
            expanded = " ".join(part for part in (query, extra) if part)
            response = page.goto(
                SEARCH_BASE + quote_plus(expanded),
                wait_until="domcontentloaded",
                timeout=GOTO_TIMEOUT_MS,
            )
            if response is not None and response.status == 403:
                raise RuntimeError("HTTP 403")
            page.wait_for_selector("li.B382Gq_listItem", timeout=SELECTOR_TIMEOUT_MS)
            if "Forbidden" in page.title():
                raise RuntimeError("HTTP 403")
            for _ in range(SCROLL_COUNT):
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                page.wait_for_timeout(SCROLL_WAIT_MS)
            html = page.content()
            before = len(listings)
            _collect_from_html(html, listings, seen_urls)
            print(
                f"[scrape] query={expanded!r} html_len={len(html)} "
                f"items={len(listings) - before} total={len(listings)} "
                f"title={page.title()!r}"
            )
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


async def _scrape_with_page(page, query: str, expand: bool = True) -> list[dict]:
    """Async counterpart of _scrape_with_browser, used for concurrent jobs."""
    listings: list[dict] = []
    seen_urls: set[str] = set()
    for extra in (QUERY_EXPANSIONS if expand else [""]):
        if extra and extra in query.lower():
            continue
        expanded = " ".join(part for part in (query, extra) if part)
        response = await page.goto(
            SEARCH_BASE + quote_plus(expanded),
            wait_until="domcontentloaded",
            timeout=GOTO_TIMEOUT_MS,
        )
        if response is not None and response.status == 403:
            raise RuntimeError("HTTP 403")
        await page.wait_for_selector(
            "li.B382Gq_listItem", timeout=SELECTOR_TIMEOUT_MS
        )
        if "Forbidden" in await page.title():
            raise RuntimeError("HTTP 403")
        for _ in range(SCROLL_COUNT):
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(SCROLL_WAIT_MS)
        html = await page.content()
        before = len(listings)
        _collect_from_html(html, listings, seen_urls)
        print(
            f"[scrape] query={expanded!r} html_len={len(html)} "
            f"items={len(listings) - before} total={len(listings)} "
            f"title={(await page.title())!r}"
        )
        if len(listings) >= NUM_LISTINGS:
            break
    if not listings:
        raise RuntimeError("no listings found")
    return listings


async def _scrape_query_async(page, query: str, expand: bool = True) -> list[dict]:
    listings = await _scrape_with_page(page, query, expand)
    if len(listings) < SPECIFIC_QUERY_MIN:
        broader = " ".join(query.split()[:-1])
        if broader:
            extra = await _scrape_with_page(page, broader, expand)
            listings = _merge_listings(listings, extra)
    return listings


def _run_async(coro):
    """Run a coroutine, even if Streamlit already has an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _scrape_jobs_async(
    jobs: list[tuple[int, str, bool]],
    on_job_done=None,
) -> dict[int, list[dict]]:
    """Scrape uncached jobs on one browser with several pages at a time.

    Playwright's sync API is not thread-safe, so this uses the async API
    on a single event loop and a fresh browser that is closed afterwards.
    It never touches the Streamlit-cached sync browser.
    """
    results: dict[int, list[dict]] = {}
    stealth = _new_stealth()
    async with async_playwright() as pw:
        stealth.hook_playwright_context(pw)
        browser = await pw.chromium.launch(headless=True)
        try:
            sem = asyncio.Semaphore(MAX_CONCURRENT_PAGES)

            async def run_one(index: int, query: str, expand: bool) -> None:
                async with sem:
                    started = time.perf_counter()
                    context = await browser.new_context(**_page_kwargs())
                    page = await context.new_page()
                    try:
                        listings: list[dict] = []
                        last_exc: Exception | None = None
                        for attempt in range(1, MAX_ATTEMPTS + 1):
                            try:
                                listings = await _scrape_query_async(
                                    page, query, expand
                                )
                                last_exc = None
                                break
                            except Exception as exc:
                                last_exc = exc
                                if attempt == MAX_ATTEMPTS:
                                    break
                                delay = random.uniform(*RETRY_DELAY_RANGE)
                                print(
                                    f"[search] query={query!r} attempt "
                                    f"{attempt} failed ({exc}); "
                                    f"retrying in {delay:.1f}s",
                                    file=sys.stderr,
                                )
                                await asyncio.sleep(delay)
                        elapsed = time.perf_counter() - started
                        if last_exc is not None and not listings:
                            print(
                                f"[search] MISS query={query!r} "
                                f"elapsed={elapsed:.2f}s FAILED: {last_exc}",
                                file=sys.stderr,
                            )
                            results[index] = []
                        else:
                            print(
                                f"[search] MISS query={query!r} "
                                f"items={len(listings)} elapsed={elapsed:.2f}s"
                            )
                            search_cache_put(query, expand, listings)
                            results[index] = listings
                    finally:
                        try:
                            await context.close()
                        except Exception:
                            pass
                    if on_job_done is not None:
                        on_job_done(index, query, results[index])

            await asyncio.gather(
                *(run_one(index, query, expand) for index, query, expand in jobs)
            )
        finally:
            try:
                await browser.close()
            except Exception:
                pass
    return results


def scrape_queries_concurrent(
    jobs: list[tuple[int, str, bool]],
    on_job_done=None,
) -> dict[int, list[dict]]:
    """Public hook so tests can stub the Playwright batch."""
    if not jobs:
        return {}
    return _run_async(_scrape_jobs_async(jobs, on_job_done=on_job_done))


def _normalize_job(job) -> tuple[str, bool, str]:
    if isinstance(job, dict):
        query = job["query"]
        expand = bool(job.get("expand", True))
        slot = str(job.get("slot") or "items")
        return query, expand, slot
    if isinstance(job, (tuple, list)) and len(job) >= 2:
        return str(job[0]), bool(job[1]), "items"
    raise TypeError(f"bad search job: {job!r}")


def _score_listings(listings: list[dict]) -> list[dict]:
    ensure_mock_profile()
    profile = load_profile()
    taste_words = generate_taste_profile()
    scored = []
    for listing in listings:
        item = dict(listing)
        item["score"] = score_listing(item["title"], profile, taste_words)
        scored.append(item)
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored


last_batch_stats: dict = {"hits": 0, "misses": 0}


def search_listings_many(
    jobs: list,
    sort_by_score: bool = False,
    on_progress=None,
) -> list[list[dict]]:
    """Fetch many (query, expand) searches, using the disk cache and
    scraping only the misses concurrently.

    `jobs` is a list of dicts with `query`, optional `expand` (default
    True) and optional `slot` (used only for progress text). Results
    line up with `jobs`.
    """
    parsed = [_normalize_job(job) for job in jobs]
    results: list[list[dict] | None] = [None] * len(parsed)
    done_by_slot: dict[str, int] = {}
    total_by_slot: dict[str, int] = {}
    for _query, _expand, slot in parsed:
        total_by_slot[slot] = total_by_slot.get(slot, 0) + 1
        done_by_slot.setdefault(slot, 0)

    def announce(slot: str) -> None:
        if on_progress is None:
            return
        done_by_slot[slot] += 1
        label = "brands" if slot == "brand" else (
            f"{slot}s" if not slot.endswith("s") else slot
        )
        on_progress(f"Searching {label} {done_by_slot[slot]}/{total_by_slot[slot]}")

    global last_batch_stats
    misses: list[tuple[int, str, bool]] = []
    hits = 0
    for index, (query, expand, slot) in enumerate(parsed):
        cached = search_cache_get(query, expand)
        if cached is not None:
            print(
                f"[search] HIT query={query!r} items={len(cached)}"
            )
            results[index] = cached
            announce(slot)
            hits += 1
        else:
            misses.append((index, query, expand))
    last_batch_stats = {"hits": hits, "misses": len(misses)}

    if misses:
        if on_progress is not None and not any(results):
            on_progress(
                f"Searching Depop ({len(misses)} quer"
                f"{'y' if len(misses) == 1 else 'ies'})..."
            )

        def on_job_done(index: int, query: str, listings: list[dict]) -> None:
            _query, _expand, slot = parsed[index]
            announce(slot)

        scraped = scrape_queries_concurrent(misses, on_job_done=on_job_done)
        for index, query, expand in misses:
            listings = scraped.get(index, [])
            results[index] = listings
            search_cache_put(query, expand, listings)

    finalized: list[list[dict]] = []
    for listings in results:
        items = list(listings or [])
        if sort_by_score:
            items = _score_listings(items)
        finalized.append(items)
    return finalized


def _similar_items(seed_url: str, limit: int) -> list[dict]:
    browser = get_healthy_browser()
    page = browser.new_page(**_page_kwargs())
    try:
        page.goto(
            seed_url, wait_until="domcontentloaded", timeout=GOTO_TIMEOUT_MS
        )
        page.wait_for_timeout(SIMILAR_WAIT_MS)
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
    for obj in raw or []:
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
def similar_items(seed_url: str, limit: int = 12) -> list[dict]:
    """Depop's own 'more like this' feed for one listing, mapped to the
    standard listing dict. The API rejects out-of-browser callers, so the
    fetch runs inside a live product page."""
    cached = similar_cache_get(seed_url, limit)
    if cached is not None:
        print(f"[search] similar HIT seed={seed_url!r} items={len(cached)}")
        return cached
    started = time.perf_counter()
    try:
        items = _similar_items(seed_url, limit)
    except PlaywrightError:
        # A dead cached browser should not poison the closet build.
        reset_browser()
        items = _similar_items(seed_url, limit)
    print(
        f"[search] similar MISS seed={seed_url!r} items={len(items)} "
        f"elapsed={time.perf_counter() - started:.2f}s"
    )
    similar_cache_put(seed_url, limit, items)
    return items


@st.cache_data(ttl=3600)
def search_listings(
    query: str, sort_by_score: bool = True, expand: bool = True
) -> list[dict]:
    """Scrape listings for a query. With `sort_by_score` (default), score
    and rank by profile terms; otherwise keep Depop's relevance order.
    `expand` controls the query-expansion loop for precise searches.

    Results are cached on disk per (query, expand) for six hours, so a
    Streamlit restart does not force a fresh scrape.
    """
    listings = search_cache_get(query, expand)
    if listings is not None:
        print(f"[search] HIT query={query!r} items={len(listings)}")
    else:
        started = time.perf_counter()
        last_exc: Exception | None = None
        listings = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                listings = scrape_once(query, expand)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt == MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"Failed after {MAX_ATTEMPTS} attempts: {exc}"
                    ) from exc
                delay = random.uniform(*RETRY_DELAY_RANGE)
                print(
                    f"Attempt {attempt} failed ({exc}); "
                    f"retrying in {delay:.1f}s...",
                    file=sys.stderr,
                )
                time.sleep(delay)
        print(
            f"[search] MISS query={query!r} items={len(listings)} "
            f"elapsed={time.perf_counter() - started:.2f}s"
        )
        search_cache_put(query, expand, listings)

    if sort_by_score:
        return _score_listings(listings)
    return list(listings)


def main() -> None:
    listings = search_listings(DEFAULT_QUERY)
    print(json.dumps(listings, ensure_ascii=False, indent=2))
    print(f"Success: scraped {len(listings)} listings.", file=sys.stderr)


if __name__ == "__main__":
    main()
