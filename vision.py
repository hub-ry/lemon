"""Vision scoring for style fit, backed by DeepSeek Flash and a SQLite cache."""

import base64
import json
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import threading
from pathlib import Path

import requests

from llm import get_vision_client
from search import USER_AGENTS
from style_data import style_context

CACHE_PATH = Path(__file__).with_name("vision_cache.db")

# Braces are doubled so SCORE_PROMPT.format(style=...) survives.
SCORE_PROMPT = (
    "You are an expert fashion stylist. Score how well this clothing item "
    "fits the fashion style '{style}'. Consider silhouette, fabric, color "
    "palette, and details. Reply with JSON only: "
    '{{"score": <integer 0-10>, "reason": "<up to 5 words>"}}'
)

OUTFIT_PROMPT = (
    "You are an expert fashion stylist. Here are three clothing pieces: "
    "a top, a bottom, and shoes, for the fashion style '{style}'. Judge "
    "how well they work together as one cohesive outfit: color harmony, "
    "silhouette, formality match, and style consistency. Reply with JSON "
    'only: {{"score": <integer 0-10>, "reason": "<up to 8 words>"}}'
)

# Assembly only samples this many items from the pool head, so the head
# gets full coverage. A random deep sample of the rest lets vision promote
# sleepers that text search buried.
VISION_WINDOW = 8
DISCOVERY_SAMPLE = 2

# Bump when the prompts change; stale cache rows then never match.
PROMPT_VERSION = 2


def _cache_key(url: str, style: str) -> str:
    return f"v{PROMPT_VERSION}:{url}:{style}"

_client = None
_client_model = None
# Per-process cache of fetched images; combos share items, so this cuts
# repeat downloads during outfit judging.
_DATA_URL_CACHE: dict[str, str] = {}

# Circuit breaker: after a few empty replies in a row the API is in a
# degraded mood; stop calling and ride Depop's order until the cooldown.
_CONSECUTIVE_EMPTY = 0
_COOLDOWN_UNTIL = 0.0
_COOLDOWN_SECONDS = 90

# A generate must never stall on vision. One 20s budget covers every
# rerank_pool call in a search; each API call is capped well below the
# old 120s timeout that left the spinner spinning for minutes.
VISION_RERANK_BUDGET = 20.0
VISION_CALL_TIMEOUT = 8.0
VISION_RETRY_SLEEP = 0.2
VISION_OUTFIT_BUDGET = 3.0

_budget_lock = threading.Lock()
_deadline: float | None = None


def start_vision_budget(seconds: float = VISION_RERANK_BUDGET) -> None:
    """Start a process-wide deadline for subsequent vision calls."""
    global _deadline
    with _budget_lock:
        _deadline = time.monotonic() + seconds


def clear_vision_budget() -> None:
    global _deadline
    with _budget_lock:
        _deadline = None


def vision_budget_remaining() -> float | None:
    """Seconds left on the active budget, or None when no budget is set."""
    with _budget_lock:
        if _deadline is None:
            return None
        return _deadline - time.monotonic()


def vision_budget_exhausted() -> bool:
    remaining = vision_budget_remaining()
    return remaining is not None and remaining <= 0.05


def _call_timeout() -> float:
    remaining = vision_budget_remaining()
    if remaining is None:
        return VISION_CALL_TIMEOUT
    return max(0.0, min(VISION_CALL_TIMEOUT, remaining))




def _get_client():
    """One shared vision client: DeepSeek first, then XAI. None if no key."""
    global _client, _client_model
    if _client is None:
        _client, _client_model = get_vision_client()
    return _client, _client_model


def _connect_cache() -> sqlite3.Connection:
    conn = sqlite3.connect(CACHE_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS vision_scores ("
        "key TEXT NOT NULL, style TEXT NOT NULL, "
        "score INTEGER NOT NULL, reason TEXT NOT NULL, "
        "PRIMARY KEY (key, style))"
    )
    return conn


def _cached(url: str, style: str) -> dict | None:
    with _connect_cache() as conn:
        row = conn.execute(
            "SELECT score, reason FROM vision_scores "
            "WHERE key = ? AND style = ?",
            (_cache_key(url, style), style),
        ).fetchone()
    if row is None:
        return None
    return {"score": row[0], "reason": row[1]}


def _store(url: str, style: str, score: int, reason: str) -> None:
    with _connect_cache() as conn:
        conn.execute(
            "INSERT INTO vision_scores (key, style, score, reason) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(key, style) DO UPDATE SET score = excluded.score, "
            "reason = excluded.reason",
            (_cache_key(url, style), style, score, reason),
        )


def image_data_url(url: str) -> str:
    """Download and inline the image; API servers cannot always reach CDNs."""
    if url in _DATA_URL_CACHE:
        return _DATA_URL_CACHE[url]
    response = requests.get(
        url, timeout=5, headers={"User-Agent": USER_AGENTS[0]}
    )
    response.raise_for_status()
    mime = response.headers.get("Content-Type", "image/jpeg").split(";")[0]
    encoded = base64.b64encode(response.content).decode()
    data_url = f"data:{mime};base64,{encoded}"
    _DATA_URL_CACHE[url] = data_url
    return data_url


def _parse_score(raw: str) -> dict | None:
    """Pull {score, reason} out of a model reply; None when unparseable."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            score = int(parsed.get("score", -1))
            if 0 <= score <= 10:
                return {"score": score, "reason": str(parsed.get("reason", ""))[:60]}
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    # Fallback: a labeled score in prose, like "Score: 7".
    score_match = re.search(r"score\s*[:=]\s*(\d{1,2})", raw, re.IGNORECASE)
    if score_match:
        score = int(score_match.group(1))
        if 0 <= score <= 10:
            return {"score": score, "reason": raw.strip()[:60]}
    return None


def _ask_vision(content: list[dict]) -> dict | None:
    """One vision call, retrying empty or truncated replies once. Opens a
    circuit breaker after repeated empty replies: the provider is
    degraded, so stop calling and keep Depop's order for a while."""
    global _CONSECUTIVE_EMPTY, _COOLDOWN_UNTIL
    client, model = _get_client()
    if client is None:
        return None
    if time.monotonic() < _COOLDOWN_UNTIL:
        return None
    if vision_budget_exhausted():
        return None
    timeout = _call_timeout()
    if timeout <= 0.05:
        return None
    raw = ""
    # One retry only when there is still time; never sleep for seconds.
    attempts = 2 if timeout > 3 else 1
    for attempt in range(attempts):
        if vision_budget_exhausted():
            return None
        timeout = _call_timeout()
        if timeout <= 0.05:
            return None
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=300,
            timeout=timeout,
        )
        raw = response.choices[0].message.content or ""
        if raw.strip():
            parsed = _parse_score(raw)
            if parsed is not None:
                _CONSECUTIVE_EMPTY = 0
                return parsed
        else:
            _CONSECUTIVE_EMPTY += 1
            if _CONSECUTIVE_EMPTY >= 3:
                _COOLDOWN_UNTIL = time.monotonic() + _COOLDOWN_SECONDS
                print(
                    "vision API degraded (empty replies); "
                    f"using Depop's order for {_COOLDOWN_SECONDS}s"
                )
                return None
        if attempt + 1 < attempts and not vision_budget_exhausted():
            time.sleep(min(VISION_RETRY_SLEEP, max(0.0, _call_timeout())))
    print(f"vision parse failed after retries: {raw[:120]!r}")
    return None


def score_item_for_style(image_url: str, style: str) -> dict | None:
    """Vision score for one item, cached by (url, style). None on failure."""
    if not image_url:
        return None
    cached = _cached(image_url, style)
    if cached is not None:
        return cached
    try:
        data_url = image_data_url(image_url)
    except requests.RequestException:
        return None
    prompt = SCORE_PROMPT.format(style=style)
    context = style_context(style)
    if context:
        prompt = f"{prompt} {context}"
    parsed = _ask_vision([
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    if parsed is not None:
        _store(image_url, style, parsed["score"], parsed["reason"])
    return parsed


def score_outfit(outfit: dict, style: str) -> dict | None:
    """Vision-judge one full outfit, cached by its item URLs."""
    urls = [
        item.get("image_url") for item in outfit.values()
        if item.get("image_url")
    ]
    if not urls:
        return None
    cache_key = "|".join(sorted(urls))
    cached = _cached(cache_key, style)
    if cached is not None:
        return cached
    content: list[dict] = []
    prompt = OUTFIT_PROMPT.format(style=style)
    context = style_context(style)
    if context:
        prompt = f"{prompt} {context}"
    content.append({"type": "text", "text": prompt})
    for url in urls:
        try:
            content.append(
                {"type": "image_url", "image_url": {"url": image_data_url(url)}}
            )
        except requests.RequestException:
            return None
    parsed = _ask_vision(content)
    if parsed is not None:
        _store(cache_key, style, parsed["score"], parsed["reason"])
    return parsed



def _drain_vision_futures(futures, describe) -> list[tuple[object, dict | None]]:
    """Collect vision futures, abandoning leftovers when the budget ends."""
    pending = {future: tag for tag, future in futures}
    collected: list[tuple[object, dict | None]] = []
    while pending:
        remaining = vision_budget_remaining()
        if remaining is not None and remaining <= 0.05:
            print(f"vision {describe} skipped remaining calls (budget exhausted)")
            for future in pending:
                future.cancel()
            for tag in pending.values():
                collected.append((tag, None))
            break
        timeout = 0.5 if remaining is None else max(0.05, min(0.5, remaining))
        done, _leftover = wait(
            pending.keys(), timeout=timeout, return_when=FIRST_COMPLETED
        )
        if not done:
            continue
        for future in done:
            tag = pending.pop(future)
            try:
                result = future.result(timeout=0)
            except Exception as exc:
                print(f"vision call failed for {tag!r}: {type(exc).__name__}")
                result = None
            collected.append((tag, result))
    return collected


def rank_outfits(candidates: list[dict], style: str) -> list[dict]:
    """Vision-judge full outfits and order them best first. Unscored
    candidates trail in their original order."""
    if not candidates:
        return candidates
    if vision_budget_exhausted():
        print("outfit vision skipped (budget exhausted)")
        return candidates
    scored: list[tuple[int, dict]] = []
    unscored: list[dict] = []
    executor = ThreadPoolExecutor(max_workers=3)
    try:
        futures = [
            (
                candidate,
                executor.submit(score_outfit, candidate["outfit"], style),
            )
            for candidate in candidates
        ]
        for candidate, result in _drain_vision_futures(futures, "outfit rank"):
            if result is None:
                unscored.append(candidate)
            else:
                candidate["outfit_score"] = result["score"]
                candidate["outfit_reason"] = result["reason"]
                scored.append((result["score"], candidate))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [candidate for _, candidate in scored] + unscored


def rerank_pool(items: list[dict]) -> list[dict]:
    """Vision-rank a pool: head plus random deep draws. Depop's order
    breaks ties. If the vision API is missing or fails, the pool passes
    through unchanged."""
    if not items:
        return items

    count = len(items)
    if count <= VISION_WINDOW:
        candidate_indexes = list(range(count))
    else:
        deep = random.sample(
            range(VISION_WINDOW, count),
            min(DISCOVERY_SAMPLE, count - VISION_WINDOW),
        )
        candidate_indexes = list(range(VISION_WINDOW)) + deep

    # Apply disk-cached scores immediately so a warm generate can rerank
    # without waiting on the API. Only uncached items spend the budget.
    scored: list[tuple[int, dict]] = []
    unscored: list[dict] = []
    need_api: list[int] = []
    for index in candidate_indexes:
        item = items[index]
        image_url = item.get("image_url")
        style = item.get("style") or "Default"
        cached = _cached(image_url, style) if image_url else None
        if cached is not None:
            item["vision_score"] = cached["score"]
            item["vision_reason"] = cached["reason"]
            scored.append((cached["score"], item))
        else:
            need_api.append(index)

    client, _model = _get_client()
    if not need_api:
        pass
    elif client is None:
        print("No vision API key found; skipping uncached vision rerank.")
        unscored.extend(items[index] for index in need_api)
        need_api = []
    elif vision_budget_exhausted():
        print("vision rerank skipped uncached items (budget exhausted)")
        unscored.extend(items[index] for index in need_api)
        need_api = []
    else:
        executor = ThreadPoolExecutor(max_workers=3)
        try:
            futures = [
                (
                    index,
                    executor.submit(
                        score_item_for_style,
                        items[index].get("image_url"),
                        items[index].get("style") or "Default",
                    ),
                )
                for index in need_api
            ]
            for index, result in _drain_vision_futures(futures, "rerank"):
                item = items[index]
                if result is None:
                    unscored.append(item)
                else:
                    item["vision_score"] = result["score"]
                    item["vision_reason"] = result["reason"]
                    scored.append((result["score"], item))
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    # Python sort is stable, so equal scores keep Depop's order.
    scored.sort(key=lambda pair: pair[0], reverse=True)

    seen = {id(item) for _, item in scored} | {id(item) for item in unscored}
    tail = [item for item in items if id(item) not in seen]
    return [item for _, item in scored] + unscored + tail
