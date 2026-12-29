from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .image_cache import default_image_cache_dir, get_cached_image
from .profile import parse_price_amount
from .store import ListingRecord, PersonalFinderStore

DEFAULT_VINTED_REPO = Path(os.environ.get("VINTED_FINDER_REPO") or "/Users/ryanhubbart/github/vinted-finder")
_DEPOP_SLUG_RE = re.compile(r"/products/([^/?#]+)")


def _depop_external_id(url: str) -> str:
    m = _DEPOP_SLUG_RE.search(url or "")
    if m:
        return m.group(1)
    parsed = urlparse(url or "")
    slug = parsed.path.strip("/").split("/")[-1]
    if slug:
        return slug
    return hashlib.sha256((url or "").encode("utf-8")).hexdigest()[:16]


def _format_usd(amount: float | None, fallback: str = "") -> str:
    if fallback:
        return fallback
    if amount is None:
        return ""
    return f"${amount:,.2f}"


def normalize_vinted_item(item: dict[str, Any], *, source_query: str = "") -> ListingRecord | None:
    if item.get("is_sold") or item.get("is_reserved") or item.get("is_hidden"):
        return None
    url = str(item.get("url") or "").strip()
    ext_id = str(item.get("id") or "").strip()
    if not url or not ext_id:
        return None

    price = item.get("price")
    if price is None or (isinstance(price, str) and not price.strip()):
        price = parse_price_amount(item.get("price_display") or item.get("price_text"))
    else:
        try:
            price = float(price)
        except (TypeError, ValueError):
            price = parse_price_amount(price)
            if price is None:
                price = parse_price_amount(item.get("price_display") or item.get("price_text"))

    currency = str(item.get("currency") or "USD").strip() or "USD"
    price_display = str(item.get("price_display") or item.get("price_text") or "").strip()
    if not price_display and price is not None:
        sym = {"USD": "$", "GBP": "£", "EUR": "€"}.get(currency, "")
        price_display = f"{sym}{price:,.2f}" if sym else f"{price:,.2f} {currency}"

    image_url = str(item.get("image_url") or "").strip()
    if not image_url:
        imgs = item.get("image_urls") or []
        if isinstance(imgs, list) and imgs:
            image_url = str(imgs[0])

    return ListingRecord(
        source="vinted",
        external_id=ext_id,
        url=url,
        title=str(item.get("title") or "").strip(),
        price=price,
        currency=currency,
        price_display=price_display,
        brand=str(item.get("brand") or "").strip(),
        size=str(item.get("size") or "").strip(),
        condition=str(item.get("condition") or "").strip(),
        category=str(item.get("category") or "").strip(),
        color=str(item.get("color") or "").strip(),
        image_url=image_url,
        source_query=source_query,
        raw_json=json.dumps(item, ensure_ascii=False),
    )


def normalize_depop_item(item: dict[str, Any], *, source_query: str = "") -> ListingRecord | None:
    url = str(item.get("url") or "").strip()
    if not url:
        return None
    ext_id = _depop_external_id(url)
    price_raw = item.get("price") or ""
    price = parse_price_amount(price_raw)
    price_display = _format_usd(price, str(price_raw).strip())

    return ListingRecord(
        source="depop",
        external_id=ext_id,
        url=url,
        title=str(item.get("title") or "").strip(),
        price=price,
        currency="USD",
        price_display=price_display,
        brand=str(item.get("brand") or "").strip(),
        size=str(item.get("size") or "").strip(),
        condition=str(item.get("condition") or "").strip(),
        category=str(item.get("category") or "").strip(),
        color=str(item.get("color") or "").strip(),
        image_url=str(item.get("image_url") or "").strip(),
        source_query=source_query or str(item.get("source_query") or ""),
        raw_json=json.dumps(item, ensure_ascii=False),
    )


def ingest_vinted(
    store: PersonalFinderStore,
    queries: list[str],
    *,
    limit_per_query: int = 12,
    domain: str = "vinted.com",
    vinted_repo: Path = DEFAULT_VINTED_REPO,
    vinted_python: Path | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    py = vinted_python or (vinted_repo / ".venv" / "bin" / "python")
    cli = vinted_repo / "cli.py"
    stats: dict[str, Any] = {
        "source": "vinted",
        "queries_run": 0,
        "fetched": 0,
        "inserted": 0,
        "updated": 0,
        "skipped": 0,
        "errors": [],
        "listing_keys": [],
    }
    if not py.exists() or not cli.exists():
        stats["errors"].append(f"vinted-finder not found at {vinted_repo}")
        return stats

    seen_keys: set[str] = set()
    for q in queries:
        stats["queries_run"] += 1
        cmd = [
            str(py),
            str(cli),
            "search",
            q,
            "--limit",
            str(limit_per_query),
            "--domain",
            domain,
            "--json",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(vinted_repo),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except Exception as exc:
            stats["errors"].append(f"{q!r}: {type(exc).__name__}: {exc}")
            continue

        stdout = (proc.stdout or "").strip()
        if not stdout:
            err = (proc.stderr or "").strip()[:200] or f"exit code {proc.returncode}"
            stats["errors"].append(f"{q!r}: {err}")
            continue

        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            stats["errors"].append(f"{q!r}: invalid JSON ({exc})")
            continue
        if not isinstance(payload, dict):
            stats["errors"].append(f"{q!r}: unexpected JSON payload type ({type(payload).__name__})")
            continue

        status = payload.get("status")
        if status not in ("ok", "empty"):
            stats["errors"].append(f"{q!r}: status={status} ({payload.get('error') or 'no detail'})")
            continue

        for raw_item in payload.get("listings") or []:
            rec = normalize_vinted_item(raw_item, source_query=q)
            if rec is None:
                stats["skipped"] += 1
                continue
            stats["fetched"] += 1
            is_new = store.upsert_listing(rec)
            if is_new:
                stats["inserted"] += 1
            else:
                stats["updated"] += 1
            if rec.listing_key not in seen_keys:
                seen_keys.add(rec.listing_key)
                stats["listing_keys"].append(rec.listing_key)

    return stats


def _query_overlap_score(query: str, target_queries: list[str]) -> int:
    q_toks = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    best = 0
    for tq in target_queries:
        t_toks = set(re.findall(r"[a-z0-9]+", tq.lower()))
        best = max(best, len(q_toks & t_toks))
    return best


def ingest_depop(
    store: PersonalFinderStore,
    queries: list[str],
    *,
    search_db_path: Path,
    limit_per_query: int = 12,
    live_depop: bool = False,
    depop_repo: Path | None = None,
    depop_python: Path | None = None,
    exclude_urls: set[str] | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "source": "depop",
        "queries_run": 0,
        "fetched": 0,
        "inserted": 0,
        "updated": 0,
        "skipped": 0,
        "errors": [],
        "listing_keys": [],
    }
    excluded = {u.strip().rstrip("/") for u in (exclude_urls or set())}
    max_total = max(1, limit_per_query * max(1, len(queries)))
    seen_keys: set[str] = set()

    if live_depop and depop_repo is not None:
        py = depop_python or (depop_repo / ".venv" / "bin" / "python")
        script = depop_repo / "search.py"
        if py.exists() and script.exists():
            for q in queries:
                stats["queries_run"] += 1
                try:
                    proc = subprocess.run(
                        [str(py), str(script), q],
                        cwd=str(depop_repo),
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                    if proc.returncode == 0 and (proc.stdout or "").strip():
                        items = json.loads(proc.stdout)
                        if isinstance(items, list):
                            for raw in items[:limit_per_query]:
                                rec = normalize_depop_item(raw, source_query=q)
                                if rec is None or rec.url.rstrip("/") in excluded:
                                    stats["skipped"] += 1
                                    continue
                                stats["fetched"] += 1
                                is_new = store.upsert_listing(rec)
                                stats["inserted" if is_new else "updated"] += 1
                                if rec.listing_key not in seen_keys:
                                    seen_keys.add(rec.listing_key)
                                    stats["listing_keys"].append(rec.listing_key)
                    else:
                        err = (proc.stderr or "").strip()[:160] or f"exit {proc.returncode}"
                        stats["errors"].append(f"live {q!r}: {err}")
                except Exception as exc:
                    stats["errors"].append(f"live {q!r}: {type(exc).__name__}: {exc}")
        else:
            stats["errors"].append(f"depop-finder search.py not found at {depop_repo}")

    if not search_db_path.exists():
        if not live_depop:
            stats["errors"].append(f"Depop cache DB not found at {search_db_path}")
        return stats

    conn = sqlite3.connect(str(search_db_path), timeout=30.0)
    try:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        rows: list[tuple[str, float, str]] = []
        if "search_results" in tables:
            rows = conn.execute(
                "SELECT query, fetched_at, listings_json FROM search_results ORDER BY fetched_at DESC"
            ).fetchall()
    finally:
        conn.close()

    rows.sort(
        key=lambda r: (_query_overlap_score(r[0], queries), float(r[1] or 0.0)),
        reverse=True,
    )

    per_cached_query = max(4, limit_per_query // 2)
    for cached_query, _fetched_at, lj in rows:
        if len(seen_keys) >= max_total:
            break
        try:
            items = json.loads(lj or "[]")
        except json.JSONDecodeError:
            continue
        taken_here = 0
        for raw in items:
            if len(seen_keys) >= max_total or taken_here >= per_cached_query:
                break
            rec = normalize_depop_item(raw, source_query=cached_query)
            if rec is None:
                stats["skipped"] += 1
                continue
            if rec.url.rstrip("/") in excluded:
                stats["skipped"] += 1
                continue
            if rec.listing_key in seen_keys:
                continue
            stats["fetched"] += 1
            is_new = store.upsert_listing(rec)
            stats["inserted" if is_new else "updated"] += 1
            seen_keys.add(rec.listing_key)
            stats["listing_keys"].append(rec.listing_key)
            taken_here += 1

    return stats


def cache_listing_images(
    store: PersonalFinderStore,
    listings: list[ListingRecord],
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_dir = cache_dir or default_image_cache_dir()
    stats: dict[str, Any] = {
        "cache_dir": str(resolved_dir),
        "total": len(listings),
        "cached": 0,
        "downloaded": 0,
        "failed": 0,
        "no_url": 0,
    }
    for rec in listings:
        _, local_path, status = get_cached_image(rec.image_url, cache_dir=resolved_dir)
        if local_path and local_path != rec.image_cache_path:
            rec.image_cache_path = local_path
            store.update_image_cache_path(rec.listing_key, local_path)
        if status.startswith("failed"):
            stats["failed"] += 1
        elif status in stats:
            stats[status] += 1
    stats["loaded"] = stats["cached"] + stats["downloaded"]
    return stats
