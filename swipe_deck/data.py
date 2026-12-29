from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import re
import sqlite3
import statistics
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

DEFAULT_IMAGE_CACHE_DIR = Path("/Volumes/EXTREME/depop-finder-image-cache")

CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("cargo pants", re.compile(r"\bcargo\b", re.I)),
    ("bomber jacket", re.compile(r"\bbomber\b|\bflight jacket\b", re.I)),
    ("work jacket", re.compile(r"\bdetroit\b|\bchore\b|\bwork\s*jacket\b|\bcarhartt\b.*\bjacket\b", re.I)),
    ("waxed jacket", re.compile(r"\bbarbour\b.*\b(jacket|coat|bedale|beaufort|royston)\b|\bwaxed\b", re.I)),
    ("vest", re.compile(r"\bvest\b|\bgilet\b", re.I)),
    ("jacket", re.compile(r"\bjacket\b|\bcoat\b|\bparka\b|\banorak\b|\bblazer\b|\bpuffer\b|\bwindbreaker\b", re.I)),
    ("hoodie", re.compile(r"\bhoodie\b|\bsweatshirt\b|\bzip[- ]?up\b", re.I)),
    ("sweater", re.compile(r"\bsweater\b|\bknit\b|\bcardigan\b|\bjumper\b|\bpullover\b", re.I)),
    ("jeans", re.compile(r"\bjeans?\b|\bdenim\b", re.I)),
    ("shorts", re.compile(r"\bshorts?\b|\bjorts\b", re.I)),
    ("pants", re.compile(r"\bpants?\b|\btrousers?\b|\bchinos?\b|\bslacks\b", re.I)),
    ("shirt", re.compile(r"\bshirt\b|\btee\b|\btop\b|\bpolo\b|\bflannel\b", re.I)),
]

PRICE_RE = re.compile(r"([0-9]+(?:\.[0-9]{1,2})?)")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


MUTED_TERMS = (
    "fireman",
    "firemen",
    "adidas tang",
    "frog button",
    "tang jacket",
    "tang suit",
    "pacsun",
    "pac sun",
    "zara",
)
_MUTED_RE = re.compile("|".join(rf"\b{re.escape(t)}\b" for t in MUTED_TERMS))


_ADIDAS_WORD_RE = re.compile(r"\badidas\b")
_TANG_WORD_RE = re.compile(r"\btang\b")


def is_muted_card(card: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(card.get(k) or "") for k in ("title", "brand", "source_query", "url")
    ).lower()
    normalized = re.sub(r"[_\-/]+", " ", haystack)
    if _MUTED_RE.search(normalized):
        return True
    return bool(_ADIDAS_WORD_RE.search(normalized) and _TANG_WORD_RE.search(normalized))


def parse_price(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) and val > 0 else None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    m = PRICE_RE.search(text)
    if not m:
        return None
    try:
        val = float(m.group(1))
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def format_price(price: float | None, fallback_display: str = "") -> str:
    if price is not None and math.isfinite(price):
        if abs(price - round(price)) < 0.005:
            return "$" + str(round(price))
        return "$" + f"{price:.2f}"
    return fallback_display.strip() or "—"


def infer_garment_category(title: str, source_query: str = "", category: str = "") -> str:
    combined = f"{title} {category} {source_query}".strip()
    for label, pattern in CATEGORY_PATTERNS:
        if pattern.search(combined):
            return label
    return "apparel"


_BRAND_ALIASES: dict[str, str] = {
    "kapital k": "kapital",
    "polo by ralph lauren": "polo ralph lauren",
    "c p company": "cp company",
    "story mfg": "story mfg",
    "engineered garments ny": "engineered garments",
    "our legacy workshop": "our legacy",
}


def normalize_brand(brand: str) -> str:
    b = re.sub(r"[.]+", "", (brand or "").strip().lower())
    b = re.sub(r"\s+", " ", b).strip()
    if b in {"", "unknown", "other", "none", "unbranded", "vintage", "n/a"}:
        return ""
    return _BRAND_ALIASES.get(b, b)


def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", (query or "").strip().lower())


def quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def stable_sort_key(listing_key: str) -> str:
    return hashlib.sha256(f"swatch-deck:{listing_key}".encode("utf-8")).hexdigest()


def resolve_local_image(
    image_cache_path: str,
    image_url: str,
    image_cache_dir: Path | None,
) -> str | None:
    candidates: list[Path] = []
    if image_cache_path:
        p = Path(image_cache_path)
        if not p.name.startswith("._"):
            candidates.append(p)
    if image_url and image_cache_dir is not None and image_cache_dir.exists():
        digest = hashlib.sha256(image_url.encode("utf-8")).hexdigest()[:24]
        candidates.append(image_cache_dir / f"{digest}.jpg")
        candidates.append(image_cache_dir / f"{digest}.webp")
        candidates.append(image_cache_dir / f"{digest}.png")
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 100:
                return str(cand)
        except OSError:
            continue
    return None


class SwipeDeckStore:

    def __init__(
        self,
        repo_root: Path | str,
        *,
        personal_db_path: Path | str | None = None,
        sell_tracker_db_path: Path | str | None = None,
        search_cache_db_path: Path | str | None = None,
        image_cache_dir: Path | str | None = None,
        taste_profile_path: Path | str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.personal_db_path = (Path(personal_db_path) if personal_db_path else self.repo_root / "personal_finder.sqlite").resolve()
        self.sell_tracker_db_path = (Path(sell_tracker_db_path) if sell_tracker_db_path else self.repo_root / "sell_tracker.sqlite").resolve()
        self.search_cache_db_path = (Path(search_cache_db_path) if search_cache_db_path else self.repo_root / ".cache" / "search.sqlite").resolve()
        self.image_cache_dir = Path(image_cache_dir).resolve() if image_cache_dir else DEFAULT_IMAGE_CACHE_DIR
        self.taste_profile_path = (Path(taste_profile_path) if taste_profile_path else self.repo_root / "personal_taste_profile.json").resolve()
        self._write_lock = threading.Lock()
        self._score_lock = threading.Lock()
        self._ensure_vote_tables()

    @contextmanager
    def _connect_personal(self, *, immediate: bool = False):
        self.personal_db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.personal_db_path),
            timeout=30.0,
            isolation_level=None if immediate else "",
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=30000")
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if immediate and conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            if immediate and conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _ensure_vote_tables(self) -> None:
        with self._connect_personal() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS personal_votes (
                    listing_key TEXT PRIMARY KEY,
                    label INTEGER NOT NULL CHECK(label IN (-1, 1)),
                    note TEXT NOT NULL DEFAULT '',
                    voted_at TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    brand TEXT NOT NULL DEFAULT '',
                    price REAL,
                    price_display TEXT NOT NULL DEFAULT '',
                    size TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    image_url TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS swipe_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    listing_key TEXT NOT NULL,
                    vote TEXT NOT NULL CHECK(vote IN ('up', 'down')),
                    label INTEGER NOT NULL CHECK(label IN (-1, 1)),
                    jev_score REAL,
                    listed_price REAL,
                    comp_median_price REAL,
                    is_wildcard INTEGER NOT NULL DEFAULT 0,
                    voted_at TEXT NOT NULL,
                    reverted_at TEXT
                )
                """
            )
            conn.commit()

    def _load_personal_votes(self) -> dict[str, dict[str, Any]]:
        if not self.personal_db_path.exists():
            return {}
        with self._connect_personal() as conn:
            rows = conn.execute(
                "SELECT listing_key, label, note, voted_at FROM personal_votes"
            ).fetchall()
        return {
            r["listing_key"]: {
                "label": int(r["label"]),
                "vote": "up" if int(r["label"]) == 1 else "down",
                "note": r["note"] or "",
                "voted_at": r["voted_at"] or "",
            }
            for r in rows
        }

    def _load_personal_scores(self) -> dict[str, dict[str, Any]]:
        if not self.personal_db_path.exists():
            return {}
        with self._connect_personal() as conn:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "personal_scores" not in tables:
                return {}
            rows = conn.execute(
                """
                SELECT listing_key, model_id, resolved_model, taste_prob,
                       sub_scores_json, cost_usd, image_status, scored_at
                FROM personal_scores
                WHERE error IS NULL AND taste_prob IS NOT NULL
                ORDER BY scored_at DESC, id DESC
                """
            ).fetchall()
        scores: dict[str, dict[str, Any]] = {}
        for r in rows:
            lk = r["listing_key"]
            if lk in scores:
                continue
            try:
                sub = json.loads(r["sub_scores_json"] or "{}")
            except json.JSONDecodeError:
                sub = {}
            scores[lk] = {
                "model_id": r["model_id"],
                "resolved_model": r["resolved_model"],
                "taste_prob": float(r["taste_prob"]),
                "taste_match": float(sub.get("taste_match", r["taste_prob"])),
                "silhouette_vibe": float(sub["silhouette_vibe"]) if "silhouette_vibe" in sub else None,
                "price_value": float(sub["price_value"]) if "price_value" in sub else None,
                "cost_usd": float(r["cost_usd"] or 0.0),
                "image_status": r["image_status"] or "",
                "scored_at": r["scored_at"] or "",
            }
        return scores

    def _load_merged_listings(self) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}

        if self.personal_db_path.exists():
            with self._connect_personal() as conn:
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "listings" in tables:
                    for r in conn.execute("SELECT * FROM listings").fetchall():
                        d = dict(r)
                        lk = d["listing_key"]
                        price = parse_price(d.get("price"))
                        if price is None:
                            price = parse_price(d.get("price_display"))
                        merged[lk] = {
                            "listing_key": lk,
                            "source": (d.get("source") or "").lower(),
                            "external_id": d.get("external_id") or "",
                            "url": d.get("url") or "",
                            "title": d.get("title") or "",
                            "brand": d.get("brand") or "",
                            "size": d.get("size") or "",
                            "condition": d.get("condition") or "",
                            "category": d.get("category") or "",
                            "color": d.get("color") or "",
                            "price": price,
                            "currency": d.get("currency") or "USD",
                            "price_display": format_price(price, d.get("price_display") or ""),
                            "image_url": d.get("image_url") or "",
                            "image_cache_path": d.get("image_cache_path") or "",
                            "source_query": d.get("source_query") or "",
                            "first_seen_at": d.get("first_seen_at") or "",
                            "last_seen_at": d.get("last_seen_at") or "",
                            "likes": None,
                            "tracker_status": None,
                            "origin_dbs": ["personal_finder"],
                        }

        if self.sell_tracker_db_path.exists():
            conn = sqlite3.connect(str(self.sell_tracker_db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                query_map: dict[str, str] = {}
                if "listing_queries" in tables:
                    for qr in conn.execute(
                        "SELECT listing_key, query FROM listing_queries ORDER BY first_seen_at ASC"
                    ).fetchall():
                        query_map.setdefault(qr["listing_key"], qr["query"])
                if "listings" in tables:
                    for r in conn.execute("SELECT * FROM listings").fetchall():
                        d = dict(r)
                        lk = d["listing_key"]
                        price = parse_price(d.get("last_price"))
                        if price is None:
                            price = parse_price(d.get("initial_price"))
                        if price is None:
                            price = parse_price(d.get("price_display"))
                        sq = query_map.get(lk, "")
                        if lk in merged:
                            existing = merged[lk]
                            if not existing["image_cache_path"] and d.get("image_cache_path"):
                                existing["image_cache_path"] = d["image_cache_path"]
                            if not existing["source_query"] and sq:
                                existing["source_query"] = sq
                            if existing["price"] is None and price is not None:
                                existing["price"] = price
                                existing["price_display"] = format_price(price, d.get("price_display") or "")
                            if d.get("last_likes") is not None:
                                existing["likes"] = d["last_likes"]
                            existing["tracker_status"] = d.get("status")
                            existing["origin_dbs"].append("sell_tracker")
                        else:
                            merged[lk] = {
                                "listing_key": lk,
                                "source": (d.get("source") or "").lower(),
                                "external_id": d.get("external_id") or "",
                                "url": d.get("url") or "",
                                "title": d.get("title") or "",
                                "brand": d.get("brand") or "",
                                "size": d.get("size") or "",
                                "condition": d.get("condition") or "",
                                "category": d.get("category") or "",
                                "color": d.get("color") or "",
                                "price": price,
                                "currency": d.get("currency") or "USD",
                                "price_display": format_price(price, d.get("price_display") or ""),
                                "image_url": d.get("image_url") or "",
                                "image_cache_path": d.get("image_cache_path") or "",
                                "source_query": sq,
                                "first_seen_at": d.get("first_seen_at") or "",
                                "last_seen_at": d.get("last_seen_at") or "",
                                "likes": d.get("last_likes"),
                                "tracker_status": d.get("status"),
                                "origin_dbs": ["sell_tracker"],
                            }
            finally:
                conn.close()

        for item in merged.values():
            item["garment_type"] = infer_garment_category(
                item["title"], item["source_query"], item["category"]
            )
            local_path = resolve_local_image(
                item["image_cache_path"], item["image_url"], self.image_cache_dir
            )
            item["local_image_path"] = local_path
            item["has_local_image"] = local_path is not None

        return merged

    def _build_comp_pool(self, merged: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        pool: list[dict[str, Any]] = []
        seen_urls: set[str] = set()

        def _norm_comp_url(u: str) -> str:
            u = (u or "").strip().lower().rstrip("/")
            u = re.sub(r"^https?://(?:www\.)?", "", u)
            return u

        for lk, item in merged.items():
            if item["price"] is None:
                continue
            cur = str(item.get("currency") or "").strip().upper()
            if cur and cur != "USD":
                continue
            pdisp = str(item.get("price_display") or "")
            if re.search(r"(?:£|€|¥|\b(?:GBP|EUR|JPY|CAD|AUD|NZD)\b|(?:CA|AU|NZ)\$)", pdisp, re.I):
                continue
            url = _norm_comp_url(item.get("url") or "")
            if url:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
            pool.append(
                {
                    "id": lk,
                    "price": float(item["price"]),
                    "brand": normalize_brand(item.get("brand") or ""),
                    "query": normalize_query(item.get("source_query") or ""),
                    "garment_type": item["garment_type"],
                    "source": item["source"],
                }
            )

        if self.search_cache_db_path.exists():
            conn = sqlite3.connect(str(self.search_cache_db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "search_results" in tables:
                    for row in conn.execute(
                        "SELECT query, listings_json FROM search_results"
                    ).fetchall():
                        q = normalize_query(row["query"] or "")
                        try:
                            items = json.loads(row["listings_json"] or "[]")
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(items, list):
                            continue
                        for idx, raw in enumerate(items):
                            if not isinstance(raw, dict):
                                continue
                            url = str(raw.get("url") or "").strip()
                            norm_u = _norm_comp_url(url)
                            if norm_u and norm_u in seen_urls:
                                continue
                            raw_cur = str(raw.get("currency") or "").strip().upper()
                            raw_price_str = str(raw.get("price") or "").strip()
                            if raw_cur and raw_cur != "USD":
                                continue
                            if raw_price_str.startswith(("£", "€", "¥", "CA$", "AU$", "NZ$")):
                                continue
                            price = parse_price(raw.get("price"))
                            if price is None:
                                continue
                            if norm_u:
                                seen_urls.add(norm_u)
                            title = str(raw.get("title") or "")
                            brand = normalize_brand(str(raw.get("brand") or ""))
                            pool.append(
                                {
                                    "id": f"cache:{q}:{idx}",
                                    "price": price,
                                    "brand": brand,
                                    "query": q,
                                    "garment_type": infer_garment_category(title, q, ""),
                                    "source": "depop" if "depop.com" in url else ("vinted" if "vinted." in url else "cache"),
                                }
                            )
            finally:
                conn.close()

        return pool

    @staticmethod
    def _index_comp_pool(comp_pool: list[dict[str, Any]]) -> dict[str, Any]:
        by_bg: dict[tuple[str, str], list[tuple[str, float]]] = {}
        by_q: dict[str, list[tuple[str, float]]] = {}
        by_g: dict[str, list[tuple[str, float]]] = {}
        by_b: dict[str, list[tuple[str, float]]] = {}
        all_rows: list[tuple[str, float]] = []
        for c in comp_pool:
            pair = (c["id"], c["price"])
            all_rows.append(pair)
            b = c["brand"]
            g = c["garment_type"]
            q = c["query"]
            if b and g != "apparel":
                by_bg.setdefault((b, g), []).append(pair)
            if q:
                by_q.setdefault(q, []).append(pair)
            if g != "apparel":
                by_g.setdefault(g, []).append(pair)
            if b:
                by_b.setdefault(b, []).append(pair)
        return {"bg": by_bg, "q": by_q, "g": by_g, "b": by_b, "all": all_rows}

    def _estimate_price(
        self,
        item: dict[str, Any],
        comp_pool: list[dict[str, Any]],
        *,
        comp_index: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lk = item["listing_key"]
        brand = normalize_brand(item.get("brand") or "")
        query = normalize_query(item.get("source_query") or "")
        gtype = item["garment_type"]
        listed_price = item["price"]

        idx = comp_index if comp_index is not None else self._index_comp_pool(comp_pool)

        def _excl(bucket: list[tuple[str, float]] | None) -> list[float]:
            if not bucket:
                return []
            return [price for cid, price in bucket if cid != lk]

        tiers: list[tuple[str, list[float]]] = []
        if brand and gtype != "apparel":
            tiers.append((f"same brand + {gtype}", _excl(idx["bg"].get((brand, gtype)))))
        if query:
            tiers.append(("same query comps", _excl(idx["q"].get(query))))
        if gtype != "apparel":
            tiers.append((f"same category ({gtype})", _excl(idx["g"].get(gtype))))
        if brand:
            tiers.append(("same brand comps", _excl(idx["b"].get(brand))))

        chosen_basis = "local market comps"
        chosen_prices: list[float] = []
        for basis, prices in tiers:
            if len(prices) >= 3:
                chosen_basis = basis
                chosen_prices = prices
                break
        if not chosen_prices and gtype == "apparel":
            chosen_prices = _excl(idx["all"])

        if not chosen_prices:
            return {
                "p25": None,
                "median": None,
                "p75": None,
                "comp_count": 0,
                "comp_basis": "insufficient comps",
                "deal_delta_pct": None,
                "deal_status": "unknown",
                "deal_label": "No local comps yet",
                "summary": "No local comps yet",
            }

        sp = sorted(chosen_prices)
        p25 = round(quantile(sp, 0.25), 2)
        med = round(statistics.median(sp), 2)
        p75 = round(quantile(sp, 0.75), 2)

        deal_delta_pct: int | None = None
        deal_status = "fair"
        deal_label = "at market median"
        if listed_price is not None and med > 0:
            deal_delta_pct = int(round(((listed_price - med) / med) * 100.0))
            if deal_delta_pct <= -8:
                deal_status = "below"
                deal_label = f"{abs(deal_delta_pct)}% below median"
            elif deal_delta_pct >= 8:
                deal_status = "above"
                deal_label = f"{deal_delta_pct}% above median"
            else:
                deal_status = "fair"
                deal_label = "at market median"

        summary = (
            f"Est. {format_price(p25)}–{format_price(p75)} "
            f"(median {format_price(med)}, {len(sp)} {chosen_basis})"
        )
        return {
            "p25": p25,
            "median": med,
            "p75": p75,
            "comp_count": len(sp),
            "comp_basis": chosen_basis,
            "deal_delta_pct": deal_delta_pct,
            "deal_status": deal_status,
            "deal_label": deal_label,
            "summary": summary,
        }

    def _classify_wildcards(self, cards: list[dict[str, Any]]) -> None:
        has_scored = any(c["jev"] is not None for c in cards)
        for c in cards:
            if c["jev"] is not None:
                prob = c["jev"]["taste_prob"]
                vibe = c["jev"].get("silhouette_vibe")
                match = c["jev"].get("taste_match", prob)
                divergent = vibe is not None and abs(vibe - match) >= 0.18
                if divergent or (0.15 <= prob < 0.42):
                    c["is_wildcard"] = True
                    c["wildcard_reason"] = (
                        "low-agreement · vibe vs match"
                        if divergent
                        else "off-pattern · edge score"
                    )
                else:
                    c["is_wildcard"] = False
                    c["wildcard_reason"] = ""
            else:
                digest = int(hashlib.sha256(str(c["listing_key"]).encode("utf-8")).hexdigest()[:8], 16)
                is_wild = (digest % 2 == 0) if has_scored else (digest % 5 == 4)
                if is_wild:
                    c["is_wildcard"] = True
                    c["wildcard_reason"] = "off-pattern · unscored discovery"
                else:
                    c["is_wildcard"] = False
                    c["wildcard_reason"] = ""

    def _interleave_cards(self, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        main_pool = [c for c in cards if not c.get("is_wildcard")]
        wild_pool = [c for c in cards if c.get("is_wildcard")]

        main_pool.sort(
            key=lambda c: (
                0 if c["jev"] is not None else 1,
                -(c["jev"]["taste_prob"] if c["jev"] else -1.0),
                c["price_estimate"]["deal_delta_pct"]
                if c["price_estimate"]["deal_delta_pct"] is not None
                else 999,
                stable_sort_key(c["listing_key"]) if c["jev"] is None else c["listing_key"],
            )
        )
        wild_pool.sort(
            key=lambda c: (
                0 if c["jev"] is not None else 1,
                stable_sort_key(c["listing_key"]),
            )
        )

        ordered: list[dict[str, Any]] = []
        mi = 0
        wi = 0
        while mi < len(main_pool) or wi < len(wild_pool):
            slot = len(ordered)
            want_wild = (slot % 5 == 4)
            if want_wild and wi < len(wild_pool):
                ordered.append(wild_pool[wi])
                wi += 1
            elif mi < len(main_pool):
                ordered.append(main_pool[mi])
                mi += 1
            elif wi < len(wild_pool):
                ordered.append(wild_pool[wi])
                wi += 1
        return ordered

    def _classify_and_interleave(self, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._classify_wildcards(cards)
        return self._interleave_cards(cards)

    def _build_all_cards(self) -> list[dict[str, Any]]:
        merged = self._load_merged_listings()
        scores = self._load_personal_scores()
        votes = self._load_personal_votes()
        comp_pool = self._build_comp_pool(merged)
        comp_index = self._index_comp_pool(comp_pool)

        raw_cards: list[dict[str, Any]] = []
        for lk, item in merged.items():
            jev = scores.get(lk)
            vote_info = votes.get(lk)
            est = self._estimate_price(item, comp_pool, comp_index=comp_index)
            raw_cards.append(
                {
                    "listing_key": lk,
                    "listing_id": lk,
                    "source": item["source"],
                    "url": item["url"],
                    "title": item["title"],
                    "brand": item["brand"],
                    "size": item["size"],
                    "condition": item["condition"],
                    "garment_type": item["garment_type"],
                    "source_query": item["source_query"],
                    "price": item["price"],
                    "price_display": item["price_display"],
                    "image_url": item["image_url"],
                    "image_endpoint": f"/api/image/{quote(lk, safe='')}",
                    "has_local_image": item["has_local_image"],
                    "local_image_path": item["local_image_path"],
                    "likes": item["likes"],
                    "tracker_status": item["tracker_status"],
                    "jev": jev,
                    "price_estimate": est,
                    "vote": vote_info["vote"] if vote_info else None,
                    "voted_at": vote_info["voted_at"] if vote_info else None,
                    "is_wildcard": False,
                    "wildcard_reason": "",
                }
            )

        return self._classify_and_interleave(raw_cards)

    def get_cards(
        self,
        *,
        source: str = "all",
        filter_mode: str = "unrated",
        all_cards: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        cards = all_cards if all_cards is not None else self._build_all_cards()
        src = (source or "all").strip().lower()
        flt = (filter_mode or "unrated").strip().lower()

        out: list[dict[str, Any]] = []
        for c in cards:
            if flt in {"unrated", "wildcards", "scored"} and is_muted_card(c):
                continue
            if src in {"vinted", "depop"} and c["source"] != src:
                continue
            if flt == "unrated" and c["vote"] is not None:
                continue
            elif flt == "wildcards" and (not c["is_wildcard"] or c["vote"] is not None):
                continue
            elif flt == "scored" and (c["jev"] is None or c["vote"] is not None):
                continue
            elif flt == "liked" and c["vote"] != "up":
                continue
            elif flt == "noped" and c["vote"] != "down":
                continue
            public_card = {k: v for k, v in c.items() if k != "local_image_path"}
            out.append(public_card)
        if flt == "unrated" and out:
            out = self._interleave_cards(out)
        return out

    def get_image_target(self, listing_key: str) -> tuple[str | None, str | None]:
        img_cache_path = ""
        img_url = ""
        if self.personal_db_path.exists():
            with self._connect_personal() as conn:
                has_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='listings'"
                ).fetchone()
                if has_tbl:
                    row = conn.execute(
                        "SELECT image_cache_path, image_url FROM listings WHERE listing_key = ?",
                        (listing_key,),
                    ).fetchone()
                    if row is not None:
                        img_cache_path = row["image_cache_path"] or ""
                        img_url = row["image_url"] or ""
        if (not img_cache_path or not img_url) and self.sell_tracker_db_path.exists():
            conn = sqlite3.connect(str(self.sell_tracker_db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                has_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='listings'"
                ).fetchone()
                if has_tbl:
                    row = conn.execute(
                        "SELECT image_cache_path, image_url FROM listings WHERE listing_key = ?",
                        (listing_key,),
                    ).fetchone()
                    if row is not None:
                        if not img_cache_path:
                            img_cache_path = row["image_cache_path"] or ""
                        if not img_url:
                            img_url = row["image_url"] or ""
            finally:
                conn.close()
        if not img_cache_path and not img_url:
            return None, None
        local_path = resolve_local_image(img_cache_path, img_url, self.image_cache_dir)
        return local_path, img_url or None

    def get_stats(self, *, all_cards: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        cards = all_cards if all_cards is not None else self._build_all_cards()
        total = len(cards)
        vinted = sum(1 for c in cards if c["source"] == "vinted")
        depop = sum(1 for c in cards if c["source"] == "depop")
        scored = sum(1 for c in cards if c["jev"] is not None)
        local_imgs = sum(1 for c in cards if c["has_local_image"])
        wildcards_total = sum(1 for c in cards if c["is_wildcard"])
        yes = sum(1 for c in cards if c["vote"] == "up")
        no = sum(1 for c in cards if c["vote"] == "down")
        rated = yes + no
        muted_unrated = sum(1 for c in cards if c["vote"] is None and is_muted_card(c))
        unrated = (total - rated) - muted_unrated
        unscored_eligible = sum(
            1 for c in cards if c["jev"] is None and c["vote"] is None and not is_muted_card(c)
        )

        wild_rated = 0
        wild_yes = 0
        with self._connect_personal() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       SUM(CASE WHEN vote = 'up' THEN 1 ELSE 0 END) AS ups
                FROM swipe_log
                WHERE reverted_at IS NULL AND is_wildcard = 1
                """
            ).fetchone()
            if row:
                wild_rated = int(row["cnt"] or 0)
                wild_yes = int(row["ups"] or 0)
            undo_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM swipe_log WHERE reverted_at IS NULL"
                ).fetchone()[0]
            )

        return {
            "total_cards": total,
            "vinted_count": vinted,
            "depop_count": depop,
            "scored_count": scored,
            "unscored_count": unscored_eligible,
            "local_image_count": local_imgs,
            "wildcards_total": wildcards_total,
            "rated": rated,
            "yes": yes,
            "no": no,
            "unrated": unrated,
            "muted_count": muted_unrated,
            "wildcard_rated": wild_rated,
            "wildcard_yes": wild_yes,
            "wildcard_yes_rate": round(wild_yes / wild_rated, 3) if wild_rated > 0 else None,
            "can_undo": undo_cnt > 0,
        }

    def record_vote(self, listing_key: str, vote: str, note: str = "") -> dict[str, Any]:
        v = (vote or "").strip().lower()
        if v not in {"up", "down"}:
            raise ValueError(f"Invalid vote {vote!r}; expected 'up' or 'down'")
        label = 1 if v == "up" else -1

        all_cards = self._build_all_cards()
        card = next((c for c in all_cards if c["listing_key"] == listing_key), None)
        if card is None:
            raise KeyError(f"Unknown listing_key: {listing_key}")

        now = utc_now_iso()
        jev_score = card["jev"]["taste_prob"] if card["jev"] else None
        comp_median = card["price_estimate"]["median"] if card["price_estimate"] else None
        is_wild = 1 if card["is_wildcard"] else 0

        with self._write_lock:
            with self._connect_personal(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT INTO personal_votes (
                        listing_key, label, note, voted_at,
                        title, brand, price, price_display, size, source, url, image_url
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(listing_key) DO UPDATE SET
                        label = excluded.label,
                        note = excluded.note,
                        voted_at = excluded.voted_at,
                        title = excluded.title,
                        brand = excluded.brand,
                        price = excluded.price,
                        price_display = excluded.price_display,
                        size = excluded.size,
                        source = excluded.source,
                        url = excluded.url,
                        image_url = excluded.image_url
                    """,
                    (
                        listing_key,
                        label,
                        note,
                        now,
                        card["title"],
                        card["brand"],
                        card["price"],
                        card["price_display"],
                        card["size"],
                        card["source"],
                        card["url"],
                        card["image_url"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO swipe_log (
                        listing_key, vote, label, jev_score, listed_price,
                        comp_median_price, is_wildcard, voted_at, reverted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        listing_key,
                        v,
                        label,
                        jev_score,
                        card["price"],
                        comp_median,
                        is_wild,
                        now,
                    ),
                )

        return {
            "ok": True,
            "listing_key": listing_key,
            "vote": v,
            "label": label,
            "stats": self.get_stats(),
        }

    def undo_last_vote(self) -> dict[str, Any]:
        undone_info: dict[str, Any] | None = None
        with self._write_lock:
            with self._connect_personal(immediate=True) as conn:
                last = conn.execute(
                    """
                    SELECT id, listing_key, vote, label, voted_at
                    FROM swipe_log
                    WHERE reverted_at IS NULL
                    ORDER BY id DESC
                    LIMIT 1
                    """
                ).fetchone()
                if last is not None:
                    now = utc_now_iso()
                    lk = last["listing_key"]
                    undone_info = {
                        "listing_key": lk,
                        "vote": last["vote"],
                        "voted_at": last["voted_at"],
                    }
                    conn.execute(
                        "UPDATE swipe_log SET reverted_at = ? WHERE id = ?",
                        (now, last["id"]),
                    )
                    prev = conn.execute(
                        """
                        SELECT label, voted_at
                        FROM swipe_log
                        WHERE reverted_at IS NULL AND listing_key = ?
                        ORDER BY id DESC
                        LIMIT 1
                        """,
                        (lk,),
                    ).fetchone()
                    if prev is not None:
                        conn.execute(
                            "UPDATE personal_votes SET label = ?, voted_at = ? WHERE listing_key = ?",
                            (int(prev["label"]), prev["voted_at"], lk),
                        )
                    else:
                        conn.execute(
                            "DELETE FROM personal_votes WHERE listing_key = ?",
                            (lk,),
                        )

        if undone_info is None:
            return {
                "ok": False,
                "reason": "nothing_to_undo",
                "card": None,
                "stats": self.get_stats(),
            }
        lk = undone_info["listing_key"]

        all_cards = self._build_all_cards()
        restored = next((c for c in all_cards if c["listing_key"] == lk), None)
        if restored is not None:
            restored = {k: v for k, v in restored.items() if k != "local_image_path"}

        return {
            "ok": True,
            "undone": undone_info,
            "card": restored,
            "stats": self.get_stats(),
        }

    def score_unscored_batch(self, limit: int = 10) -> dict[str, Any]:
        capped = max(1, min(int(limit), 12))
        with self._score_lock:
            unscored = [
                c
                for c in self._build_all_cards()
                if c["jev"] is None and c["vote"] is None and not is_muted_card(c)
            ][:capped]
            if not unscored:
                return {"ok": True, "scored": 0, "cost_usd": 0.0, "stats": self.get_stats()}

            from personal_finder.profile import load_taste_profile
            from personal_finder.ranker import DEFAULT_MODEL_ID, load_dotenv_key, score_unscored_listings
            from personal_finder.store import ListingRecord, PersonalFinderStore

            api_key = load_dotenv_key("OPENROUTER_API_KEY", repo_root=self.repo_root)
            if not api_key:
                return {"ok": False, "error": "OPENROUTER_API_KEY not configured", "scored": 0, "cost_usd": 0.0}
            if not self.taste_profile_path.exists():
                return {"ok": False, "error": "personal_taste_profile.json not found", "scored": 0, "cost_usd": 0.0}

            profile = load_taste_profile(self.taste_profile_path)
            records: list[ListingRecord] = []
            for c in unscored:
                records.append(
                    ListingRecord(
                        source=c["source"],
                        external_id=c["listing_key"].split(":", 1)[-1],
                        url=c["url"],
                        title=c["title"],
                        price=c["price"],
                        currency="USD",
                        price_display=c["price_display"],
                        brand=c["brand"],
                        size=c["size"],
                        condition=c["condition"],
                        category=c["garment_type"],
                        color="",
                        image_url=c["image_url"],
                        image_cache_path=c.get("local_image_path") or "",
                        source_query=c["source_query"],
                    )
                )

            with PersonalFinderStore(self.personal_db_path) as pf_store:
                with self._write_lock:
                    for rec in records:
                        pf_store.upsert_listing_with_key(rec)

                _scores_map, run_stats = score_unscored_listings(
                    pf_store,
                    records,
                    profile,
                    api_key=api_key,
                    model_id=DEFAULT_MODEL_ID,
                    with_images=True,
                    cache_dir=self.image_cache_dir,
                )
            scored_ok = int(run_stats.get("newly_scored", 0))
            total_cost = round(float(run_stats.get("total_cost_usd", 0.0)), 6)
            return {
                "ok": True,
                "scored": scored_ok,
                "cost_usd": total_cost,
                "stats": self.get_stats(),
            }
