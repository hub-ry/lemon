from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENERIC_BRANDS = {
    "", "other", "unknown", "none", "n/a", "unbranded", "no brand", "vintage",
}

STOPWORDS = {
    "the", "and", "for", "with", "from", "this", "that", "size", "mens", "men",
    "man", "womens", "women", "new", "preloved", "pre", "owned", "used", "very",
    "good", "great", "condition", "fit", "style", "look", "item", "piece",
    "clothing", "clothes", "wear", "colour", "color", "multi", "medium",
    "large", "small", "xl", "xxl", "xs", "xxs",
}

KIND_TO_SEARCH_TERM: dict[str, str] = {
    "trouser": "pleated trousers",
    "dress_shirt": "oxford button down shirt",
    "knit": "knit sweater",
    "jean": "relaxed vintage jeans",
    "tee": "heavyweight vintage tee",
    "overshirt": "flannel overshirt",
    "closed_outer": "vintage workwear jacket",
    "cargo": "baggy cargo pants",
    "loafer": "leather loafers",
    "vest": "sweater vest",
    "open_jacket": "chore jacket",
    "blazer": "wool blazer",
    "polo": "knit polo",
    "sneaker": "retro sneakers",
}

_PRICE_NUM_RE = re.compile(r"(\d[\d.,]*)")
_WORD_RE = re.compile(r"[a-z0-9]+")


def parse_price_amount(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val >= 0 else None
    m = _PRICE_NUM_RE.search(str(raw))
    if not m:
        return None
    num = m.group(1).rstrip(".,")
    if not num:
        return None
    if "," in num and "." in num:
        if num.rfind(",") > num.rfind("."):
            num = num.replace(".", "").replace(",", ".")
        else:
            num = num.replace(",", "")
    elif "," in num:
        parts = num.split(",")
        if len(parts) == 2 and 1 <= len(parts[1]) <= 2:
            num = parts[0] + "." + parts[1]
        else:
            num = num.replace(",", "")
    try:
        val = float(num)
        return val if val >= 0 else None
    except ValueError:
        return None


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(sorted_vals[lo], 2)
    val = sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)
    return round(val, 2)


def _price_summary(values: list[float]) -> dict[str, Any]:
    clean = sorted(v for v in values if v is not None and 0 < v < 5000)
    if not clean:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    return {
        "count": len(clean),
        "min": round(clean[0], 2),
        "p25": _percentile(clean, 25),
        "median": _percentile(clean, 50),
        "p75": _percentile(clean, 75),
        "max": round(clean[-1], 2),
    }


def _normalize_brand(brand: str | None) -> str:
    if not brand:
        return ""
    b = " ".join(str(brand).strip().split())
    if b.lower() in GENERIC_BRANDS:
        return ""
    return b


def _tokenize_title(title: str, brand: str = "") -> list[str]:
    brand_tokens = set(_WORD_RE.findall(brand.lower())) if brand else set()
    tokens = _WORD_RE.findall((title or "").lower())
    out: list[str] = []
    for tok in tokens:
        if len(tok) < 3 or tok.isdigit() or tok in STOPWORDS or tok in brand_tokens:
            continue
        out.append(tok)
    return out


def _canonical_url(url: str | None) -> str:
    return (url or "").strip().rstrip("/")


@dataclass
class TasteProfile:
    generated_at: str
    profile_hash: str
    gender: str = "Men"
    styles: list[str] = field(default_factory=list)
    explicit_likes: list[str] = field(default_factory=list)
    explicit_dislikes: list[str] = field(default_factory=list)
    summary_counts: dict[str, int] = field(default_factory=dict)
    liked_brands: list[dict[str, Any]] = field(default_factory=list)
    disliked_brands: list[dict[str, Any]] = field(default_factory=list)
    price_bands: dict[str, dict[str, Any]] = field(default_factory=dict)
    preferred_sizes: list[dict[str, Any]] = field(default_factory=list)
    preferred_kinds: list[dict[str, Any]] = field(default_factory=list)
    preferred_slots: list[dict[str, Any]] = field(default_factory=list)
    positive_keywords: list[str] = field(default_factory=list)
    negative_keywords: list[str] = field(default_factory=list)
    style_notes: list[str] = field(default_factory=list)
    liked_exemplars: list[dict[str, Any]] = field(default_factory=list)
    disliked_exemplars: list[dict[str, Any]] = field(default_factory=list)
    standing_queries: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    def to_prompt_context(self) -> dict[str, Any]:
        liked_band = self.price_bands.get("liked") or {}
        return {
            "gender": self.gender,
            "styles": self.styles,
            "explicit_likes": self.explicit_likes,
            "explicit_dislikes": self.explicit_dislikes,
            "preferred_sizes": [s["size"] for s in self.preferred_sizes[:6]],
            "liked_price_band_usd": {
                "p25": liked_band.get("p25"),
                "median": liked_band.get("median"),
                "p75": liked_band.get("p75"),
                "max": liked_band.get("max"),
            },
            "liked_brands": [
                f"{b['brand']} ({b['likes']}W/{b['dislikes']}L)"
                for b in self.liked_brands[:8]
            ],
            "disliked_brands": [
                f"{b['brand']} ({b['likes']}W/{b['dislikes']}L)"
                for b in self.disliked_brands[:8]
            ],
            "preferred_garments": [k["kind"] for k in self.preferred_kinds[:8]],
            "positive_keywords": self.positive_keywords[:12],
            "negative_keywords": self.negative_keywords[:12],
            "style_rules": self.style_notes[:4],
            "liked_examples": [
                f"{e['title']} | {e['brand'] or 'Unbranded'} | {e['price']} | size {e['size'] or '?'}"
                for e in self.liked_exemplars[:6]
            ],
            "disliked_examples": [
                f"{e['title']} | {e['brand'] or 'Unbranded'} | {e['price']} | size {e['size'] or '?'}"
                for e in self.disliked_exemplars[:6]
            ],
        }


def load_taste_profile(path: str | Path) -> TasteProfile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = {f.name for f in fields(TasteProfile)}
    filtered = {k: v for k, v in data.items() if k in allowed}
    return TasteProfile(**filtered)


def _load_search_cache_index(search_db_path: Path | None) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not search_db_path or not search_db_path.exists():
        return index
    conn = sqlite3.connect(str(search_db_path), timeout=30.0)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "search_results" in tables:
            for query, lj in conn.execute("SELECT query, listings_json FROM search_results").fetchall():
                try:
                    items = json.loads(lj or "[]")
                except json.JSONDecodeError:
                    continue
                for item in items:
                    u = _canonical_url(item.get("url"))
                    if u and u not in index:
                        enriched = dict(item)
                        enriched["source_query"] = query
                        index[u] = enriched
        if "similar_results" in tables:
            for (lj,) in conn.execute("SELECT listings_json FROM similar_results").fetchall():
                try:
                    items = json.loads(lj or "[]")
                except json.JSONDecodeError:
                    continue
                for item in items:
                    u = _canonical_url(item.get("url"))
                    if u and u not in index:
                        index[u] = dict(item)
    finally:
        conn.close()
    return index


def _extract_style_notes(conn: sqlite3.Connection) -> list[str]:
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "outfit_comments" not in tables:
        return []
    rows = conn.execute(
        "SELECT comment FROM outfit_comments WHERE comment IS NOT NULL AND length(trim(comment)) >= 15 ORDER BY updated_at DESC LIMIT 40"
    ).fetchall()
    notes: list[str] = []
    seen: set[str] = set()
    for (text,) in rows:
        cleaned = " ".join(str(text).strip().split())
        if len(cleaned) > 140:
            cleaned = cleaned[:137].rstrip() + "..."
        low = cleaned.lower()
        if any(k in low for k in ("pattern", "baggy", "oversized", "skinny", "fit", "clean", "layer", "color", "vintage", "too busy")):
            if low not in seen:
                seen.add(low)
                notes.append(cleaned)
        if len(notes) >= 4:
            break
    return notes


def _select_diverse_exemplars(items: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_brands: Counter[str] = Counter()
    seen_kinds: Counter[str] = Counter()
    ranked = sorted(
        items,
        key=lambda x: (
            1 if x.get("brand") else 0,
            1 if x.get("price_num") is not None else 0,
            1 if x.get("kind") else 0,
            x.get("timestamp") or "",
        ),
        reverse=True,
    )
    for item in ranked:
        if len(out) >= limit:
            break
        b = (item.get("brand") or "").lower()
        k = (item.get("kind") or "").lower()
        if b and seen_brands[b] >= 2:
            continue
        if k and seen_kinds[k] >= 2 and len(ranked) > limit:
            continue
        price_val = item.get("price_num")
        out.append({
            "title": item.get("title") or "",
            "brand": item.get("brand") or "",
            "price": item.get("price_display") or (f"${price_val:.2f}" if price_val is not None else ""),
            "size": item.get("size") or "",
            "kind": item.get("kind") or "",
            "url": item.get("url") or "",
        })
        if b:
            seen_brands[b] += 1
        if k:
            seen_kinds[k] += 1
    return out


def _generate_standing_queries(
    *,
    gender: str,
    styles: list[str],
    liked_brands: list[dict[str, Any]],
    preferred_kinds: list[dict[str, Any]],
    positive_keywords: list[str],
) -> list[str]:
    prefix = "mens" if gender.lower().startswith("m") else ("womens" if gender.lower().startswith("w") else "")
    queries: list[str] = []
    seen: set[str] = set()

    def add(q: str) -> None:
        cleaned = " ".join(q.strip().split())
        low = cleaned.lower()
        if cleaned and low not in seen:
            seen.add(low)
            queries.append(cleaned)

    brand_garment_hints = {
        "carhartt": "vintage carhartt jacket",
        "barbour": "barbour jacket",
        "ralph lauren": "vintage ralph lauren knit sweater",
        "polo ralph lauren": "vintage polo ralph lauren button down",
        "wrangler": "vintage wrangler relaxed jeans",
        "american vintage": "vintage flannel overshirt",
        "american eagle": "baggy cargo pants",
        "van heusen": "vintage striped dress shirt",
    }
    for b in liked_brands:
        bname = b["brand"].lower()
        if bname in brand_garment_hints:
            add(f"{prefix} {brand_garment_hints[bname]}".strip())
        elif b["likes"] >= 2 and b["win_rate"] >= 0.4:
            add(f"{prefix} vintage {b['brand']}".strip())
        if len(queries) >= 3:
            break

    style_lower = [s.lower() for s in styles]
    academia = any("academia" in s for s in style_lower)
    streetwear = any("street" in s for s in style_lower)

    for k in preferred_kinds:
        kind = k["kind"]
        term = KIND_TO_SEARCH_TERM.get(kind)
        if not term:
            continue
        if kind in ("trouser", "dress_shirt", "knit", "loafer", "vest", "blazer") and academia:
            add(f"{prefix} dark academia {term}".strip())
        elif kind in ("cargo", "jean", "tee", "overshirt", "closed_outer") and streetwear:
            add(f"{prefix} vintage streetwear {term}".strip())
        else:
            add(f"{prefix} vintage {term}".strip())
        if len(queries) >= 7:
            break

    fallbacks = [
        f"{prefix} dark academia pleated trousers",
        f"{prefix} vintage streetwear workwear jacket",
        f"{prefix} vintage knit sweater",
        f"{prefix} baggy vintage jeans",
        f"{prefix} vintage flannel overshirt",
    ]
    for fb in fallbacks:
        if len(queries) >= 6:
            break
        add(fb)

    return queries[:8]


def get_voted_urls_from_user_db(user_db_path: str | Path) -> set[str]:
    p = Path(user_db_path)
    if not p.exists():
        return set()
    conn = sqlite3.connect(str(p), timeout=30.0)
    try:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        urls: set[str] = set()
        if "piece_votes" in tables:
            for (u, k) in conn.execute("SELECT url, piece_key FROM piece_votes").fetchall():
                if u:
                    urls.add(_canonical_url(u))
                if k and str(k).startswith("http"):
                    urls.add(_canonical_url(k))
        return urls
    finally:
        conn.close()


def build_taste_profile(
    *,
    user_db_path: str | Path,
    search_db_path: str | Path | None = None,
    personal_db_path: str | Path | None = None,
) -> TasteProfile:
    user_db = Path(user_db_path)
    if not user_db.exists():
        raise FileNotFoundError(f"user_profile.db not found at {user_db}")

    cache_index = _load_search_cache_index(Path(search_db_path) if search_db_path else None)

    conn = sqlite3.connect(str(user_db), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        explicit_likes: list[str] = []
        explicit_dislikes: list[str] = []
        if "preferences" in tables:
            for row in conn.execute("SELECT key, value FROM preferences").fetchall():
                try:
                    val = json.loads(row["value"])
                except (TypeError, json.JSONDecodeError):
                    val = [row["value"]] if row["value"] else []
                if row["key"] == "likes" and isinstance(val, list):
                    explicit_likes = [str(x) for x in val]
                elif row["key"] == "dislikes" and isinstance(val, list):
                    explicit_dislikes = [str(x) for x in val]

        gender = "Men"
        styles: list[str] = []
        if "user_preferences" in tables:
            up = conn.execute("SELECT gender, styles FROM user_preferences LIMIT 1").fetchone()
            if up:
                gender = up["gender"] or "Men"
                try:
                    s_val = json.loads(up["styles"] or "[]")
                    if isinstance(s_val, list):
                        styles = [str(x) for x in s_val]
                except json.JSONDecodeError:
                    pass

        records: dict[str, dict[str, Any]] = {}
        piece_vote_count = 0
        if "piece_votes" in tables:
            for row in conn.execute("SELECT * FROM piece_votes").fetchall():
                piece_vote_count += 1
                url = _canonical_url(row["url"] or row["piece_key"])
                rec_key = url or str(row["piece_key"])
                cached = cache_index.get(url, {})
                price_disp = row["price"] or cached.get("price") or ""
                records[rec_key] = {
                    "label": int(row["label"]),
                    "title": row["title"] or cached.get("title") or "",
                    "brand": _normalize_brand(row["brand"]) or _normalize_brand(cached.get("brand")),
                    "size": (row["size"] or cached.get("size") or "").strip(),
                    "price_display": str(price_disp),
                    "price_num": parse_price_amount(price_disp),
                    "kind": (row["kind"] or "").strip(),
                    "slot": (row["slot"] or "").strip(),
                    "url": row["url"] or row["piece_key"] or "",
                    "timestamp": row["updated_at"] or row["created_at"] or "",
                    "origin": "piece_votes",
                }

        saved_count = 0
        if "saved_items" in tables:
            for row in conn.execute("SELECT * FROM saved_items").fetchall():
                saved_count += 1
                url = _canonical_url(row["item_id"])
                if not url or url in records:
                    continue
                cached = cache_index.get(url, {})
                price_disp = row["price"] or cached.get("price") or ""
                records[url] = {
                    "label": 1,
                    "title": row["title"] or cached.get("title") or "",
                    "brand": _normalize_brand(cached.get("brand")),
                    "size": (cached.get("size") or "").strip(),
                    "price_display": str(price_disp),
                    "price_num": parse_price_amount(price_disp),
                    "kind": "",
                    "slot": "",
                    "url": row["item_id"] or "",
                    "timestamp": row["timestamp"] or "",
                    "origin": "saved_items",
                }

        if "closets" in tables:
            for row in conn.execute("SELECT * FROM closets").fetchall():
                url = _canonical_url(row["source_url"])
                if not url or url in records:
                    continue
                records[url] = {
                    "label": 1,
                    "title": row["title"] or "",
                    "brand": "",
                    "size": "",
                    "price_display": "",
                    "price_num": None,
                    "kind": "",
                    "slot": "",
                    "url": row["source_url"] or "",
                    "timestamp": row["timestamp"] or "",
                    "origin": "closets",
                }

        style_notes = _extract_style_notes(conn)
    finally:
        conn.close()

    personal_vote_count = 0
    if personal_db_path and Path(personal_db_path).exists():
        pconn = sqlite3.connect(str(personal_db_path), timeout=30.0)
        pconn.row_factory = sqlite3.Row
        try:
            ptables = {
                r[0] for r in pconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "personal_votes" in ptables:
                for row in pconn.execute("SELECT * FROM personal_votes").fetchall():
                    personal_vote_count += 1
                    url = _canonical_url(row["url"])
                    rec_key = url or row["listing_key"]
                    price_num = row["price"] if row["price"] is not None else parse_price_amount(row["price_display"])
                    records[rec_key] = {
                        "label": int(row["label"]),
                        "title": row["title"] or "",
                        "brand": _normalize_brand(row["brand"]),
                        "size": (row["size"] or "").strip(),
                        "price_display": row["price_display"] or (f"${price_num:.2f}" if price_num is not None else ""),
                        "price_num": price_num,
                        "kind": "",
                        "slot": "",
                        "url": row["url"] or "",
                        "timestamp": row["voted_at"] or "",
                        "origin": "personal_votes",
                    }
        finally:
            pconn.close()

    liked_items = [r for r in records.values() if r["label"] == 1]
    disliked_items = [r for r in records.values() if r["label"] == -1]

    _generic_brands = {"other", "vintage", "unbranded", "unknown", "none", "n/a", "american vintage"}
    _brand_aliases = {
        "cp company": "C.P. Company",
        "c.p. company": "C.P. Company",
        "story mfg": "Story Mfg.",
        "story mfg.": "Story Mfg.",
        "kapital k": "Kapital",
    }
    _accessory_noise = ("socks", "sock ", " hat", "beanie", "wallet chain", "keychain", "accessory", "trucker hat", "bucket hat")

    brand_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"likes": 0, "dislikes": 0})
    brand_display: dict[str, str] = {}
    for r in records.values():
        b_raw = (r["brand"] or "").strip()
        if not b_raw:
            continue
        b_low = b_raw.lower()
        if b_low in _generic_brands:
            continue
        canonical = _brand_aliases.get(b_low)
        b_key = canonical.lower() if canonical else b_low
        if canonical:
            brand_display[b_key] = canonical
        elif b_key not in brand_display or (brand_display[b_key].islower() and not b_raw.islower()):
            brand_display[b_key] = b_raw
        if r["label"] == 1:
            brand_counts[b_key]["likes"] += 1
        else:
            title_low = f" {(r.get('title') or '').lower()} "
            if any(tok in title_low for tok in _accessory_noise):
                continue
            brand_counts[b_key]["dislikes"] += 1

    global_prior = len(liked_items) / max(len(records), 1)
    prior_weight = 15.0

    brand_stats = []
    for b_key, c in brand_counts.items():
        b = brand_display[b_key]
        tot = c["likes"] + c["dislikes"]
        win = round(c["likes"] / tot, 3) if tot else 0.0
        bayes = round((c["likes"] + prior_weight * global_prior) / (tot + prior_weight), 3)
        brand_stats.append({
            "brand": b,
            "likes": c["likes"],
            "dislikes": c["dislikes"],
            "total": tot,
            "win_rate": win,
            "bayes_rate": bayes,
        })

    liked_brands = sorted(
        [b for b in brand_stats if b["likes"] >= 1 and b["win_rate"] >= 0.25],
        key=lambda b: (b["likes"] >= 5, b["bayes_rate"], b["likes"]),
        reverse=True,
    )[:12]

    disliked_brands = sorted(
        [
            b for b in brand_stats
            if b["dislikes"] >= 2
            and b["win_rate"] < 0.25
            and b["likes"] <= 3
            and b["bayes_rate"] <= global_prior * 0.92
        ],
        key=lambda b: (-b["bayes_rate"], b["dislikes"]),
        reverse=True,
    )[:12]

    price_bands = {
        "liked": _price_summary([r["price_num"] for r in liked_items if r["price_num"] is not None]),
        "disliked": _price_summary([r["price_num"] for r in disliked_items if r["price_num"] is not None]),
    }

    size_ctr = Counter(r["size"] for r in liked_items if r["size"])
    preferred_sizes = [{"size": s, "likes": c} for s, c in size_ctr.most_common(10)]

    kind_likes = Counter(r["kind"] for r in liked_items if r["kind"])
    kind_dislikes = Counter(r["kind"] for r in disliked_items if r["kind"])
    preferred_kinds = []
    for kind, lc in kind_likes.most_common(12):
        dc = kind_dislikes.get(kind, 0)
        preferred_kinds.append({
            "kind": kind,
            "likes": lc,
            "dislikes": dc,
            "win_rate": round(lc / (lc + dc), 3),
        })

    slot_ctr = Counter(r["slot"] for r in liked_items if r["slot"])
    preferred_slots = [{"slot": s, "likes": c} for s, c in slot_ctr.most_common(6)]

    pos_toks = Counter()
    neg_toks = Counter()
    for r in liked_items:
        pos_toks.update(set(_tokenize_title(r["title"], r["brand"])))
    for r in disliked_items:
        neg_toks.update(set(_tokenize_title(r["title"], r["brand"])))

    n_pos = max(len(liked_items), 1)
    n_neg = max(len(disliked_items), 1)
    all_vocab = set(pos_toks) | set(neg_toks)
    kw_scores: list[tuple[float, str, int, int]] = []
    for tok in all_vocab:
        pc = pos_toks[tok]
        nc = neg_toks[tok]
        if pc + nc < 2:
            continue
        p_pos = (pc + 0.5) / (n_pos + 1.0)
        p_neg = (nc + 0.5) / (n_neg + 1.0)
        score = math.log(p_pos / p_neg)
        kw_scores.append((score, tok, pc, nc))

    positive_keywords = [
        tok for score, tok, pc, _ in sorted(kw_scores, reverse=True)
        if score > 0.25 and pc >= 2
    ][:15]
    negative_keywords = [
        tok for score, tok, _, nc in sorted(kw_scores)
        if score < -0.25 and nc >= 3
    ][:15]

    liked_exemplars = _select_diverse_exemplars(liked_items, limit=6)
    disliked_exemplars = _select_diverse_exemplars(disliked_items, limit=6)

    standing_queries = _generate_standing_queries(
        gender=gender,
        styles=styles,
        liked_brands=liked_brands,
        preferred_kinds=preferred_kinds,
        positive_keywords=positive_keywords,
    )

    summary_counts = {
        "total_labeled": len(records),
        "liked": len(liked_items),
        "disliked": len(disliked_items),
        "piece_votes": piece_vote_count,
        "saved_items": saved_count,
        "personal_votes": personal_vote_count,
    }

    hash_payload = json.dumps(
        {
            "summary_counts": summary_counts,
            "gender": gender,
            "styles": styles,
            "explicit_likes": explicit_likes,
            "explicit_dislikes": explicit_dislikes,
            "liked_brands": liked_brands,
            "disliked_brands": disliked_brands,
            "price_bands": price_bands,
            "preferred_sizes": preferred_sizes,
            "preferred_kinds": preferred_kinds,
            "positive_keywords": positive_keywords,
            "negative_keywords": negative_keywords,
            "style_notes": style_notes,
            "liked_exemplars": liked_exemplars,
            "disliked_exemplars": disliked_exemplars,
            "standing_queries": standing_queries,
        },
        sort_keys=True,
    )
    profile_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:16]

    return TasteProfile(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        profile_hash=profile_hash,
        gender=gender,
        styles=styles,
        explicit_likes=explicit_likes,
        explicit_dislikes=explicit_dislikes,
        summary_counts=summary_counts,
        liked_brands=liked_brands,
        disliked_brands=disliked_brands,
        price_bands=price_bands,
        preferred_sizes=preferred_sizes,
        preferred_kinds=preferred_kinds,
        preferred_slots=preferred_slots,
        positive_keywords=positive_keywords,
        negative_keywords=negative_keywords,
        style_notes=style_notes,
        liked_exemplars=liked_exemplars,
        disliked_exemplars=disliked_exemplars,
        standing_queries=standing_queries,
    )
