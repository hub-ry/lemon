"""Gallery tab: a scrollable grid of every composed fit card.

Composed cards (new_*.png) remember which listing photos they were built
from, so when the cutout pipeline changes (CUTOUT_VERSION) or an
AI-cleaned replacement becomes available, the card is re-composed from
source instead of serving a stale PNG. Screenshots ingested from
.cache/shots by earlier versions can't be re-composed; they are shown
only under "Old screenshots".
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import streamlit as st
from PIL import Image

from ai_clean import enqueue, get_replacement, replacement_path
from cutout import (
    CUTOUT_VERSION,
    cache_path,
    cached_score,
    get_cutout,
    quality_problems,
)
from fitcard import compose, flatten, total_price
from layers import can_layer

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
GALLERY_DIR = CACHE_DIR / "gallery"
SHOTS_DIR = CACHE_DIR / "shots"
CUTOUT_DIR = CACHE_DIR / "cutouts"
SEARCH_DB = CACHE_DIR / "search.sqlite"
PROFILE_DB = ROOT / "user_profile.db"
LAB_ITEMS = CACHE_DIR / "lab" / "items.json"

# Fit-card files already produced by earlier sessions live under shots/.
CARD_NAME_RE = re.compile(r"(?:^|_)card_\d+\.(png|jpe?g)$", re.I)
CUTOUT_KINDS = ("shoes", "bottoms", "garment", "top", "bottom")

SLOT_WORDS: dict[str, tuple[str, ...]] = {
    "shoes": (
        "shoes", "boots", "sneakers", "heels", "loafers", "slippers",
        "sandals", "trainers", "oxfords", "derby", "dunks",
    ),
    "bottom": (
        "jeans", "pants", "trousers", "skirt", "shorts", "cargo",
        "chinos", "slacks",
    ),
    "accessory": (
        "hat", "cap", "beanie", "bag", "belt", "watch", "sunglasses",
        "necklace",
    ),
    "top": (
        "top", "shirt", "tee", "blazer", "jacket", "sweater", "knit",
        "vest", "coat", "hoodie", "cardigan", "turtleneck", "polo",
        "fleece", "puffer", "parka", "flannel", "jumper", "crewneck",
    ),
}

LAB_SLOT = {
    "sneakers": "shoes",
    "flannel": "top",
    "tee": "top",
    "blazer": "top",
    "dress": "top",
    "coat": "top",
    "puffer": "top",
}

STYLE_STREET = re.compile(
    r"streetwear|cargo|puffer|graphic tee|sneakers|trainers|yeezy|"
    r"fear of god|north face",
    re.I,
)
STYLE_ACADEMIA = re.compile(
    r"academia|loafer|blazer|tweed|trouser|overcoat|dress shirt|"
    r"brooks brothers|harris",
    re.I,
)


def _cache_hash(url: str, kind: str, version: int) -> str:
    raw = f"v{version}:{kind}:{url}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def find_cutout(url: str) -> Path | None:
    """Path of a cached cutout for this listing photo, if one exists.

    Tries current and older cache-key versions and kinds so leftover
    files from earlier cutout revisions still count. Never downloads.
    """
    if not url:
        return None
    for version in (3, 2, 1):
        for kind in CUTOUT_KINDS:
            path = CUTOUT_DIR / f"{_cache_hash(url, kind, version)}.png"
            if path.exists():
                return path
    for digest in (
        hashlib.sha256(url.encode()).hexdigest()[:32],
        hashlib.md5(url.encode()).hexdigest(),
    ):
        path = CUTOUT_DIR / f"{digest}.png"
        if path.exists():
            return path
    return None


def _load_json_listings(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    found: list[dict] = []
    if isinstance(data, list):
        candidates = data
    elif isinstance(data, dict):
        candidates = []
        for key, value in data.items():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        item = dict(item)
                        item.setdefault("_hint", key)
                        candidates.append(item)
            elif isinstance(value, dict) and value.get("image_url"):
                candidates.append(value)
    else:
        return []
    for item in candidates:
        if isinstance(item, dict) and item.get("image_url"):
            found.append(item)
    return found


def cached_listings() -> list[dict]:
    """Unique listings already stored locally: search cache, similar
    results, saved items, lab JSON. No network."""
    items: list[dict] = []
    if SEARCH_DB.exists():
        try:
            con = sqlite3.connect(f"file:{SEARCH_DB}?mode=ro", uri=True)
        except sqlite3.Error:
            con = None
        if con is not None:
            try:
                for query, blob in con.execute(
                    "SELECT query, listings_json FROM search_results"
                ):
                    for item in json.loads(blob):
                        item = dict(item)
                        item["query"] = query
                        items.append(item)
                for _seed, blob in con.execute(
                    "SELECT seed_url, listings_json FROM similar_results"
                ):
                    for item in json.loads(blob):
                        item = dict(item)
                        item.setdefault("query", "similar")
                        items.append(item)
            except (sqlite3.Error, json.JSONDecodeError):
                pass
            finally:
                con.close()
    if PROFILE_DB.exists():
        try:
            con = sqlite3.connect(f"file:{PROFILE_DB}?mode=ro", uri=True)
            for title, price, image_url in con.execute(
                "SELECT title, price, image_url FROM saved_items"
            ):
                items.append({
                    "title": title,
                    "price": price,
                    "image_url": image_url,
                    "url": "",
                    "brand": "",
                    "size": "",
                    "original_price": "",
                    "query": "saved",
                })
            con.close()
        except sqlite3.Error:
            pass
    for item in _load_json_listings(LAB_ITEMS):
        item = dict(item)
        hint = item.get("_hint") or ""
        item.setdefault("query", f"lab {hint}".strip())
        items.append(item)
    for extra in (
        CACHE_DIR / "lab" / "cream.json",
        CACHE_DIR / "lab" / "pants.json",
    ):
        for item in _load_json_listings(extra):
            item = dict(item)
            item.setdefault("query", extra.name)
            items.append(item)

    seen: set[str] = set()
    unique: list[dict] = []
    for item in items:
        key = item.get("image_url") or item.get("url") or ""
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def classify_slot(item: dict) -> str | None:
    """Slot from a lab hint, or from the listing title/category only."""
    hint = item.get("_hint")
    if hint in LAB_SLOT:
        return LAB_SLOT[hint]
    from slots import classify_slot as slot_of

    return slot_of({"title": item.get("title"), "category": item.get("category"),
                    "brand": item.get("brand")})


def style_group(item: dict) -> str:
    text = " ".join(p for p in (item.get("query"), item.get("title"),
                                item.get("_hint")) if p)
    if STYLE_STREET.search(text):
        return "street"
    if STYLE_ACADEMIA.search(text):
        return "academia"
    return "other"


def listings_with_cutouts() -> dict[str, list[dict]]:
    """Listings that already have a cutout, grouped by slot."""
    grouped: dict[str, list[dict]] = {
        "top": [], "bottom": [], "shoes": [], "accessory": [],
    }
    for item in cached_listings():
        path = find_cutout(item.get("image_url") or "")
        if path is None:
            continue
        slot = classify_slot(item)
        if slot not in grouped:
            continue
        entry = dict(item)
        entry["_path"] = str(path)
        entry["_slot"] = slot
        grouped[slot].append(entry)
    return grouped


def _open_cutout(item: dict) -> tuple[Image.Image, bool] | None:
    try:
        with Image.open(item["_path"]) as image:
            return image.convert("RGBA"), True
    except OSError:
        return None


def compose_outfit(pieces_items: dict[str, dict]) -> Image.Image | None:
    """Compose a card through the v3 pipeline (see load_piece). None if a
    piece can't be loaded at all."""
    pieces: dict[str, tuple[Image.Image, bool] | None] = {}
    for slot, item in pieces_items.items():
        url = item.get("image_url") or ""
        loaded = load_piece(slot, url)[0] if url else _open_cutout(item)
        if loaded is None:
            return None
        pieces[slot] = loaded
    try:
        card, _placed, stack = compose(pieces)
    except Exception:
        return None
    if stack:
        card = flatten(card, stack)
    return card.convert("RGB")


# Slot name in a plan -> cutout cleanup kind.
SLOT_KIND = {"shoes": "shoes", "bottom": "bottoms"}


def piece_kind(slot: str) -> str:
    return SLOT_KIND.get(slot, "garment")


def _item_record(slot: str, item: dict) -> dict:
    return {
        "slot": slot,
        "title": item.get("title") or "",
        "price": item.get("price") or "",
        "brand": item.get("brand") or "",
        "url": item.get("url") or "",
        "size": item.get("size") or "",
        "image_url": item.get("image_url") or "",
        "query": item.get("query") or "",
    }


def piece_problems(url: str, kind: str) -> list[str]:
    """Quality problems of the current cutout of `url`; ["failed"] when no
    cutout could be made. Never downloads. 'folded' is left to the picker
    — AI cleanup cannot unfold a pants photo."""
    if not cache_path(url, kind=kind).exists():
        return ["failed"]
    problems = quality_problems(cached_score(url, kind=kind), kind)
    return [name for name in problems if name != "folded"]


def ai_slots_for(items: list[dict]) -> list[str]:
    """Slots that should show an AI-cleaned replacement right now."""
    slots = []
    for item in items:
        url, slot = item.get("image_url"), item.get("slot")
        if url and replacement_path(url).exists():
            slots.append(slot)
    return sorted(slots)


def load_piece(slot: str, url: str) -> tuple[tuple[Image.Image, bool] | None, bool]:
    """(piece for compose, is_ai) through the v3 pipeline: cutout (downloads
    and cleans when not cached), quality check, AI-cleaned replacement when
    the cutout fails and one exists; failing pieces without one are
    queued for regeneration."""
    kind = piece_kind(slot)
    try:
        piece = get_cutout(url, kind=kind)
    except Exception:
        piece = None
    # A replacement only exists for a photo that was flagged or picked by
    # hand, so it always wins over the cutout.
    replacement = get_replacement(url)
    if replacement is not None:
        return (replacement, True), True
    problems = piece_problems(url, kind)
    if problems:
        enqueue(url, kind, problems)
    return piece, False


def coherent(pieces: dict[str, dict]) -> dict[str, dict]:
    """Drop pairings that make no sense: a piece whose own title says it
    belongs in another slot, and a layer that can't really go over the
    top under it (layers.can_layer). An unlayerable outer piece is kept
    as the top by itself."""
    out = {}
    for slot, item in pieces.items():
        own = classify_slot({"title": item.get("title"), "_hint": item.get("_hint")})
        expected = "top" if slot == "layer" else slot
        if own is not None and own != expected:
            continue
        out[slot] = item
    if "layer" in out and "top" in out and not can_layer(out["layer"], out["top"]):
        out["top"] = out.pop("layer")
    elif "layer" in out and "top" not in out:
        out["top"] = out.pop("layer")
    return out


def caption_from_meta(meta: dict) -> str:
    lines = []
    for item in meta.get("items") or []:
        brand = (item.get("brand") or "").strip()
        title = (item.get("title") or "").strip()
        price = (item.get("price") or "").strip()
        name = brand or title or item.get("slot") or "item"
        if brand and title and brand.lower() not in title.lower():
            name = f"{brand} · {title}"
        elif title:
            name = title
        bit = name
        if price:
            bit = f"{name}  {price}"
        lines.append(bit)
    total = meta.get("total") or ""
    if not total:
        total = total_price(meta.get("items") or [])
    if total:
        lines.append(f"Total {total}")
    return "\n".join(lines)


def _write_card(card: Image.Image, dest: Path, meta: dict) -> None:
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.png")
    card.save(tmp, format="PNG", optimize=True)
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )


def _take(pool: list[dict], used: set[str], pred=None) -> dict | None:
    for item in pool:
        key = item.get("image_url") or item.get("url") or ""
        if not key or key in used:
            continue
        if pred and not pred(item):
            continue
        used.add(key)
        return item
    return None


def _title_has(item: dict, pattern: str) -> bool:
    text = " ".join(p for p in (item.get("title"), item.get("query"),
                                item.get("_hint")) if p)
    return re.search(pattern, text, re.I) is not None


def _plan_outfits(grouped: dict[str, list[dict]], count: int = 5) -> list[dict]:
    """Varied, sensible outfits, preferring style-coherent pairings."""
    used: set[str] = set()
    academia_tops = [i for i in grouped["top"] if style_group(i) == "academia"]
    academia_bottoms = [i for i in grouped["bottom"] if style_group(i) == "academia"]
    academia_shoes = [i for i in grouped["shoes"] if style_group(i) == "academia"]
    street_tops = [i for i in grouped["top"] if style_group(i) == "street"]
    street_bottoms = [i for i in grouped["bottom"] if style_group(i) == "street"]
    street_shoes = [i for i in grouped["shoes"] if style_group(i) == "street"]
    # Fall back pools keep generation going if a style runs short.
    any_top, any_bottom, any_shoes = grouped["top"], grouped["bottom"], grouped["shoes"]
    accessories = grouped.get("accessory") or []

    plans: list[tuple[str, dict]] = [
        (
            "academia-blazer",
            {
                "layer": (academia_tops, lambda i: _title_has(i, r"blazer|tailored jacket|sport ?coat")),
                "top": (academia_tops, lambda i: _title_has(i, r"dress shirt|oxford|button[- ]?down|button[- ]?up|\bshirt\b") and not _title_has(i, r"flannel|tee|t-shirt")),
                "bottom": (academia_bottoms, lambda i: _title_has(i, r"trouser|pants|chinos")),
                "shoes": (academia_shoes, lambda i: _title_has(i, r"loafer|oxford|derby")),
            },
        ),
        (
            "academia-knit",
            {
                "top": (academia_tops, lambda i: _title_has(i, r"sweater|jumper|knit|vest|cardigan|turtleneck")),
                "bottom": (academia_bottoms, None),
                "shoes": (academia_shoes, None),
            },
        ),
        (
            "academia-coat",
            {
                "layer": (academia_tops, lambda i: _title_has(i, r"coat|overcoat|trench|peacoat")),
                "top": (academia_tops, lambda i: _title_has(i, r"blazer|sweater|jumper|knit|shirt") and not _title_has(i, r"coat|puffer")),
                "bottom": (academia_bottoms, None),
                "shoes": (academia_shoes, None),
            },
        ),
        (
            "street-puffer",
            {
                "top": (street_tops, lambda i: _title_has(i, r"puffer|north face|parka|down")),
                "bottom": (street_bottoms, lambda i: _title_has(i, r"cargo|jeans|pants")),
                "shoes": (street_shoes, lambda i: _title_has(i, r"sneaker|trainer|dunk|yeezy|boot")),
            },
        ),
        (
            "street-flannel",
            {
                "layer": (street_tops + any_top, lambda i: _title_has(i, r"flannel|plaid|tartan|overshirt")),
                "top": (street_tops + any_top, lambda i: _title_has(i, r"\btee\b|t-shirt|tshirt")),
                "bottom": (street_bottoms + any_bottom, lambda i: _title_has(i, r"jeans|cargo|pants")),
                "shoes": (street_shoes + any_shoes, lambda i: _title_has(i, r"sneaker|trainer|dunk|yeezy|boot")),
            },
        ),
    ]

    outfits: list[dict] = []
    for name, slots in plans:
        if len(outfits) >= count:
            break
        picked: dict[str, dict] = {}
        ok = True
        # Required slots first; layer is optional if we can't fill it.
        required = [s for s in ("top", "bottom", "shoes") if s in slots]
        optional = [s for s in slots if s not in required]
        for slot in required + optional:
            pool, pred = slots[slot]
            # If the style pool misses, try the mixed pool.
            item = _take(pool, used, pred)
            if item is None and pool is not any_top + any_bottom + any_shoes:
                fallback = {
                    "top": any_top, "layer": any_top,
                    "bottom": any_bottom, "shoes": any_shoes,
                    "accessory": accessories,
                }[slot]
                item = _take(fallback, used, pred)
            if item is None and slot in required:
                ok = False
                break
            if item is not None:
                picked[slot] = item
        if not ok or "top" not in picked or "bottom" not in picked or "shoes" not in picked:
            # Release anything we reserved for a failed plan.
            for item in picked.values():
                key = item.get("image_url") or item.get("url") or ""
                used.discard(key)
            continue
        # Optional accessory if one is still free and unused.
        if "accessory" not in picked:
            acc = _take(accessories, used)
            if acc is not None:
                picked["accessory"] = acc
        outfits.append({"name": name, "pieces": picked})

    # Fill any shortfall with unused top + bottom + shoes.
    while len(outfits) < count:
        top = _take(any_top, used)
        bottom = _take(any_bottom, used)
        shoes = _take(any_shoes, used)
        if not (top and bottom and shoes):
            break
        outfits.append({
            "name": f"mix-{len(outfits)+1}",
            "pieces": {"top": top, "bottom": bottom, "shoes": shoes},
        })
    return outfits


def generate_cached_outfits(count: int = 5) -> list[Path]:
    """Build `count` new fit cards from cached cutouts and save them
    under .cache/gallery/new_01.png …"""
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    grouped = listings_with_cutouts()
    plans = _plan_outfits(grouped, count)
    written: list[Path] = []
    for index, plan in enumerate(plans, start=1):
        dest = GALLERY_DIR / f"new_{index:02d}.png"
        items = [_item_record(slot, item) for slot, item in plan["pieces"].items()]
        if write_composed(dest, plan["name"], items):
            written.append(dest)
    return written


def write_composed(dest: Path, name: str, items: list[dict], extra: dict | None = None) -> bool:
    """Compose `items` (records with slot + image_url) into `dest` and
    record the cutout version and AI slots it was built with."""
    pieces = coherent({item["slot"]: item for item in items})
    card = compose_outfit(pieces)
    if card is None:
        return False
    kept = [dict(item, slot=slot) for slot, item in pieces.items()]
    meta = {
        "source": "cached-compose",
        "name": name,
        "items": kept,
        "total": total_price(kept),
        "cutout_version": CUTOUT_VERSION,
        "ai_slots": ai_slots_for(kept),
    }
    if extra:
        meta.update(extra)
        meta["items"] = kept  # never let extra overwrite composed items
        meta["source"] = meta.get("source") or "cached-compose"
    _write_card(card, dest, meta)
    return True


def ingest_generated_outfits(outfits: list[dict], styles: list[str] | None = None) -> list[Path]:
    """Write generator outfits into the gallery so they show in the viewer."""
    from principles import outfit_features
    from votes import outfit_hash

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for outfit in outfits:
        pieces = outfit.get("outfit") or {}
        items = [_item_record(slot, item) for slot, item in pieces.items()]
        urls = [item.get("url") or "" for item in items]
        digest = outfit_hash(urls)
        dest = GALLERY_DIR / f"gen_{digest}.png"
        name = outfit.get("formula") or "generated"
        extra = {
            "generated": True,
            "formula": name,
            "styles": list(styles or []),
            "outfit_hash": digest,
            "price_warning": outfit.get("price_warning") or "",
            "features": outfit.get("features") or outfit_features(
                pieces, formula=name, styles=styles or []
            ),
        }
        if dest.exists():
            # Refresh metadata even if the card already exists.
            sidecar = dest.with_suffix(".json")
            if sidecar.exists():
                try:
                    meta = json.loads(sidecar.read_text())
                    meta.update({k: v for k, v in extra.items() if k != "items"})
                    sidecar.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
                except (OSError, json.JSONDecodeError):
                    pass
            written.append(dest)
            continue
        if write_composed(dest, name, items, extra=extra):
            written.append(dest)
    return written



def _gallery_items_by_url() -> dict[str, dict]:
    by_url: dict[str, dict] = {}
    if not GALLERY_DIR.exists():
        return by_url
    for path in GALLERY_DIR.glob("*.json"):
        try:
            meta = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for item in meta.get("items") or []:
            url = item.get("url") or ""
            if url:
                by_url[url] = item
    return by_url


def _enriched_items(row: dict, by_url: dict[str, dict]) -> list[dict]:
    items = list(row.get("items") or [])
    urls = list(row.get("item_urls") or [])
    if not items and urls:
        items = [{"url": url} for url in urls]
    enriched = []
    for index, item in enumerate(items):
        url = item.get("url") or (urls[index] if index < len(urls) else "")
        merged = dict(by_url.get(url) or {})
        merged.update({key: val for key, val in item.items() if val})
        if url and not merged.get("url"):
            merged["url"] = url
        enriched.append(merged)
    return enriched


def backfill_gallery_features(force: bool = False) -> int:
    """Fill empty (or, if force, all) vote/comment feature snapshots.

    Gallery cards restore size, brand, and image_url when a vote row
    only kept the display record (no photo URL).
    """
    from principles import outfit_features, pieces_from_items
    from votes import rows_missing_features, update_features
    import sqlite3
    import profile as profile_mod

    by_url = _gallery_items_by_url()
    if force:
        rows = []
        with sqlite3.connect(profile_mod.DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            for table in ("outfit_votes", "outfit_comments"):
                for row in conn.execute(f"SELECT * FROM {table}"):
                    rec = {
                        "table": table,
                        "outfit_hash": row["outfit_hash"],
                        "item_urls": json.loads(row["item_urls"] or "[]"),
                        "items": json.loads(row["items"] or "[]"),
                        "styles": json.loads(row["styles"] or "[]"),
                        "formula": row["formula"] or "",
                    }
                    if table == "outfit_comments":
                        rec["comment"] = row["comment"] or ""
                    rows.append(rec)
    else:
        rows = rows_missing_features()
    updated = 0
    for row in rows:
        items = _enriched_items(row, by_url)
        features = outfit_features(
            pieces_from_items(items),
            formula=row.get("formula") or "",
            styles=row.get("styles") or [],
        )
        if row.get("table") == "outfit_comments":
            from principles import comment_sentiment
            features["comment_sentiment"] = comment_sentiment(row.get("comment") or "")
        if not features:
            continue
        update_features(row["table"], row["outfit_hash"], features)
        updated += 1
    return updated


def _recover_image_urls(items: list[dict]) -> list[dict]:
    """Cards written before v4 stored no photo URL; find it again from the
    local listing caches by listing URL."""
    if all(item.get("image_url") for item in items):
        return items
    by_url = {i.get("url"): i for i in cached_listings() if i.get("url")}
    out = []
    for item in items:
        found = by_url.get(item.get("url")) or {}
        merged = dict(item)
        merged.setdefault("image_url", found.get("image_url") or "")
        if not merged["image_url"]:
            merged["image_url"] = found.get("image_url") or ""
        merged.setdefault("query", found.get("query") or "")
        out.append(merged)
    return out


def is_old(meta: dict) -> bool:
    """Ingested screenshots: no listing data, can't be re-composed."""
    return meta.get("source") != "cached-compose"


def is_stale(meta: dict) -> bool:
    """A composed card built with an older cutout pipeline, or before an
    AI-cleaned replacement it should now use."""
    if is_old(meta):
        return False
    if meta.get("cutout_version") != CUTOUT_VERSION:
        return True
    return sorted(meta.get("ai_slots") or []) != ai_slots_for(meta.get("items") or [])


def refresh_stale_cards() -> list[Path]:
    """Re-compose every stale composed card from its source photos."""
    done = []
    for path in sorted(GALLERY_DIR.glob("new_*.png")):
        meta = _meta_for(path)
        if not is_stale(meta):
            continue
        items = _recover_image_urls(meta.get("items") or [])
        if write_composed(path, meta.get("name") or path.stem, items):
            done.append(path)
    return done


def ingest_existing_cards() -> list[Path]:
    """Copy already-produced fit cards from .cache/shots into gallery."""
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    if not SHOTS_DIR.exists():
        return copied
    for src in SHOTS_DIR.iterdir():
        if not src.is_file() or not CARD_NAME_RE.search(src.name):
            continue
        dest = GALLERY_DIR / f"shot_{src.name}"
        if dest.exists():
            copied.append(dest)
            continue
        try:
            with Image.open(src) as image:
                image.load()
                rgb = image.convert("RGB")
        except OSError:
            continue
        tmp = dest.with_suffix(".tmp.png")
        rgb.save(tmp, format="PNG", optimize=True)
        tmp.replace(dest)
        if not dest.with_suffix(".json").exists():
            dest.with_suffix(".json").write_text(json.dumps({
                "source": f"shots/{src.name}",
                "name": src.stem,
                "items": [],
                "total": "",
            }, indent=2) + "\n")
        copied.append(dest)
    return copied


def _meta_for(path: Path) -> dict:
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        return {"name": path.stem, "items": [], "total": ""}
    try:
        data = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError):
        return {"name": path.stem, "items": [], "total": ""}
    return data if isinstance(data, dict) else {"name": path.stem, "items": []}


def list_gallery_cards() -> list[dict]:
    """Every displayable gallery image, newest first. Skips contact
    sheets (names starting with _) and files that will not open."""
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    cards: list[dict] = []
    for path in GALLERY_DIR.iterdir():
        if not path.is_file():
            continue
        if path.name.startswith("_"):
            continue
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        try:
            with Image.open(path) as image:
                image.load()
        except OSError:
            continue
        meta = _meta_for(path)
        cards.append({
            "path": path,
            "mtime": path.stat().st_mtime,
            "meta": meta,
            "old": is_old(meta),
            "caption": caption_from_meta(meta) or meta.get("name") or path.stem,
        })
    cards.sort(key=lambda c: c["mtime"], reverse=True)
    return cards


def write_contact_sheet(paths: list[Path], dest: Path | None = None) -> Path:
    dest = dest or (GALLERY_DIR / "_new5.png")
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    images: list[Image.Image] = []
    height = 800
    gap = 16
    for path in paths:
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
        except OSError:
            continue
        width = max(1, round(rgb.width * height / rgb.height))
        images.append(rgb.resize((width, height), Image.Resampling.LANCZOS))
    if not images:
        sheet = Image.new("RGB", (900, 400), "white")
        sheet.save(dest, format="PNG", optimize=True)
        return dest
    total_w = sum(im.width for im in images) + gap * (len(images) + 1)
    sheet = Image.new("RGB", (total_w, height + 2 * gap), "white")
    x = gap
    for im in images:
        sheet.paste(im, (x, gap))
        x += im.width + gap
    sheet.save(dest, format="PNG", optimize=True)
    return dest


def _grid(cards: list[dict]) -> None:
    columns = st.columns(3)
    for index, card in enumerate(cards):
        with columns[index % 3]:
            with st.container(border=True):
                st.image(str(card["path"]), width="stretch")
                ai = card["meta"].get("ai_slots") or []
                if ai:
                    st.caption("AI-cleaned: " + ", ".join(ai))
                if card["caption"]:
                    st.caption(card["caption"])


VIEWER_HEIGHT = 860


def viewer_fit(path: Path) -> dict | None:
    """A composed card as viewer data: its pieces re-loaded through the
    v3 pipeline (AI-cleaned replacements included) and laid out by
    fitcard.compose, without the white canvas."""
    from gallery_viewer import fit_data

    meta = _meta_for(path)
    pieces = {}
    for item in meta.get("items") or []:
        url = item.get("image_url")
        if not url:
            continue
        pieces[item["slot"]] = load_piece(item["slot"], url)[0]
    from votes import outfit_hash

    urls = [item.get("url") or "" for item in (meta.get("items") or [])]
    meta = dict(meta)
    meta.setdefault("outfit_hash", outfit_hash(urls))
    if not meta.get("features"):
        from principles import outfit_features, pieces_from_items
        meta["features"] = outfit_features(
            pieces_from_items(meta.get("items") or []),
            formula=meta.get("formula") or meta.get("name") or "",
            styles=meta.get("styles") or [],
        )
    return fit_data(meta, pieces, meta.get("ai_slots") or [])


@st.cache_data(show_spinner=False, max_entries=64)
def _viewer_fit_cached(path: str, mtime: float) -> dict | None:
    return viewer_fit(Path(path))


def render() -> None:
    """Streamlit Gallery tab: one fit at a time, cutouts on the page
    background, arrow keys flip fits client-side. Stale composed cards
    are re-composed first; old screenshots go in an expander."""
    import streamlit.components.v1 as components
    from gallery_viewer import viewer_html

    stale = [p for p in GALLERY_DIR.glob("new_*.png") if is_stale(_meta_for(p))]
    if stale:
        with st.spinner(f"Re-composing {len(stale)} cards with the current cutouts..."):
            refresh_stale_cards()
    cards = list_gallery_cards()
    current = [c for c in cards if not c["old"]]
    old = [c for c in cards if c["old"]]
    if not current and not old:
        st.info("No fit cards yet. Generate outfits and they will show up here.")
        return
    fits = []
    for card in sorted(current, key=lambda c: c["path"].name):
        fit = _viewer_fit_cached(str(card["path"]), card["mtime"])
        if fit:
            fits.append(fit)
    from votes import (
        VOTE_GOAL,
        comments_for,
        save_comment,
        save_vote,
        vote_tally,
        votes_for,
    )
    from gallery_viewer import render_viewer

    tally = vote_tally()
    st.caption(
        f"Your taste: {tally['total']} / {tally['goal']} votes "
        f"({tally['up']} up, {tally['down']} down). "
        "After 50 the app can start learning what you like. "
        "↑ or K to thumbs up, ↓ or J to thumbs down. "
        "Leave a note on any fit (Enter to save, Esc to return to the arrows)."
    )
    hashes = [fit.get("outfit_hash") or "" for fit in fits]
    known = votes_for(hashes)
    notes = comments_for(hashes)
    for fit in fits:
        digest = fit.get("outfit_hash") or ""
        fit["vote"] = known.get(digest)
        fit["comment"] = notes.get(digest, fit.get("comment") or "")
    start_index = int(st.session_state.get("gallery_viewer_idx") or 0)
    event = render_viewer(
        fits, VIEWER_HEIGHT, tally["total"], VOTE_GOAL, start_index=start_index
    )
    if isinstance(event, dict):
        if isinstance(event.get("index"), int):
            st.session_state["gallery_viewer_idx"] = event["index"]
        digest = event.get("hash") or ""
        fit = next((f for f in fits if f.get("outfit_hash") == digest), None)
        urls = []
        if fit is not None:
            urls = [u for u in (fit.get("item_urls") or [
                item.get("url") for item in (fit.get("items") or [])
            ]) if u]
        from principles import outfit_features, pieces_from_items

        def _snapshot(fit: dict) -> dict:
            features = fit.get("features") or {}
            if features:
                return features
            return outfit_features(
                pieces_from_items(fit.get("items") or []),
                formula=fit.get("formula") or fit.get("name") or "",
                styles=fit.get("styles") or [],
            )

        if event.get("action") == "vote" and fit is not None and event.get("label") in (1, -1):
            save_vote(
                urls=urls,
                label=int(event["label"]),
                features=_snapshot(fit),
                items=fit.get("items") or [],
                styles=fit.get("styles") or [],
                formula=fit.get("formula") or fit.get("name") or "",
                source="gallery",
            )
            st.rerun()
        if event.get("action") == "comment" and fit is not None:
            from principles import comment_sentiment
            note = str(event.get("comment") or "")
            features = dict(_snapshot(fit))
            features["comment_sentiment"] = comment_sentiment(note)
            save_comment(
                urls=urls,
                comment=note,
                features=features,
                items=fit.get("items") or [],
                styles=fit.get("styles") or [],
                formula=fit.get("formula") or fit.get("name") or "",
                source="gallery",
            )
            st.rerun()
    if old:
        with st.expander(f"Old screenshots ({len(old)}), made before v3 and not re-composable"):
            _grid(old)


if __name__ == "__main__":
    refreshed = refresh_stale_cards()
    print(f"refreshed={len(refreshed)}")
    new_paths = sorted(GALLERY_DIR.glob("new_*.png")) or generate_cached_outfits(5)
    sheet = write_contact_sheet(new_paths)
    print(f"new_cards={len(new_paths)}")
    for path in new_paths:
        print(path)
    print(f"contact_sheet={sheet}")
    print(f"gallery_count={len(list_gallery_cards())}")
