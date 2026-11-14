"""Gallery tab: a scrollable grid of every composed fit card.

Looks in .cache/shots for already-made cards, copies them into
.cache/gallery, and can compose new cards from listings that already
have a cutout on disk. Nothing here scrapes Depop or downloads photos.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import streamlit as st
from PIL import Image

from fitcard import compose, flatten, total_price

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
    hint = item.get("_hint")
    if hint in LAB_SLOT:
        return LAB_SLOT[hint]
    text = " ".join(p for p in (item.get("title"), item.get("query")) if p)
    lowered = text.lower()
    for slot, words in SLOT_WORDS.items():
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                return slot
    return None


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
    """Compose a card from already-cached cutouts. None if a piece is
    missing or unreadable. Uses fitcard.compose; does not edit it."""
    pieces: dict[str, tuple[Image.Image, bool] | None] = {}
    for slot, item in pieces_items.items():
        loaded = _open_cutout(item)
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


def _item_record(slot: str, item: dict) -> dict:
    return {
        "slot": slot,
        "title": item.get("title") or "",
        "price": item.get("price") or "",
        "brand": item.get("brand") or "",
        "url": item.get("url") or "",
        "size": item.get("size") or "",
    }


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
                item = _take(fallback, used, pred) or _take(fallback, used)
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
        card = compose_outfit(plan["pieces"])
        if card is None:
            continue
        dest = GALLERY_DIR / f"new_{index:02d}.png"
        items = [_item_record(slot, item) for slot, item in plan["pieces"].items()]
        meta = {
            "source": "cached-compose",
            "name": plan["name"],
            "items": items,
            "total": total_price(items),
        }
        _write_card(card, dest, meta)
        written.append(dest)
    return written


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


def render() -> None:
    """Streamlit Gallery tab: 3-column scrollable grid, newest first."""
    ingest_existing_cards()
    cards = list_gallery_cards()
    st.subheader("Gallery")
    st.caption(
        "Every fit card already made, newest first. Scroll the grid."
    )
    if not cards:
        st.info("No fit cards yet. Generate outfits and they will show up here.")
        return
    st.caption(f"{len(cards)} cards")
    columns = st.columns(3)
    for index, card in enumerate(cards):
        with columns[index % 3]:
            with st.container(border=True):
                st.image(str(card["path"]), width="stretch")
                if card["caption"]:
                    st.caption(card["caption"])


if __name__ == "__main__":
    ingest_existing_cards()
    new_paths = generate_cached_outfits(5)
    sheet = write_contact_sheet(new_paths)
    print(f"new_cards={len(new_paths)}")
    for path in new_paths:
        print(path)
    print(f"contact_sheet={sheet}")
    print(f"gallery_count={len(list_gallery_cards())}")
