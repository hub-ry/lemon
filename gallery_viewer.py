"""Gallery viewer: one outfit at a time, cutouts straight on the page.

Every fit is sent to a single HTML component as data (transparent PNG
pieces plus their kts.fitz layout rects from fitcard.compose), so the
arrow keys and prev/next buttons flip between fits in the browser with
no Streamlit rerun. There is no white card: the pieces sit on the page
background. A layered top rests as the outer garment; hovering it slides
the outer piece aside to show the inner one.
"""

from __future__ import annotations

import json
from pathlib import Path

import base64
import io

from PIL import Image

import streamlit.components.v1 as components

from fitcard import compose

# Pieces show at most ~450px tall on the stage; 720 keeps them sharp on
# 2x screens. WebP keeps the alpha and is ~10x smaller than PNG.
PIECE_MAX_SIDE = 720


def to_webp_uri(image: Image.Image, max_side: int = PIECE_MAX_SIDE) -> str:
    image = image.convert("RGBA")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=86, method=4)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()
SLOT_LABEL = {"top": "Top", "layer": "Layer", "bottom": "Bottoms", "shoes": "Shoes"}


def fit_data(meta: dict, pieces: dict, ai_slots: list[str]) -> dict | None:
    """One fit for the viewer: pieces with rects as 0..1 fractions of a
    9:16 stage. `pieces` maps slot -> (RGBA image, is_cutout)."""
    pieces = {slot: value for slot, value in pieces.items() if value is not None}
    if not pieces:
        return None
    _card, placed, stack = compose(pieces)
    stacked = {piece["slot"]: piece for piece in stack}
    out = []
    for slot, (image, is_cutout) in pieces.items():
        if slot not in placed:
            continue
        entry = {
            "slot": slot,
            "src": to_webp_uri(image),
            "rect": list(placed[slot]),
            "ai": slot in ai_slots,
            "tile": not is_cutout,
        }
        if slot in stacked:
            entry["split"] = list(stacked[slot]["split"])
            entry["role"] = "inner" if slot == "top" else "outer"
        out.append(entry)
    items = []
    for item in meta.get("items") or []:
        if item.get("slot") not in placed:
            continue
        items.append({
            "slot": SLOT_LABEL.get(item.get("slot"), item.get("slot") or ""),
            "title": item.get("title") or "",
            "price": item.get("price") or "",
            "url": item.get("url") or "",
            "ai": item.get("slot") in ai_slots,
        })
    urls = [item.get("url") or "" for item in (meta.get("items") or [])]
    return {
        "name": meta.get("name") or "",
        "total": meta.get("total") or "",
        "pieces": out,
        "items": items,
        "layered": bool(stack),
        "outfit_hash": meta.get("outfit_hash") or "",
        "price_warning": meta.get("price_warning") or "",
        "formula": meta.get("formula") or meta.get("name") or "",
        "vote": meta.get("vote"),
        "comment": meta.get("comment") or "",
        "features": meta.get("features") or {},
        "item_urls": urls,
    }


TEMPLATE = Path(__file__).with_name("gallery_viewer.html")


def viewer_html(fits: list[dict], height: int) -> str:
    data = json.dumps(fits).replace("</", "<\\/")
    return (TEMPLATE.read_text()
            .replace("__FITS__", data)
            .replace("__HEIGHT__", str(height)))


COMPONENT_DIR = Path(__file__).resolve().parent / "viewer_component"
_viewer = components.declare_component("gallery_viewer", path=str(COMPONENT_DIR))


def render_viewer(
    fits: list[dict],
    height: int,
    vote_count: int = 0,
    vote_goal: int = 50,
    start_index: int = 0,
):
    """Mount the one-fit viewer and return a vote or comment event, or None."""
    return _viewer(
        fits=fits,
        height=height,
        vote_count=vote_count,
        vote_goal=vote_goal,
        start_index=start_index,
        default=None,
        key="gallery_viewer",
    )
