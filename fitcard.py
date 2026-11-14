"""Compose an outfit into one kts.fitz-style flat lay.

The card is a pure-white 9:16 canvas. The top sits upper-left, the
bottoms run down the left-center under it, shoes sit lower-right, and any
accessories stack in the right column above the shoes. Every piece is a
background-removed cutout scaled to fit its box, so relative scale stays
close to a real flat lay. Labels live outside the image.
"""

import base64
import io
import re

from PIL import Image

CANVAS_SIZE = (900, 1600)  # 9:16, same as a TikTok photo post
JPEG_QUALITY = 88
# Fallback photos (removal failed) are inset so they read as tiles.
FALLBACK_SCALE = 0.86

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as canvas fractions

# Measured off @kts.fitz posts: left column ~56% wide, right column ~38%.
TOP_BOX: Box = (0.04, 0.06, 0.58, 0.44)
BOTTOM_BOX: Box = (0.04, 0.45, 0.56, 0.98)
SHOES_BOX: Box = (0.59, 0.65, 0.97, 0.87)
ACCESSORY_COLUMN: Box = (0.61, 0.07, 0.95, 0.62)
# With no accessories the right column would sit empty, so the top widens
# into it and the shoes grow and ride higher; pieces fill the canvas.
TOP_BOX_WIDE: Box = (0.03, 0.04, 0.80, 0.44)
SHOES_BOX_HIGH: Box = (0.57, 0.49, 0.98, 0.84)

MAIN_SLOTS = ("top", "layer", "bottom", "shoes")
# A layered top rests as the outer garment alone; the inner piece hides
# under it (scaled into the outer's body) until hover splits them.
INNER_HIDDEN_SCALE = 0.8
# Hover: outer and inner end up side by side across this band.
SPLIT_BOX: Box = (0.03, 0.04, 0.97, 0.45)
# Even breathing room between the top's hem and the bottoms' waistband;
# the bottoms may move up into space the top leaves, never further.
PIECE_GAP = 0.015
BOTTOM_MAX_TOP = 0.50

PRICE_RE = re.compile(r"([^\d\s.,]*)\s*([\d,]+(?:\.\d+)?)")


def layout(slots: list[str]) -> dict[str, Box]:
    """Box for every slot. Unknown slots count as accessories and split
    the right column evenly, top to bottom, in the order given."""
    accessories = [slot for slot in slots if slot not in MAIN_SLOTS]
    boxes: dict[str, Box] = {}
    for slot in ("top", "layer"):
        if slot in slots:
            boxes[slot] = TOP_BOX if accessories else TOP_BOX_WIDE
    if "bottom" in slots:
        boxes["bottom"] = BOTTOM_BOX
    if "shoes" in slots:
        boxes["shoes"] = SHOES_BOX if accessories else SHOES_BOX_HIGH
    if accessories:
        x0, y0, x1, y1 = ACCESSORY_COLUMN
        step = (y1 - y0) / len(accessories)
        gap = min(0.015, step * 0.1)
        for i, slot in enumerate(accessories):
            boxes[slot] = (x0, y0 + i * step, x1, y0 + (i + 1) * step - gap)
    return boxes


def fit_rect(
    size: tuple[int, int], box: tuple[int, int, int, int], valign: str = "center"
) -> tuple[int, int, int, int]:
    """Largest aspect-preserving rect for `size` in a pixel box, centered
    across and placed at the box's top, center or bottom. It never leaves
    the box, so no piece is ever cut by the card edge."""
    width, height = size
    bx0, by0, bx1, by1 = box
    scale = min((bx1 - bx0) / width, (by1 - by0) / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x = bx0 + ((bx1 - bx0) - w) // 2
    slack = (by1 - by0) - h
    y = by0 + {"top": 0, "bottom": slack}.get(valign, slack // 2)
    return x, y, x + w, y + h


def _pixel_box(box: Box, canvas: tuple[int, int]) -> tuple[int, int, int, int]:
    cw, ch = canvas
    return (round(box[0] * cw), round(box[1] * ch),
            round(box[2] * cw), round(box[3] * ch))


def split_rects(
    inner: tuple[int, int],
    outer: tuple[int, int],
    box: Box,
    canvas: tuple[int, int] = CANVAS_SIZE,
) -> tuple[Box, Box]:
    """Side-by-side spots for the hover state: inner on the left, outer
    on the right, splitting `box` (canvas fractions) in two."""
    x0, y0, x1, y1 = box
    mid = (x0 + x1) / 2
    gap = 0.015
    cw, ch = canvas
    left = _pixel_box((x0, y0, mid - gap, y1), canvas)
    right = _pixel_box((mid + gap, y0, x1, y1), canvas)
    li = fit_rect(inner, left)
    ro = fit_rect(outer, right)
    return ((li[0] / cw, li[1] / ch, li[2] / cw, li[3] / ch),
            (ro[0] / cw, ro[1] / ch, ro[2] / cw, ro[3] / ch))


def _paste(card: Image.Image, image: Image.Image, rect) -> None:
    x0, y0, x1, y1 = rect
    resized = image.convert("RGBA").resize(
        (x1 - x0, y1 - y0), Image.Resampling.LANCZOS
    )
    card.paste(resized, (x0, y0), resized)


def compose(
    pieces: dict[str, tuple[Image.Image, bool] | None],
    canvas: tuple[int, int] = CANVAS_SIZE,
) -> tuple[Image.Image, dict[str, Box], list[dict]]:
    """White flat lay, each placed piece's rect as canvas fractions (for
    hotspots), and the layered stack. When an outfit has both a top and a
    layer, those two are left off the image and returned in `stack`
    (inner first) with their resting and side-by-side rects, so the page
    can draw and animate them. Slots whose image is None are left out."""
    present = [slot for slot, value in pieces.items() if value is not None]
    boxes = layout(present)
    card = Image.new("RGB", canvas, "white")
    cw, ch = canvas
    placed: dict[str, Box] = {}

    def frac(rect) -> Box:
        return (rect[0] / cw, rect[1] / ch, rect[2] / cw, rect[3] / ch)

    stacked = "top" in present and "layer" in present
    stack: list[dict] = []
    if stacked:
        inner_img, outer_img = pieces["top"][0], pieces["layer"][0]
        outer = fit_rect(outer_img.size, _pixel_box(boxes["top"], canvas), "bottom")
        ox0, oy0, ox1, oy1 = outer
        dx = round((ox1 - ox0) * (1 - INNER_HIDDEN_SCALE) / 2)
        dy = round((oy1 - oy0) * (1 - INNER_HIDDEN_SCALE) / 2)
        inner = fit_rect(inner_img.size, (ox0 + dx, oy0 + dy, ox1 - dx, oy1 - dy))
        split_inner, split_outer = split_rects(
            inner_img.size, outer_img.size, SPLIT_BOX, canvas
        )
        placed["top"], placed["layer"] = frac(inner), frac(outer)
        stack = [
            {"slot": "top", "image": inner_img, "rect": frac(inner),
             "split": split_inner},
            {"slot": "layer", "image": outer_img, "rect": frac(outer),
             "split": split_outer},
        ]

    # Tops sit on the line just above the bottoms, so every card has the
    # same gap between them however tall the top photo is.
    order = sorted(present, key=lambda slot: slot != "top" and slot != "layer")
    top_hem = None
    if stacked:
        top_hem = max(rect[3] for rect in (outer, inner))
    for slot in order:
        if stacked and slot in ("top", "layer"):
            continue
        image, is_cutout = pieces[slot]
        box = _pixel_box(boxes[slot], canvas)
        valign = "center"
        if slot in ("top", "layer"):
            valign = "bottom"
        elif slot == "bottom":
            valign = "top"
            if top_hem is not None:
                y0 = top_hem + round(PIECE_GAP * ch)
                box = (box[0], min(y0, round(BOTTOM_MAX_TOP * ch)), box[2], box[3])
        if not is_cutout:
            x0, y0, x1, y1 = box
            dx = round((x1 - x0) * (1 - FALLBACK_SCALE) / 2)
            dy = round((y1 - y0) * (1 - FALLBACK_SCALE) / 2)
            box = (x0 + dx, y0 + dy, x1 - dx, y1 - dy)
        rect = fit_rect(image.size, box, valign)
        if slot in ("top", "layer"):
            top_hem = rect[3] if top_hem is None else max(top_hem, rect[3])
        _paste(card, image, rect)
        placed[slot] = frac(rect)
    return card, placed, stack


def flatten(card: Image.Image, stack: list[dict]) -> Image.Image:
    """The card with its stack drawn in at rest: only the outer garment
    shows, since the inner one hides beneath it (static fallback)."""
    out = card.copy()
    cw, ch = out.size
    for piece in stack[-1:]:
        x0, y0, x1, y1 = piece["rect"]
        _paste(out, piece["image"],
               (round(x0 * cw), round(y0 * ch), round(x1 * cw), round(y1 * ch)))
    return out


def to_png_uri(image: Image.Image, max_side: int = 700) -> str:
    image = image.convert("RGBA")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def to_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def parse_price(text: str) -> tuple[str, float] | None:
    """('$', 45.0) from '$45.00'; None when there is no number."""
    match = PRICE_RE.search(text or "")
    if not match:
        return None
    return match.group(1), float(match.group(2).replace(",", ""))


def total_price(items: list[dict]) -> str:
    """Sum of the listed prices, e.g. '$123'. Unpriced items are skipped;
    '' when nothing has a price or currencies differ."""
    parsed = [p for p in (parse_price(i.get("price") or "") for i in items) if p]
    if not parsed or len({symbol for symbol, _ in parsed}) > 1:
        return ""
    total = sum(amount for _, amount in parsed)
    amount = f"{total:,.0f}" if total == int(total) else f"{total:,.2f}"
    return f"{parsed[0][0]}{amount}"


# Depop's placeholder when a seller picks no brand or size.
PLACEHOLDERS = {"other", "n/a", "none", "unknown"}


def _real(value) -> str:
    text = (value or "").strip()
    return "" if text.lower() in PLACEHOLDERS else text


def label_parts(item: dict) -> dict[str, str]:
    """Label text for a piece. Missing brand or size stay empty rather
    than guessed; original price shows only when it differs."""
    price = (item.get("price") or "").strip()
    original = (item.get("original_price") or "").strip()
    return {
        "brand": _real(item.get("brand")),
        "size": _real(item.get("size")),
        "price": price,
        "original_price": original if original and original != price else "",
    }
