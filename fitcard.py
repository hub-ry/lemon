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
BOTTOM_BOX: Box = (0.05, 0.46, 0.57, 0.97)
SHOES_BOX: Box = (0.59, 0.65, 0.97, 0.87)
ACCESSORY_COLUMN: Box = (0.61, 0.07, 0.95, 0.62)
# With nothing in the right column above the shoes, the top may widen
# into it and the shoes ride a little higher, like kts.fitz's 3-piece fits.
TOP_BOX_WIDE: Box = (0.03, 0.05, 0.70, 0.45)
SHOES_BOX_HIGH: Box = (0.58, 0.54, 0.97, 0.80)

MAIN_SLOTS = ("top", "layer", "bottom", "shoes")
# Stack geometry, relative to the outer layer: the inner top is narrower
# and rides up so its collar shows above the jacket's.
INNER_WIDTH = 0.82
INNER_RISE = 0.045
# Clothesline hover: the string runs across the upper card and each
# stacked garment hangs from it in its own cell.
LINE_Y = 0.07
HANG_AREA: Box = (0.05, 0.085, 0.95, 0.52)
HANG_GAP = 0.04

LAYER_WORDS = (
    "jacket", "overshirt", "blazer", "coat", "cardigan", "fleece", "puffer",
    "windbreaker", "bomber", "shacket", "flannel", "zip up", "zip-up",
    "hoodie", "parka", "anorak", "varsity", "overcoat", "trucker",
)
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
    size: tuple[int, int], box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Largest aspect-preserving rect for `size` centered in a pixel box."""
    width, height = size
    bx0, by0, bx1, by1 = box
    scale = min((bx1 - bx0) / width, (by1 - by0) / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x = bx0 + ((bx1 - bx0) - w) // 2
    y = by0 + ((by1 - by0) - h) // 2
    return x, y, x + w, y + h


def _pixel_box(box: Box, canvas: tuple[int, int]) -> tuple[int, int, int, int]:
    cw, ch = canvas
    return (round(box[0] * cw), round(box[1] * ch),
            round(box[2] * cw), round(box[3] * ch))


def stack_rects(
    inner: tuple[int, int],
    outer: tuple[int, int],
    box: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Pixel rects for an inner top under an outer layer, together scaled
    to fit `box`. The inner top is centered, a bit narrower, and raised so
    its neckline peeks out; its hem shows if it is longer than the jacket."""
    ow, oh = 1000.0, 1000.0 * outer[1] / outer[0]
    iw = ow * INNER_WIDTH
    ih = iw * inner[1] / inner[0]
    ix0, iy0 = (ow - iw) / 2, -INNER_RISE * oh
    gy0, gy1 = min(0.0, iy0), max(oh, iy0 + ih)
    gx0, gx1 = 0.0, ow
    gx, gy, gx2, gy2 = fit_rect((round(gx1 - gx0), round(gy1 - gy0)), box)
    scale = (gx2 - gx) / (gx1 - gx0)

    def place(x0, y0, x1, y1):
        return (round(gx + (x0 - gx0) * scale), round(gy + (y0 - gy0) * scale),
                round(gx + (x1 - gx0) * scale), round(gy + (y1 - gy0) * scale))

    return place(ix0, iy0, ix0 + iw, iy0 + ih), place(0, 0, ow, oh)


def hang_rects(
    sizes: list[tuple[int, int]], canvas: tuple[int, int] = CANVAS_SIZE
) -> list[Box]:
    """Clothesline spots, left to right: each garment fits its cell and
    hangs from the top of it (top-aligned, centered across)."""
    x0, y0, x1, y1 = HANG_AREA
    count = max(1, len(sizes))
    cell = (x1 - x0 - HANG_GAP * (count - 1)) / count
    cw, ch = canvas
    rects = []
    for i, size in enumerate(sizes):
        cx0 = x0 + i * (cell + HANG_GAP)
        px = _pixel_box((cx0, y0, cx0 + cell, y1), canvas)
        rx0, ry0, rx1, ry1 = fit_rect(size, px)
        top = px[1]
        rects.append((rx0 / cw, top / ch, rx1 / cw, (top + ry1 - ry0) / ch))
    return rects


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
    (inner first) with their flat-lay and clothesline rects, so the page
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
        inner, outer = stack_rects(
            inner_img.size, outer_img.size, _pixel_box(boxes["top"], canvas)
        )
        hangs = hang_rects([outer_img.size, inner_img.size], canvas)
        placed["top"], placed["layer"] = frac(inner), frac(outer)
        stack = [
            {"slot": "top", "image": inner_img, "rect": frac(inner),
             "hang": hangs[1]},
            {"slot": "layer", "image": outer_img, "rect": frac(outer),
             "hang": hangs[0]},
        ]

    for slot in present:
        if stacked and slot in ("top", "layer"):
            continue
        image, is_cutout = pieces[slot]
        box = _pixel_box(boxes[slot], canvas)
        if not is_cutout:
            x0, y0, x1, y1 = box
            dx = round((x1 - x0) * (1 - FALLBACK_SCALE) / 2)
            dy = round((y1 - y0) * (1 - FALLBACK_SCALE) / 2)
            box = (x0 + dx, y0 + dy, x1 - dx, y1 - dy)
        rect = fit_rect(image.size, box)
        _paste(card, image, rect)
        placed[slot] = frac(rect)
    return card, placed, stack


def flatten(card: Image.Image, stack: list[dict]) -> Image.Image:
    """The card with its stack drawn in, inner first (static fallback)."""
    out = card.copy()
    cw, ch = out.size
    for piece in stack:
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


def is_layer(item: dict) -> bool:
    title = (item.get("title") or "").lower()
    return any(word in title for word in LAYER_WORDS)


def assign_layers(outfits: list[dict], top_pool: list[dict], used: set[str]) -> None:
    """Give each outfit a top plus an outer layer where the pool allows.
    An outfit whose top is already a jacket gets an inner top under it;
    otherwise a jacket-like listing goes over its top. Items come only
    from the real pool, never reused, and join `used`."""
    for outfit in outfits:
        pieces = outfit["outfit"]
        top = pieces.get("top")
        if not top or "layer" in pieces:
            continue
        want_layer = not is_layer(top)
        match = next(
            (item for item in top_pool
             if item.get("url") not in used and item.get("url") != top.get("url")
             and is_layer(item) == want_layer),
            None,
        )
        if match is None:
            continue
        used.add(match["url"])
        if want_layer:
            outer, inner = match, top
        else:
            outer, inner = top, match
        rebuilt = {"top": inner, "layer": outer}
        rebuilt.update({k: v for k, v in pieces.items() if k != "top"})
        outfit["outfit"] = rebuilt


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
