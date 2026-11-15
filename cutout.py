"""Background-removed cutouts of listing photos, cached on disk.

Each image URL maps to one PNG under .cache/cutouts/, keyed by a hash of
the URL, so reruns skip both the download and the model. rembg (u2net on
onnxruntime) does the removal. Any failure falls back to the original
photo, so a card always has something to show.
"""

import hashlib
import io
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "cutouts"
MODEL_NAME = "u2net"
# Bump when the cleanup changes so stale cutouts are recomputed.
CUTOUT_VERSION = 3
# Mask cleanup: an opening this fraction of the short side cuts thin
# strings (hang tags), then pieces smaller than KEEP_RATIO of the largest
# blob go (tags, stray letters). Box-like blobs go too.
OPEN_FRACTION = 0.018
KEEP_RATIO = 0.18
BOX_EXTENT = 0.86
BOX_SOLIDITY = 0.96
# Shoe photos: a long horizontal edge with a solid, straight-sided band
# under it is the box the shoes stand on.
BOX_ROW_FILL = 0.93
BOX_EDGE_TOLERANCE = 0.03
BOX_MIN_ROWS = 0.10
# Floor/backdrop left inside the mask (e.g. the wedge between pant legs):
# pixels this close (CIE76 ΔE) to the photo's own border colours, in a
# blob touching the mask's outside edge, are background.
FLOOR_DELTA_E = 12.0
# ...and only when it is also far from the garment's own colour.
FLOOR_GARMENT_DELTA_E = 18.0
FLOOR_MIN_AREA = 0.0008
BORDER_RING = 0.05
# Box residue: pixels this close to the cut box's colour just above the
# cut are leftover lid.
BOX_RESIDUE_DELTA_E = 14.0
BOX_RESIDUE_BAND = 0.10
# Skin (hands holding shoes, legs in worn shots) in YCrCb.
SKIN_CR = (138, 173)
SKIN_CB = (77, 127)
SKIN_MIN_AREA = 0.004
# Tags lying on a garment: a compact, flat, light blob that stands out
# from the garment's own colour.
TAG_MIN_AREA = 0.002
TAG_MAX_AREA = 0.05
TAG_DELTA_E = 35.0
TAG_EXTENT = 0.5
# Cutouts are stored at this longest side; cards never draw them larger.
MAX_SIDE = 900
# Pixels with alpha at or below this count as background when trimming.
ALPHA_FLOOR = 12
DOWNLOAD_TIMEOUT = 20
WORKERS = 6
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36"
)

_SESSION = None
_SESSION_LOCK = threading.Lock()


def cache_key(url: str, kind: str = "garment") -> str:
    raw = f"v{CUTOUT_VERSION}:{kind}:{url}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def cache_path(url: str, cache_dir: Path = CACHE_DIR, kind: str = "garment") -> Path:
    return cache_dir / f"{cache_key(url, kind)}.png"


def _component_is_box(component: np.ndarray) -> bool:
    """A blob that fills its bounding box and its hull: a shoe box, a
    tag card, a folded bag, never a garment."""
    rows, cols = np.nonzero(component)
    area = rows.size
    bbox = (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)
    if area / bbox < BOX_EXTENT:
        return False
    from skimage.morphology import convex_hull_image

    hull = convex_hull_image(component).sum()
    return area / max(hull, 1) >= BOX_SOLIDITY


def _line_fit(xs: np.ndarray) -> tuple[float, float, float]:
    """(slope, intercept, rms residual) of x over row index."""
    ys = np.arange(xs.size)
    slope, intercept = np.polyfit(ys, xs, 1)
    residual = float(np.sqrt(np.mean((xs - (slope * ys + intercept)) ** 2)))
    return float(slope), float(intercept), residual


def _row_edges(mask: np.ndarray, y0: int, y1: int):
    band = mask[y0:y1]
    lefts = np.array([np.argmax(r) for r in band], dtype=float)
    rights = np.array([r.size - 1 - np.argmax(r[::-1]) for r in band], dtype=float)
    fill = band.sum(axis=1) / (rights - lefts + 1)
    return lefts, rights, fill


def find_box_top(mask: np.ndarray, gray: np.ndarray) -> int | None:
    """Row where a shoe box starts under the shoes, or None.

    A box shows as horizontal image edges (its lid, label or top edge)
    over a solid band whose left or right side is a straight line. From
    such a band, walk up while that side stays on its line: the row
    where it leaves the line is the top of the box."""
    from skimage.feature import canny
    from skimage.transform import probabilistic_hough_line

    rows = np.nonzero(mask.any(axis=1))[0]
    cols = np.nonzero(mask.any(axis=0))[0]
    if rows.size == 0:
        return None
    top, bottom = int(rows[0]), int(rows[-1])
    height, width = bottom - top + 1, int(cols[-1] - cols[0] + 1)
    edges = canny(gray, sigma=2.0) & ndimage.binary_erosion(mask, iterations=2)
    angles = np.deg2rad(np.r_[np.linspace(-90, -80, 6), np.linspace(80, 90, 6)])
    lines = probabilistic_hough_line(
        edges, threshold=10, line_length=int(0.12 * width), line_gap=8,
        theta=angles, rng=0,
    )
    stop = bottom - max(3, int(0.03 * height))
    tolerance = BOX_EDGE_TOLERANCE * width * 0.5
    best = None
    for y in sorted({int(round((p0[1] + p1[1]) / 2)) for p0, p1 in lines}):
        if not (top + 0.3 * height <= y <= stop - 8):
            continue
        # Skip the few rows the edge itself straddles.
        y += 3
        if not mask[y:stop].any(axis=1).all():
            continue
        lefts, rights, fill = _row_edges(mask, y, stop)
        if fill.mean() < BOX_ROW_FILL or (rights - lefts).mean() < 0.4 * width:
            continue
        for xs, side in ((lefts, "left"), (rights, "right")):
            slope, intercept, residual = _line_fit(xs)
            if residual > tolerance or abs(slope) > 0.8:
                continue
            # Walk up from the band while this side stays on its line.
            cut = y
            for yy in range(y - 1, top, -1):
                row = mask[yy]
                if not row.any():
                    break
                x = np.argmax(row) if side == "left" else row.size - 1 - np.argmax(row[::-1])
                predicted = slope * (yy - y) + intercept
                if abs(x - predicted) > 2 * tolerance:
                    break
                cut = yy
            if cut - top < 0.2 * height or stop - cut < BOX_MIN_ROWS * height:
                continue
            if best is None or cut < best:
                best = cut
    return best


def _drop_box_residue(keep: np.ndarray, rgb: np.ndarray, box_top: int) -> np.ndarray:
    """Remove lid strips left just above a cut box: pixels matching the
    box's colour in a band above the cut that connect down to it."""
    box = keep.copy()
    box[:box_top] = False
    if box.sum() < 50:
        return keep
    lab = _lab(rgb)
    box_colour = np.median(lab[box], axis=0)
    rows = np.nonzero(keep.any(axis=1))[0]
    band = int(BOX_RESIDUE_BAND * (rows[-1] - rows[0] + 1))
    near = np.zeros_like(keep)
    near[max(0, box_top - band):box_top + 1] = True
    residue = keep & near & (np.linalg.norm(lab - box_colour, axis=-1) < BOX_RESIDUE_DELTA_E)
    cut_row = np.zeros_like(keep)
    cut_row[box_top:box_top + 2] = True
    residue = _touching(residue | (keep & cut_row), cut_row) & near
    out = keep.copy()
    out[residue] = False
    return out


def clean_mask(
    alpha: np.ndarray,
    kind: str = "garment",
    gray: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean keep-mask for a cutout's alpha (H x W uint8)."""
    solid = alpha > 127
    if not solid.any():
        return solid
    radius = max(1, int(OPEN_FRACTION * min(alpha.shape)))
    opened = ndimage.binary_opening(solid, iterations=radius)
    if not opened.any():
        opened = solid
    labels, count = ndimage.label(opened)
    if count == 0:
        return solid
    sizes = ndimage.sum(opened, labels, range(1, count + 1))
    largest = sizes.max()
    keep = np.zeros_like(opened)
    for index, size in enumerate(sizes, start=1):
        if size < KEEP_RATIO * largest:
            continue
        component = labels == index
        if count > 1 and _component_is_box(component):
            continue
        keep |= component
    if not keep.any():
        keep = labels == (int(np.argmax(sizes)) + 1)
    if kind == "shoes" and gray is not None:
        box_top = find_box_top(keep, gray)
        if box_top is not None:
            if rgb is not None:
                keep = _drop_box_residue(keep, rgb, box_top)
            keep[box_top:] = False
            labels, count = ndimage.label(keep)
            if count:
                sizes = ndimage.sum(keep, labels, range(1, count + 1))
                keep = np.isin(labels, 1 + np.nonzero(sizes >= KEEP_RATIO * sizes.max())[0])
    # Grow back what the opening shaved off, but only inside the original
    # alpha, so soft edges survive and dropped blobs stay dropped.
    keep = ndimage.binary_dilation(keep, iterations=radius + 2)
    return keep & (alpha > 0)


def _lab(rgb: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab

    return rgb2lab(rgb.astype(np.float64) / 255.0)


def _touching(component_mask: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Labels of `component_mask` blobs that touch `region`."""
    labels, count = ndimage.label(component_mask)
    if count == 0:
        return np.zeros_like(component_mask)
    hit = np.unique(labels[region & component_mask])
    hit = hit[hit > 0]
    return np.isin(labels, hit)


def floor_pixels(original: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Background left inside the mask: colour-matches the photo's border
    (outside the mask) and connects to the mask's outside edge. Catches
    the floor wedge between pant legs and backdrop slivers."""
    height, width = keep.shape
    ring = max(2, int(BORDER_RING * min(height, width)))
    border = np.zeros_like(keep)
    border[:ring], border[-ring:], border[:, :ring], border[:, -ring:] = True, True, True, True
    # Floor right next to the piece is lit like the floor between its legs,
    # so sample a ring just outside the mask as well as the photo border.
    near = ndimage.binary_dilation(keep, iterations=max(4, ring // 2)) & ~keep
    samples = np.concatenate([original[border & ~keep], original[near]])
    if samples.shape[0] < 50:
        return np.zeros_like(keep)
    from scipy.cluster.vq import kmeans2

    rng = np.random.default_rng(0)
    pick = samples[rng.choice(samples.shape[0], min(4000, samples.shape[0]), replace=False)]
    lab_samples = _lab(pick[None, :, :])[0]
    centers, _ = kmeans2(lab_samples, 6, minit="++", seed=0)
    lab = _lab(original)
    distance = np.min(
        np.linalg.norm(lab[:, :, None, :] - centers[None, None, :, :], axis=-1), axis=-1
    )
    garment = np.median(lab[keep], axis=0)
    rows = np.nonzero(keep.any(axis=1))[0]
    lower = np.zeros_like(keep)
    lower[int(rows[0] + 0.35 * (rows[-1] - rows[0])):] = True
    candidate = (
        keep & lower & (distance < FLOOR_DELTA_E)
        & (np.linalg.norm(lab - garment, axis=-1) > FLOOR_GARMENT_DELTA_E)
    )
    if not candidate.any():
        return candidate
    # The photo frame counts as outside too: a wedge between legs that run
    # off the bottom of the photo opens onto the frame, not onto the mask.
    outside = np.pad(~keep, 1, constant_values=True)
    outside_edge = ndimage.binary_dilation(outside, iterations=2)[1:-1, 1:-1] & keep
    floor = _touching(candidate, outside_edge)
    labels, count = ndimage.label(floor)
    if count == 0:
        return floor
    sizes = ndimage.sum(floor, labels, range(1, count + 1))
    # A floor wedge is one or two solid blobs. Many ragged fragments mean
    # the garment itself shares the floor's colours (camo, grey on grey),
    # so leave it alone.
    order = [i for i in np.argsort(-sizes) if sizes[i] >= FLOOR_MIN_AREA * keep.sum()]
    if len(order) > 3:
        return np.zeros_like(keep)
    floor = np.isin(labels, np.asarray(order, dtype=int) + 1)
    # Never eat most of the piece: then the garment *is* floor-coloured.
    if floor.sum() > 0.25 * keep.sum():
        return np.zeros_like(keep)
    return floor


def skin_pixels(original: np.ndarray, keep: np.ndarray, touch_frame: bool = True) -> np.ndarray:
    """Skin-tone blobs inside the mask (hands, legs). With `touch_frame`,
    only blobs that reach the photo's border count: a hand enters from
    the edge, tan leather does not."""
    ycc = np.asarray(Image.fromarray(original).convert("YCbCr"), dtype=np.int16)
    cb, cr = ycc[..., 1], ycc[..., 2]
    skin = keep & (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) & (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1])
    skin = ndimage.binary_opening(skin, iterations=2)
    if touch_frame:
        frame = np.zeros_like(keep)
        frame[:3], frame[-3:], frame[:, :3], frame[:, -3:] = True, True, True, True
        frame = ndimage.binary_dilation(frame, iterations=4)
        skin = _touching(skin, frame)
    labels, count = ndimage.label(skin)
    if count == 0:
        return skin
    sizes = ndimage.sum(skin, labels, range(1, count + 1))
    return np.isin(labels, 1 + np.nonzero(sizes >= SKIN_MIN_AREA * keep.sum())[0])


def tag_pixels(original: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Hang/price tags lying on a garment: compact, low-texture blobs much
    lighter than the garment's dominant colour, near the silhouette edge
    or the hem."""
    lab = _lab(original)
    body = lab[keep]
    if body.shape[0] < 100:
        return np.zeros_like(keep)
    dominant = np.median(body, axis=0)
    distance = np.linalg.norm(lab - dominant, axis=-1)
    lighter = lab[..., 0] > dominant[0] + 20
    candidate = keep & (distance > TAG_DELTA_E) & lighter
    candidate = ndimage.binary_opening(candidate, iterations=2)
    labels, count = ndimage.label(candidate)
    tags = np.zeros_like(keep)
    total = keep.sum()
    rows = np.nonzero(keep.any(axis=1))[0]
    lower = rows[0] + 0.55 * (rows[-1] - rows[0]) if rows.size else 0
    edge = ndimage.binary_dilation(~keep, iterations=int(0.04 * min(keep.shape))) & keep
    texture = ndimage.generic_gradient_magnitude(lab[..., 0], ndimage.sobel)
    for index in range(1, count + 1):
        blob = labels == index
        area = blob.sum()
        if not (TAG_MIN_AREA * total <= area <= TAG_MAX_AREA * total):
            continue
        ys, xs = np.nonzero(blob)
        extent = area / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1))
        if extent < TAG_EXTENT:
            continue
        if not ((blob & edge).any() or ys.mean() > lower):
            continue
        # Garment prints/logos are busy; tags are flat card.
        if np.median(texture[blob]) > 25:
            continue
        tags |= ndimage.binary_dilation(blob, iterations=3)
    return tags & keep


def _inpaint(rgba: Image.Image, region: np.ndarray) -> Image.Image:
    """Fill `region` from its surroundings (biharmonic), on a crop around
    it so it stays fast."""
    from skimage.restoration import inpaint_biharmonic

    ys, xs = np.nonzero(region)
    pad = 12
    y0, y1 = max(0, ys.min() - pad), min(region.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(region.shape[1], xs.max() + pad + 1)
    arr = np.asarray(rgba).copy()
    crop = arr[y0:y1, x0:x1, :3].astype(np.float64) / 255.0
    filled = inpaint_biharmonic(crop, region[y0:y1, x0:x1], channel_axis=-1)
    arr[y0:y1, x0:x1, :3] = np.clip(filled * 255, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr, "RGBA")
    return out


def _largest_parts(keep: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(keep)
    if count <= 1:
        return keep
    sizes = ndimage.sum(keep, labels, range(1, count + 1))
    return np.isin(labels, 1 + np.nonzero(sizes >= KEEP_RATIO * sizes.max())[0])


def _perimeter(mask: np.ndarray) -> int:
    return int((mask & ~ndimage.binary_erosion(mask)).sum())


def score_mask(keep: np.ndarray, rgb: np.ndarray | None, kind: str = "garment") -> dict:
    """How usable a cleaned mask is, from the whole photo frame.

    ragged:  mask perimeter over its convex hull's perimeter; torn or
             floor-chewed edges push it up.
    skin:    share of the piece that is skin (hands, legs, a model).
    holes:   share of the filled silhouette that is see-through.
    cropped: largest share of one photo side the piece runs off.
    area:    share of the photo the piece covers.
    """
    from skimage.morphology import convex_hull_image

    area = float(keep.mean())
    if not keep.any():
        return {"ragged": 0.0, "skin": 0.0, "holes": 0.0, "cropped": 0.0, "area": 0.0}
    hull = convex_hull_image(keep)
    filled = ndimage.binary_fill_holes(keep)
    edges = [keep[0], keep[-1], keep[:, 0], keep[:, -1]]
    skin = 0.0
    if rgb is not None:
        # Beige and tan garments sit inside the skin colour range, so only
        # skin that stands apart from the piece's own colour counts.
        lab = _lab(rgb)
        own = np.median(lab[keep], axis=0)
        apart = np.linalg.norm(lab - own, axis=-1) > SKIN_APART_DELTA_E
        found = skin_pixels(rgb, keep, touch_frame=kind == "shoes") & apart
        skin = float(found.sum() / keep.sum())
    worn = 0.0
    if rgb is not None and kind == "bottoms":
        worn = _worn_score(keep, rgb)
    if rgb is not None and kind == "shoes":
        # A pair of shoes is wider than tall. A tall shoe "cutout" with
        # skin anywhere in it is a person wearing them.
        rows = np.nonzero(keep.any(axis=1))[0]
        cols = np.nonzero(keep.any(axis=0))[0]
        tall = (rows[-1] - rows[0]) > SHOES_TALL * (cols[-1] - cols[0])
        lab = _lab(rgb)
        own = np.median(lab[keep], axis=0)
        apart = np.linalg.norm(lab - own, axis=-1) > SKIN_APART_DELTA_E
        loose_skin = (skin_pixels(rgb, keep, touch_frame=False) & apart).sum() / keep.sum()
        if tall and loose_skin > 0.01:
            worn = 2 * WORN_DELTA_E
    hanger = hanger_score(keep, rgb) if kind == "garment" else 0.0
    on_box = box_score(keep) if kind == "shoes" else 0.0
    cropped = round(max(float(e.mean()) for e in edges), 3)
    folded = folded_score(keep) if kind == "bottoms" else 0.0
    return {
        "hanger": hanger,
        "box": on_box,
        "worn": round(worn, 1),
        "ragged": round(_perimeter(keep) / max(_perimeter(hull), 1), 3),
        "skin": round(skin, 4),
        "holes": round(float((filled & ~keep).sum() / filled.sum()), 4),
        "cropped": cropped,
        "folded": folded,
        "area": round(area, 4),
    }


SKIN_APART_DELTA_E = 15.0
def _row_extents(keep: np.ndarray):
    rows = np.nonzero(keep.any(axis=1))[0]
    left = np.argmax(keep, axis=1)
    right = keep.shape[1] - 1 - np.argmax(keep[:, ::-1], axis=1)
    return rows, left, right


def hanger_score(keep: np.ndarray, rgb: np.ndarray | None) -> float:
    """1.0 when the top of a garment cutout is a hanger: a narrow hook
    sticking up above the shoulders, or a wide, thin, wood-coloured bar
    at the very top that differs from the garment."""
    rows, left, right = _row_extents(keep)
    if rows.size < 20:
        return 0.0
    y0, y1 = rows[0], rows[-1]
    height = y1 - y0 + 1
    widths = keep.sum(axis=1)
    max_width = widths[rows].max()
    # Hook: the first few percent of the piece is a thin stalk.
    top = widths[y0:y0 + max(3, int(HANGER_HOOK_ROWS * height))]
    if top.size and np.all(top < HANGER_HOOK_WIDTH * max_width):
        return 1.0
    if rgb is None:
        return 0.0
    lab = _lab(rgb)
    own = np.median(lab[keep], axis=0)
    wood = (
        keep
        & (lab[..., 0] > 40) & (lab[..., 1] > 2) & (lab[..., 1] < 30)
        & (lab[..., 2] > 18)
        & (np.linalg.norm(lab - own, axis=-1) > HANGER_DELTA_E)
    )
    band = np.zeros_like(keep)
    band[y0:y0 + int(0.3 * height)] = True
    wood = ndimage.binary_opening(wood & band, iterations=2)
    labels, count = ndimage.label(wood)
    for index in range(1, count + 1):
        blob = labels == index
        ys, xs = np.nonzero(blob)
        w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
        if (
            blob.sum() >= HANGER_MIN_AREA * keep.sum()
            and w >= HANGER_BAR_WIDTH * max_width
            and w >= 2.0 * h
            and ys.min() <= y0 + 0.08 * height
        ):
            return 1.0
    return 0.0


def box_score(keep: np.ndarray) -> float:
    """For shoes: share of the cutout's height that is a box or paper
    sheet under them: solid rows at the bottom whose left and right
    edges are straight lines. Soles curve; boxes don't."""
    rows, left, right = _row_extents(keep)
    if rows.size < 20:
        return 0.0
    y0, y1 = rows[0], rows[-1]
    height = y1 - y0 + 1
    widths = keep.sum(axis=1)
    max_width = widths[rows].max()
    span = right - left + 1
    solid = (widths >= BOX_SOLID_FILL * span) & (span >= BOX_SOLID_WIDTH * max_width)
    run = 0
    for y in range(y1, y0 - 1, -1):
        if not solid[y]:
            # allow a ragged last few rows (soft mask edge)
            if run == 0 and y1 - y < 0.02 * height:
                continue
            break
        run += 1
    if run < BOX_MIN_RUN * height:
        return 0.0
    ys = np.arange(y1 - run + 1, y1 + 1)
    ys = ys[solid[ys]]
    straight = True
    for edge in (left[ys], right[ys]):
        coef = np.polyfit(ys, edge, 1)
        resid = np.abs(edge - np.polyval(coef, ys))
        if np.percentile(resid, 90) > BOX_EDGE_RESID * max_width:
            straight = False
    return round(run / height, 3) if straight else 0.0


def _worn_score(keep: np.ndarray, rgb: np.ndarray) -> float:
    """For bottoms: how differently coloured the top band of the piece is
    from its middle. A model photo keeps the shirt above the trousers; a
    flat lay's waistband matches the legs. (Shoes below the hem are too
    common in flat lays, from dark hems and shadows, to use.)"""
    rows = np.nonzero(keep.any(axis=1))[0]
    y0, y1 = rows[0], rows[-1] + 1
    span = y1 - y0
    lab = _lab(rgb)

    def band(a: float, b: float):
        region = np.zeros_like(keep)
        region[y0 + int(a * span): y0 + int(b * span)] = True
        values = lab[keep & region]
        return np.median(values, axis=0) if len(values) else None

    top, middle = band(0.0, 0.15), band(0.35, 0.75)
    if top is None or middle is None:
        return 0.0
    return float(np.linalg.norm(top - middle))


WORN_DELTA_E = 30.0
HANGER_HOOK_ROWS = 0.04
HANGER_HOOK_WIDTH = 0.08
HANGER_DELTA_E = 20.0
HANGER_MIN_AREA = 0.01
HANGER_BAR_WIDTH = 0.3
BOX_SOLID_FILL = 0.97
BOX_SOLID_WIDTH = 0.45
BOX_MIN_RUN = 0.06
BOX_EDGE_RESID = 0.015
SHOES_TALL = 1.6
# hanger/box are scored and saved but not acted on until tuned on lab
# photos: an untuned limit would queue AI cleaning for half the closet.
# Folded pants: scored for bottoms and acted on in the picker (exclude
# clear folds, deprioritize milder ones). AI cleanup cannot unfold pants,
# so piece_problems strips "folded" before queueing.
QUALITY_LIMITS = {"hanger": float("inf"), "box": float("inf"), "worn": WORN_DELTA_E, "ragged": 1.85, "skin": 0.02, "holes": 0.08, "cropped": 0.5, "folded": 0.75}
QUALITY_MIN_AREA = 0.04
FOLDED_EXCLUDE = 0.75
FOLDED_SOFT = 0.45


def folded_score(keep: np.ndarray) -> float:
    """0..1, higher = pants look folded / too short-and-wide.

    Full-length trouser photos are taller than they are wide (roughly
    1.6+). A folded stack is a short, wide rectangle that usually sits
    fully inside the frame. A short aspect that runs off the photo is
    often a crop, not a fold, so it is scored more gently.
    """
    if keep is None or not np.any(keep):
        return 0.0
    rows = np.nonzero(keep.any(axis=1))[0]
    cols = np.nonzero(keep.any(axis=0))[0]
    if rows.size < 20 or cols.size < 20:
        return 0.0
    height = int(rows[-1] - rows[0] + 1)
    width = int(cols[-1] - cols[0] + 1)
    aspect = height / max(width, 1)
    edges = [keep[0], keep[-1], keep[:, 0], keep[:, -1]]
    cropped = max(float(e.mean()) for e in edges)
    band = keep[rows[0]:rows[-1] + 1]
    widths = band.sum(axis=1)
    max_w = max(int(widths.max()), 1)
    mid = widths[int(0.35 * height):int(0.65 * height)]
    mid_frac = float(mid.mean() / max_w) if mid.size else 0.0
    if aspect >= 1.55:
        score = 0.0
    elif aspect >= 1.40:
        score = 0.2
    elif aspect >= 1.25:
        score = 0.5
    elif aspect >= 1.15:
        score = 0.7
    else:
        score = 1.0
    if aspect < 1.4 and mid_frac >= 0.9:
        score = min(1.0, score + 0.15)
    if cropped >= 0.3 and aspect >= 1.15:
        score = max(0.0, score - 0.4)
    return round(float(score), 3)


def sheer_score(keep: np.ndarray, rgb: np.ndarray | None) -> float:
    """0..1, higher = very light, low-texture fabric (sheer cream/white)."""
    if rgb is None or keep is None or not np.any(keep):
        return 0.0
    pix = rgb[keep].astype(float)
    if len(pix) < 50:
        return 0.0
    light = float(pix.mean() / 255.0)
    luma = pix.dot([0.299, 0.587, 0.114])
    texture = float(luma.std())
    if light < 0.55:
        return 0.0
    if light >= 0.62 and texture <= 14:
        return 1.0
    if light >= 0.62 and texture <= 18:
        return 0.7
    if light >= 0.70 and texture <= 22:
        return 0.6
    return 0.0


def chromatic_dominant(rgb: np.ndarray, keep: np.ndarray) -> list[int] | None:
    """A representative RGB: the most chromatic sizable cluster, else the median."""
    if rgb is None or keep is None or not np.any(keep):
        return None
    pix = rgb[keep]
    if len(pix) < 20:
        return None
    bins = (pix // 32).astype(int)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    total = int(counts.sum())
    best = None
    best_sat = -1
    for key, count in zip(keys, counts):
        if count / total < 0.08:
            continue
        center = (key * 32 + 16).astype(int)
        sat = int(center.max() - center.min())
        if sat > best_sat:
            best_sat, best = sat, center
    if best is not None and best_sat >= 18:
        return [int(v) for v in best]
    med = np.median(pix, axis=0)
    return [int(round(v)) for v in med]


def sleeveless_score(keep: np.ndarray) -> float:
    """0..1, higher = a vest / sleeveless silhouette (armhole notches).

    A sweater vest has a solid torso and a gap on both sides in the
    upper third (the armholes) against its convex hull. An open shirt
    also leaves a large *center* gap, so that is not scored as sleeveless.
    """
    if keep is None or not np.any(keep):
        return 0.0
    from skimage.morphology import convex_hull_image

    rows = np.nonzero(keep.any(axis=1))[0]
    cols = np.nonzero(keep.any(axis=0))[0]
    if rows.size < 20 or cols.size < 20:
        return 0.0
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
    height, width = y1 - y0 + 1, x1 - x0 + 1
    roi = keep[y0:y1 + 1, x0:x1 + 1]
    hull = convex_hull_image(roi)
    gap = hull & ~roi
    band = slice(int(0.12 * height), int(0.48 * height))
    left = gap[band, : max(1, int(0.35 * width))]
    right = gap[band, int(0.65 * width):]
    mid = gap[band, int(0.25 * width):int(0.75 * width)]
    if left.size == 0 or right.size == 0:
        return 0.0
    left_m, right_m, mid_m = float(left.mean()), float(right.mean()), float(mid.mean())
    # True vests have an almost solid torso (mid ~ 0). A V-neck
    # jumper can show a moderate center gap in this band and is
    # not sleeveless.
    if mid_m >= 0.045:
        return 0.0
    both = (left_m * right_m) ** 0.5
    if left_m < 0.035 or right_m < 0.035:
        return 0.0
    if both >= 0.05:
        return 1.0 if both >= 0.07 else 0.7
    return 0.0


def item_cutout_look(item: dict, slot: str) -> dict | None:
    """folded / sheer / dominant color / sleeveless from a cached cutout, or None."""
    url = item.get("image_url") or ""
    if not url:
        return None
    kind = "bottoms" if slot == "bottom" else ("shoes" if slot == "shoes" else "garment")
    path = cache_path(url, kind=kind)
    if not path.exists():
        return None
    try:
        from PIL import Image
        arr = np.array(Image.open(path).convert("RGBA"))
    except (OSError, ValueError):
        return None
    keep = arr[:, :, 3] > 40
    if not keep.any():
        return None
    rgb = arr[:, :, :3]
    return {
        "folded": folded_score(keep) if slot == "bottom" else 0.0,
        "sheer": sheer_score(keep, rgb) if slot == "bottom" else 0.0,
        "sleeveless": sleeveless_score(keep) if slot in {"top", "layer", ""} else 0.0,
        "dominant": chromatic_dominant(rgb, keep),
    }


def quality_problems(score: dict | None, kind: str = "garment") -> list[str]:
    """Names of the checks a cutout fails; empty means it is fine."""
    if not score:
        return []
    limits = dict(QUALITY_LIMITS)
    if kind != "bottoms":
        # Folded only applies to pants; other kinds should not fail it.
        limits = {k: v for k, v in limits.items() if k != "folded"}
    bad = [k for k, limit in limits.items() if score.get(k, 0) > limit]
    if score.get("area", 1) < QUALITY_MIN_AREA:
        bad.append("empty")
    if kind != "shoes" and "skin" in bad:
        # Red, tan and brown fabric reads as skin too often to act on by
        # itself; a model is caught by "worn", "cropped" or "ragged".
        bad.remove("skin")
    return bad


def apply_cleanup(
    image: Image.Image, kind: str = "garment", original: Image.Image | None = None
) -> Image.Image:
    """Clean a raw rembg cutout; see cleanup_with_score."""
    return cleanup_with_score(image, kind, original)[0]


def cleanup_with_score(
    image: Image.Image, kind: str = "garment", original: Image.Image | None = None
) -> tuple[Image.Image, dict]:
    """Clean a raw rembg cutout and score the result. With the original
    photo (same size), also drop leftover floor, hands on shoes and tags
    lying on the garment."""
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    gray = np.asarray(rgba.convert("L"), dtype=float) / 255.0
    rgb = None
    if original is not None and original.size == rgba.size:
        rgb = np.asarray(original.convert("RGB"))
        gray = np.asarray(original.convert("L"), dtype=float) / 255.0
    keep = clean_mask(alpha, kind, gray, rgb)
    if rgb is not None and keep.any():
        before = keep.copy()
        if kind == "bottoms":
            keep = keep & ~floor_pixels(rgb, keep)
        if kind == "shoes":
            keep = keep & ~skin_pixels(rgb, keep)
        if kind in ("garment", "bottoms"):
            tags = tag_pixels(rgb, keep)
            if tags.any():
                # Tag parts over the garment get painted over with the
                # garment around them; parts hanging off it are dropped.
                # "Over" means inside the garment's convex outline, so a
                # tag lying on the hem at the photo edge is painted over
                # instead of leaving a white notch.
                from skimage.morphology import convex_hull_image

                inside = tags & convex_hull_image(keep & ~tags)
                if inside.any():
                    rgba = _inpaint(rgba, inside)
                keep = keep & ~(tags & ~inside)
        keep = _largest_parts(keep)
        if keep.sum() < 0.5 * before.sum():  # cleanup went wrong
            keep = before
    if keep.any():
        alpha = np.where(keep, alpha, 0).astype(np.uint8)
        rgba.putalpha(Image.fromarray(alpha))
    return trim_to_alpha(rgba), score_mask(keep, rgb, kind)


def trim_to_alpha(image: Image.Image, floor: int = ALPHA_FLOOR) -> Image.Image:
    """Crop an RGBA image to the bounding box of its visible pixels."""
    alpha = image.getchannel("A").point(lambda a: 255 if a > floor else 0)
    box = alpha.getbbox()
    return image.crop(box) if box else image


def _session():
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            from rembg import new_session

            _SESSION = new_session(MODEL_NAME)
        return _SESSION


def _download(url: str) -> Image.Image:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as resp:
        data = resp.read()
    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert("RGB")


def remove_background(image: Image.Image, kind: str = "garment") -> Image.Image:
    """RGBA cutout of the main subject, cleaned of tags, boxes and
    specks, trimmed tight."""
    return remove_background_scored(image, kind)[0]


def remove_background_scored(
    image: Image.Image, kind: str = "garment"
) -> tuple[Image.Image, dict]:
    from rembg import remove

    cut = remove(image, session=_session(), post_process_mask=True)
    return cleanup_with_score(cut, kind, image)


def score_path(path: Path) -> Path:
    return path.with_suffix(".json")


def cached_score(url: str, cache_dir: Path = CACHE_DIR, kind: str = "garment") -> dict | None:
    """The quality score saved beside a cached cutout, if any."""
    try:
        return json.loads(score_path(cache_path(url, cache_dir, kind)).read_text())
    except (OSError, ValueError):
        return None


def get_cutout(
    url: str, cache_dir: Path = CACHE_DIR, kind: str = "garment"
) -> tuple[Image.Image, bool]:
    """(image, is_cutout). Cached cutouts load from disk. When removal
    fails the original photo comes back opaque with is_cutout False, and
    nothing is cached so a later run can retry."""
    path = cache_path(url, cache_dir, kind)
    if path.exists():
        try:
            with Image.open(path) as cached:
                return cached.convert("RGBA"), True
        except OSError:
            path.unlink(missing_ok=True)
    try:
        original = _download(url)
    except Exception as exc:
        print(f"[cutout] download failed {url}: {type(exc).__name__}: {exc}")
        raise
    original.thumbnail((MAX_SIDE, MAX_SIDE))
    try:
        cut, score = remove_background_scored(original, kind)
        # A mask that kept almost nothing is a failed removal.
        if cut.width * cut.height < 0.04 * original.width * original.height:
            raise ValueError("mask kept too little of the photo")
    except Exception as exc:
        print(f"[cutout] removal failed {url}: {type(exc).__name__}: {exc}", flush=True)
        return original.convert("RGBA"), False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    cut.save(tmp, format="PNG", optimize=True)
    tmp.replace(path)
    score_path(path).write_text(json.dumps(score))
    return cut, True


def get_cutouts(
    urls: list[str] | dict[str, str],
    cache_dir: Path = CACHE_DIR,
    workers: int = WORKERS,
) -> dict[str, tuple[Image.Image, bool] | None]:
    """Cutouts for many URLs at once; pass {url: kind} to clean shoes
    differently. A URL whose photo cannot be downloaded maps to None."""
    kinds = urls if isinstance(urls, dict) else {u: "garment" for u in urls}
    unique = [u for u in dict.fromkeys(kinds) if u]

    def one(url: str):
        try:
            return get_cutout(url, cache_dir, kinds[url])
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(unique, pool.map(one, unique)))
