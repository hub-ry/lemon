"""Background-removed cutouts of listing photos, cached on disk.

Each image URL maps to one PNG under .cache/cutouts/, keyed by a hash of
the URL, so reruns skip both the download and the model. rembg (u2net on
onnxruntime) does the removal. Any failure falls back to the original
photo, so a card always has something to show.
"""

import hashlib
import io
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
CUTOUT_VERSION = 2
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


def clean_mask(
    alpha: np.ndarray, kind: str = "garment", gray: np.ndarray | None = None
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
            keep[box_top:] = False
            labels, count = ndimage.label(keep)
            if count:
                sizes = ndimage.sum(keep, labels, range(1, count + 1))
                keep = np.isin(labels, 1 + np.nonzero(sizes >= KEEP_RATIO * sizes.max())[0])
    # Grow back what the opening shaved off, but only inside the original
    # alpha, so soft edges survive and dropped blobs stay dropped.
    keep = ndimage.binary_dilation(keep, iterations=radius + 2)
    return keep & (alpha > 0)


def apply_cleanup(image: Image.Image, kind: str = "garment") -> Image.Image:
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    gray = np.asarray(rgba.convert("L"), dtype=float) / 255.0
    keep = clean_mask(alpha, kind, gray)
    if keep.any():
        alpha = np.where(keep, alpha, 0).astype(np.uint8)
        rgba.putalpha(Image.fromarray(alpha))
    return trim_to_alpha(rgba)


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
    from rembg import remove

    cut = remove(image, session=_session(), post_process_mask=True)
    return apply_cleanup(cut, kind)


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
        cut = remove_background(original, kind)
        # A mask that kept almost nothing is a failed removal.
        if cut.width * cut.height < 0.04 * original.width * original.height:
            raise ValueError("mask kept too little of the photo")
    except Exception as exc:
        print(f"[cutout] removal failed {url}: {type(exc).__name__}: {exc}")
        return original.convert("RGBA"), False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    cut.save(tmp, format="PNG", optimize=True)
    tmp.replace(path)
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
