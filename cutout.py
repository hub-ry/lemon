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

from PIL import Image

CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "cutouts"
MODEL_NAME = "u2net"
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


def cache_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]


def cache_path(url: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"{cache_key(url)}.png"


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


def remove_background(image: Image.Image) -> Image.Image:
    """RGBA cutout of the main subject, trimmed tight."""
    from rembg import remove

    cut = remove(image, session=_session(), post_process_mask=True)
    return trim_to_alpha(cut.convert("RGBA"))


def get_cutout(url: str, cache_dir: Path = CACHE_DIR) -> tuple[Image.Image, bool]:
    """(image, is_cutout). Cached cutouts load from disk. When removal
    fails the original photo comes back opaque with is_cutout False, and
    nothing is cached so a later run can retry."""
    path = cache_path(url, cache_dir)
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
        cut = remove_background(original)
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
    urls: list[str], cache_dir: Path = CACHE_DIR, workers: int = WORKERS
) -> dict[str, tuple[Image.Image, bool] | None]:
    """Cutouts for many URLs at once. A URL whose photo cannot even be
    downloaded maps to None."""
    unique = list(dict.fromkeys(u for u in urls if u))

    def one(url: str):
        try:
            return get_cutout(url, cache_dir)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(unique, pool.map(one, unique)))
