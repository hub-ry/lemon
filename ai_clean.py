"""AI-cleaned replacements for cutouts that fail the quality checks.

When a listing photo can't be cut out cleanly (a model wearing it, the
piece running off the photo, torn edges), the app queues it here. A clean
flat-lay product shot of the same item is generated from the listing photo
by Grok image generation (outside the app), dropped into `sources/`, and
cut out into `<key>.png`. The app then uses the replacement and marks the
piece "AI-cleaned".
"""

import hashlib
import json
import threading
from pathlib import Path

from PIL import Image

AI_DIR = Path(__file__).resolve().parent / ".cache" / "ai_clean"
PROMPT = (
    "same garment, laid flat, front view, plain white background, "
    "studio product shot, no person, no tags, no box"
)
_LOCK = threading.Lock()


def url_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]


def replacement_path(url: str, ai_dir: Path = AI_DIR) -> Path:
    return ai_dir / f"{url_key(url)}.png"


def source_path(url: str, ai_dir: Path = AI_DIR) -> Path:
    return ai_dir / "sources" / f"{url_key(url)}.png"


def get_replacement(url: str, ai_dir: Path = AI_DIR) -> Image.Image | None:
    path = replacement_path(url, ai_dir)
    if not path.exists():
        return None
    try:
        with Image.open(path) as image:
            return image.convert("RGBA")
    except OSError:
        return None


def load_queue(ai_dir: Path = AI_DIR) -> dict:
    try:
        return json.loads((ai_dir / "queue.json").read_text())
    except (OSError, ValueError):
        return {}


def enqueue(url: str, kind: str, problems: list[str], ai_dir: Path = AI_DIR) -> bool:
    """Record a failing piece once. True when it was newly added."""
    with _LOCK:
        queue = load_queue(ai_dir)
        if url in queue or replacement_path(url, ai_dir).exists():
            return False
        queue[url] = {"key": url_key(url), "kind": kind, "problems": problems}
        ai_dir.mkdir(parents=True, exist_ok=True)
        tmp = ai_dir / "queue.json.tmp"
        tmp.write_text(json.dumps(queue, indent=1))
        tmp.replace(ai_dir / "queue.json")
        return True


def process_sources(ai_dir: Path = AI_DIR) -> list[str]:
    """Cut out every generated source that has no replacement yet; returns
    the URLs done. Generated shots are already on white, so this is the
    regular cutout path without floor or box guessing beyond the usual."""
    from cutout import remove_background

    done = []
    for url, entry in load_queue(ai_dir).items():
        src = source_path(url, ai_dir)
        out = replacement_path(url, ai_dir)
        if not src.exists() or out.exists():
            continue
        with Image.open(src) as image:
            image = image.convert("RGB")
        image.thumbnail((900, 900))
        cut = remove_background(image, entry.get("kind", "garment"))
        cut.save(out, format="PNG", optimize=True)
        done.append(url)
    return done


if __name__ == "__main__":
    print(f"cut out {len(process_sources())} AI-cleaned replacements")
