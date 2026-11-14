"""AI-generated kts.fitz-style flat lays (test batch for the Fits tab).

The real listing photos go to xAI's multi-image edit endpoint as
references (up to 5), and Grok Imagine renders one pure-white 9:16 flat
lay with the pieces placed like a @kts.fitz post, including layering when
the outfit has a jacket or overshirt. Results are cached on disk, keyed by
the outfit's listing URLs, so a batch is paid for once.
"""

import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from llm import load_dotenv

CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "ai_fits"
EDITS_URL = "https://api.x.ai/v1/images/edits"
DEFAULT_IMAGE_MODEL = "grok-imagine-image-2.0"
MAX_REFERENCES = 5  # xAI multi-image edit limit
TICKS_PER_USD = 10_000_000_000
TIMEOUT = 180

# Slot order is also the reference order sent to the API.
SLOT_ORDER = ("top", "layer", "bottom", "shoes", "accessory")
SLOT_WORDS = {
    "top": "the top",
    "layer": "the outer layer (jacket / overshirt)",
    "bottom": "the pants",
    "shoes": "the shoes",
    "accessory": "the accessory",
}
class AIGenError(RuntimeError):
    pass


def ordered_pieces(pieces: dict[str, dict]) -> list[tuple[str, dict]]:
    """(slot, item) in reference order, capped at the API's 5 images."""
    known = [(slot, pieces[slot]) for slot in SLOT_ORDER if pieces.get(slot)]
    extra = [(slot, item) for slot, item in pieces.items()
             if slot not in SLOT_ORDER and item]
    return (known + extra)[:MAX_REFERENCES]


def outfit_key(pieces: list[tuple[str, dict]]) -> str:
    joined = "|".join(f"{slot}={item.get('url', '')}" for slot, item in pieces)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


def build_prompt(pieces: list[tuple[str, dict]]) -> str:
    refs = "; ".join(
        f"<IMAGE_{i}> is {SLOT_WORDS.get(slot, 'an accessory')}"
        for i, (slot, _) in enumerate(pieces)
    )
    slots = {slot for slot, _ in pieces}
    layering = (
        "Layering: lay the outer layer open in the upper-left slot with the "
        "top visibly underneath it, collar and front of the top showing "
        "through the open jacket, overlapping naturally like a real flat lay. "
        if "layer" in slots and "top" in slots else ""
    )
    return (
        "Create a single overhead flat-lay outfit photo on a pure white "
        "(#FFFFFF) seamless background, in the style of @kts.fitz TikTok fit "
        f"posts. Use exactly these real clothing items: {refs}. Reproduce "
        "each garment faithfully: same color, fabric, wash, graphics, logos, "
        "fades and wear. Do not invent new garments or change their design. "
        "Composition (portrait 9:16): the top laid flat in the upper-left "
        "half with sleeves spread slightly; the pants directly below it, "
        "laid flat vertically and running down the left-center to near the "
        "bottom edge; the shoes as a pair in the lower-right, angled "
        "slightly; small accessories stacked in the right column above the "
        f"shoes. {layering}Realistic relative scale between pieces. Clean "
        "tight cutout look: no shadows, no props, no hangers, no people, no "
        "text, no borders, generous even white space between pieces. Crisp, "
        "evenly lit product photography."
    )


def _image_ref(item: dict) -> dict:
    return {"url": item["image_url"], "type": "image_url"}


def _api_key() -> str:
    load_dotenv()
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        raise AIGenError(
            "XAI_API_KEY is not set. Add it to the repo .env to generate "
            "AI previews."
        )
    return key


def has_api_key() -> bool:
    load_dotenv()
    return bool(os.environ.get("XAI_API_KEY", "").strip())


def cached_result(
    pieces: list[tuple[str, dict]], cache_dir: Path = CACHE_DIR
) -> dict | None:
    """The cached render for these pieces, or None."""
    key = outfit_key(pieces)
    image_path = cache_dir / f"{key}.jpg"
    meta_path = cache_dir / f"{key}.json"
    if not (image_path.exists() and meta_path.exists()):
        return None
    return {**json.loads(meta_path.read_text()), "path": str(image_path),
            "cached": True}


def generate_flatlay(
    pieces: list[tuple[str, dict]], cache_dir: Path = CACHE_DIR
) -> dict:
    """{'path', 'cost_usd', 'cached', 'model'} for one outfit. Cached
    results return without calling the API."""
    cached = cached_result(pieces, cache_dir)
    if cached is not None:
        return cached
    key = outfit_key(pieces)
    image_path = cache_dir / f"{key}.jpg"
    meta_path = cache_dir / f"{key}.json"

    model = os.environ.get("XAI_IMAGE_MODEL", DEFAULT_IMAGE_MODEL)
    body = {
        "model": model,
        "prompt": build_prompt(pieces),
        "images": [_image_ref(item) for _, item in pieces],
        "aspect_ratio": "9:16",
        "resolution": "1k",
        "response_format": "b64_json",
        "n": 1,
    }
    request = urllib.request.Request(
        EDITS_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise AIGenError(f"xAI image edit failed ({exc.code}): {detail}") from exc
    data = (payload.get("data") or [{}])[0]
    if not data.get("b64_json"):
        raise AIGenError("xAI returned no image")
    ticks = (payload.get("usage") or {}).get("cost_in_usd_ticks")
    meta = {
        "model": model,
        "cost_usd": ticks / TICKS_PER_USD if ticks is not None else None,
        "urls": [item.get("url") for _, item in pieces],
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(base64.b64decode(data["b64_json"]))
    meta_path.write_text(json.dumps(meta))
    return {**meta, "path": str(image_path), "cached": False}
