"""Size fit against the wearer's profile.

Defaults match Ryan (6'3", 185 lb): tops L/XL, pants 34/34. A shoe size
is optional; when it is unset, shoes are never dropped for size.
Unknown sizes are kept with a small penalty, not rejected.
"""

from __future__ import annotations

import re

from profile import load_size_profile

# Hard rejects (clear misses). Soft misses get a penalty but stay in play.
TOP_DROP = {"XS", "S", "XXS", "XXXS"}
TOP_PENALTY = {"M", "XXL", "2XL", "3XL", "XXXL"}
TOP_OK = {"L", "XL"}
KIDS_RE = re.compile(r"\b(\d+\s*years?|youth|boys?'?|girls?'?|kids?)\b", re.I)

# Waist: profile 34, accept 33-35. Clear miss is <=31 or >=38.
WAIST_HARD_LOW = 31
WAIST_HARD_HIGH = 38
# Length: accept 32 or longer (34+), or unknown. Drop only very short.
LENGTH_HARD_HIGH_SHORT = 30  # 30 or shorter is a clear miss

UNKNOWN_PENALTY = 1
SOFT_PENALTY = 2
MATCH_SCORE = 0  # lower is better; used as a penalty


def parse_top_size(size: str) -> str | None:
    if not size:
        return None
    raw = size.strip().upper().replace(" ", "")
    raw = raw.replace("SIZE", "")
    aliases = {"MEDIUM": "M", "LARGE": "L", "SMALL": "S", "X-LARGE": "XL",
               "XLARGE": "XL", "XXLARGE": "XXL", "2X": "XXL", "3X": "3XL"}
    raw = aliases.get(raw, raw)
    if raw in TOP_OK | TOP_DROP | TOP_PENALTY | {"OTHER", "ONESIZE", "OS"}:
        return raw if raw in TOP_OK | TOP_DROP | TOP_PENALTY else None
    # "L/XL" style
    if raw in {"L/XL", "XL/L"}:
        return "L"
    return raw if raw in {"XS", "S", "M", "L", "XL", "XXL", "3XL"} else None


def parse_waist_length(size: str) -> tuple[int | None, int | None]:
    """Return (waist, inseam) in inches, either may be None."""
    if not size:
        return None, None
    text = size.strip().lower().replace("”", '"').replace("″", '"')
    # 34x32, 34/32, 34 x 32, W34 L32, 34W 32L
    m = re.search(
        r"(?:w\s*)?(\d{2})\s*[x/\- ]\s*(?:l\s*)?(\d{2})",
        text,
        re.I,
    )
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        # 34x32 is waist x length; 34/34 too. If one is 28-44 and the
        # other is 26-38, prefer the conventional waist-first order.
        return a, b
    m = re.search(r"w\s*(\d{2})", text, re.I)
    waist = int(m.group(1)) if m else None
    m = re.search(r"l\s*(\d{2})", text, re.I)
    length = int(m.group(1)) if m else None
    if waist is None:
        m = re.search(r"(\d{2})\s*\"", text)
        if m:
            waist = int(m.group(1))
        else:
            m = re.search(r"\b(\d{2})\b", text)
            if m:
                n = int(m.group(1))
                if 26 <= n <= 44:
                    waist = n
    return waist, length


def parse_shoe_size(size: str) -> float | None:
    if not size:
        return None
    m = re.search(r"(?:us\s*)?(\d{1,2}(?:\.\d)?)", size.strip(), re.I)
    if not m:
        return None
    value = float(m.group(1))
    if 4 <= value <= 18:
        return value
    return None


def load_profile() -> dict:
    """Wearer sizes, with Ryan's known defaults when unset."""
    data = load_size_profile()
    return {
        "top_sizes": list(data.get("top_sizes") or ["L", "XL"]),
        "pant_waist": int(data.get("pant_waist") or 34),
        "pant_length": int(data.get("pant_length") or 34),
        "shoe_size": data.get("shoe_size"),  # float or None
    }


def top_fit(size: str, profile: dict | None = None) -> str:
    """'ok', 'soft', 'unknown', or 'drop'."""
    profile = profile or load_profile()
    if size and KIDS_RE.search(size):
        return "drop"
    key = parse_top_size(size or "")
    ok = {s.upper() for s in profile["top_sizes"]}
    if not key:
        return "unknown" if not (size or "").strip() or (size or "").strip().lower() in {
            "other", "one size", "onesize", "?",
        } else "unknown"
    if key in ok:
        return "ok"
    if key in TOP_DROP:
        return "drop"
    if key in TOP_PENALTY:
        return "soft"
    return "unknown"


def pants_fit(size: str, profile: dict | None = None) -> str:
    profile = profile or load_profile()
    waist, length = parse_waist_length(size or "")
    if waist is None and not (size or "").strip():
        return "unknown"
    if waist is None:
        # Letter sizes on pants, or unparseable.
        key = parse_top_size(size or "")
        if key in TOP_DROP:
            return "drop"
        if key in {"M"}:
            return "soft"
        if key in {"L", "XL"}:
            return "soft"  # letter size is not a waist; keep with penalty
        return "unknown"
    target = profile["pant_waist"]
    # Accept 33-35 around a 34" profile (task). Scale if the profile moves.
    accept_lo, accept_hi = target - 1, target + 1
    if waist <= WAIST_HARD_LOW or waist >= WAIST_HARD_HIGH:
        return "drop"
    waist_status = "ok" if accept_lo <= waist <= accept_hi else "soft"
    if length is None:
        return waist_status
    if length <= LENGTH_HARD_HIGH_SHORT:
        return "drop"
    # 32-34+ is accepted; shorter than 32 but above 30 is soft.
    if length < 32:
        return "soft" if waist_status == "ok" else waist_status
    return waist_status


def shoe_fit(size: str, profile: dict | None = None) -> str:
    profile = profile or load_profile()
    wanted = profile.get("shoe_size")
    if wanted is None:
        return "ok"  # no shoe filter until the wearer sets a size
    got = parse_shoe_size(size or "")
    if got is None:
        return "unknown"
    wanted = float(wanted)
    if abs(got - wanted) <= 0.5:
        return "ok"
    if abs(got - wanted) <= 1.0:
        return "soft"
    return "drop"


def slot_fit(item: dict, slot: str, profile: dict | None = None) -> str:
    profile = profile or load_profile()
    size = item.get("size") or ""
    expected = "top" if slot == "layer" else slot
    if expected in {"top", "layer"}:
        return top_fit(size, profile)
    if expected == "bottom":
        return pants_fit(size, profile)
    if expected == "shoes":
        return shoe_fit(size, profile)
    return "unknown"


def size_penalty(item: dict, slot: str, profile: dict | None = None) -> int | None:
    """Penalty points, or None when the piece is a clear size miss."""
    fit = slot_fit(item, slot, profile)
    if fit == "drop":
        return None
    if fit == "ok":
        return MATCH_SCORE
    if fit == "soft":
        return SOFT_PENALTY
    return UNKNOWN_PENALTY


def outfit_size_penalty(pieces: dict, profile: dict | None = None) -> int | None:
    """Sum of penalties, or None if any piece is a hard miss."""
    profile = profile or load_profile()
    total = 0
    for slot, item in pieces.items():
        penalty = size_penalty(item, slot, profile)
        if penalty is None:
            return None
        total += penalty
    return total
