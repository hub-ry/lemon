"""Build a taste profile from the user's saved items."""

import re
from collections import Counter

from profile import load_saved_items

# Generic words, sizes, brands, and generic marketplace fillers that carry
# no taste signal.
STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "it", "its", "mens", "men's", "womens", "women's", "unisex",
    "vintage", "size", "new", "used", "brand", "rare", "item", "levis",
    "levi's", "s", "m", "l", "xl", "xxl", "depop", "free", "shipping",
}

WORD_RE = re.compile(r"[a-z0-9'_-]+")


def generate_taste_profile(limit: int = 5) -> list[str]:
    """Return the top `limit` words across saved item titles, minus stop words."""
    counter = Counter()
    for item in load_saved_items():
        for word in WORD_RE.findall(item["title"].lower()):
            if word in STOP_WORDS or word.isdigit() or len(word) < 2:
                continue
            counter[word] += 1
    return [word for word, _ in counter.most_common(limit)]
