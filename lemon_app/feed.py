"""Eligibility, request matching and card data shared by Explore and similar items."""
import re
from dataclasses import dataclass

import numpy as np

from lemon_app.big_brother import Advice, purchase_advice, within_budget
from lemon_app.discovery_ops import effective_max_price, search_patterns
from lemon_app.requests_queue import same_link

PHOTO_QUALITY_CUTOFF = 0.68


@dataclass(frozen=True)
class VisualSeed:
    vec: np.ndarray | None = None
    label: str | None = None
    lens_mode: bool = False
    crop_url: str | None = None
    slot: str | None = None
    views: np.ndarray | None = None
    embedding_mode: str | None = None


@dataclass(frozen=True)
class SessionSignals:
    clicks: np.ndarray | None
    weights: np.ndarray | None
    prospects: dict[tuple[str, str], np.ndarray]
    modes: np.ndarray | None


@dataclass(frozen=True)
class Eligibility:
    hidden: set[str]
    strict_fit: bool
    price_mode: str
    maximum: float | None
    minimum: float | None = None
    archive: bool = False
    saved: bool = False

    def review(self, item) -> Advice | None:
        if item['listing_key'] in self.hidden or self.strict_fit and not item['in_size_ok']:
            return None
        if (item.get('auth') or {}).get('label') in ('AI_GENERATED', 'STOCK_DROPSHIP'):
            return None
        if item.get('is_training_item') and not (self.archive or self.saved):
            return None
        cap = self.maximum
        if cap is None and self.price_mode == 'bands':
            cap = effective_max_price(item['category'])
        if not within_budget(item, cap):
            return None
        if self.minimum is not None and (item['price'] is None or item['price'] < self.minimum):
            return None
        advice = purchase_advice(item)
        if self.strict_fit and advice.misfit and not (self.archive or self.saved):
            return None
        return advice


@dataclass(frozen=True)
class Match:
    fraction: float = 0
    expanded: int = 0
    similar: bool = False
    hits: int = 0

    def boost(self, weight):
        return weight * self.fraction + 0.35 * min(self.expanded, 3)


@dataclass(frozen=True)
class Search:
    category: str
    include: list[str]
    exclude: list[str]
    expanded: list[str]
    patterns: list[re.Pattern]
    requested: bool
    link: str
    constrained: bool

    @classmethod
    def from_nudge(cls, nudge, category, request):
        link = request['text'] if request and request['kind'] == 'link' else ''
        return cls(category, nudge['include'], nudge['exclude'], nudge['expanded'],
                   search_patterns(nudge['include']), bool(request), link,
                   any(nudge[k] for k in ('exclude', 'category', 'min_price', 'max_price')))

    def match(self, item) -> Match | None:
        direct = self.link and same_link(item.get('url'), self.link)
        if self.category and item['category'] != self.category and not direct:
            return None
        if not self.requested and not self.include and not self.exclude:
            return Match()
        hay = f"{item['title']} {item['brand']} {item['category']} {item['size']}".lower()
        if any(term in hay for term in self.exclude):
            return None
        hits = sum(bool(pattern.search(hay)) for pattern in self.patterns)
        similar = not direct if self.link else hits < len(self.patterns)
        if similar and (not self.requested or not (hits or self.category)):
            return None
        if self.requested and not self.link and not self.patterns and not self.constrained:
            return None
        return Match(sum(w in hay for w in self.include) / max(1, len(self.include)),
                     sum(w in hay for w in self.expanded), similar, hits)


def is_gem(item):
    return item.get('photo_quality', 0.78) < PHOTO_QUALITY_CUTOFF and item['taste_score'] > 0


@dataclass(frozen=True)
class FeedFilters:
    eligibility: Eligibility
    search: Search
    seed: VisualSeed
    cohort: str
    board: str
    gems_only: bool
    hide_pants: bool

    def match(self, item, prospect):
        if self.gems_only:
            if not is_gem(item):
                return None
        elif (
            not self.board and not self.search.requested and self.seed.vec is None
            and item.get('photo_quality', 0.78) < PHOTO_QUALITY_CUTOFF
        ):
            return None
        if self.hide_pants and item['category'] == 'pants':
            return None
        if self.board and (not prospect or prospect['board'] != self.board):
            return None
        if self.cohort == 'fresh' and not item.get('is_fresh'):
            return None
        if self.cohort == 'archive' and item.get('is_fresh'):
            return None
        if self.cohort not in ('', 'all', 'fresh', 'archive') and item.get('cohort') != self.cohort:
            return None
        return self.search.match(item)


def listing_card(item, advice, prospect, similarity=None):
    fields = ('id', 'listing_key', 'source', 'title', 'brand', 'size', 'price', 'category', 'url', 'photo')
    card = {key: item[key] for key in fields}
    default = 'Saved' if similarity is not None else 'Dark'
    card.update(deal=item.get('deal'), prospected=prospect is not None,
                board=prospect['board'] if prospect else default, fit_check=advice.fit_check,
                purchase_adjustment=advice.adjustment, quip=advice.quip(item))
    if similarity is not None:
        card['similarity'] = round(similarity, 3)
    else:
        card.update(taste_score=item['taste_score'], embedding_mode=item.get('embedding_mode', 'raw'),
                    photo_quality=float(item.get('photo_quality', 0.78)),
                    expert_verdict=(item.get('expert') or {}).get('verdict'))
    return card
