"""Thin provider facade wiring critic, mannequin rendering, and Peak Outfit planning."""
from pathlib import Path

from lemon_app.config import MANNEQUIN_CACHE, SNAPSHOT_CACHE
from lemon_app.critic import check_item_liveness, get_or_build_snapshot, sweep_liveness
from lemon_app.mannequin import (
    generate_mannequin,
    generate_multi_item_mannequin,
    mannequin_cache_key,
    suggest_closet_pairings,
)
from lemon_app.outfits import enforce_outfit_slots, generate_peak_outfits


class VisionProviders:
    def __init__(
        self, catalog, store, style_cfg,
        api_key='', bfl_key='', bible='',
        snapshot_cache=SNAPSHOT_CACHE, mannequin_cache=MANNEQUIN_CACHE,
    ):
        self.catalog = catalog
        self.store = store
        self.style_cfg = style_cfg
        self.api_key = api_key
        self.bfl_key = bfl_key
        self.bible = bible
        self.snapshot_cache = Path(snapshot_cache)
        self.mannequin_cache = Path(mannequin_cache)
        self.snapshot_cache.mkdir(parents=True, exist_ok=True)
        self.mannequin_cache.mkdir(parents=True, exist_ok=True)

        self.store.init_peak_gallery(self.mannequin_cache)

    def peak_gallery(self):
        outfits, earlier = self.store.peak_gallery()
        for outfit in outfits:
            # Catalog positions can change when cohorts are reloaded.
            for item in outfit['items']:
                current = self.catalog.by_key.get(item['listing_key'])
                item['id'] = current['id'] if current else None
                item['photo'] = current['photo'] if current else None
            for piece in outfit['closet_items']:
                current = self.catalog.closet_by_id.get(piece['id'])
                piece['photo'] = current['photo'] if current else None
            url = outfit.get('mannequin_url')
            if url and not (self.mannequin_cache / Path(url).name).is_file():
                outfit['mannequin_url'] = None
        saved = {o['mannequin_url'] for o in outfits}
        images = [f'/photo/mannequin/{name}' for name in earlier if (self.mannequin_cache / name).is_file()]
        return {'outfits': outfits, 'earlier_renders': [url for url in images if url not in saved]}

    def suggest_closet_pairings(self, item):
        return suggest_closet_pairings(self.catalog, item)

    def mannequin_cache_key(self, listing_key, closet_ids, backend='gemini', shoe_style='black leather lug-sole derbies'):
        return mannequin_cache_key(listing_key, closet_ids, backend=backend, shoe_style=shoe_style)

    def check_item_liveness(self, item, ttl_hours=6):
        return check_item_liveness(self.catalog, self.store, item, ttl_hours=ttl_hours)

    def sweep_liveness(self, listing_keys, max_items=15):
        return sweep_liveness(self.catalog, self.store, listing_keys, max_items=max_items)

    def get_or_build_snapshot(self, item_id, check_live=True):
        return get_or_build_snapshot(self, item_id, check_live=check_live)

    def generate_mannequin(self, item_id=None, closet_ids=None, shoe_style='black leather lug-sole derbies', backend=''):
        return generate_mannequin(self, item_id=item_id, closet_ids=closet_ids, shoe_style=shoe_style, backend=backend)

    def generate_multi_item_mannequin(
        self, item_ids, closet_ids=None, shoe_style='black leather lug-sole derbies', backend='nb_pro',
    ):
        return generate_multi_item_mannequin(
            self, item_ids, closet_ids=closet_ids, shoe_style=shoe_style, backend=backend,
        )

    def _enforce_outfit_slots(self, listing_ids, closet_ids, cand_by_id):
        return enforce_outfit_slots(self.catalog, listing_ids, closet_ids, cand_by_id)

    def generate_peak_outfits(self, pool_items, max_outfits=3, render=True, backend='nb_pro'):
        return generate_peak_outfits(self, pool_items, max_outfits=max_outfits, render=render, backend=backend)
