"""Local negative examples for whole outfits, separate from garment preferences."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix='peak-feedback')


def combination(keys, owned):
    return hashlib.sha256(json.dumps([sorted(keys), sorted(owned)]).encode()).hexdigest()


def _color(image):
    w, h = image.size
    patch = image.crop((w * .32, h * .32, w * .68, h * .68))
    return np.median(np.asarray(patch.resize((16, 16))), axis=(0, 1))


def _garments(raw):
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        w, h = image.size
        half = min(w / 2, h * .21)
        return [image.crop((w/2-half, h*y, w/2+half, h*z)).resize((224, 224))
                for y, z in ((.14, .50), (.50, .90))]


def _encode(store, identity, crops):
    try:
        from discovery_lab.lens import _encode_pil_batch
        vectors = _encode_pil_batch(crops).astype('<f4')
        store.update_peak_vectors(identity, vectors.tobytes())
    except Exception:
        logging.exception('Peak image encoding failed. Using paired colors.')


def deleted_example(outfit, raw):
    signature = combination([i['listing_key'] for i in outfit['items']],
                            [c['id'] for c in outfit['closet_items']]) if outfit else None
    try:
        crops = _garments(raw) if raw else []
    except (OSError, ValueError, Image.DecompressionBombError):
        crops = []
    colors = np.asarray([_color(c) for c in crops], dtype='<f4').tobytes()
    return signature, colors, crops


def learn_render(store, identity, crops):
    if crops:
        _encoder.submit(_encode, store, identity, crops)


@lru_cache(maxsize=256)
def _photo_color(path):
    try:
        with Image.open(path) as image:
            return _color(image.convert('RGB'))
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=32)
def _owned_vector(path):
    from discovery_lab.lens import encode_image_bytes
    return encode_image_bytes(Path(path).read_bytes(), segment=False)[0]


class PeakPreferences:
    """Compare paired upper and lower garments against the nearest discarded looks."""

    def __init__(self, catalog, examples):
        self.catalog = catalog
        self.blocked = {sig for sig, _, _ in examples if sig}
        self.colors = np.array([np.frombuffer(c, '<f4').reshape(2, 3) for _, c, _ in examples if c])
        self.vectors = np.array([np.frombuffer(v, '<f4').reshape(2, -1) for _, _, v in examples if v])

    def _vector(self, piece):
        if 'listing_key' in piece:
            if piece.get('embedding_mode') == 'raw':
                return self.catalog.vectors[piece['id']]
            return None
        try:
            return _owned_vector(piece['path'])
        except (OSError, ImportError, RuntimeError, StopIteration):
            return None

    def penalty(self, plan, lead):
        catalog = self.catalog
        items = [catalog.by_id[i] for i in plan['listing_ids']]
        signature = combination([i['listing_key'] for i in items], plan['closet_ids'])
        if signature in self.blocked:
            return None
        top = catalog.by_key.get(lead) or catalog.closet_by_id.get(lead.removeprefix('owned:'))
        pieces = items + [catalog.closet_by_id[i] for i in plan['closet_ids']]
        bottom = next((p for p in pieces if p.get('category') == 'pants' or p.get('slot') == 'bottom'), None)
        if not top or not bottom:
            return 0
        penalty = 0
        if self.colors.size:
            colors = [_photo_color(p['path']) for p in (top, bottom)]
            if all(c is not None for c in colors):
                distance = np.linalg.norm(self.colors - colors, axis=2).max(axis=1).min()
                penalty = .25 * max(0, 1 - distance / 70)
        if self.vectors.size:
            pair = [self._vector(p) for p in (top, bottom)]
            if all(v is not None and v.size == self.vectors.shape[2] for v in pair):
                # Both garments must resemble the same rejected combination.
                similarity = np.einsum('ijk,jk->ij', self.vectors, pair).min(axis=1).max()
                penalty += max(0, float(similarity) - .45)
        return penalty
