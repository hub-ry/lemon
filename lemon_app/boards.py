"""Pinterest board selection and cached visual preferences."""
import json
import os

import numpy as np

from discovery_lab import pinterest_capture as capture
from lemon_app.catalog import _board_inspiration
from lemon_app.discovery_ops import multi_interest_scores


class DiscoverBoards:
    def __init__(self, catalog, store):
        self.catalog = catalog
        self.store = store
        self.loaded = {}
        self.legacy = '' if catalog.demo else os.getenv('LEMON_PINTEREST_BOARD', '').strip()
        if self.legacy:
            self.legacy = capture.normalize_board_url(self.legacy)
            store.add_board(self.legacy)
        for url in store.board_choices():
            try:
                self._load(url)
            except (OSError, ValueError, KeyError, RuntimeError, ImportError):
                continue
        self._refresh()

    def _load(self, url):
        from discovery_lab.lens import load_or_encode_inspo

        pins, folder = _board_inspiration(url)
        mode = self.catalog.embedding_mode
        vectors = load_or_encode_inspo(pins, strip_bg=mode == 'nobg', cache_path=folder / f'inspo_{mode}.npz')
        scores = multi_interest_scores(self.catalog.vectors, np.vstack(list(vectors.values())))
        compatible = np.array([it['embedding_mode'] == mode for it in self.catalog.items], dtype=bool)
        # Equalize board influence regardless of pin count or visual diversity.
        if compatible.any():
            values = scores[compatible]
            scores = np.clip((scores - values.mean()) / max(float(values.std()), 0.01), -3, 3)
        name = json.loads((folder / 'manifest.json').read_text()).get('board_name')
        self.loaded[url] = (name, pins, vectors, np.where(compatible, scores, 0.0))

    def _refresh(self):
        self.choices = self.store.board_choices()
        selected = [data[3] for url, data in self.loaded.items() if self.choices.get(url)]
        self.bias = np.mean(selected, axis=0) * 0.65 if selected else np.zeros(len(self.catalog.items))
        self.photos = {p['id']: p for _, pins, _, _ in self.loaded.values() for p in pins}
        self.vectors = {key: v for _, _, vecs, _ in self.loaded.values() for key, v in vecs.items()}

    def add(self, raw):
        url = capture.normalize_board_url(raw if isinstance(raw, str) else '')
        if url not in self.loaded:
            manifest = capture.DEFAULT_BOARDS_DIR / capture.board_slug(url) / 'manifest.json'
            if not manifest.exists() and not self.catalog.demo:
                args = capture.build_parser().parse_args(['capture', url])
                capture.cmd_capture(args)
            self._load(url)
            self.store.add_board(url)
            self._refresh()

    def select(self, urls):
        if not isinstance(urls, list) or any(not isinstance(u, str) or u not in self.loaded for u in urls):
            raise ValueError('Choose an imported Pinterest board.')
        self.store.select_boards(urls)
        self._refresh()

    def describe(self):
        boards = []
        for url, enabled in self.choices.items():
            name, pins, *_ = self.loaded.get(url, (None, []))
            boards.append({
                'url': url, 'name': name or url.rstrip('/').split('/')[-1].replace('-', ' ').title(),
                'enabled': enabled and bool(pins),
                'pins': [{k: pin[k] for k in ('id', 'label', 'photo')} for pin in pins],
            })
        return {'boards': boards, 'local': [] if self.legacy else self.catalog.inspo}
