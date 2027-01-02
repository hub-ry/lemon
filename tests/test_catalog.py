"""Embedding-space alignment invariants between archive, cohorts, and ranking."""
import json

import numpy as np

from lemon_app.catalog import CatalogIndex
from lemon_app.ranking import FeedEngine
from lemon_app.storage import ProspectStore


def _make_fake_cache(tmp_path, *, cohort_modes):
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir(parents=True)
    cohorts_dir = cache_dir / 'cohorts'
    cohorts_dir.mkdir()

    img = tmp_path / 'dummy.jpg'
    img.write_bytes(b'\xff\xd8\xff\xd9')

    arch_rows = [
        {'listing_key': f'depop:a{i}', 'title': f'Olive Jacket {i}', 'brand': 'Barbour', 'price': 60.0, 'label': i % 2, 'path': str(img)}
        for i in range(6)
    ]
    np.savez(cache_dir / 'photos.npz', rows=json.dumps(arch_rows))

    # Raw space points along axis 0; nobg space points along axis 1 (orthogonal so mixing is obvious).
    raw_sig = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (6, 1))
    raw_mod = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (6, 1))
    nobg_sig = np.tile(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), (6, 1))
    nobg_mod = np.tile(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), (6, 1))
    np.savez(cache_dir / 'siglip.npz', x=raw_sig)
    np.savez(cache_dir / 'moda.npz', x=raw_mod)
    np.savez(cache_dir / 'siglip_nobg.npz', x=nobg_sig)
    np.savez(cache_dir / 'moda_nobg.npz', x=nobg_mod)

    for cid, strip_bg in cohort_modes:
        cdir = cohorts_dir / cid
        cdir.mkdir()
        c_rows = [
            {
                'listing_key': f'grailed:{cid}_{j}',
                'source': 'grailed',
                'title': f'Waxed Anorak {cid} {j}',
                'brand': 'Barbour',
                'price': 80.0,
                'size': 'XL',
                'category': 'outerwear',
                'path': str(img),
                'url': f'https://example.com/{cid}/{j}',
                'in_size_ok': True,
                'frozen_combo': 1.0,
            }
            for j in range(2)
        ]
        vec = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32) if strip_bg else np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        np.savez(
            cdir / 'cohort.npz',
            rows=json.dumps(c_rows),
            siglip=np.tile(vec, (2, 1)),
            moda=np.tile(vec, (2, 1)),
        )
        manifest = {'cohort_id': cid, 'in_size_ok': 2, 'frozen_at': '2026-12-30T00:00:00Z'}
        if strip_bg is not None:
            manifest['strip_bg'] = strip_bg
        (cdir / 'manifest.json').write_text(json.dumps(manifest))

    return cache_dir, cohorts_dir


def test_archive_uses_nobg_vectors_when_nobg_cohort_loaded(tmp_path):
    cache_dir, cohorts_dir = _make_fake_cache(tmp_path, cohort_modes=[('c_nobg', True)])
    cat = CatalogIndex({}, demo=False, cache_dir=cache_dir, cohorts_dir=cohorts_dir)

    assert cat.embedding_mode == 'nobg'
    arch_item = cat.by_key['depop:a0']
    cohort_item = cat.by_key['grailed:c_nobg_0']
    assert arch_item['embedding_mode'] == 'nobg'
    assert cohort_item['embedding_mode'] == 'nobg'
    # Same direction in nobg space -> cosine similarity must be ~1.0, not 0.0 from raw/nobg mixing.
    sim = float(cat.vectors[arch_item['id']] @ cat.vectors[cohort_item['id']])
    assert sim > 0.99


def test_archive_uses_raw_vectors_when_only_legacy_raw_cohort_exists(tmp_path):
    cache_dir, cohorts_dir = _make_fake_cache(tmp_path, cohort_modes=[('dec29_legacy', None)])
    cat = CatalogIndex({}, demo=False, cache_dir=cache_dir, cohorts_dir=cohorts_dir)

    assert cat.embedding_mode == 'raw'
    arch_item = cat.by_key['depop:a0']
    cohort_item = cat.by_key['grailed:dec29_legacy_0']
    assert arch_item['embedding_mode'] == 'raw'
    assert cohort_item['embedding_mode'] == 'raw'
    sim = float(cat.vectors[arch_item['id']] @ cat.vectors[cohort_item['id']])
    assert sim > 0.99


def test_mixed_raw_and_nobg_cohorts_never_compare_cross_space(tmp_path):
    cache_dir, cohorts_dir = _make_fake_cache(tmp_path, cohort_modes=[('c_raw', False), ('c_nobg', True)])
    cat = CatalogIndex({}, demo=False, cache_dir=cache_dir, cohorts_dir=cohorts_dir)
    store = ProspectStore(db_path=tmp_path / 'test.sqlite')
    feed = FeedEngine(cat, store, {})

    nobg_item = cat.by_key['grailed:c_nobg_0']
    sim_board = feed.get_similar_board(nobg_item['id'], max_price=200.0, price_mode='flat')
    returned_modes = {cat.by_id[it['id']]['embedding_mode'] for it in sim_board['items']}
    assert returned_modes == {'nobg'}


def test_pinterest_board_drives_feed_and_serves_only_manifest_images(tmp_path, monkeypatch):
    import threading
    from urllib.request import urlopen
    from urllib.error import HTTPError

    import pytest
    from PIL import Image

    from discovery_lab import lens, pinterest_capture
    from lemon_app import catalog, server

    cache, cohorts = _make_fake_cache(tmp_path, cohort_modes=[('new', False)])
    monkeypatch.setattr(catalog, 'OUT', cache)
    monkeypatch.setattr(catalog, 'COHORTS_DIR', cohorts)
    boards = tmp_path / 'boards'
    boards.symlink_to(tmp_path / 'captures', target_is_directory=True)
    monkeypatch.setattr(pinterest_capture, 'DEFAULT_BOARDS_DIR', boards)
    monkeypatch.setenv('LEMON_PINTEREST_BOARD', 'https://www.pinterest.com/me/style/')
    folder = tmp_path / 'captures' / 'me--style'
    images = folder / 'images'
    images.mkdir(parents=True)
    photo = images / '1234567890abcdef.webp'
    Image.new('RGB', (8, 8), 'green').save(photo, format='WEBP')
    (images / 'stale.jpg').write_bytes(b'old')
    (folder / 'manifest.json').write_text(json.dumps({
        'board_url': 'https://www.pinterest.com/me/style/',
        'stop_reason': 'end_of_board',
        'pins': [{'title': 'Olive jacket', 'local_path': 'images/' + photo.name},
                 {'title': 'Missing photo'}],
    }))
    monkeypatch.setattr(lens, '_encode_pil_batch', lambda batch: np.tile(
        np.array([1, 0, 0, 0, 1, 0, 0, 0]) / np.sqrt(2), (len(batch), 1)))
    # Only the second listing matches the pin.
    cohort = cohorts / 'new' / 'cohort.npz'
    with np.load(cohort) as data:
        rows, vectors = data['rows'], data['siglip']
    vectors[0] = [0, 1, 0, 0]
    np.savez(cohort, rows=rows, siglip=vectors, moda=vectors)
    httpd, app = server.create_server(port=0, db_path=tmp_path / 'test.db')
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{httpd.server_port}'
    try:
        with urlopen(base + '/api/closet') as res:
            pins = json.load(res)['inspo']
        assert [pin['label'] for pin in pins] == ['Olive jacket']
        with urlopen(base + pins[0]['photo']) as res:
            assert res.read() == photo.read_bytes()
        with pytest.raises(HTTPError) as err:
            urlopen(base + '/photo/inspo/stale.jpg')
        assert err.value.code == 404
        with urlopen(base + '/api/feed?category=outerwear') as res:
            assert json.load(res)['items'][0]['listing_key'] == 'grailed:new_1'
        assert app.catalog.inspo_affinity[-1] > 0.99
    finally:
        httpd.shutdown()
        httpd.server_close()
