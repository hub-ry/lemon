import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest


def test_invalid_query_returns_json_without_breaking_server(demo_client):
    for route in ('feed', 'similar/0', 'blind_queue'):
        for price in ('abc', '-1', 'nan', 'inf', '1e999', '10&max_price=20'):
            with pytest.raises(HTTPError) as exc:
                demo_client.get(f'/api/{route}?max_price={price}')
            assert exc.value.code == 400 and json.load(exc.value)['error']
    assert demo_client.get('/api/feed?max_price=bands')['items']


def test_bad_bodies_do_not_write_or_trigger_generation(demo_client):
    for route, raw in [
        ('prospect', b'{'), ('prospect', b''), ('prospect', b'null'),
        ('prospect', b'{"listing_key": []}'), ('prospect', b'{}'),
        ('prospect', b'{"listing_key": "\\ud800"}'), ('prospect', b'\xff'),
        ('session', b'{"max_price": NaN}'), ('peak_outfits', b'[]'),
        ('peak_outfits', b'{"render": "false"}'), ('peak_outfits', b'{"item_ids":[{}]}'),
        ('peak_outfits', b'{"max_outfits":"lots"}'), ('cohort_vote', b'{"label": true}'),
    ]:
        req = Request(demo_client.base + '/api/' + route, data=raw,
                      headers={'Content-Type': 'application/json', 'Origin': demo_client.base})
        with pytest.raises(HTTPError) as exc:
            urlopen(req)
        assert exc.value.code == 400 and json.load(exc.value)['error']
    assert demo_client.get('/api/closet')['prospects'] == []
    assert demo_client.get('/api/peak_outfits')['outfits'] == []


def test_duplicate_lens_upload_does_not_evict_another_search(demo_client, monkeypatch, tmp_path):
    import base64

    from lemon_app import lens, ranking

    app = demo_client.app
    monkeypatch.setattr(ranking, 'LENS_CROP_DIR', tmp_path)
    monkeypatch.setattr(lens, 'encode_lens_views', lambda *_: (app.catalog.vectors[:1], None, {}))

    def upload(n):
        data = base64.b64encode(bytes([n])).decode()
        return demo_client.post('/api/lens', {'image': data})['lens_id']

    first = upload(0)
    for i in range(1, 32):
        upload(i)
    upload(31)
    assert demo_client.get('/api/feed?lens_id=' + first)['lens_mode']
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(upload, range(32, 72)))
    assert len(set(ids)) == 40
    assert sum(demo_client.get('/api/feed?lens_id=' + lid)['lens_mode'] for lid in ids) == 32


def test_lens_missing_weights_gives_offline_fetch_command(demo_client, monkeypatch):
    import base64
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from lemon_app import lens

    def missing(*, repo_id, filename, local_files_only):
        assert local_files_only
        raise FileNotFoundError(filename)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=missing))
    monkeypatch.setattr(lens, '_MODELS', None)
    monkeypatch.setattr(lens, 'segment_garment', lambda image, slot: (None, {'segmented': False}))
    data = base64.b64encode(Path(demo_client.app.catalog.by_id[0]['path']).read_bytes()).decode()
    with pytest.raises(HTTPError) as exc:
        demo_client.post('/api/lens', {'image': data})
    assert exc.value.code == 400
    assert 'hf download timm/ViT-B-16-SigLIP open_clip_model.safetensors' in json.load(exc.value)['error']
