"""Provider boundaries: Gemini and BFL responses are faked at urlopen, everything else is real HTTP."""
import base64
import io
import json
import urllib.error
import urllib.request

import pytest

from lemon_app.config import SNAPSHOT_CACHE

GEMINI = 'generativelanguage.googleapis.com'
BFL = 'api.bfl.ai'
PNG = base64.b64encode(b'\x89PNG fake').decode()


def gemini_body(payload):
    return {'candidates': [{'content': {'parts': [payload]}}]}


class FakeUpstream:
    """Route Gemini/BFL calls to handlers, pass localhost calls through to the real server."""

    def __init__(self, monkeypatch):
        self.calls = []
        self.handlers = {}
        real = urllib.request.urlopen

        def fake(req, *args, **kwargs):
            url = req.full_url if isinstance(req, urllib.request.Request) else req
            for host, handler in self.handlers.items():
                if host in url:
                    body = json.loads(req.data) if getattr(req, 'data', None) else None
                    self.calls.append((host, url, body))
                    result = handler(url, body)
                    if isinstance(result, Exception):
                        raise result
                    raw = result if isinstance(result, bytes) else json.dumps(result).encode()
                    return _Resp(raw)
            return real(req, *args, **kwargs)

        monkeypatch.setattr(urllib.request, 'urlopen', fake)

    def count(self, host):
        return sum(1 for h, _, _ in self.calls if h == host)


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def upstream(monkeypatch):
    return FakeUpstream(monkeypatch)


def critic_verdict(score='82'):
    return gemini_body({'text': json.dumps({
        'verdict': 'BUY', 'score': score, 'brand_read': 'Barbour', 'price_verdict': 'STEAL',
        'price_note': 'Under brand median', 'fit_note': 'XL fits', 'archetype_note': 'Dark utility',
        'one_liner': 'Buy it.',
    })})


def test_demo_snapshot_does_not_write_into_real_cache(demo_client):
    before = set(SNAPSHOT_CACHE.glob('*.json')) if SNAPSHOT_CACHE.exists() else set()
    for item_id in range(3):
        demo_client.post(f'/api/snapshot/{item_id}', {'check_live': False})
    after = set(SNAPSHOT_CACHE.glob('*.json')) if SNAPSHOT_CACHE.exists() else set()
    assert after == before


def test_offline_placeholder_is_not_cached_once_key_is_added(demo_client, upstream):
    offline = demo_client.post('/api/snapshot/0', {'check_live': False})
    assert 'Offline' in offline['verdict']['one_liner']

    demo_client.app.providers.api_key = 'test-key'
    upstream.handlers[GEMINI] = lambda url, body: critic_verdict()
    live = demo_client.post('/api/snapshot/0', {'check_live': False})
    assert live['verdict']['verdict'] == 'BUY'
    assert upstream.count(GEMINI) == 1


def test_critic_is_grounded_in_price_and_cached_after_success(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    upstream.handlers[GEMINI] = lambda url, body: critic_verdict(score='82')

    snap = demo_client.post('/api/snapshot/0', {'check_live': False})
    assert snap['verdict']['score'] == 82
    prompt = upstream.calls[0][2]['contents'][0]['parts'][1]['text']
    assert '$110.00' in prompt and 'local brand median $175.0 across 10 listings' in prompt

    demo_client.post('/api/snapshot/0', {'check_live': False})
    assert upstream.count(GEMINI) == 1


def test_critic_failure_is_reported_and_retried(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    upstream.handlers[GEMINI] = lambda url, body: urllib.error.URLError('down')

    snap = demo_client.post('/api/snapshot/0', {'check_live': False})
    assert snap['verdict']['score'] == -1
    assert 'URLError' in snap['verdict']['one_liner']
    assert 'test-key' not in json.dumps(snap)

    upstream.handlers[GEMINI] = lambda url, body: critic_verdict()
    assert demo_client.post('/api/snapshot/0', {'check_live': False})['verdict']['verdict'] == 'BUY'


def test_peak_outfit_planner_output_is_cleaned(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    plan = {'outfits': [
        # Hallucinated id, a second jacket, a fake closet piece, and no bottoms.
        {'title': 'A', 'note': '', 'listing_ids': [0, 3, 999], 'closet_ids': ['charcoal_snap', 'ghost'], 'shoes': 'derbies'},
        # Catalog-only top with no bottoms.
        {'title': 'B', 'note': '', 'listing_ids': [2], 'closet_ids': [], 'shoes': 'clogs'},
    ]}
    upstream.handlers[GEMINI] = lambda url, body: gemini_body({'text': json.dumps(plan)})

    res = demo_client.post('/api/peak_outfits', {'item_ids': [0, 3, 2, 4], 'max_outfits': 2, 'render': False})
    a, b = res['outfits']

    assert [it['id'] for it in a['items']] == [0]
    assert [c['id'] for c in a['closet_items']] == ['charcoal_snap', 'tech_black_pants']
    assert b['closet_items'] == []
    cats = [demo_client.app.catalog.by_id[it['id']]['category'] for it in b['items']]
    assert cats == ['knits', 'pants']


def test_peak_outfit_planner_garbage_falls_back_to_rules(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    upstream.handlers[GEMINI] = lambda url, body: gemini_body({'text': 'not json'})

    res = demo_client.post('/api/peak_outfits', {'max_outfits': 3, 'render': False})
    assert res['ok'] is True and len(res['outfits']) >= 2
    assert any(not o['uses_closet'] for o in res['outfits'])


def test_mannequin_falls_back_to_gemini_when_bfl_fails_and_caches(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    demo_client.app.providers.bfl_key = 'bfl-key'
    upstream.handlers[BFL] = lambda url, body: urllib.error.HTTPError(url, 500, 'boom', {}, None)
    upstream.handlers[GEMINI] = lambda url, body: gemini_body({'inlineData': {'mimeType': 'image/png', 'data': PNG}})

    first = demo_client.post('/api/mannequin', {'item_id': 0})
    assert first['ok'] is True and first['backend'] == 'gemini_31_lite' and first['cached'] is False
    assert upstream.count(BFL) == 1 and upstream.count(GEMINI) == 1

    second = demo_client.post('/api/mannequin', {'item_id': 0})
    assert second['cached'] is True and second['mannequin_url'] == first['mannequin_url']
    assert len(upstream.calls) == 2


def test_mannequin_without_keys_makes_no_network_call(demo_client, upstream):
    upstream.handlers[GEMINI] = lambda url, body: AssertionError('should not call Gemini')
    upstream.handlers[BFL] = lambda url, body: AssertionError('should not call BFL')

    res = demo_client.post('/api/mannequin', {'item_id': 0})
    assert res['ok'] is False and 'Offline demo mode' in res['error']
    assert upstream.calls == []


def test_peak_outfit_keeps_shirt_palette_separate(demo_client, upstream, tmp_path):
    from PIL import Image

    shirt = Image.new('RGB', (100, 100), 'tan')
    shirt.paste('#485460', (20, 20, 80, 80))
    shirt.save(tmp_path / 'shirt.png')
    demo_client.app.catalog.by_id[4]['path'] = tmp_path / 'shirt.png'
    demo_client.app.providers.api_key = 'test-key'
    plan = {'outfits': [{'title': 'Layers', 'note': '', 'listing_ids': [0, 4, 1],
                         'closet_ids': [], 'shoes': 'sneakers'}]}

    def respond(url, body):
        if 'responseModalities' in body['generationConfig']:
            return gemini_body({'inlineData': {'mimeType': 'image/png', 'data': PNG}})
        return gemini_body({'text': json.dumps(plan)})

    upstream.handlers[GEMINI] = respond
    demo_client.post('/api/peak_outfits', {'item_ids': [0, 4, 1], 'max_outfits': 1, 'render': True})
    prompt = upstream.calls[-1][2]['contents'][0]['parts'][-1]['text']
    assert any('Image 2 (SHIRT / TOP ONLY)' in line and '#485460' in line for line in prompt.splitlines())


def test_critic_ranking_survives_reload_but_expires_on_price_change(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    verdict = dict(verdict='PASS', score=20, one_liner='Cuffs need repair')
    upstream.handlers[GEMINI] = lambda url, body: gemini_body({'text': json.dumps(verdict)})
    url = '/api/feed?category=pants'
    assert demo_client.get(url)['items'][0]['listing_key'] == 'demo:2'
    demo_client.post('/api/snapshot/1', {'check_live': False})
    demo_client.post('/api/cohort/reload', {})
    assert demo_client.get(url)['items'][0]['listing_key'] != 'demo:2'
    assert upstream.count(GEMINI) == 1
    demo_client.app.catalog.by_id[1]['price'] = 37
    demo_client.post('/api/snapshot/1', {'check_live': False})
    assert upstream.count(GEMINI) == 2
    assert '$37.00' in upstream.calls[-1][2]['contents'][0]['parts'][1]['text']


def test_peak_outfits_cannot_add_a_measured_misfit_or_dismissed_pants(demo_client):
    demo_client.app.catalog.by_key['demo:2']['measurements'] = [
        dict(dimension='inseam', value=29, unit='in', source='description')]
    demo_client.post('/api/dismiss', {'listing_key': 'demo:6'})
    res = demo_client.post('/api/peak_outfits', {'item_ids': [0, 2], 'render': False})
    chosen = {it['listing_key'] for outfit in res['outfits'] for it in outfit['items']}
    assert not chosen.intersection({'demo:2', 'demo:6'})
    assert 'demo:8' in chosen


def test_peak_rotates_outerwear_and_reuses_only_after_exhaustion(demo_client):
    def pick():
        response = demo_client.post('/api/peak_outfits', {'item_ids': [0, 3], 'max_outfits': 1, 'render': False})
        return response['outfits'][0]['items'][0]['id']

    assert [pick(), pick(), pick()] == [0, 3, 0]


def test_peak_replaces_repeated_jacket_in_model_output(demo_client, upstream):
    demo_client.app.providers.api_key = 'test-key'
    plan = {'outfits': [{'listing_ids': [0, 1]}] * 2}
    upstream.handlers[GEMINI] = lambda url, body: gemini_body({'text': json.dumps(plan)})
    response = demo_client.post('/api/peak_outfits', {'item_ids': [0, 3], 'max_outfits': 2, 'render': False})
    assert [o['items'][0]['id'] for o in response['outfits']] == [0, 3]


def test_closet_renders_prospects_with_owned_pieces(demo_client, monkeypatch):
    def render(ids, closet_ids, **kwargs):
        return {'ok': True, 'ids': ids, 'closet_ids': closet_ids}

    monkeypatch.setattr(demo_client.app.providers, 'generate_multi_item_mannequin', render)
    demo_client.post('/api/prospect', {'listing_key': 'demo:1'})
    data = {'prospect_keys': ['demo:1'], 'closet_ids': ['tech_black_pants']}
    assert demo_client.post('/api/mannequin', data) == {'ok': True, 'ids': [0], 'closet_ids': ['tech_black_pants']}
    demo_client.post('/api/unprospect', {'listing_key': 'demo:1'})
    assert not demo_client.post('/api/mannequin', data)['ok']


def test_peak_gallery_survives_restart_and_catalog_changes(demo_client, upstream):
    from lemon_app.server import LemonApp

    app = demo_client.app
    choice = {'item_ids': [0, 3], 'max_outfits': 1, 'render': False}
    assert demo_client.get('/api/peak_outfits')['outfits'] == []
    first = demo_client.post('/api/peak_outfits', choice)['outfits']
    restarted = LemonApp(demo=True, db_path=app.store.db_path, demo_dir=app.providers.mannequin_cache.parent)
    app.providers = restarted.providers
    assert demo_client.get('/api/peak_outfits')['outfits'] == first
    second = demo_client.post('/api/peak_outfits', choice)['outfits']
    assert second[0]['items'][0]['id'] == 3
    assert demo_client.get('/api/peak_outfits')['outfits'] == second + first
    del app.providers.catalog.by_key['demo:1']
    unavailable = demo_client.get('/api/peak_outfits')['outfits'][1]['items'][0]
    assert unavailable['id'] is None and not unavailable['photo']
    assert not upstream.calls


def test_prior_renders_stay_separate_from_new_try_ons(tmp_path):
    from lemon_app.server import LemonApp

    folder = tmp_path / 'imgs' / 'mannequins'
    folder.mkdir(parents=True)
    (folder / 'abcdef123456789000.png').write_bytes(b'prior')
    for _ in range(2):
        app = LemonApp(demo=True, db_path=tmp_path / 'db.sqlite', demo_dir=folder.parent)
        assert app.providers.peak_gallery()['earlier_renders'] == ['/photo/mannequin/abcdef123456789000.png']
        (folder / 'abcdef123456789001.png').write_bytes(b'new')


def test_delete_single_peak_keeps_siblings_and_rotation(demo_client):
    from lemon_app.server import LemonApp

    generated = demo_client.post('/api/peak_outfits', {'item_ids': [0, 3], 'render': False})['outfits']
    first, second = generated
    app = demo_client.app
    history = app.store.peak_leads()
    path = '/api/peak_outfits/delete'
    assert demo_client.post(path, {'peak_id': first['peak_id']})['ok']
    app.providers = LemonApp(demo=True, db_path=app.store.db_path,
                             demo_dir=app.providers.mannequin_cache.parent).providers
    assert demo_client.get('/api/peak_outfits')['outfits'] == [second]
    assert not demo_client.post(path, {'peak_id': first['peak_id']})['ok']
    assert demo_client.post(path, {'peak_id': second['peak_id']})['ok']
    assert not demo_client.get('/api/peak_outfits')['outfits']
    assert app.store.peak_leads() == history


def test_peak_deletion_prevents_repeating_pair_and_keeps_listing(demo_client, upstream):
    choice = {'item_ids': [0], 'max_outfits': 1, 'render': False}
    first = demo_client.post('/api/peak_outfits', choice)['outfits'][0]
    assert first['closet_items']
    demo_client.post('/api/peak_outfits/delete', {'peak_id': first['peak_id']})
    next_look = demo_client.post('/api/peak_outfits', choice)['outfits'][0]
    assert not next_look['closet_items']
    assert next_look['items'][0]['id'] == 0
    assert not upstream.calls


def test_prior_render_feedback_changes_pairing_without_network(demo_client, upstream):
    from PIL import Image

    from lemon_app.server import LemonApp

    app = demo_client.app
    folder = app.providers.mannequin_cache
    path = folder / 'abcdef123456789000.png'
    photo = Image.new('RGB', (120, 180), (48, 62, 46))
    photo.paste((28, 30, 32), (0, 90, 120, 180))
    photo.save(path)
    archive = LemonApp(demo=True, db_path=folder.parent / 'archive.sqlite', demo_dir=folder.parent)
    app.store, app.providers = archive.store, archive.providers
    choice = {'item_ids': [0, 3], 'max_outfits': 1, 'render': False}
    url = demo_client.get('/api/peak_outfits')['earlier_renders'][0]
    assert demo_client.post('/api/peak_outfits/delete', {'peak_id': url})['ok']
    assert not path.exists()
    assert not demo_client.post('/api/peak_outfits/delete', {'peak_id': url})['ok']
    look = demo_client.post('/api/peak_outfits', choice)['outfits'][0]
    assert look['items'][0]['id'] == 3
    assert not upstream.calls


def test_measured_drape_and_updated_evidence_reach_image_provider(demo_client, upstream):
    app = demo_client.app
    app.providers.api_key = 'fake'
    upstream.handlers[GEMINI] = lambda *_: gemini_body({'inlineData': {'data': PNG}})
    pants = app.catalog.by_id[1]
    pants['measurements'] = [{'dimension': 'inseam', 'value': 81.28, 'unit': 'cm', 'source': 'seller'}]
    body = {'item_id': 1, 'backend': 'nb_pro'}
    first = demo_client.post('/api/mannequin', body)
    def prompt():
        return upstream.calls[-1][2]['contents'][0]['parts'][-1]['text']
    assert '81.28 cm' in prompt() and '2.54 cm shorter' in prompt()
    assert 'clean break' not in prompt()
    pants['measurements'][0].update(value=35, unit='in')
    second = demo_client.post('/api/mannequin', body)
    assert first['mannequin_url'] != second['mannequin_url']
    assert '5.08 cm longer' in prompt()
    assert demo_client.post('/api/mannequin', body)['cached']
    pants['measurements'].append({'dimension': 'inseam', 'value': 29, 'unit': 'in', 'source': 'tag'})
    demo_client.post('/api/mannequin', body)
    assert 'conflict' in prompt() and 'longer' not in prompt()
    assert 'shorter' not in prompt()


def test_multi_item_fit_uses_correct_image_and_no_invented_measurements(demo_client, upstream):
    app = demo_client.app
    app.providers.api_key = 'fake'
    upstream.handlers[GEMINI] = lambda *_: gemini_body({'inlineData': {'data': PNG}})
    for key in ('demo:1', 'demo:2'):
        demo_client.post('/api/prospect', {'listing_key': key})
    app.catalog.by_id[0]['measurements'] = [
        {'dimension': 'body_length', 'value': 26, 'unit': 'in', 'source': 'seller'},
        {'dimension': 'pit_to_pit', 'value': 56, 'unit': 'cm', 'source': 'seller'},
    ]
    assert demo_client.post('/api/mannequin', {'prospect_keys': ['demo:1', 'demo:2']})['ok']
    prompt = upstream.calls[-1][2]['contents'][0]['parts'][-1]['text']
    assert 'Image 1' in prompt and '2.54 cm shorter' in prompt and '56 cm' in prompt
    assert 'Image 2' in prompt and 'inseam unknown' in prompt and 'clean break' not in prompt


def test_sweep_requires_sale_evidence(demo_client, upstream):
    catalog = demo_client.app.catalog
    catalog.demo = False
    cases = {
        'demo:1': (404, b'', 'unknown'),
        'demo:3': (200, b'{"is_sold":true}', 'sold'),
        'demo:4': (200, b'{"is_sold":false}', 'active'),
        'demo:5': (None, b'', 'unknown'),
        'demo:7': (403, b'', 'unknown'),
    }
    for key, (code, body, _) in cases.items():
        url = 'https://store.test/' + key
        catalog.by_key[key]['url'] = url
        demo_client.post('/api/prospect', {'listing_key': key})
        if code is None:
            upstream.handlers[url] = lambda *_: urllib.error.URLError('offline')
        elif code == 200:
            upstream.handlers[url] = lambda *_args, body=body: body
        else:
            upstream.handlers[url] = lambda url, _, code=code: urllib.error.HTTPError(url, code, '', {}, None)

    before = {row['listing_key'] for row in demo_client.get('/api/feed?max_price=bands')['items']}
    assert {'demo:1', 'demo:3', 'demo:5'} <= before
    sweep = demo_client.post('/api/liveness/sweep', {})
    assert {k: v['status'] for k, v in sweep['results'].items()} == {k: v[2] for k, v in cases.items()}
    assert sweep['sold'] == 1
    feed = demo_client.get('/api/feed?max_price=bands')
    keys = {row['listing_key'] for row in feed['items']}
    assert keys == before - {'demo:3'}


def test_startup_repairs_only_legacy_http_sales(demo_client):
    from lemon_app.storage import ProspectStore

    store = demo_client.app.store
    for key, reason in [('demo:1', 'http_404'), ('demo:3', 'sold_marker')]:
        store.set_listing_status(key, 'sold', reason)
    ProspectStore(store.db_path)
    feed = demo_client.get('/api/feed?max_price=bands')
    assert feed['sold_hidden'] == 1
    assert store.get_listing_status('demo:1')['status'] == 'unknown'
    assert store.get_listing_status('demo:3')['status'] == 'sold'
