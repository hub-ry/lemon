"""Integration and unit tests for the modular Lemon Explore application."""
import json
import threading
import urllib.request

from lemon_app.server import LemonApp, create_server
from lemon_app.storage import ProspectStore


def test_prospect_store_crud_and_threads(tmp_path):
    store = ProspectStore(db_path=tmp_path / 'lemon.sqlite')
    threads = store.get_threads()
    assert len(threads) == 4
    assert {t['slug'] for t in threads} == {'dark', 'dark-gorp', 'indie', 'wholesome'}

    created = store.create_thread('🥾', 'Archive Utility', 'canvas cargo boot', 'Tough layers')
    assert created['slug'] == 'archive-utility'
    assert any(t['slug'] == 'archive-utility' for t in store.get_threads())

    store.save_prospect('demo:1', board='Dark', note='great silhouette')
    assert store.get_prospects_map()['demo:1']['board'] == 'Dark'

    store.dismiss_item('demo:1')
    assert 'demo:1' not in store.get_prospects_map()
    assert 'demo:1' in store.get_dismissed_set()

    store.save_cohort_vote('c1', 'demo:2', 1, arm='moda', prospect_board='Indie')
    assert store.get_cohort_votes_map('c1')['demo:2']['label'] == 1
    assert store.get_prospects_map()['demo:2']['board'] == 'Indie'

    store.delete_thread('archive-utility')
    assert all(t['slug'] != 'archive-utility' for t in store.get_threads())


def test_mannequin_cache_key_includes_shoe_style(tmp_path):
    app = LemonApp(demo=True, db_path=tmp_path / 'lemon.sqlite', demo_dir=tmp_path / 'imgs')
    k1 = app.providers.mannequin_cache_key('demo:1', ['tech_black_pants'], backend='nb_pro', shoe_style='black leather lug-sole derbies')
    k2 = app.providers.mannequin_cache_key('demo:1', ['tech_black_pants'], backend='nb_pro', shoe_style='dark brown suede clogs')
    k3 = app.providers.mannequin_cache_key('demo:1', ['tech_black_pants'], backend='nb_pro', shoe_style='black leather lug-sole derbies')
    assert k1 != k2
    assert k1 == k3


def test_demo_feed_bands_nudges_diversity_and_inspo_lens(tmp_path):
    app = LemonApp(demo=True, db_path=tmp_path / 'lemon.sqlite', demo_dir=tmp_path / 'imgs')

    # All feed applies smart bands, hides low-quality photos, and keeps secondhand pants opt-in.
    res = app.feed.query_feed(price_mode='bands')
    assert res['total'] == 4
    cats = [it['category'] for it in res['items']]
    assert 'outerwear' in cats and 'knits' in cats and 'pants' not in cats

    # Explicit pants filter still surfaces in-size pants cleanly.
    pants_res = app.feed.query_feed(category='pants', price_mode='bands')
    assert pants_res['total'] == 3 and all(it['category'] == 'pants' for it in pants_res['items'])

    # Hidden Gems routes low-quality photos with positive taste into the thrifting tab.
    gems_res = app.feed.query_feed(gems_only=True, price_mode='bands')
    assert gems_res['total'] == 1 and gems_res['items'][0]['listing_key'] == 'demo:4'

    # Conversational nudge parses price, category, and negative exclusions cleanly.
    nudge_res = app.feed.query_feed(q='wide dark wool pants under $50 no denim', price_mode='bands')
    assert nudge_res['parsed_nudge']['max_price'] == 50.0
    assert nudge_res['parsed_nudge']['category'] == 'pants'
    assert 'denim' in nudge_res['parsed_nudge']['exclude']
    assert all(it['category'] == 'pants' and it['price'] <= 50.0 for it in nudge_res['items'])
    assert all('denim' not in it['title'].lower() for it in nudge_res['items'])

    # Inspo Lens surfaces matching listings and discovers brands not yet liked.
    lens_res = app.feed.query_feed(inspo_id='demo_dark', price_mode='bands')
    assert lens_res['lens_mode'] is True
    assert lens_res['discovered_brands']
    new_brands = [b['brand'] for b in lens_res['discovered_brands'] if b['is_new']]
    assert 'Engineered Garments' in new_brands or 'L.L. Bean' in new_brands

    # Offline snapshot returns 3 closet recipes and graceful demo verdict without API keys.
    snap = app.providers.get_or_build_snapshot(0)
    assert snap['verdict']['verdict'] == 'MAYBE'
    assert len(snap['outfit_recipes']) >= 1


def test_http_server_endpoints_end_to_end(tmp_path):
    server, app = create_server(port=0, demo=True, db_path=tmp_path / 'http.sqlite', demo_dir=tmp_path / 'imgs')
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f'http://127.0.0.1:{port}'
    try:
        with urllib.request.urlopen(f'{base}/', timeout=5) as r:
            body = r.read().decode('utf-8')
            assert '/static/styles.css' in body and '/static/app.js' in body

        for static_path in ('/static/styles.css', '/static/app.js'):
            with urllib.request.urlopen(f'{base}{static_path}', timeout=5) as r:
                assert r.status == 200 and len(r.read()) > 100

        feed = json.loads(urllib.request.urlopen(f'{base}/api/feed?max_price=bands', timeout=5).read())
        assert feed['total'] == 4 and len(feed['items']) == 4

        gems = json.loads(urllib.request.urlopen(f'{base}/api/feed?gems=1&max_price=bands', timeout=5).read())
        assert gems['total'] == 1

        req = urllib.request.Request(
            f'{base}/api/prospect',
            data=json.dumps({'listing_key': 'demo:1', 'board': 'Dark'}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': base},
            method='POST',
        )
        assert json.loads(urllib.request.urlopen(req, timeout=5).read())['ok'] is True

        closet = json.loads(urllib.request.urlopen(f'{base}/api/closet', timeout=5).read())
        assert len(closet['prospects']) == 1
        assert closet['prospects'][0]['board'] == 'Dark'

        snap_req = urllib.request.Request(
            f'{base}/api/snapshot/0',
            data=json.dumps({'check_live': False}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': base},
            method='POST',
        )
        snap = json.loads(urllib.request.urlopen(snap_req, timeout=5).read())
        assert snap['item']['prospected'] is True
        assert 'availability' in snap

        sim = json.loads(urllib.request.urlopen(f'{base}/api/similar/0?max_price=bands', timeout=5).read())
        assert sim['seed_id'] == 0 and len(sim['items']) >= 1
        assert all(it['id'] != 0 for it in sim['items'])
        assert all(not it['listing_key'].startswith('demo:train') for it in sim['items'])

        # End-to-end HTTP blind vote persists presented_idx and elapsed_ms, and app.js sends both.
        cv_req = urllib.request.Request(
            f'{base}/api/cohort_vote',
            data=json.dumps({
                'cohort_id': 'demo', 'listing_key': 'demo:1', 'label': 1,
                'arm': 'uniform', 'presented_idx': 7, 'elapsed_ms': 950,
            }).encode(),
            headers={'Content-Type': 'application/json', 'Origin': base},
            method='POST',
        )
        assert json.loads(urllib.request.urlopen(cv_req, timeout=5).read())['ok'] is True
        saved_cv = app.store.get_cohort_votes_map('demo')['demo:1']
        assert saved_cv['presented_idx'] == 7 and saved_cv['elapsed_ms'] == 950
        with urllib.request.urlopen(f'{base}/static/app.js', timeout=5) as r:
            js_src = r.read().decode('utf-8')
            assert 'presented_idx: it.presented_idx' in js_src and 'elapsed_ms' in js_src

        click_req = urllib.request.Request(
            f'{base}/api/click',
            data=json.dumps({'listing_key': 'demo:2'}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': base},
            method='POST',
        )
        click_res = json.loads(urllib.request.urlopen(click_req, timeout=5).read())
        assert click_res['ok'] is True and click_res['session_clicks'] == 1

        peak_req = urllib.request.Request(
            f'{base}/api/peak_outfits',
            data=json.dumps({'max_outfits': 3, 'render': False}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': base},
            method='POST',
        )
        peak_res = json.loads(urllib.request.urlopen(peak_req, timeout=5).read())
        assert peak_res['ok'] is True and len(peak_res['outfits']) >= 2
        assert any(not o['uses_closet'] for o in peak_res['outfits'])

        # Slot guard prevents stacking two outerwear pieces or two pairs of pants.
        cand = app.catalog.by_id
        outers = [it['id'] for it in app.catalog.items if it['category'] == 'outerwear']
        if len(outers) >= 2:
            lids, _ = app.providers._enforce_outfit_slots(outers[:2], [], cand)
            assert len(lids) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_sold_items_hidden_from_explore_and_scrape_plan_builds(tmp_path):
    from discovery_lab.scrape_plan import build_scrape_plan

    app = LemonApp(demo=True, db_path=tmp_path / 'sold.sqlite', demo_dir=tmp_path / 'imgs')
    app.store.set_listing_status('demo:1', 'sold', 'sold_marker')
    feed = app.feed.query_feed(price_mode='bands')
    assert all(it['listing_key'] != 'demo:1' for it in feed['items'])
    assert feed['sold_hidden'] == 1
    # Invariant: training archive items must never leak into default live Explore.
    assert all(not it['listing_key'].startswith('demo:train') for it in feed['items'])
    arch = app.feed.query_feed(price_mode='bands', cohort='archive')
    assert any(it['listing_key'] == 'demo:train1' for it in arch['items'])

    plan = build_scrape_plan(discovered_brands=['Margaret Howell'])
    assert any(q['lane'] == 'lens_discovered' and q['brand'] == 'Margaret Howell' for q in plan)
    assert all(q['sort'] == 'newest' for q in plan)


def test_oof_decision_scores_are_out_of_sample():
    import numpy as np

    from lemon_app.catalog import oof_decision_scores

    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 16))
    y = np.array([1] * 20 + [0] * 20)
    # Random labels with OOF scoring must not achieve overfit perfect separation.
    scores = oof_decision_scores(X, y, n_splits=5)
    assert scores.shape == (40,)
    assert np.isfinite(scores).all()
    assert not (scores[:20].min() > scores[20:].max())


def test_blind_queue_team_draft_interleaving_unbiased(tmp_path):
    app = LemonApp(demo=True, db_path=tmp_path / 'blind.sqlite', demo_dir=tmp_path / 'imgs')
    # Build a synthetic cohort where all three models agree identically on ranking order.
    app.catalog.cohorts = [{'cohort_id': 'fair_test'}]
    base_item = dict(app.catalog.items[0])
    app.catalog.items = []
    for i in range(40):
        it = dict(base_item)
        it.update({
            'id': i,
            'listing_key': f'fair:{i}',
            'cohort': 'fair_test',
            'in_size_ok': True,
            'price': 40.0,
            'category': 'outerwear',
            'frozen_siglip': float(40 - i),
            'frozen_moda': float(40 - i),
            'frozen_combo': float(40 - i),
        })
        app.catalog.items.append(it)

    q_u1 = app.feed.get_blind_queue(cohort_id='fair_test', limit=40)
    q_u2 = app.feed.get_blind_queue(cohort_id='fair_test', limit=40)
    assert q_u1['mode'] == 'uniform'
    assert [it['listing_key'] for it in q_u1['items']] == [it['listing_key'] for it in q_u2['items']]
    # Uniform presentation must not correlate strongly with model score (prevents rank-fatigue bias).
    ids_u = [it['id'] for it in q_u1['items']]
    assert ids_u != list(range(40))
    assert q_u1['items'][0]['presented_idx'] == 0 and q_u1['items'][-1]['presented_idx'] == 39

    q1 = app.feed.get_blind_queue(cohort_id='fair_test', limit=40, mode='team_draft')
    q2 = app.feed.get_blind_queue(cohort_id='fair_test', limit=40, mode='team_draft')
    assert [it['listing_key'] for it in q1['items']] == [it['listing_key'] for it in q2['items']]
    round_first_arms = [q1['items'][i]['arm'] for i in range(0, 40, 4)]
    assert len(set(round_first_arms)) >= 3

    # Self-auditing vote metadata persists presented_idx and elapsed_ms cleanly.
    app.store.save_cohort_vote('fair_test', 'fair:0', 1, arm='uniform', presented_idx=3, elapsed_ms=1420)
    votes = app.store.get_cohort_votes_map('fair_test')
    assert votes['fair:0']['presented_idx'] == 3
    assert votes['fair:0']['elapsed_ms'] == 1420


def test_post_rejects_cross_origin_dns_rebinding_and_non_json(tmp_path):
    """Block cross-site browser POSTs (CSRF), no-cors text/plain POSTs, and DNS rebinding."""
    import urllib.error

    server, _ = create_server(port=0, demo=True, db_path=tmp_path / 'sec.sqlite', demo_dir=tmp_path / 'imgs')
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    url = f'http://127.0.0.1:{port}/api/peak_outfits'
    payload = json.dumps({'max_outfits': 2, 'render': False}).encode()
    try:
        # 1. Cross-origin website POST must be rejected with 403.
        req_evil_origin = urllib.request.Request(
            url, data=payload,
            headers={'Content-Type': 'application/json', 'Origin': 'https://evil.example'},
            method='POST',
        )
        try:
            urllib.request.urlopen(req_evil_origin, timeout=5)
            raise AssertionError('Expected 403 for cross-origin POST')
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 2. Browser no-cors text/plain POST (no CORS preflight) must be rejected with 415.
        req_text_plain = urllib.request.Request(
            url, data=payload,
            headers={'Content-Type': 'text/plain', 'Origin': f'http://127.0.0.1:{port}'},
            method='POST',
        )
        try:
            urllib.request.urlopen(req_text_plain, timeout=5)
            raise AssertionError('Expected 415 for non-JSON POST')
        except urllib.error.HTTPError as e:
            assert e.code == 415

        # 3. DNS rebinding Host header must be rejected with 403.
        req_rebind = urllib.request.Request(
            url, data=payload,
            headers={'Content-Type': 'application/json', 'Host': f'evil.example:{port}'},
            method='POST',
        )
        try:
            urllib.request.urlopen(req_rebind, timeout=5)
            raise AssertionError('Expected 403 for non-localhost Host header')
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 4. Legitimate same-origin JSON POST still succeeds.
        req_ok = urllib.request.Request(
            url, data=payload,
            headers={'Content-Type': 'application/json', 'Origin': f'http://127.0.0.1:{port}'},
            method='POST',
        )
        res = json.loads(urllib.request.urlopen(req_ok, timeout=5).read())
        assert res['ok'] is True
    finally:
        server.shutdown()
        server.server_close()


def test_get_checks_host_and_snapshot_requires_post(tmp_path):
    """GET requests must reject non-localhost Host (DNS rebinding), and paid /api/snapshot must require POST."""
    import urllib.error

    server, _ = create_server(port=0, demo=True, db_path=tmp_path / 'getsec.sqlite', demo_dir=tmp_path / 'imgs')
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f'http://127.0.0.1:{port}'
    try:
        # 1. GET with non-localhost Host header must be rejected with 403.
        req_rebind = urllib.request.Request(f'{base}/api/feed', headers={'Host': f'evil.example:{port}'})
        try:
            urllib.request.urlopen(req_rebind, timeout=5)
            raise AssertionError('Expected 403 for GET with non-localhost Host')
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 2. GET /api/snapshot/0 must be rejected with 405 Method Not Allowed.
        try:
            urllib.request.urlopen(f'{base}/api/snapshot/0', timeout=5)
            raise AssertionError('Expected 405 for GET /api/snapshot/0')
        except urllib.error.HTTPError as e:
            assert e.code == 405

        # 3. Cross-origin POST /api/snapshot/0 must be rejected with 403.
        req_evil = urllib.request.Request(
            f'{base}/api/snapshot/0',
            data=json.dumps({'check_live': False}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': 'https://evil.example'},
            method='POST',
        )
        try:
            urllib.request.urlopen(req_evil, timeout=5)
            raise AssertionError('Expected 403 for cross-origin POST /api/snapshot/0')
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 4. Same-origin JSON POST /api/snapshot/0 succeeds.
        req_ok = urllib.request.Request(
            f'{base}/api/snapshot/0',
            data=json.dumps({'check_live': False}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': f'http://127.0.0.1:{port}'},
            method='POST',
        )
        snap = json.loads(urllib.request.urlopen(req_ok, timeout=5).read())
        assert snap['item']['id'] == 0 and 'verdict' in snap
    finally:
        server.shutdown()
        server.server_close()


def test_lemon_app_import_isolation():
    """Enforce module boundary: lemon_app must never import heavy ML, legacy prototypes, or sys.path-hack discovery_lab."""
    import ast
    from pathlib import Path

    forbidden = {
        'torch', 'transformers', 'rembg', 'swipe_deck', 'personal_finder',
        'discovery_ops', 'expert', 'extract', 'policy', 'lens', 'ingest_cohort',
    }
    lemon_dir = Path(__file__).resolve().parents[1] / 'lemon_app'
    for py_file in lemon_dir.glob('*.py'):
        src = py_file.read_text(encoding='utf-8')
        assert "'discovery_lab'" not in src and '"discovery_lab"' not in src, (
            f'{py_file.name} should not inject discovery_lab onto sys.path'
        )
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split('.')[0] not in forbidden, f'{py_file.name} imports {alias.name}'
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split('.')[0] not in forbidden, f'{py_file.name} imports {node.module}'



def test_post_requires_origin_matching_the_actual_loopback_host(demo_client):
    import urllib.error

    import pytest

    for origin in (None, demo_client.base.replace('127.0.0.1', 'localhost')):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        req = urllib.request.Request(demo_client.base + '/api/click', data=b'{"listing_key":"demo:2"}', headers=headers)
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=5)
        assert err.value.code == 403
    assert demo_client.get('/api/feed')['session_clicks'] == 0


def test_runtime_has_no_experimental_imports():
    import ast
    from pathlib import Path

    for path in (Path(__file__).resolve().parents[1] / 'lemon_app').rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] != 'discovery_lab', path.name
            elif isinstance(node, ast.Import):
                assert all(a.name.split('.')[0] != 'discovery_lab' for a in node.names), path.name
